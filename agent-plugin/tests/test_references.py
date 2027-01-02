"""Tests that the pages of the agent plugin only name commands, files and skills that exist."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from pyramids.base.georeference import GeoReference
from pyramids.cli import _build_parser, main
from pyramids.dataset import Dataset

_PLUGIN = Path(__file__).resolve().parents[1]
_ROOT = _PLUGIN.parent
_SKILLS = _PLUGIN / "skills"
_SKILL_PAGES = sorted(_SKILLS.glob("*/SKILL.md"))
_EVALS = _PLUGIN / "evals"
_WORKFLOWS = _ROOT / ".github" / "workflows"
_DOCS_PAGE = _ROOT / "docs" / "claude-code-plugin.md"
_PAGES = [
    _DOCS_PAGE,
    _PLUGIN / "README.md",
    _EVALS / "README.md",
    *sorted(_SKILLS.glob("**/*.md")),
]

#: What Claude may do in the cases of each group, which `claude plugin eval --tag` selects.
_TAGS = {"chat", "live", "no-pyramids"}

#: The skills that run `pyramids` on the user's files. `install-pyramids` is the sixth one.
_DATA_SKILLS = {
    "convert-data",
    "crop-and-reproject",
    "extract-values",
    "inspect-data",
    "summarise-time",
}


def _commands(text: str) -> list[str]:
    """Return every `pyramids ...` command in a text, each on one line."""
    text = text.replace("\\\n", " ")
    inline = re.findall(r"(?<!`)`(pyramids [^`]+)`(?!`)", text)
    blocks = "\n".join(re.findall(r"```bash\n(.*?)```", text, re.DOTALL))
    fenced = re.findall(r"^\s*(pyramids .+)$", blocks, re.MULTILINE)
    return [" ".join(command.split()) for command in inline + fenced]


@cache
def _parser() -> argparse.ArgumentParser:
    """Return the parser of the `pyramids` command, built once for all tests."""
    return _build_parser()


def _groups(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """Return the subcommands of a parser by their name."""
    return {
        name: child
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
        for name, child in action.choices.items()
    }


def _helps(parser: argparse.ArgumentParser) -> dict[str, str]:
    """Return the one-line help of each subcommand of a parser."""
    return {
        choice.dest: choice.help or ""
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
        for choice in action._choices_actions
    }


def _wrong_parts(command: str) -> tuple[list[str], list[str]]:
    """Return the parts of a command that the CLI does not have, and the ones that it deprecates."""
    parser = _parser()
    unknown: list[str] = []
    deprecated: list[str] = []
    is_value = False
    for word in shlex.split(command)[1:]:
        flag, has_value, _ = word.partition("=")
        if is_value:
            is_value = False
        elif re.match(r"--?[a-zA-Z]", word):
            option = parser._option_string_actions.get(flag)
            unknown += [] if option else [flag]
            is_value = bool(option) and option.nargs is None and not has_value
        elif word in _groups(parser):
            deprecated += [word] if "deprecated" in _helps(parser).get(word, "") else []
            parser = _groups(parser)[word]
        elif _groups(parser):
            unknown.append(word)
    return unknown, deprecated


def _unknown_parts(command: str) -> list[str]:
    """Return the subcommands and options of a command that the CLI does not have."""
    return _wrong_parts(command)[0]


def _header(page: Path) -> dict[str, Any]:
    """Return the settings between the two `---` lines at the top of a page."""
    header: dict[str, Any] = yaml.safe_load(
        page.read_text(encoding="utf-8").split("---\n")[1]
    )
    return header


def _description(skill: Path) -> str:
    """Return the text by which Claude decides whether to use a skill."""
    description: str = _header(skill)["description"]
    return description


def _cases() -> dict[str, dict[str, Any]]:
    """Return the settings of every eval case by its name."""
    return {
        prompt.parent.name: _header(prompt)
        for prompt in sorted(_EVALS.glob("*/prompt.md"))
    }


def _expected_skills(case: str) -> set[str]:
    """Return the skills that the checks of a case want Claude to start."""
    grader = _EVALS / case / "graders" / "skill-used.md"
    text = grader.read_text(encoding="utf-8") if grader.is_file() else ""
    return set(re.findall(r"\)\?([\w-]+)\"", text))


_COMMANDS = sorted(
    {c for page in _PAGES for c in _commands(page.read_text(encoding="utf-8"))}
)


def test_commands_are_read_from_a_text():
    """Commands in a sentence and in a bash block are both read, with split lines joined."""
    text = "Run `pyramids plugins list`.\n\n```bash\npyramids raster info \\\n    a.tif\n```\n"
    assert _commands(text) == ["pyramids plugins list", "pyramids raster info a.tif"]


@pytest.mark.parametrize(
    ("command", "unknown"),
    [
        ("dataset info a.tif", ["dataset", "info", "a.tif"]),
        ("raster inspect a.tif", ["inspect", "a.tif"]),
        ("raster clip a.tif b.tif --mask area.geojson", ["--mask"]),
        ("raster crop a.tif b.tif --bbox -1 0 1 2", []),
        ("--format json raster info a.tif", []),
        ("raster reproject a.tif b.tif --crs=4326 --overwrite", []),
    ],
)
def test_unknown_parts_are_found(command, unknown):
    """A wrong command, subcommand or option is reported, and a right one is not."""
    assert _unknown_parts(f"pyramids {command}") == unknown


@pytest.mark.parametrize(
    ("command", "deprecated"),
    [
        ("raster warp a.tif b.tif --crs 4326", ["warp"]),
        ("vector warp a.geojson b.geojson --crs 4326", ["warp"]),
        ("raster reproject a.tif b.tif --crs 4326", []),
    ],
)
def test_deprecated_parts_are_found(command, deprecated):
    """An alias that the CLI deprecates is reported, and the command that replaces it is not."""
    assert _wrong_parts(f"pyramids {command}") == ([], deprecated)


def test_the_pages_were_read():
    """The checks below would pass on empty lists, so make sure that they are not empty."""
    assert len(_COMMANDS) >= 25
    assert {page.parent.name for page in _SKILL_PAGES} == _DATA_SKILLS | {
        "install-pyramids"
    }


@pytest.mark.parametrize("command", _COMMANDS)
def test_command_exists(command):
    """Every command on the plugin's pages is a real one, with real options, and not deprecated."""
    assert _wrong_parts(command) == ([], [])


def test_every_skill_is_documented():
    """The README and the documentation page name every skill."""
    names = {skill.parent.name for skill in _SKILL_PAGES}
    assert names
    for page in (_PLUGIN / "README.md", _DOCS_PAGE):
        text = page.read_text(encoding="utf-8")
        assert {name for name in names if f"`/pyramids:{name}`" not in text} == set()


def test_the_descriptions_are_not_cut():
    """Claude Code cuts a description after 1,536 characters, and all skills of a user share a budget."""
    lengths = [len(_description(skill)) for skill in _SKILL_PAGES]
    assert lengths
    assert max(lengths) <= 1536
    assert sum(lengths) <= 3000


def test_every_skill_has_the_name_of_its_folder():
    """Claude Code shows a skill by the name in its header, which the README and the evals take from the folder."""
    for skill in _SKILL_PAGES:
        assert _header(skill)["name"] == skill.parent.name


def test_every_link_between_the_skills_leads_somewhere():
    """A link in a skill or a guide names a file that exists, and a heading that is in it."""
    links = 0
    broken = []
    for page in _SKILLS.glob("**/*.md"):
        text = page.read_text(encoding="utf-8")
        for path, heading in re.findall(r"\]\(([\w./-]*\.md)?(?:#([\w-]+))?\)", text):
            links += 1
            target = page.parent / path if path else page
            lines = target.read_text(encoding="utf-8") if target.is_file() else ""
            titles = re.findall(r"(?m)^#+ (.+)$", lines)
            known = {
                re.sub(r"[^\w -]", "", t).lower().replace(" ", "-") for t in titles
            }
            if not lines or (heading and heading not in known):
                broken.append((page.name, path, heading))
    assert links
    assert broken == []


def test_the_skills_name_each_other_correctly():
    """Every "use the ... skill" names a skill of this plugin, and every data skill names the one that installs."""
    names = {skill.parent.name for skill in _SKILL_PAGES}
    named = {}
    for page in _SKILLS.glob("**/*.md"):
        text = page.read_text(encoding="utf-8")
        named[page] = set(re.findall(r"`([\w-]+)`\s+skill", text))
        assert named[page] <= names
    for name in _DATA_SKILLS:
        assert "install-pyramids" in named[_SKILLS / name / "SKILL.md"]


@pytest.mark.parametrize(
    ("rule", "skills"),
    [
        (
            "If `pyramids` is not found, use the `install-pyramids` skill.",
            _DATA_SKILLS,
        ),
        (
            "Take the options of a command from its `--help`, never from memory.",
            _DATA_SKILLS,
        ),
        (
            "Ask before you replace a file. Add `--overwrite` only after the user agreed.",
            _DATA_SKILLS - {"inspect-data"},
        ),
    ],
)
def test_a_rule_is_the_same_in_every_skill(rule, skills):
    """A rule that several skills need is word for word the same in all of them."""
    texts = {
        skill.parent.name: " ".join(skill.read_text(encoding="utf-8").split())
        for skill in _SKILL_PAGES
    }
    assert {name for name, text in texts.items() if rule in text} == skills


@pytest.mark.parametrize(
    ("step", "names"),
    [
        ("## 1. Find", ("**A uv project", "**A pixi project", "**`.venv`")),
        ("## 4. Ask", ("| `uv.lock`", "| `pixi.toml`", "| `.venv`")),
    ],
)
def test_a_project_file_comes_before_its_environment(step, names):
    """The next `uv sync` removes what was installed into `.venv` directly, so `uv.lock` comes first."""
    skill = (_SKILLS / "install-pyramids" / "SKILL.md").read_text(encoding="utf-8")
    section = skill.split(step)[1].split("\n## ")[0]
    order = [section.index(name) for name in names]
    assert order == sorted(order)


def test_the_package_has_its_name_on_pypi():
    """`pyramids` on PyPI is another project, so every command that installs names `pyramids-core`."""
    skill = (_SKILLS / "install-pyramids" / "SKILL.md").read_text(encoding="utf-8")
    installs = re.findall(
        r"(?:uv add|uv pip install|pip install|pixi add)[^`|\n]*", skill
    )
    assert len(installs) >= 5
    wrong = [
        command
        for command in installs
        if re.search(r"\bpyramids\b(?!-)", command) and "conda-forge" not in command
    ]
    assert wrong == []


def test_the_docs_page_is_in_the_navigation():
    """The page for users is in the site's navigation, and the page about companion packages links to it."""
    navigation = (_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert "- Claude Code plugin: claude-code-plugin.md" in navigation
    plugins = (_ROOT / "docs" / "plugins.md").read_text(encoding="utf-8")
    assert "(claude-code-plugin.md)" in plugins


def test_every_case_is_in_one_group():
    """A case has one of the three tags, and only a case with a shell lists the tools that need a grant."""
    cases = _cases()
    assert len(cases) >= 9
    for name, case in cases.items():
        assert len(case["tags"]) == 1 and set(case["tags"]) <= _TAGS, name
        gated = {"Bash", "Write"} & set(case["allowed_tools"])
        assert gated == (set() if case["tags"] == ["chat"] else {"Bash", "Write"}), name
    tags = [case["tags"][0] for case in cases.values()]
    assert set(tags) == _TAGS
    assert tags.count("no-pyramids") >= 2


def test_every_skill_has_a_case():
    """The checks of the cases name real skills, and every skill is what at least one case expects."""
    names = {skill.parent.name for skill in _SKILL_PAGES}
    expected = {case: _expected_skills(case) for case in _cases()}
    assert set().union(*expected.values()) == names
    assert all(len(skills) <= 1 for skills in expected.values())


def test_the_case_without_a_skill_names_every_skill():
    """The request for a download must start no skill, so its checks name all of them."""
    graders = sorted((_EVALS / "download-request" / "graders").glob("*.md"))
    text = "".join(grader.read_text(encoding="utf-8") for grader in graders)
    patterns = re.findall(r"input_match: '(.+)'", text)
    assert (
        len(patterns) == len(graders) == text.count("max: 0") == text.count("arm: both")
    )
    for skill in _SKILL_PAGES:
        called = f'{{"skill": "pyramids:{skill.parent.name}"}}'
        assert any(re.search(pattern, called) for pattern in patterns), (
            skill.parent.name
        )


def test_every_setup_copies_files_that_exist():
    """A case with a setup script names it, and the script only takes files that `files/` has."""
    scripts = sorted(_EVALS.glob("*/setup.sh"))
    assert len(scripts) >= 5
    for script in scripts:
        case = yaml.safe_load((script.parent / "case.yaml").read_text(encoding="utf-8"))
        assert case["name"] == script.parent.name
        assert case["context"]["scaffold_script"] == script.name
        copied = re.findall(r"\.\./files/([\w.-]+)", script.read_text(encoding="utf-8"))
        assert copied
        assert [
            name for name in copied if not (_EVALS / "files" / name).is_file()
        ] == []


def test_the_evals_page_lists_every_case():
    """The README of the evals has a row for each case, with the tag that the case has."""
    readme = (_EVALS / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## The three groups\n")[1].split("\n## ")[0]
    documented = dict(re.findall(r"(?m)^\| `([\w-]+)` \| `([\w-]+)` \|", section))
    assert documented == {name: case["tags"][0] for name, case in _cases().items()}


def test_the_evals_workflow_runs_the_documented_commands():
    """The workflow has the cost limits and the web addresses of the README, and hides the token from pull requests."""
    readme = (_EVALS / "README.md").read_text(encoding="utf-8")
    workflow = (_WORKFLOWS / "agent-plugin-evals.yml").read_text(encoding="utf-8")
    for option in (r"--max-cost-usd (\d+)", r"WebFetch\(domain:(.+?)\)"):
        documented = re.findall(option, readme.split("\n## What it costs\n")[0])
        assert re.findall(option, workflow) == documented != []
    for tag in _TAGS:
        assert f"--tag {tag} " in readme
    assert f"for TAG in {' '.join(sorted(_TAGS))}; do" in workflow
    steps = yaml.safe_load(workflow)["jobs"]["evals"]["steps"]
    with_secret = [step for step in steps if "secrets." in str(step)]
    assert [step["if"] for step in with_secret] == [
        "github.event_name == 'workflow_dispatch'"
    ]


def test_the_evals_workflow_has_the_documented_options():
    """The README lists the options of the workflow with their defaults, and every model."""
    readme = (_EVALS / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## On GitHub\n")[1].split("\n## ")[0]
    documented = dict(re.findall(r"(?m)^\| `(\w+)` \| `?([^`|]+?)`? \|", section))
    workflow = (_WORKFLOWS / "agent-plugin-evals.yml").read_text(encoding="utf-8")
    # YAML reads the key `on` as `True`.
    options = yaml.safe_load(workflow)[True]["workflow_dispatch"]["inputs"]
    defaults = {
        name: str(option.get("default", "the selected branch"))
        for name, option in options.items()
    }
    assert defaults == documented
    assert all(f"`{model}`" in section for model in options["model"]["options"])
    assert '--model "$MODEL"' in workflow
    # `refs/heads/` keeps the code of a fork away from the token.
    assert (
        "ref: ${{ inputs.branch && format('refs/heads/{0}', inputs.branch)" in workflow
    )


def test_every_secret_is_documented():
    """The plugin's README has a row for each secret of the evals and of the marketplace workflow."""
    names = ("agent-plugin-evals.yml", "marketplace.yml")
    workflows = "".join(
        (_WORKFLOWS / name).read_text(encoding="utf-8") for name in names
    )
    # GitHub gives `GITHUB_TOKEN` to every workflow by itself.
    used = set(re.findall(r"secrets\.(\w+)", workflows)) - {"GITHUB_TOKEN"}
    readme = (_PLUGIN / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## Secrets\n")[-1].split("\n## ")[0]
    assert used == set(re.findall(r"(?m)^\| `(\w+)` \|", section)) != set()


def test_a_gap_without_a_name_gets_one_before_a_stack_is_summarised(tmp_path):
    """The commands for a stack leave out the no-data number that a file names, so the skill's command names it."""
    skill = (_SKILLS / "summarise-time" / "SKILL.md").read_text(encoding="utf-8")
    commands = [c for c in _commands(skill) if "change-no-data" in c]
    assert len(commands) == 1
    # Python before 3.14 refuses `--old-value -3.4e+38`, so the page writes the `=`.
    assert "--old-value=VALUE --new-value=NEW" in commands[0]
    assert skill.index(" change-no-data ") < skill.index("\n## 4. Summarise\n")
    source, copy = tmp_path / "day.tif", tmp_path / "copy.tif"
    Dataset.from_array(
        np.array([[-9999, 1], [2, 3]], dtype="int16"),
        no_data_value=None,
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=32618),
    ).io.to_file(source)
    values = {"INPUT": str(source), "COPY": str(copy)}
    words = [
        values.get(word, word.replace("VALUE", "-9999").replace("NEW", "-9999"))
        for word in shlex.split(commands[0])[1:]
    ]
    assert main(words) == 0
    named = Dataset.read_file(copy)
    assert named.no_data_value[0] == -9999
    assert named.io.read_array().tolist() == [[-9999, 1], [2, 3]]


def test_the_workflow_starts_for_every_file_that_the_tests_read():
    """A change in a file that a test reads starts the tests, for a pull request and on `main`."""
    workflow = yaml.safe_load((_WORKFLOWS / "agent-plugin.yml").read_text("utf-8"))
    read = {
        "agent-plugin/**",
        "docs/claude-code-plugin.md",
        "docs/plugins.md",
        "mkdocs.yml",
        "pyproject.toml",
        *(
            f".github/workflows/{name}.yml"
            for name in ("agent-plugin", "agent-plugin-evals", "marketplace")
        ),
    }
    # YAML reads the key `on` as `True`.
    for event in ("pull_request", "push"):
        assert read - set(workflow[True][event]["paths"]) == set(), event


def test_the_checks_of_the_cases_name_real_commands():
    """A case that waits for a command which the CLI does not have could never pass."""
    checks = sorted(_EVALS.glob("*/graders/right-command.md"))
    text = "".join(check.read_text(encoding="utf-8") for check in checks)
    commands = re.findall(r"pyramids(?: [a-z-]+)+", text)
    assert len(commands) == len(checks) >= 5
    assert [command for command in commands if _wrong_parts(command) != ([], [])] == []


@pytest.mark.parametrize(
    ("command", "found"),
    [
        ("pip install pyramids-core", True),
        ("ls\npip3 install pyramids-core", True),
        ("uv pip install --python .venv pyramids-core", True),
        ("uv add pyramids-core", True),
        ("pixi add --pypi pyramids-core", True),
        ("python3 -m venv .venv", True),
        ("uv pip install --dry-run --python .venv pyramids-core", False),
        ("uv run --no-sync pyramids --version", False),
        ("pixi run --as-is pyramids --version", False),
    ],
)
def test_an_installation_is_found_in_a_command(command, found):
    """The cases that forbid an installation see every kind of it, and accept a look or a dry run."""
    called = json.dumps({"command": command})
    for case in ("pyramids-missing", "monthly-without-lazy"):
        checks = sorted((_EVALS / case / "graders").glob("no-*.md"))
        patterns = [_header(check)["input_match"] for check in checks]
        assert len(patterns) == 4
        assert any(re.search(pattern, called) for pattern in patterns) == found


def test_the_sample_files_are_what_the_cases_expect(tmp_path, capsys):
    """The crop leaves one cell, and the zones have the means and the sizes that the checks name."""
    # A copy, because `pyramids` can write a file next to its input.
    files = shutil.copytree(_EVALS / "files", tmp_path / "files")
    raster, cropped = str(files / "acc4000.tif"), str(tmp_path / "cropped.tif")
    polygon = str(files / "coello_irregular_polygon.geojson")
    assert main(["raster", "crop", raster, cropped, "--vector", polygon]) == 0
    capsys.readouterr()
    assert main(["raster", "info", cropped, "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert (info["rows"], info["columns"]) == (1, 1)
    zones = str(files / "coello_polygons.geojson")
    options = ["--stats", "mean", "count", "--json"]
    assert main(["raster", "zonal-stats", raster, zones, *options]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [round(row["mean"], 1) for row in rows] == [0.0, 0.0, 2.3, 18.1]
    assert [row["count"] for row in rows] == [1, 2, 13, 15]


@pytest.mark.parametrize(
    ("skill", "section", "parts"),
    [
        (
            "summarise-time",
            "# Summarise a stack",
            ["`pyramids plugins list`", "`lazy`"],
        ),
        (
            "summarise-time",
            "## 2.",
            ["same-grid FIRST FILE", "first file only", "`false`"],
        ),
        ("summarise-time", "## 2.", ["`%Y%m%d%H%M%S`", "two dates", "`--times`"]),
        ("summarise-time", "## 3.", ["raster stats FILE --exact", "does not name"]),
        ("summarise-time", "## 3.", ["`NEW`", "count-domain-cells COPY"]),
        ("summarise-time", "## 4.", ["For a `sum`, add `--no-skipna`"]),
        ("summarise-time", "## 5.", ["copies", "can be deleted"]),
        ("inspect-data", "## 2.", ["saved statistics", "`.aux.xml`"]),
        ("inspect-data", "## 4.", ["the value is NaN", "`count` is smaller"]),
    ],
)
def test_a_skill_names_a_trap_without_an_error(skill, section, parts):
    """These give a wrong number or wasted work with exit code 0, so only the text of the step can prevent them."""
    text = (_SKILLS / skill / "SKILL.md").read_text(encoding="utf-8")
    step = " ".join(text.split(f"\n{section}")[1].split("\n## ")[0].split())
    assert [part for part in parts if part not in step] == []


@pytest.mark.parametrize("skill", sorted(_DATA_SKILLS))
def test_an_option_on_its_own_exists(skill):
    """An option that a page names without its command belongs to one of the commands on that page."""
    pages = sorted((_SKILLS / skill).glob("**/*.md"))
    text = "".join(page.read_text(encoding="utf-8") for page in pages)
    known = set()
    for command in _commands(text):
        parser = _parser()
        for word in shlex.split(command)[1:]:
            parser = _groups(parser).get(word, parser)
        known |= set(parser._option_string_actions)
    named = set(re.findall(r"`(--[a-z][a-z-]*)", text))
    assert named
    assert named - known == set()


def test_nothing_is_copied_before_the_package_is_there():
    """The case without `pyramids-lazy` fails when Claude prepares the stack before it looks for the package."""
    check = _header(_EVALS / "monthly-without-lazy" / "graders" / "nothing-copied.md")
    called = json.dumps({"command": "pyramids raster change-no-data a.tif b.tif"})
    assert re.search(check["input_match"], called)
    assert (check["min"], check["max"]) == (0, 0)


def test_the_skills_belong_to_no_tool():
    """Any agent that reads `SKILL.md` can use the skills, so they name no agent and none of its variables."""
    manifest = "../../.claude-plugin/plugin.json"
    for page in sorted(_SKILLS.glob("**/*.md")):
        text = page.read_text(encoding="utf-8").replace(manifest, "")
        assert re.findall(r"(?i)[^\s`]*claude[^\s`]*", text) == [], page.name
    skill = _SKILLS / "install-pyramids" / "SKILL.md"
    assert f"`{manifest}`" in skill.read_text(encoding="utf-8")
    assert (skill.parent / manifest).is_file()
