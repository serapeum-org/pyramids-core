"""Guard how this repo pins the shared composite actions from `serapeum-org/github-actions`.

The org convention is pin-by-SHA with the tag in a trailing comment, and that comment is the only
human-readable record of which version is running. Until #1784 three of the four actions pinned
`e65132ca` -- a commit tagged **only** `github-release/v1.6.0` -- under comments naming
`pypi-release/v1.6.0`, `mkdocs/v1.6.0` and `pixi/v1.6.0`, none of which was ever released. The pins
worked; the comments pointed at nothing, so neither "which version is this?" nor "is it current?"
could be answered without resolving SHAs by hand.

These are assertions over the workflows rather than a test suite: the change they protect is CI
configuration with no importable unit, and resolving a tag to a SHA needs the infra repo over the
network, which a unit test must not do. So each assertion encodes a consequence that *is* readable
offline -- the one namespace `e65132ca` is legitimately tagged in, the shape every ref must have,
an input the newer action no longer accepts, and an input it newly offers.

`.github/dependabot.yml` is guarded here too, because it is what rewrote these pins wrongly in the
first place: Dependabot resolves a monorepo bump per repository, not per namespaced action, so it
stamps one release's version number into every namespace's comment. #1707 did that, and the state
it replaced was wrong the same way -- so the config has to keep those bumps in their own pull
request, where the comments can be checked by namespace before merging.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

# Pure text inspection of committed workflows -- no osgeo, no built wheel -- so this belongs in the
# `core` selection alongside the other CI-wiring guards.
pytestmark = pytest.mark.core

# Both extensions: GitHub Actions reads `.yaml` as readily as `.yml`, so globbing one of them would
# silently stop scanning a workflow added under the other.
_WORKFLOWS = sorted(
    path
    for extension in ("*.yml", "*.yaml")
    for path in (Path(__file__).resolve().parents[2] / ".github" / "workflows").glob(
        extension
    )
)

# The only tag `e65132ca` carries is `github-release/v1.6.0`, so `release/github` is the one action
# that may pin it. Verify with `git tag --points-at e65132ca` in serapeum-org/github-actions.
_GITHUB_RELEASE_ONLY_COMMIT = "e65132ca10fc27245cfd787c2148ddac3b44e668"

# Deliberately `\S+` rather than 40 hex characters: a call site pinned by tag or branch is the
# stronger form of the defect this module guards -- it drops the SHA half of the convention while
# reading as more correct -- so it has to be *captured* here to be rejected below, not filtered out.
_PIN = re.compile(
    r"uses:\s*serapeum-org/github-actions/actions/(?P<action>[\w/-]+)@(?P<ref>\S+)"
)

_SHA = re.compile(r"^[0-9a-f]{40}$")

_DEPENDABOT = Path(__file__).resolve().parents[2] / ".github" / "dependabot.yml"

# The pixi version pin is spelled `version:` by the setup action itself and
# `package-manager-version:` by the three actions that call it internally.
_VERSION_INPUT = {
    "python-setup/pixi": "version:",
    "mkdocs-deploy": "package-manager-version:",
    "release/pypi": "package-manager-version:",
    "release/github": "package-manager-version:",
}


def _pins() -> list[tuple[Path, int, str, str]]:
    """Return every shared-action pin as `(workflow, line number, action path, ref)`.

    The ref is whatever the call site actually pins -- a SHA normally, but a tag or branch if the
    convention has been broken, which is a case this module reports rather than skips.
    """
    found = []
    for workflow in _WORKFLOWS:
        lines = workflow.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, 1):
            match = _PIN.search(line)
            if match:
                found.append((workflow, number, match["action"], match["ref"]))
    return found


def _call_site_inputs(workflow: Path, line_number: int) -> str:
    """Return the `with:` block that follows a `uses:` line, as raw text.

    The block runs to the end of the step: `with:` is a *sibling* of `uses:` at the same
    indentation, not a child of it, so it ends at the first line indented less than the `uses:`
    line, or at the next `- ` item at that same indentation. Reading the text rather than parsing
    the YAML keeps the trailing tag comments this module is about, which a parser would drop.

    Args:
        workflow: The workflow file to read.
        line_number: 1-indexed line of the `uses:` key whose inputs are wanted.

    Returns:
        The following block's text, newline-joined; empty when the step passes no inputs.
    """
    lines = workflow.read_text(encoding="utf-8").splitlines()
    uses = lines[line_number - 1]
    indent = len(uses) - len(uses.lstrip())
    block = []
    for line in lines[line_number:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            block.append(line)
            continue
        own_indent = len(line) - len(line.lstrip())
        if own_indent < indent or (own_indent == indent and stripped.startswith("- ")):
            break
        block.append(line)
    return "\n".join(block)


class TestSharedActionPinsNameATagThatExists:
    """#1784's criteria, each as a consequence readable without resolving tags over the network."""

    def test_only_release_github_pins_the_github_release_only_commit(self):
        """`e65132ca` is tagged in one namespace, so exactly one action may pin it."""
        trespassers = [
            f"{workflow.name}:{number} {action}"
            for workflow, number, action, sha in _pins()
            if sha == _GITHUB_RELEASE_ONLY_COMMIT and action != "release/github"
        ]

        assert not trespassers, (
            f"these call sites pin {_GITHUB_RELEASE_ONLY_COMMIT[:7]}, which carries no tag in their "
            f"own action's namespace: {trespassers}. Their version comments would name a tag that "
            f"was never released (#1784) -- pin the newest tag in each action's own namespace"
        )

    def test_no_mkdocs_deploy_call_site_passes_the_removed_deploy_token_input(self):
        """`mkdocs/v2.0.0` deleted `deploy-token`; passing it logs an "Unexpected input(s)" warning.

        Test scenario:
            The input was declared `required: true` but no command ever read it -- the gh-pages push
            authenticates with the credential `actions/checkout` persists, which is why removing it
            is safe as long as each deploy job keeps `contents: write` and checkout's default
            `persist-credentials: true`.
        """
        offenders = [
            f"{workflow.name}:{number}"
            for workflow, number, action, _ in _pins()
            if action == "mkdocs-deploy"
            and "deploy-token:" in _call_site_inputs(workflow, number)
        ]

        assert not offenders, (
            f"these mkdocs-deploy call sites still pass `deploy-token`: {offenders}. mkdocs/v2.0.0 "
            f"removed that input, so every run logs an 'Unexpected input(s)' warning (#1784)"
        )

    def test_every_pin_is_a_full_sha_not_a_mutable_ref(self):
        """The convention is pin-by-SHA *with* the tag in a comment; a tag alone is not half of it.

        Test scenario:
            A mutable ref reads as more correct than what #1784 found on `main` -- `@pixi/v1.3.0`
            names a tag that really exists -- while actually being weaker, since the tag can be
            moved to different code under the same name. `_PIN` captures any ref precisely so this
            assertion can reject the non-SHA ones instead of the pattern silently skipping them.
        """
        mutable = [
            f"{workflow.name}:{number} {action}@{ref}"
            for workflow, number, action, ref in _pins()
            if not _SHA.match(ref)
        ]

        assert not mutable, (
            f"these call sites pin a mutable ref rather than a 40-character SHA: {mutable}. A tag "
            f"can be repointed at different code under the same name, so the SHA is the half of "
            f"the convention that actually pins anything"
        )

    def test_every_shared_action_call_site_pins_the_pixi_version(self):
        """Nothing may let pixi float to `latest` once the action exposes a pin for it.

        Test scenario:
            Every one of the 12 call sites pins `v0.84.2`, under one of two input names: the setup
            action takes `version:`, while the three actions that call it internally take
            `package-manager-version:` and forward it. Before #1784 the publish step was the one
            site that could not pin at all and said so in a six-line comment tracking the upstream
            request; the input shipped in `pypi-release/v1.1.0`, so the pin is now expressible at
            every site and this covers all four actions rather than only the ones that changed.
        """
        sites = _pins()

        assert sites, (
            "no shared-action call site found at all -- this guard must follow them"
        )
        for workflow, number, action, _ in sites:
            expected = _VERSION_INPUT.get(action)
            assert expected is not None, (
                f"{workflow.name}:{number} calls `{action}`, which this guard has no pixi-version "
                f"input name for -- add it to _VERSION_INPUT rather than leaving the site unchecked"
            )
            inputs = _call_site_inputs(workflow, number)
            assert expected in inputs, (
                f"{workflow.name}:{number} ({action}) does not pass `{expected}`, so the pixi it "
                f"installs floats to latest while every other step pins it (#1784)"
            )

    def test_each_action_is_pinned_to_one_ref_across_the_repo(self):
        """Two call sites of one action on different refs means a bump was applied by halves."""
        by_action: dict[str, set[str]] = {}
        for _, _, action, ref in _pins():
            by_action.setdefault(action, set()).add(ref)
        split = {
            action: sorted(refs) for action, refs in by_action.items() if len(refs) > 1
        }

        assert not split, (
            f"these actions are pinned to more than one ref: {split}. A partially-applied bump "
            f"leaves two versions of one action running in the same repo"
        )


class TestDependabotKeepsTheMonorepoBumpsReviewable:
    """The config must not let a `serapeum-org/github-actions` bump ride in with ordinary ones.

    Dependabot is not merely the thing that has to be corrected after #1784 -- it is what caused
    it, twice. The only defence expressible in `dependabot.yml` is to keep those bumps in their own
    pull request, so the trailing comments get resolved per namespace instead of being skimmed
    inside a batch of unrelated action updates.
    """

    @staticmethod
    def _actions_entry() -> dict:
        """Return the `github-actions` entry of `.github/dependabot.yml`."""
        config = yaml.safe_load(_DEPENDABOT.read_text(encoding="utf-8"))
        entries = [
            update
            for update in config["updates"]
            if update["package-ecosystem"] == "github-actions"
        ]
        assert len(entries) == 1, (
            f"expected exactly one github-actions entry in .github/dependabot.yml, found "
            f"{len(entries)} -- this guard reads the single entry"
        )
        return entries[0]

    def test_the_shared_action_monorepo_has_its_own_group(self):
        """A group matching the monorepo, and it must not be the catch-all."""
        groups = self._actions_entry().get("groups") or {}
        owned = {
            name: group
            for name, group in groups.items()
            if any(
                p.startswith("serapeum-org/github-actions")
                for p in group.get("patterns", [])
            )
        }

        assert owned, (
            "no group in .github/dependabot.yml matches `serapeum-org/github-actions*`, so a "
            "monorepo bump lands batched with unrelated action updates and its invented tag "
            "comments get merged unread (#1784, caused by #1707)"
        )
        for name, group in owned.items():
            assert "*" not in group.get("patterns", []), (
                f"group `{name}` matches the monorepo via a bare `*` catch-all, which defeats the "
                f"point -- it must match `serapeum-org/github-actions*` specifically"
            )

    def test_no_other_group_sweeps_the_monorepo_back_in(self):
        """A catch-all group has to exclude the monorepo, or the split is cosmetic."""
        groups = self._actions_entry().get("groups") or {}
        leaks = [
            name
            for name, group in groups.items()
            if "*" in group.get("patterns", [])
            and not any(
                p.startswith("serapeum-org/github-actions")
                for p in group.get("exclude-patterns", [])
            )
        ]

        assert not leaks, (
            f"these catch-all groups do not exclude `serapeum-org/github-actions*`: {leaks}. "
            f"Dependabot puts a dependency in the first matching group, so an unexcluded `*` can "
            f"swallow the monorepo bump and undo the separation (#1784)"
        )
