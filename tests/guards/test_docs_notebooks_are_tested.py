"""Guard: every example notebook the docs jobs execute is also tested in CI.

The docs jobs set ``notebooks-continue-on-error``, so a notebook that fails there is published
without outputs and leaves only a warning in the log. The ``notebooks`` pixi task and the docs jobs
keep separate skip lists, and thirteen notebooks once sat in the gap between them: executed for the
site, tested nowhere, and all of them broken (#1869).

A notebook may be excluded from the docs jobs and still be tested; only the reverse is a blind spot.
"""

from __future__ import annotations

import shlex
import tomllib
from fnmatch import fnmatch
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.core

_REPO = Path(__file__).resolve().parents[2]
_EXAMPLES = "docs/examples"
_WORKFLOWS = _REPO / ".github" / "workflows"


def _notebooks() -> set[str]:
    """Repo-relative posix paths of the example notebooks."""
    return {
        path.relative_to(_REPO).as_posix()
        for path in (_REPO / _EXAMPLES).rglob("*.ipynb")
        if ".ipynb_checkpoints" not in path.parts
    }


def _collected(arguments: list[str]) -> set[str]:
    """Notebooks a pytest argument list collects, honouring ``--ignore`` and ``--ignore-glob``."""
    roots = [arg for arg in arguments if arg.startswith(_EXAMPLES)]
    skips = [
        arg.split("=", 1)[1]
        for arg in arguments
        if arg.startswith(("--ignore=", "--ignore-glob="))
    ]
    return {
        notebook
        for notebook in _notebooks()
        if any(notebook == root or notebook.startswith(f"{root}/") for root in roots)
        and not any(fnmatch(notebook, skip) for skip in skips)
    }


def _tested_notebooks() -> set[str]:
    """Notebooks run by the ``notebooks`` task or by an nbval row of the extras matrix."""
    manifest = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    tested = _collected(
        shlex.split(manifest["tool"]["pixi"]["tasks"]["notebooks"]["cmd"])
    )
    workflow = yaml.safe_load((_WORKFLOWS / "tests.yml").read_text(encoding="utf-8"))
    matrix = workflow["jobs"]["extras-package"]["strategy"]["matrix"]
    for target in matrix["target"]:
        arguments = shlex.split(f"{target['paths']} {target['strict']}")
        if "--nbval" in arguments:
            tested |= _collected(arguments)
    return tested


def _docs_exclusions(job: str) -> list[str]:
    """The ``notebooks-exclude`` patterns of one docs deploy job, relative to the examples."""
    workflow = yaml.safe_load(
        (_WORKFLOWS / "github-pages-mkdocs.yml").read_text(encoding="utf-8")
    )
    inputs = [step.get("with", {}) for step in workflow["jobs"][job]["steps"]]
    [patterns] = [
        given["notebooks-exclude"] for given in inputs if "notebooks-exclude" in given
    ]
    return patterns.split()


@pytest.mark.parametrize("job", ["deploy-main", "deploy-release"])
def test_every_notebook_the_docs_job_executes_is_tested(job):
    """No notebook is executed for the site without a CI step that fails when it breaks.

    Args:
        job: The docs deploy job whose exclusion list is checked.

    Test scenario:
        Skipping a notebook in the ``notebooks`` task, or dropping it from the ``lazy_notebooks``
        row, without excluding it from the docs jobs reopens the gap.
    """
    exclusions = [f"{_EXAMPLES}/{pattern}" for pattern in _docs_exclusions(job)]
    executed = {
        notebook
        for notebook in _notebooks()
        if not any(fnmatch(notebook, pattern) for pattern in exclusions)
    }
    untested = sorted(executed - _tested_notebooks())

    assert executed, f"{job} executes no notebooks, so this guard checks nothing"
    assert not untested, (
        f"{job} executes these notebooks but no CI step tests them: {untested}. Test them in the "
        "`notebooks` task or the `lazy_notebooks` row of tests.yml, or add them to "
        "`notebooks-exclude` in both docs deploy jobs."
    )
