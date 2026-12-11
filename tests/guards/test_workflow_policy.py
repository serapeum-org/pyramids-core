"""Guard two workflow policies that nothing else can enforce from inside the test suite.

Both are CI configuration with no importable unit, so these are assertions rather than a test
module -- each one fails if the change that introduced it is reverted.

1. `pypi-install-test.yml` must never become a release gate. It installs the ALREADY-PUBLISHED
   package from PyPI, so it reports on a release that has already happened; wiring it to
   `pull_request` or `push` would let a PyPI outage, or an upstream dependency with no wheel for
   one interpreter, block a PR or a release. That is the opposite of its purpose (#1789), and the
   mistake is a one-line edit away.

2. `.github/workflows` must stay statically linted. `actionlint` type-checks `${{ }}` expressions
   against the objects they index, which is how the dead `matrix.extra.extra_pip` branch in
   `pure-wheel-test.yml` was found -- a read of a property no matrix row defined, invisible to YAML
   linting and to every test here (#1790). Dropping the hook silently restores that blind spot.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

# Pure text/YAML inspection of committed config -- no osgeo, no built wheel -- so this belongs in
# the `core` selection alongside the other CI-wiring guards.
pytestmark = pytest.mark.core

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYPI_INSTALL_TEST = _REPO_ROOT / ".github" / "workflows" / "pypi-install-test.yml"
_PRE_COMMIT = _REPO_ROOT / ".pre-commit-config.yaml"


def _triggers(workflow: Path) -> dict:
    """Return a workflow's `on:` block.

    PyYAML resolves the bare key `on` to the boolean `True` (YAML 1.1), so the block is looked up
    under both spellings rather than whichever one this PyYAML happens to produce.

    Args:
        workflow: The workflow file to read.

    Returns:
        The mapping of trigger name to its configuration.
    """
    parsed = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    block = parsed.get("on", parsed.get(True))
    assert isinstance(block, dict), (
        f"{workflow.name} has no mapping `on:` block, got {block!r}"
    )
    return block


class TestThePyPIInstallTestIsNeverAReleaseGate:
    """#1789's central constraint: it runs after the fact, so it can never block anything."""

    def test_it_runs_only_on_a_schedule_or_a_manual_dispatch(self):
        """`push` or `pull_request` here would gate a PR on the state of a published artifact."""
        triggers = set(_triggers(_PYPI_INSTALL_TEST))

        assert {"schedule", "workflow_dispatch"} <= triggers, (
            f"pypi-install-test.yml must declare both `schedule` and `workflow_dispatch`; it "
            f"declares {sorted(triggers)}"
        )
        gating = triggers & {
            "push",
            "pull_request",
            "pull_request_target",
            "merge_group",
        }
        assert not gating, (
            f"pypi-install-test.yml declares {sorted(gating)}, which makes it a gate on work that "
            f"has nothing to do with it: it installs the ALREADY-PUBLISHED package, so a PyPI "
            f"outage or a dependency missing one interpreter's wheel would block a PR or a "
            f"release (#1789)"
        )

    def test_the_install_forbids_an_sdist_fallback(self):
        """Without `--only-binary=:all:` pip builds the sdist, hiding the missing wheel.

        Test scenario:
            Asserted against the step's `run:` script, not the file text. The flag is also named in
            the header comment explaining why it matters, so a whole-file substring check passes
            even when the flag has been deleted from the command -- which is exactly the regression
            this is here to catch.
        """
        parsed = yaml.safe_load(_PYPI_INSTALL_TEST.read_text(encoding="utf-8"))
        scripts = [
            step["run"]
            for job in parsed["jobs"].values()
            for step in job["steps"]
            if "run" in step and "pip install" in step["run"]
        ]

        assert scripts, (
            "pypi-install-test.yml has no step whose `run:` script calls `pip install`"
        )
        for script in scripts:
            assert "--only-binary=:all:" in script, (
                f"this install step omits `--only-binary=:all:`, so pip falls back to building the "
                f"sdist and a release that published no wheel for an interpreter passes by "
                f"compiling from source -- which is not what a user gets (#1789):\n{script}"
            )


class TestWorkflowsStayStaticallyLinted:
    """The hook is the only thing that reads `${{ }}` expressions against their own types."""

    def test_the_actionlint_hook_is_wired_at_a_pinned_rev(self):
        """A floating or absent `actionlint` restores the blind spot that hid `extra_pip`."""
        config = yaml.safe_load(_PRE_COMMIT.read_text(encoding="utf-8"))
        repos = {repo["repo"]: repo for repo in config["repos"]}
        actionlint = repos.get("https://github.com/rhysd/actionlint")

        assert actionlint is not None, (
            "the actionlint hook is gone from .pre-commit-config.yaml. Nothing else type-checks "
            "`${{ }}` expressions in .github/workflows -- that is how the dead "
            "`matrix.extra.extra_pip` read was found (#1790)"
        )
        assert actionlint["rev"].startswith("v"), (
            f"actionlint must be pinned to a tagged rev, got {actionlint['rev']!r}"
        )
        ids = [hook["id"] for hook in actionlint["hooks"]]
        assert "actionlint" in ids, (
            f"the actionlint repo is wired with no actionlint hook: {ids}"
        )
