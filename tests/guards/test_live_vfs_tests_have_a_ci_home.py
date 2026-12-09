"""Guard: `live`/`vfs`-marked tests neither execute inside the release gate nor run nowhere.

#1787 found the contract half-wired both ways. `pure-wheel-test.yml`'s release-gate selector
named only `vfs`, so `live`-marked tests were *collected* there too (they turn out to be
silently skipped by `tests/conftest.py`'s own `live` guard, but the selector shouldn't rely on
that to be correct). And the 15 tests that are `live`/`vfs` but not also `core` had — and must
keep having — no CI job selecting them at all; a scheduled `live-tests.yml` is their only home.

Pure text/YAML inspection of committed workflows, so this belongs in the `core` selection.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.core

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
_PURE_WHEEL = _WORKFLOWS / "pure-wheel-test.yml"
_LIVE_WORKFLOW = _WORKFLOWS / "live-tests.yml"

# Mirrors tests/conftest.py's own `\blive\b` word-boundary match: a token embedded in a longer
# word (e.g. a hypothetical `deliverable` marker) must not count as naming `live`/`vfs`.
_NOT_VFS = re.compile(r"\bnot\s+vfs\b")
_NOT_LIVE = re.compile(r"\bnot\s+live\b")


def _triggers(workflow: dict) -> dict:
    """Return the `on:` mapping, working around PyYAML parsing bare `on` as the bool `True`."""
    return workflow.get("on") or workflow.get(True) or {}


def _core_job_run(workflow_text: str) -> str:
    """The `test-wheel-core` job's `pytest ... tests/` run line."""
    match = re.search(
        r"^  test-wheel-core:.*?run:\s*\|?\s*\n\s*(pytest[^\n]*tests/)",
        workflow_text,
        re.MULTILINE | re.DOTALL,
    )
    assert match, "could not find test-wheel-core's pytest run line in pure-wheel-test.yml"
    return match.group(1)


def test_release_gate_selector_excludes_both_live_and_vfs():
    """The release gate must not collect a single `live`- or `vfs`-marked test."""
    run_line = _core_job_run(_PURE_WHEEL.read_text(encoding="utf-8"))
    markexpr = re.search(r'-m\s+"([^"]+)"', run_line)
    assert markexpr, f"no -m \"...\" selector found in: {run_line!r}"

    assert _NOT_VFS.search(markexpr.group(1)), (
        f"pure-wheel-test.yml's release-gate selector {markexpr.group(1)!r} no longer excludes "
        f"`vfs` -- the live-network test suite would collect into the release gate"
    )
    assert _NOT_LIVE.search(markexpr.group(1)), (
        f"pure-wheel-test.yml's release-gate selector {markexpr.group(1)!r} does not exclude "
        f"`live` -- it relies on tests/conftest.py's skip-hook alone to keep those tests from "
        f"actually running, instead of saying so itself (#1787)"
    )


class TestLiveTestsWorkflowExists:
    """`live-tests.yml` is the only home for the 15 tests no other job ever selects."""

    @staticmethod
    def _workflow() -> dict:
        assert _LIVE_WORKFLOW.exists(), (
            "no .github/workflows/live-tests.yml -- the live/vfs tests outside the release "
            "gate's `core` selection have no CI job that ever runs them (#1787)"
        )
        return yaml.safe_load(_LIVE_WORKFLOW.read_text(encoding="utf-8"))

    def test_triggers_on_schedule_and_dispatch_only(self):
        """Scheduled + manual only -- never on `push`/`pull_request`, so it can't block anyone."""
        triggers = _triggers(self._workflow())
        assert "schedule" in triggers, "live-tests.yml must run on a `schedule` (drift detection)"
        assert "workflow_dispatch" in triggers, "live-tests.yml must support `workflow_dispatch`"
        assert "push" not in triggers and "pull_request" not in triggers, (
            f"live-tests.yml triggers on {sorted(triggers)} -- it must not run on `push` or "
            f"`pull_request`, or a provider outage could block a contributor's PR (#1787)"
        )

    def test_never_cancelled_mid_run(self):
        """A half-finished drift sweep proves nothing; never cancel one in flight."""
        concurrency = self._workflow().get("concurrency") or {}
        assert concurrency.get("cancel-in-progress") is False, (
            f"live-tests.yml's concurrency.cancel-in-progress is "
            f"{concurrency.get('cancel-in-progress')!r}, not False"
        )

    def test_carries_the_fork_guard_verbatim(self):
        """Secrets never reach a fork PR -- copied from pyramids-eo/live-tests.yml:33."""
        text = _LIVE_WORKFLOW.read_text(encoding="utf-8")
        guard = (
            "github.event_name != 'pull_request' || "
            "github.event.pull_request.head.repo.full_name == github.repository"
        )
        assert guard in text, f"live-tests.yml is missing the fork guard: {guard!r}"

    def test_selects_live_or_vfs_with_no_exclusion(self):
        """The whole point of this workflow: give both markers a positive, unqualified home."""
        text = _LIVE_WORKFLOW.read_text(encoding="utf-8")
        markexpr = re.search(r'-m\s+"([^"]+)"', text)
        assert markexpr, "no -m \"...\" selector found in live-tests.yml"
        tokens = {
            tok
            for tok in re.findall(r"[a-z_]+", markexpr.group(1))
            if tok not in {"and", "or"}
        }
        assert tokens == {"live", "vfs"}, (
            f"live-tests.yml selects {markexpr.group(1)!r} (tokens {sorted(tokens)}) -- it must "
            f"select exactly `live or vfs`, with no `not` exclusion, or some of the 23 tests the "
            f"release gate and the per-PR suite both deselect would still run nowhere"
        )
