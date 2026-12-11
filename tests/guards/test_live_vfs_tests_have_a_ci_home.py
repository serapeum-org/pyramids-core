"""Guard: `live`/`vfs`-marked tests neither execute inside a release gate nor run nowhere.

#1787 found the contract half-wired both ways. Every `core`-selecting job's `-m` selector named
only `vfs`, so `live`-marked tests were *collected* there too, in both `pure-wheel-test.yml` and
the seven equivalent selectors in `bundle-pypi-wheels.yml` (they turn out to be silently skipped
by `tests/conftest.py`'s own `live` guard, but a selector shouldn't rely on that to be correct).
And the 23 `live`/`vfs`-marked tests had no CI job selecting them *positively* at all — a
scheduled `live-tests.yml` is their only home.

Pure text/YAML inspection of committed workflows, so this belongs in the `core` selection.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.core

_WORKFLOWS_DIR = Path(__file__).resolve().parents[2] / ".github" / "workflows"
_LIVE_WORKFLOW = _WORKFLOWS_DIR / "live-tests.yml"
_ALL_WORKFLOWS = sorted(_WORKFLOWS_DIR.glob("*.yml")) + sorted(
    _WORKFLOWS_DIR.glob("*.yaml")
)

# Mirrors tests/conftest.py's own `\blive\b` word-boundary match: a token embedded in a longer
# word (e.g. a hypothetical `deliverable` marker) must not count as naming `live`/`vfs`.
_NOT_VFS = re.compile(r"\bnot\s+vfs\b")
_NOT_LIVE = re.compile(r"\bnot\s+live\b")

# A pytest `-m "<expr>"` selector, as it appears in a workflow `run:` step (possibly wrapped
# across a `\`-continued or `|`-block line, which `re.search` on the raw text handles either way).
_MARKEXPR = re.compile(r'-m\s+"([^"]+)"')


def _triggers(workflow: dict) -> dict:
    """Return the `on:` mapping, working around PyYAML parsing bare `on` as the bool `True`."""
    return workflow.get("on") or workflow.get(True) or {}


def _markexpr_tokens(expr: str) -> set[str]:
    """Marker names an `-m` expression mentions, with the boolean operators stripped out."""
    return {
        tok for tok in re.findall(r"[a-z_]+", expr) if tok not in {"and", "or", "not"}
    }


def _core_selectors() -> list[tuple[Path, str]]:
    """Every `-m "<expr>"` pytest selector, in any workflow, that selects for `core`.

    A `core`-selecting job runs the extras-free (bare-wheel) suite in some release- or
    merge-gating context, so every one of them must also exclude `live` and `vfs` for the
    same reason `pure-wheel-test.yml`'s own selector must (#1787) — there is nothing
    `pure-wheel-test.yml`-specific about that requirement.
    """
    found: list[tuple[Path, str]] = []
    for workflow in _ALL_WORKFLOWS:
        for match in _MARKEXPR.finditer(workflow.read_text(encoding="utf-8")):
            if "core" in _markexpr_tokens(match.group(1)):
                found.append((workflow, match.group(1)))
    return found


def test_every_core_selector_excludes_both_live_and_vfs():
    """No `core`-selecting job, in any workflow, may collect a `live`- or `vfs`-marked test."""
    selectors = _core_selectors()
    assert selectors, (
        "no `-m \"core ...\"` selector found in any workflow -- this guard lost its target"
    )

    offenders = [
        f"{workflow.name}: {expr!r}"
        for workflow, expr in selectors
        if not (_NOT_VFS.search(expr) and _NOT_LIVE.search(expr))
    ]
    assert not offenders, (
        f"these core-suite selectors do not exclude both `vfs` and `live`: {offenders} -- a "
        f"`live`/`vfs`-marked test would be collected into a release- or merge-gating job (#1787)"
    )


class TestLiveTestsWorkflowExists:
    """`live-tests.yml` is the only home for the 23 `live`/`vfs` tests; nothing else selects them."""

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
        assert "schedule" in triggers, (
            "live-tests.yml must run on a `schedule` (drift detection)"
        )
        assert "workflow_dispatch" in triggers, (
            "live-tests.yml must support `workflow_dispatch`"
        )
        assert "push" not in triggers, (
            f"live-tests.yml triggers on {sorted(triggers)} -- it must not run on `push`, or a "
            f"provider outage could block a contributor's PR (#1787)"
        )
        assert "pull_request" not in triggers, (
            f"live-tests.yml triggers on {sorted(triggers)} -- it must not run on `pull_request`, "
            f"or a provider outage could block a contributor's PR (#1787)"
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
