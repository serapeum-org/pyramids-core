"""Guard: an extras skip must come from a real marker, never a node name or a parametrize id.

``tests/conftest.py`` auto-applies ``requires_<extra>`` so a test tagged ``@pytest.mark.interop``
skips cleanly when xarray is absent. That tag has to be read from the test's **markers**.
``item.keywords`` is not that: it is a chain-map that also carries the item's own name, every
ancestor node's name, and every parametrize id. Two false gates followed, both measured and filed
as #1803:

- **A directory name.** ``tests/netcdf/interop/test_interop_write_multidim.py`` declares
  ``pytestmark = pytest.mark.core`` and carries no interop marker, yet all 47 of its tests skipped
  with "the optional interop dependency is not installed" — the gate came from the parent directory
  being called ``interop``. Measured across the suite: 33 files / 1171 tests, of which
  ``tests/stac`` + ``tests/dataset/stac`` alone were 954 that pass with ``pystac_client``
  uninstallable.
- **A parametrize id.** ``test_gdal_pin.py::test_every_environment_references_gdal_feature`` is
  parametrized over the pixi environment names in ``pyproject.toml``, one of which is ``lazy``. The
  ``[lazy]`` case — a guard that reads a TOML file and asserts the env lists the ``gdal`` feature —
  skipped whenever dask was absent: a guard that silently stopped guarding.

Both are invisible — the skip folds into "N skipped" and CI stays green — which is the failure mode
``test_extras_markers_run_in_ci.py`` exists for, one layer down. That guard asks "is this marker run
by a CI job"; this one asks "did the skip come from a marker at all".

Deliberately NOT a sweep over ``session.items``: that set is what the run *selected*, so under
``-k`` or ``-m`` such a guard inspects a handful of items and passes vacuously (observed while
writing it — the first draft went green under ``-k`` with all 1171 offenders still present). It
checks the decision function directly instead, plus the source of the hook that calls it.

Dependency-free (``ast`` + ``pathlib``), and declared ``core`` below so the bare-wheel job
actually collects it -- that job selects ``-m "core and not vfs and not live"`` POSITIVELY, so an
unmarked module is deselected. The first draft of this file claimed it "runs in the bare-wheel
``-m core`` job too" while carrying no marker at all, which is the very omission the diff fixes in
eight other modules.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._marks import EXTRA_MARKERS, extras_skip_marks, requires_interop
from tests.conftest import pytest_collection_modifyitems

pytestmark = pytest.mark.core

CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"


class _StubItem:
    """A collected-item stand-in with independent keyword and marker views.

    Args:
        keywords: Names the chain-map reports — node names and parametrize ids land here.
        markers: Names a real marker is attached for.
    """

    def __init__(self, keywords: set[str], markers: set[str]):
        self.keywords = {name: True for name in keywords}
        self._markers = markers

        self.added: list = []

    def get_closest_marker(self, name: str):
        """Return a truthy stand-in when a real marker of that name is attached, else None."""
        return object() if name in self._markers else None

    def add_marker(self, marker) -> None:
        """Record a marker the collection hook applied."""
        self.added.append(marker)


class TestExtrasSkipMarks:
    """`extras_skip_marks` reads markers and nothing else."""

    @pytest.mark.parametrize(
        "marker_name", sorted(EXTRA_MARKERS), ids=lambda name: f"gates-{name}"
    )
    def test_a_keyword_without_a_marker_earns_no_gate(self, marker_name):
        """A name present only in the keyword bag gates nothing.

        Args:
            marker_name: One registered extras marker name.

        Test scenario:
            The stub reports the name in `keywords` — as a directory name or a param id would —
            while carrying no marker. Nothing may be returned. Parametrized with `gates-<name>`
            ids on purpose: a bare `[interop]` id would itself land in `item.keywords` and gate
            this very test through the mechanism it forbids.
        """
        item = _StubItem(keywords={marker_name}, markers=set())
        assert extras_skip_marks(item) == [], (
            f"`{marker_name}` in the keyword bag alone produced a gate; the hook is reading "
            "keywords, not markers (#1803)"
        )

    def test_a_real_marker_earns_exactly_its_own_gate(self):
        """A genuinely marked item gets that extra's skip and no other.

        Test scenario:
            Marker `interop`, empty keyword bag — the inverse of the case above.
        """
        item = _StubItem(keywords=set(), markers={"interop"})
        assert extras_skip_marks(item) == [requires_interop]

    def test_an_unmarked_item_earns_nothing(self):
        """No markers and no keywords means no gate at all.

        Test scenario:
            The common case for an extras-free test; it must reach the bare-wheel job unskipped.
        """
        assert extras_skip_marks(_StubItem(keywords=set(), markers=set())) == []

    def test_every_registered_extra_is_reachable(self):
        """Each registered marker still produces its own skip, so none is silently unreachable.

        Test scenario:
            Walks `EXTRA_MARKERS` and marks one stub per entry, guarding against an entry that
            can never fire after a rename.
        """
        produced = {
            name: extras_skip_marks(_StubItem(keywords=set(), markers={name}))
            for name in EXTRA_MARKERS
        }
        unreachable = [
            name for name, marks in produced.items() if marks != [EXTRA_MARKERS[name]]
        ]
        assert not unreachable, (
            f"registered but unreachable extras markers: {unreachable}"
        )


class TestTheHookAppliesWhatTheHelperReturns:
    """The hook is exercised, not merely parsed -- calling the helper and discarding its result
    would satisfy an AST check while re-opening #1803."""

    @staticmethod
    def _run(items):
        """Drive the real collection hook over stub items with no `-m` expression.

        Args:
            items: The stub items to pass through the hook.
        """
        config = SimpleNamespace(option=SimpleNamespace(markexpr=""))
        pytest_collection_modifyitems(config, items)

    def test_a_marked_item_actually_receives_its_gate(self):
        """An item carrying `interop` comes out of the hook with `requires_interop` applied.

        Test scenario:
            The positive half. Asserts the mark object itself was added, so a hook that computes
            the right answer and drops it fails here.
        """
        item = _StubItem(keywords=set(), markers={"interop"})
        self._run([item])
        assert requires_interop in item.added, item.added

    def test_a_keyword_only_item_receives_nothing(self):
        """An item gated only by a node name or param id comes out with no extras mark.

        Test scenario:
            The negative half, and the regression #1803 itself: `live` is excluded from the
            keyword set so this measures the extras path alone.
        """
        item = _StubItem(keywords=set(EXTRA_MARKERS), markers=set())
        self._run([item])
        assert item.added == [], item.added

    def test_the_live_gate_still_fires_on_the_keyword(self):
        """`live` is deliberately still keyword-driven, and must keep working.

        Test scenario:
            `live` is not an extras marker and has no dependency to probe, so the hook reads it
            from `item.keywords` on purpose. Pinned so a later tidy-up does not sweep it into the
            marker-only path and silently start running live network tests.
        """
        item = _StubItem(keywords={"live"}, markers=set())
        self._run([item])
        assert len(item.added) == 1, item.added


class TestTheHookReadsMarkers:
    """The conftest hook must route through the helper, not re-implement the keyword test."""

    def test_the_collection_hook_calls_the_helper(self):
        """`pytest_collection_modifyitems` calls `extras_skip_marks`.

        Test scenario:
            Parses `tests/conftest.py` and looks for the call inside the hook, so reverting the
            fix to an inline loop fails here rather than silently re-gating 1171 tests.
        """
        tree = ast.parse(CONFTEST.read_text(encoding="utf-8"))
        hook = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "pytest_collection_modifyitems"
        )
        called = {
            node.func.id
            for node in ast.walk(hook)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "extras_skip_marks" in called, (
            "pytest_collection_modifyitems no longer calls extras_skip_marks; an inline "
            "`marker_name in item.keywords` test re-introduces #1803"
        )

    def test_the_hook_does_not_consult_the_keyword_bag_for_extras(self):
        """No `<extra> in item.keywords` comparison survives in the hook.

        Test scenario:
            The `live` gate legitimately uses `"live" in item.keywords` — `live` is not an extras
            marker and has no dependency to probe — so this asserts only that no EXTRA_MARKERS
            name is compared that way.
        """
        tree = ast.parse(CONFTEST.read_text(encoding="utf-8"))
        hook = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "pytest_collection_modifyitems"
        )
        offenders = []
        for node in ast.walk(hook):
            if not isinstance(node, ast.Compare) or not isinstance(node.ops[0], ast.In):
                continue
            target = node.comparators[0]
            reads_keywords = (
                isinstance(target, ast.Attribute) and target.attr == "keywords"
            )
            if not reads_keywords:
                continue
            left = node.left
            if isinstance(left, ast.Constant) and left.value in EXTRA_MARKERS:
                offenders.append(left.value)
            elif isinstance(left, ast.Name):
                offenders.append(f"<variable {left.id}>")
        assert not offenders, (
            f"the hook tests {offenders} against `item.keywords`; extras gates must come from "
            "`get_closest_marker` (#1803)"
        )
