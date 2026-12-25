"""Runtime tracer that catches a test needing an optional extra but carrying no marker.

The bare-wheel CI legs select `core` POSITIVELY (`-m "core and not vfs and not live"`), while
`tests.yml` selects by *exclusion* (`-m "not plot and not interop ..."`). A test that needs an
extra but declares no marker therefore slips through the exclusion and is picked up by the
positive selection, so it fails only after merge — four times so far (#1575, #1927, #1929, #1987),
and the `core` marker's own note in `pyproject.toml` documents the same trap (#1798).

A static check on the test's source cannot close this: #1927's test reaches the cleopatra gate
through `main(["raster", "advanced", "color-table", ...])`, where the capability appears only as a
string literal and no gated name is written in the test body at all.

This tracer watches the gate instead. It wraps the two chokepoint helpers in
`pyramids.base._utils`, records which test was executing when one fired, and fails the run naming
every recorded test that lacks the matching marker. It follows indirection to any depth — CLI,
helper, fixture, property setter — because it observes the call rather than the text.

It reports; it never adds a marker and never skips. A test that trips a gate deliberately, to
assert the missing-dependency error, opts out with `@pytest.mark.core_only`; a `benchmark`
test is out of scope (see `EXEMPT_MARKERS`).
"""

import sys
from typing import Any, Iterator

import pytest

from pyramids.base import _utils

GATED: dict[str, str] = {
    # gate helper in pyramids.base._utils -> the extras marker a caller of it must carry
    "require_cleopatra": "plot",
    "import_xarray": "interop",
}

# Markers that put a test outside the tracer's scope.
#   core_only: the test trips a gate deliberately, to assert the missing-dependency error, so
#              telling it to add the extra's marker would break the thing it tests.
#   benchmark: no core leg selects a benchmark module (they carry no `core` marker), so it can
#              never silently skip there. Giving one an extras marker would instead pull it into
#              the positive `-m interop` / `-m plot` selectors -- the opposite of what #1865
#              arranged. `tests/guards/test_marker_hygiene.py` makes the same carve-out.
EXEMPT_MARKERS = frozenset({"core_only", "benchmark"})


class ExtrasGateTracer:
    """Records extras-gate calls per test and reports the ones missing their marker."""

    def __init__(self) -> None:
        """Start with nothing traced and nothing patched."""
        self._current: Any = None
        self._touched: dict[str, dict[str, set[str]]] = {}
        self._restore: list[tuple[Any, str, Any]] = []

    def record(self, item: Any, marker: str) -> None:
        """Note that `item` reached the gate guarding `marker`."""
        # Markers, not `item.keywords`: `NodeKeywords` chains every ancestor node's name, so a
        # directory called `plot` or `interop` would put that string in the set and clear the
        # report for everything inside it -- `tests/dataset/plot`, `tests/netcdf/plot` and
        # `tests/netcdf/interop` all exist. `iter_markers()` yields only declared markers, which
        # also keeps the `EXEMPT_MARKERS` check honest against a directory named `benchmark`.
        markers = {mark.name for mark in item.iter_markers()}
        record = self._touched.setdefault(
            item.nodeid, {"markers": markers, "gates": set()}
        )
        record["gates"].add(marker)

    def offenders(self) -> list[tuple[str, str]]:
        """Return `(nodeid, marker)` for every traced test missing a gate's marker."""
        rows: list[tuple[str, str]] = []
        for nodeid, record in sorted(self._touched.items()):
            if not (record["markers"] & EXEMPT_MARKERS):
                for marker in sorted(record["gates"] - record["markers"]):
                    rows.append((nodeid, marker))
        return rows

    def install(self) -> None:
        """Wrap every gate in `GATED`, in its defining module and in every alias of it."""
        for name, marker in GATED.items():
            self._wrap(name, marker)

    def uninstall(self) -> None:
        """Restore every binding `install` replaced."""
        while self._restore:
            module, name, original = self._restore.pop()
            setattr(module, name, original)

    def _wrap(self, name: str, marker: str) -> None:
        """Replace `name` with a recording passthrough wherever it is currently bound.

        Call sites import the gate by value (`from pyramids.base._utils import
        require_cleopatra`), so each importing module holds its own reference and patching only
        the defining module reaches none of them — verified: it recorded nothing. Patching
        `_utils` as well is what makes a module imported *later* pick the wrapper up.
        """
        original = getattr(_utils, name)
        tracer = self

        def traced(*args: Any, **kwargs: Any) -> Any:
            """Record the executing test, then call the real gate unchanged."""
            if tracer._current is not None:
                tracer.record(tracer._current, marker)
            return original(*args, **kwargs)

        traced.__name__ = original.__name__
        traced.__qualname__ = original.__qualname__
        traced.__doc__ = original.__doc__
        traced.__wrapped__ = original
        for module in [_utils, *list(sys.modules.values())]:
            if module is not None and getattr(module, name, None) is original:
                setattr(module, name, traced)
                self._restore.append((module, name, original))

    def pytest_sessionstart(self, session: pytest.Session) -> None:
        """Install the wrappers once the session begins."""
        self.install()

    def pytest_unconfigure(self, config: pytest.Config) -> None:
        """Unwrap the gates so a later in-process session starts clean."""
        self.uninstall()

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item: Any, nextitem: Any) -> Iterator[None]:
        """Attribute any gate call during setup, call or teardown to `item`."""
        self._current = item
        yield
        self._current = None

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        """Fail the run when a traced test is missing its marker."""
        if self.offenders():
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter: Any) -> None:
        """List each test that reached a gate without declaring the matching marker."""
        rows = self.offenders()
        if rows:
            terminalreporter.section("extras-gate tracer", red=True, bold=True)
            terminalreporter.write_line(
                f"{len(rows)} test(s) reached an optional-extra gate without the marker that "
                "gates it. Without the marker the extras-free wheel legs select them and they "
                "fail there, not here. Add the marker, or `@pytest.mark.core_only` if the test "
                "asserts the missing-dependency error on purpose."
            )
            for nodeid, marker in rows:
                terminalreporter.write_line(
                    f"  {nodeid}  ->  add @pytest.mark.{marker}"
                )
