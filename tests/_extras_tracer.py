"""Runtime tracer that catches a test needing an optional extra but carrying no marker.

The bare-wheel CI legs select `core` POSITIVELY (`-m "core and not vfs and not live"`), while
`tests.yml` selects by *exclusion* (`-m "not plot and not interop ..."`). A test that needs an
extra but declares no marker therefore slips through the exclusion and is picked up by the
positive selection, so it fails only after merge — four times so far (#1575, #1927, #1929, #1987),
and the `core` marker's own note in `pyproject.toml` documents the same trap (#1798).

A static check on the test's source cannot close this: #1927's test reaches the cleopatra gate
through `main(["raster", "advanced", "color-table", ...])`, where the capability appears only as a
string literal and no gated name is written in the test body at all.

This tracer watches the gate instead. It wraps `require_optional`, the single helper every
`import_<package>` guard in `pyramids.base._optional_deps` delegates to, records which test was executing
when one fired, and fails the run naming every recorded test that lacks the matching marker. It
follows indirection to any depth — CLI, helper, fixture, property setter — because it observes the
call rather than the text.

It reports; it never adds a marker and never skips. A test that trips a gate deliberately, to
assert the missing-dependency error, opts out with `@pytest.mark.core_only`; a `benchmark`
test is out of scope (see `EXEMPT_MARKERS`).
"""

import sys
from typing import Any, Iterator

import pytest

from pyramids.base import _optional_deps

# The one function to trace. `require_optional` is, in its own docstring's words, "One
# implementation behind every `import_<package>` guard in this module": `import_xarray`,
# `import_zarr`, `import_dask`, `import_pyarrow`, `import_pystac_client`, `import_stac_asset`,
# `import_dask_geopandas` and `import_cleopatra` (hence `require_cleopatra`) all delegate to it, and
# call sites reach it directly too -- `to_zarr`/`from_zarr` do, which is how a missing zarr marker
# slipped past an earlier version of this module that wrapped only the helpers.
TRACED_GATE = "require_optional"

# Top-level package the gate was asked for -> the marker a caller of it must declare. Keyed on the
# top-level name, so a dotted request like `cleopatra.basemap.tiles` resolves to `cleopatra`.
#
# Deliberately NOT the full set of gated packages. Wrapping `require_optional` sees every optional
# import, but a package only belongs here once the tests that reach it already carry their marker --
# otherwise the tracer fails CI on a pre-existing gap rather than on a regression. Measured over
# `tests/{stac,base,feature,cli}` with every package mapped: 75 tests lack a marker, 74 `parquet` and
# 1 `stac`. 59 of them are in `tests/stac/test_geoparquet_spec.py`, which is marked `stac` but skips
# on pyarrow through a module-level `importorskip` (#2026). Map a package once its tests are marked.
#
# `h5py` and `kerchunk` stay out for a different reason: both arrive with the `lazy` pixi feature,
# but no marker in `tests/_marks.py::EXTRA_MARKERS` gates them on their own, so there is nothing to
# tell a caller to add. `tests/guards/test_extras_gate_tracer.py` checks this map against every
# package pyramids asks the gate for by name, so a new one needs a decision either way.
PACKAGE_MARKERS: dict[str, str] = {
    "cleopatra": "plot",
    # Ships with cleopatra. `mesh.vector.contour` asks for it alone, as it draws nothing (#2056).
    "matplotlib": "plot",
    "xarray": "interop",
    "zarr": "zarr",
}

# Markers that put a test outside the tracer's scope.
#   core_only: the test trips a gate deliberately, to assert the missing-dependency error, so
#              telling it to add the extra's marker would break the thing it tests.
#   benchmark: no core leg selects a benchmark module (they carry no `core` marker), so it can
#              never silently skip there. Giving one an extras marker would instead pull it into
#              the positive `-m interop` / `-m plot` selectors -- the opposite of what #1865
#              arranged. `tests/guards/test_marker_hygiene.py` makes the same carve-out.
EXEMPT_MARKERS = frozenset({"core_only", "benchmark"})

# Key under which a pytest-xdist worker forwards its offenders to the controller.
_WORKER_KEY = "extras_gate_offenders"


class ExtrasGateTracer:
    """Records extras-gate calls per test and reports the ones missing their marker."""

    def __init__(self) -> None:
        """Start with nothing traced and nothing patched."""
        self._current: Any = None
        self._touched: dict[str, dict[str, set[str]]] = {}
        self._restore: list[tuple[Any, str, Any]] = []
        # Offenders reported by pytest-xdist workers, collected on the controller.
        self._remote: set[tuple[str, str]] = set()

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
        """Return `(nodeid, marker)` for every traced test missing a gate's marker.

        Includes rows forwarded by pytest-xdist workers, so a controller that ran no tests itself
        still reports everything the workers saw.
        """
        rows: set[tuple[str, str]] = set(self._remote)
        for nodeid, record in self._touched.items():
            if not (record["markers"] & EXEMPT_MARKERS):
                for marker in record["gates"] - record["markers"]:
                    rows.add((nodeid, marker))
        return sorted(rows)

    def install(self) -> None:
        """Wrap `require_optional` in its defining module and in every alias of it."""
        self._wrap(TRACED_GATE)

    def uninstall(self) -> None:
        """Restore every binding `install` replaced."""
        while self._restore:
            module, name, original = self._restore.pop()
            setattr(module, name, original)

    def _wrap(self, name: str) -> None:
        """Replace `name` with a recording passthrough wherever it is currently bound.

        Call sites import the gate by value (`from pyramids.base._optional_deps import
        require_cleopatra`), so each importing module holds its own reference and patching only
        the defining module reaches none of them — verified: it recorded nothing. Patching
        `_optional_deps` as well is what makes a module imported *later* pick the wrapper up.
        """
        original = getattr(_optional_deps, name)
        tracer = self

        def traced(module_name: Any = None, *args: Any, **kwargs: Any) -> Any:
            """Record the executing test, then call the real gate unchanged."""
            requested = (
                module_name if module_name is not None else kwargs.get("module_name")
            )
            marker = PACKAGE_MARKERS.get(str(requested).split(".")[0])
            if marker is not None and tracer._current is not None:
                tracer.record(tracer._current, marker)
            if module_name is None:
                return original(*args, **kwargs)
            return original(module_name, *args, **kwargs)

        traced.__name__ = original.__name__
        traced.__qualname__ = original.__qualname__
        traced.__doc__ = original.__doc__
        traced.__wrapped__ = original
        for module in [_optional_deps, *list(sys.modules.values())]:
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
        """Fail the run when a traced test is missing its marker, or forward from an xdist worker.

        In a worker, `config.workeroutput` is the only channel back to the controller: a worker's
        `session.exitstatus` is discarded (the controller's code comes from the test reports it
        received) and xdist unregisters the terminal reporter there, so a worker that merely set
        its own exit code and printed a section would report nothing at all.
        """
        workeroutput = getattr(session.config, "workeroutput", None)
        if workeroutput is not None:
            workeroutput[_WORKER_KEY] = self.offenders()
        elif self.offenders():
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    # `optionalhook`: pytest-xdist owns this hook, and without xdist pytest rejects the unknown name
    # and aborts the whole session (exit 3). Several wheel jobs do not install xdist.
    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node: Any, error: Any) -> None:
        """Collect an xdist worker's offenders as it shuts down (controller side)."""
        forwarded = getattr(node, "workeroutput", {}).get(_WORKER_KEY) or []
        self._remote.update((nodeid, marker) for nodeid, marker in forwarded)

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
