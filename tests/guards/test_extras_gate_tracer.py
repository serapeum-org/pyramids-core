"""Guards for the extras-gate tracer: it must see a gate reached through indirection."""

import ast
import inspect
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import pyramids
from pyramids.base._errors import OptionalPackageDoesNotExist
from tests._extras_tracer import PACKAGE_MARKERS, TRACED_GATE, ExtrasGateTracer

# `core` is declared per class, not per module: `TestUnderXdist` needs pytest-xdist, which some
# extras-free wheel jobs do not install, so it must not be selected by their `-m core`.


def _utils_ast() -> ast.Module:
    """Parse `pyramids.base._optional_deps` so the gate wiring can be asserted against its real source."""
    from pyramids.base import _optional_deps

    return ast.parse(inspect.getsource(_optional_deps))


def _called_names(node: ast.AST) -> set[str]:
    """Names of plain (non-attribute) functions called anywhere inside `node`."""
    return {
        sub.func.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
    }


def _gated_packages() -> set[str]:
    """Top-level package names passed to the traced gate anywhere in pyramids' own source.

    Scans the whole package, because modules outside `pyramids.base._optional_deps` call the gate directly.
    `_vendor` is third-party code. A computed name cannot be read here; the one such call, in
    `pyramids.plot`, only ever asks for cleopatra modules.
    """
    root = Path(pyramids.__file__).parent
    packages = set()
    for module in root.rglob("*.py"):
        if "_vendor" in module.relative_to(root).parts:
            continue
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and TRACED_GATE in (
                getattr(node.func, "id", None),
                getattr(node.func, "attr", None),
            ):
                named = [kw.value for kw in node.keywords if kw.arg == "module_name"]
                for requested in node.args[:1] or named:
                    if isinstance(requested, ast.Constant) and isinstance(
                        requested.value, str
                    ):
                        packages.add(requested.value.split(".")[0])
    return packages


class _Mark:
    """Stand-in for a pytest `Mark`, carrying only its `name`."""

    def __init__(self, name: str):
        """Store the marker name."""
        self.name = name


class _Recorded:
    """Stand-in for a collected item.

    `keywords` and `markers` are set independently so a test can reproduce pytest's real
    divergence: `NodeKeywords` chains every ancestor node's name, so a directory called `plot`
    puts that string in `keywords` while no such marker was ever declared.
    """

    def __init__(
        self,
        nodeid: str,
        markers: tuple[str, ...] = (),
        keywords: tuple[str, ...] = None,
    ):
        """Record the nodeid, the declared markers, and the keywords pytest would chain."""
        self.nodeid = nodeid
        self._markers = markers
        self.keywords = {
            name: True for name in (markers if keywords is None else keywords)
        }

    def iter_markers(self):
        """Yield one `_Mark` per declared marker, as `pytest.Item.iter_markers` does."""
        return (_Mark(name) for name in self._markers)


@pytest.mark.core
class TestOffenders:
    """Tests for `ExtrasGateTracer.offenders`."""

    def test_a_gate_without_its_marker_is_an_offender(self):
        """A test that triggered `import_xarray` but carries no `interop` marker is reported."""
        tracer = ExtrasGateTracer()
        tracer.record(_Recorded("tests/t.py::test_a", ("core",)), "interop")
        assert tracer.offenders() == [("tests/t.py::test_a", "interop")], (
            tracer.offenders()
        )

    def test_the_matching_marker_clears_it(self):
        """A test already carrying the gate's marker is not reported."""
        tracer = ExtrasGateTracer()
        tracer.record(_Recorded("tests/t.py::test_a", ("core", "interop")), "interop")
        assert tracer.offenders() == [], tracer.offenders()

    def test_core_only_opts_out(self):
        """`core_only` marks a negative test that trips the gate deliberately; it is not reported."""
        tracer = ExtrasGateTracer()
        tracer.record(
            _Recorded("tests/t.py::test_raises", ("core", "core_only")), "interop"
        )
        assert tracer.offenders() == [], tracer.offenders()

    def test_a_directory_named_after_a_marker_does_not_clear_it(self):
        """A test under a `plot/` directory is still reported: dir names are not declared markers.

        `NodeKeywords` chains ancestor node names, so `item.keywords` contains "plot" for anything
        under `tests/dataset/plot/` even when nothing declared it. Reading markers instead keeps
        the report honest. Three such directories exist (`tests/dataset/plot`, `tests/netcdf/plot`,
        `tests/netcdf/interop`).
        """
        tracer = ExtrasGateTracer()
        item = _Recorded(
            "tests/dataset/plot/test_x.py::test_a", ("core",), keywords=("core", "plot")
        )
        tracer.record(item, "plot")
        assert tracer.offenders() == [
            ("tests/dataset/plot/test_x.py::test_a", "plot")
        ], tracer.offenders()

    def test_rows_forwarded_from_a_worker_are_merged(self):
        """Offenders forwarded by an xdist worker are reported alongside locally recorded ones."""
        tracer = ExtrasGateTracer()
        tracer._remote.add(("tests/netcdf/test_w.py::test_remote", "interop"))
        tracer.record(_Recorded("tests/cli/test_l.py::test_local", ("core",)), "plot")
        assert tracer.offenders() == [
            ("tests/cli/test_l.py::test_local", "plot"),
            ("tests/netcdf/test_w.py::test_remote", "interop"),
        ], tracer.offenders()

    def test_the_same_row_from_both_sides_is_reported_once(self):
        """A row recorded locally and forwarded by a worker is de-duplicated, not listed twice."""
        tracer = ExtrasGateTracer()
        row = ("tests/netcdf/test_w.py::test_x", "interop")
        tracer._remote.add(row)
        tracer.record(_Recorded(row[0], ("core",)), "interop")
        assert tracer.offenders() == [row], tracer.offenders()

    def test_a_benchmark_test_is_exempt(self):
        """A `benchmark` test is not reported: no core leg selects it, so it cannot skip silently.

        Same carve-out `tests/guards/test_marker_hygiene.py` already makes. Benchmark modules
        carry no `core` marker, so `-m core` deselects them; giving them an extras marker would
        instead pull them into the positive `-m interop` / `-m plot` selectors, which is the
        opposite of what #1865 arranged.
        """
        tracer = ExtrasGateTracer()
        tracer.record(
            _Recorded("tests/benchmarks/test_bench_netcdf.py::test_x", ("benchmark",)),
            "interop",
        )
        assert tracer.offenders() == [], tracer.offenders()

    def test_each_missing_marker_is_reported_once(self):
        """Two gates on one test yield one row per missing marker, deduplicated."""
        tracer = ExtrasGateTracer()
        item = _Recorded("tests/t.py::test_both", ("core",))
        tracer.record(item, "interop")
        tracer.record(item, "interop")
        tracer.record(item, "plot")
        assert tracer.offenders() == [
            ("tests/t.py::test_both", "interop"),
            ("tests/t.py::test_both", "plot"),
        ], tracer.offenders()


@pytest.mark.core
class TestPackageMarkerMap:
    """Tests for the package-name to marker-name map and the gate it is read against."""

    def test_every_marker_is_a_registered_extras_marker(self):
        """Each mapped marker is one the collection hook knows how to auto-skip."""
        from tests._marks import EXTRA_MARKERS

        unknown = sorted(set(PACKAGE_MARKERS.values()) - set(EXTRA_MARKERS))
        assert not unknown, (
            f"PACKAGE_MARKERS maps to marker(s) {unknown} absent from tests/_marks.py EXTRA_MARKERS"
        )

    def test_the_traced_gate_exists(self):
        """`TRACED_GATE` names a real callable in `pyramids.base._optional_deps`."""
        from pyramids.base import _optional_deps

        assert callable(getattr(_optional_deps, TRACED_GATE, None)), (
            f"{TRACED_GATE} is not a callable on pyramids.base._optional_deps"
        )

    def test_an_unmapped_package_has_no_marker(self):
        """A gated package outside the map yields no marker, so nothing is recorded for it."""
        assert PACKAGE_MARKERS.get("numpy") is None, "numpy must not map to a marker"
        assert PACKAGE_MARKERS.get("pyarrow") is None, (
            "pyarrow is knowingly unmapped pending the #2026 marking sweep"
        )

    def test_every_helper_routes_through_the_traced_gate(self):
        """Every `import_<pkg>` helper delegates to the traced gate, so one wrapper covers all.

        If a helper stops delegating, the wrapper silently stops seeing it.
        """
        helpers = [
            node
            for node in _utils_ast().body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("import_")
        ]
        assert helpers, "no import_<pkg> helpers found in pyramids.base._optional_deps"
        detached = [
            node.name for node in helpers if TRACED_GATE not in _called_names(node)
        ]
        assert not detached, (
            f"these helpers no longer route through {TRACED_GATE}, so the tracer cannot see "
            f"them: {sorted(detached)}"
        )

    def test_every_gated_package_is_mapped_or_knowingly_unmapped(self):
        """Each package pyramids asks the gate for is mapped, or listed as having no marker.

        Keeps the map from falling behind the source: a new optional dependency surfaces here
        instead of being traced into silence.
        """
        # See PACKAGE_MARKERS' comment: h5py/kerchunk have no marker of their own, and the rest
        # wait on the `importorskip` -> marker sweep in #2026 because their tests are not yet
        # marked, so tracing them would fail CI on a pre-existing gap rather than a regression.
        # `osgeo_utils` ships with GDAL, so no environment is without it and no marker is needed.
        knowingly_unmapped = {
            "h5py",
            "kerchunk",
            "pyarrow",
            "dask",
            "dask_geopandas",
            "pystac_client",
            "stac_asset",
            "osgeo_utils",
        }
        unmapped = sorted(
            pkg
            for pkg in _gated_packages()
            if pkg not in PACKAGE_MARKERS and pkg not in knowingly_unmapped
        )
        assert not unmapped, (
            f"pyramids gates on {unmapped}, which PACKAGE_MARKERS does not map and "
            f"which is not listed as knowingly unmapped - a test needing it would never be told"
        )


class _Node:
    """Stand-in for an xdist worker node, with or without a `workeroutput` mapping."""

    def __init__(self, workeroutput=None):
        """Store the mapping a worker would forward, or none at all."""
        if workeroutput is not None:
            self.workeroutput = workeroutput


@pytest.mark.core
class TestWorkerCollection:
    """Tests for `pytest_testnodedown`, the controller side of the xdist hand-off."""

    def test_a_workers_rows_are_collected(self):
        """Rows in a node's `workeroutput` land in the controller's report."""
        tracer = ExtrasGateTracer()
        tracer.pytest_testnodedown(
            _Node({"extras_gate_offenders": [("tests/t.py::test_a", "interop")]}), None
        )
        assert tracer.offenders() == [("tests/t.py::test_a", "interop")], (
            tracer.offenders()
        )

    @pytest.mark.parametrize(
        "node",
        [
            _Node(),
            _Node({}),
            _Node({"extras_gate_offenders": None}),
            _Node({"extras_gate_offenders": []}),
        ],
        ids=["no-workeroutput", "empty-dict", "none-value", "empty-list"],
    )
    def test_a_node_with_nothing_to_forward_is_harmless(self, node):
        """A node missing the key, or carrying an empty value, contributes no rows and never raises."""
        tracer = ExtrasGateTracer()
        tracer.pytest_testnodedown(node, None)
        assert tracer.offenders() == [], tracer.offenders()


@pytest.mark.core
class TestIndirection:
    """The decisive guard: a gate reached without naming it in the test body is still seen."""

    @staticmethod
    def _run_inner(
        project: Path,
        pytestmark: str,
        importee: str = "require_cleopatra",
        call: str = "require_cleopatra()",
        extra_args: tuple[str, ...] = (),
    ) -> subprocess.CompletedProcess:
        """Run a one-test pytest session whose test trips a gate only through a helper."""
        repo_root = Path(__file__).resolve().parents[2]
        (project / "conftest.py").write_text(
            textwrap.dedent(
                """
                from tests._extras_tracer import ExtrasGateTracer

                def pytest_configure(config):
                    config.pluginmanager.register(ExtrasGateTracer(), "extras-gate-tracer")
                """
            ),
            encoding="utf-8",
        )
        (project / "test_indirect.py").write_text(
            textwrap.dedent(
                f"""
                import pytest
                from pyramids.base._optional_deps import {importee}

                pytestmark = {pytestmark}

                def _helper():
                    try:
                        {call}
                    except Exception:
                        pass

                def test_through_a_helper():
                    _helper()
                """
            ),
            encoding="utf-8",
        )
        env = {**os.environ, "PYTHONPATH": str(repo_root), "MPLBACKEND": "Agg"}
        # No `--no-cov` here: pytest-cov is absent in the extras-free wheel containers
        # (verify-debian12 runs python:3.12-slim-bookworm), where the flag is unrecognised and
        # pytest exits 4 before collecting anything. The inner project has no ini file, so no
        # `addopts` turns coverage on and there is nothing to disable.
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(project),
                "-q",
                "-p",
                "no:cacheprovider",
                *extra_args,
            ],
            capture_output=True,
            text=True,
            cwd=str(repo_root),
            env=env,
        )

    def test_a_gate_reached_through_a_helper_is_reported(self, tmp_path: Path):
        """An unmarked test that trips a gate only via a helper is named, with the marker to add.

        This is the case a source-name match cannot see: the body names only `_helper`, exactly
        as #1927's test names only `main` and carries `color-table` as a string literal.
        """
        project = tmp_path / "unmarked"
        project.mkdir()
        proc = self._run_inner(project, "pytest.mark.core")
        tail = proc.stdout[-3000:]
        assert "extras-gate tracer" in proc.stdout, f"tracer section absent:\n{tail}"
        assert "test_through_a_helper  ->  add @pytest.mark.plot" in proc.stdout, tail
        assert proc.returncode == 1, f"expected exit 1, got {proc.returncode}\n{tail}"

    def test_a_direct_require_optional_call_is_traced(self, tmp_path: Path):
        """A test tripping the zarr gate is told to add `zarr`, not left unreported.

        `to_zarr` / `from_zarr` reach `require_optional("zarr", ...)` without going through any
        `import_<pkg>` helper. Tracing only the helpers missed this, which is how review finding H1
        reached the branch: the tracer saw the `xarray` gate on those tests and said nothing about
        the zarr one on the same call stack.
        """
        project = tmp_path / "zarr_gate"
        project.mkdir()
        proc = self._run_inner(
            project,
            "pytest.mark.core",
            importee="require_optional",
            call='require_optional("zarr", "needs zarr")',
        )
        tail = proc.stdout[-3000:]
        assert "test_through_a_helper  ->  add @pytest.mark.zarr" in proc.stdout, tail
        assert proc.returncode == 1, f"expected exit 1, got {proc.returncode}\n{tail}"

    def test_the_plugin_loads_without_xdist(self, tmp_path: Path):
        """The tracer still reports where pytest-xdist is absent, as in the wheel containers.

        `pytest_testnodedown` is xdist's hook. Declared as an ordinary hook it made pytest abort
        with `PluginValidationError: unknown hook` (exit 3) before running a single test.
        """
        project = tmp_path / "no_xdist"
        project.mkdir()
        proc = self._run_inner(
            project, "pytest.mark.core", extra_args=("-p", "no:xdist")
        )
        output = (proc.stdout + proc.stderr)[-3000:]
        assert "test_through_a_helper  ->  add @pytest.mark.plot" in proc.stdout, output
        assert proc.returncode == 1, f"expected exit 1, got {proc.returncode}\n{output}"

    def test_the_marker_clears_the_same_test(self, tmp_path: Path):
        """The identical test passes once it declares `plot` — the tracer only reports a real gap."""
        project = tmp_path / "marked"
        project.mkdir()
        proc = self._run_inner(project, "[pytest.mark.core, pytest.mark.plot]")
        tail = proc.stdout[-3000:]
        assert "extras-gate tracer" not in proc.stdout, (
            f"tracer fired on a marked test:\n{tail}"
        )
        assert proc.returncode == 0, f"expected exit 0, got {proc.returncode}\n{tail}"


class TestUnderXdist:
    """The worker-to-controller hand-off, driven through a real pytest-xdist session."""

    def test_an_offender_in_an_xdist_worker_still_fails_the_run(self, tmp_path: Path):
        """The report survives pytest-xdist, which is how CI runs the whole `tests/netcdf` subtree.

        A worker's `session.exitstatus` never reaches the controller, and xdist unregisters the
        terminal reporter inside workers, so a plugin that only mutates those loses both halves of
        its report. `tests.yml:84` runs `tests/netcdf` with `-n auto --dist loadfile`, and
        `:97` excludes that subtree from the serial leg, so a silent tracer there covers nothing --
        including #1987, which was fixed inside it.
        """
        project = tmp_path / "xdist"
        project.mkdir()
        proc = TestIndirection._run_inner(
            project, "pytest.mark.core", extra_args=("-n", "2", "--dist", "loadfile")
        )
        tail = proc.stdout[-3000:]
        assert "test_through_a_helper  ->  add @pytest.mark.plot" in proc.stdout, tail
        assert proc.returncode == 1, (
            f"expected exit 1 under xdist, got {proc.returncode}\n{tail}"
        )


@pytest.mark.core
@pytest.mark.core_only  # calls the gates directly to prove the wrapper is transparent
class TestTheWrapperIsTransparent:
    """The tracer must not reshape what the gate raises or returns."""

    def test_the_gates_exception_propagates_unchanged(self):
        """Tracing `import_xarray` leaves `OptionalPackageDoesNotExist` identical."""
        from pyramids.base import _optional_deps

        tracer = ExtrasGateTracer()
        before = None
        try:
            _optional_deps.import_xarray("xarray is required for to_xarray()")
        except Exception as exc:  # noqa: BLE001 - the type is the thing under test
            before = (type(exc), str(exc))
        tracer.install()
        try:
            after = None
            try:
                _optional_deps.import_xarray("xarray is required for to_xarray()")
            except Exception as exc:  # noqa: BLE001 - same
                after = (type(exc), str(exc))
        finally:
            tracer.uninstall()
        assert after == before, (
            f"tracing changed the gate's outcome: {before} -> {after}"
        )

    def test_a_dotted_keyword_call_is_traced_and_its_error_propagates(self):
        """`require_optional(module_name="zarr.x")` records `zarr` and the gate's error gets out.

        The submodule exists nowhere, so the gate raises whether or not zarr is installed.
        """
        from pyramids.base import _optional_deps

        tracer = ExtrasGateTracer()
        tracer.install()
        try:
            tracer._current = _Recorded("tests/t.py::test_kw", ("core",))
            with pytest.raises(OptionalPackageDoesNotExist, match="^needs zarr$"):
                _optional_deps.require_optional(
                    module_name="zarr.no_such_submodule", message="needs zarr"
                )
        finally:
            tracer._current = None
            tracer.uninstall()
        assert tracer.offenders() == [("tests/t.py::test_kw", "zarr")], (
            tracer.offenders()
        )

    def test_installing_twice_still_unwinds_to_the_real_gate(self):
        """A second `install` stacks a wrapper; one `uninstall` drains the stack to the original."""
        from pyramids.base import _optional_deps

        original = _optional_deps.require_optional
        tracer = ExtrasGateTracer()
        tracer.install()
        tracer.install()
        assert _optional_deps.require_optional is not original, (
            "install did not wrap the gate"
        )
        tracer.uninstall()
        assert _optional_deps.require_optional is original, (
            "uninstall left a wrapper behind after a re-entrant install"
        )

    def test_uninstall_restores_the_original_callables(self):
        """After `uninstall`, every patched binding is the function it was before."""
        from pyramids.base import _optional_deps

        originals = {TRACED_GATE: getattr(_optional_deps, TRACED_GATE)}
        tracer = ExtrasGateTracer()
        tracer.install()
        tracer.uninstall()
        restored = {TRACED_GATE: getattr(_optional_deps, TRACED_GATE)}
        assert restored == originals, (
            "uninstall did not restore pyramids.base._optional_deps"
        )
