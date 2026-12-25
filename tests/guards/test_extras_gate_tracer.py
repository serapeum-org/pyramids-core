"""Guards for the extras-gate tracer: it must see a gate reached through indirection."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests._extras_tracer import GATED, ExtrasGateTracer

pytestmark = pytest.mark.core


class _Mark:
    """Stand-in for a pytest `Mark`, carrying only its `name`."""

    def __init__(self, name: str):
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
        self.nodeid = nodeid
        self._markers = markers
        self.keywords = {
            name: True for name in (markers if keywords is None else keywords)
        }

    def iter_markers(self):
        """Yield one `_Mark` per declared marker, as `pytest.Item.iter_markers` does."""
        return (_Mark(name) for name in self._markers)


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


class TestGatedMap:
    """Tests for the `GATED` gate-name to marker-name mapping."""

    def test_every_gate_maps_to_a_registered_extras_marker(self):
        """Each traced gate names a marker the collection hook knows how to auto-skip."""
        from tests._marks import EXTRA_MARKERS

        unknown = sorted(set(GATED.values()) - set(EXTRA_MARKERS))
        assert not unknown, (
            f"GATED maps to marker(s) {unknown} absent from tests/_marks.py EXTRA_MARKERS"
        )

    def test_every_gate_exists_in_the_source_tree(self):
        """Each traced gate name is a real function in `pyramids.base._utils`."""
        from pyramids.base import _utils

        missing = sorted(
            name for name in GATED if not callable(getattr(_utils, name, None))
        )
        assert not missing, (
            f"GATED names {missing}, which are not callables on pyramids.base._utils"
        )


class TestIndirection:
    """The decisive guard: a gate reached without naming it in the test body is still seen."""

    @staticmethod
    def _run_inner(project: Path, pytestmark: str) -> subprocess.CompletedProcess:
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
                from pyramids.base._utils import require_cleopatra

                pytestmark = {pytestmark}

                def _helper():
                    try:
                        require_cleopatra()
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


@pytest.mark.core_only  # calls the gates directly to prove the wrapper is transparent
class TestTheWrapperIsTransparent:
    """The tracer must not reshape what the gate raises or returns."""

    def test_the_gates_exception_propagates_unchanged(self):
        """Tracing `import_xarray` leaves `OptionalPackageDoesNotExist` identical."""
        from pyramids.base import _utils

        tracer = ExtrasGateTracer()
        before = None
        try:
            _utils.import_xarray("xarray is required for to_xarray()")
        except Exception as exc:  # noqa: BLE001 - the type is the thing under test
            before = (type(exc), str(exc))
        tracer.install()
        try:
            after = None
            try:
                _utils.import_xarray("xarray is required for to_xarray()")
            except Exception as exc:  # noqa: BLE001 - same
                after = (type(exc), str(exc))
        finally:
            tracer.uninstall()
        assert after == before, (
            f"tracing changed the gate's outcome: {before} -> {after}"
        )

    def test_uninstall_restores_the_original_callables(self):
        """After `uninstall`, every patched binding is the function it was before."""
        from pyramids.base import _utils

        originals = {name: getattr(_utils, name) for name in GATED}
        tracer = ExtrasGateTracer()
        tracer.install()
        tracer.uninstall()
        restored = {name: getattr(_utils, name) for name in GATED}
        assert restored == originals, "uninstall did not restore pyramids.base._utils"
