"""CF `history` provenance on single-`Dataset` NetCDFBase write / round-trip (#1706).

The chain is seeded from an input file's own root `history` on read, extended by
mutating operations, and stamped back on write — so lineage round-trips. A value
set by hand through `set_global_attribute("history", ...)` overrides the chain
rather than being duplicated by it. These run in the extras-free ``core`` suite.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from pyramids.dataset import Dataset
from pyramids.dataset.engines.analysis import _Analysis
from pyramids.netcdf import GeoReference, NetCDFBase
from pyramids.netcdf.ugrid import MeshDataset

pytestmark = pytest.mark.core

GEO = GeoReference(top_left_corner=(0.0, 0.0), cell_size=0.05, epsg=4326)
EXTERNAL = "2020-01-01T00:00:00Z: external step"
CUBE = "tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc"


def _make_nc():
    """A small writable in-memory NetCDFBase container (float32, 4x5, EPSG:4326)."""
    arr = np.arange(20, dtype="float32").reshape(4, 5)
    return NetCDFBase.from_array(arr=arr, geo_ref=GEO, variable_name="temp")


def _written_history(tmp_path, nc, name="out.nc") -> str | None:
    """Write ``nc`` to a netCDF under ``tmp_path`` and read back its root `history`."""
    path = str(tmp_path / name)
    nc.to_file(path)
    return dict(
        NetCDFBase.read_file(path, open_as_multi_dimensional=True).global_attributes
    ).get("history")


class TestNetcdfHistoryProvenance:
    """Seed-from-file, append-on-op, and manual override for the NetCDFBase write seam."""

    def test_pristine_netcdf_writes_no_history_key(self, tmp_path):
        """A cube with no history and no ops writes no `history` attribute.

        Args:
            tmp_path: pytest temp directory.
        """
        assert _written_history(tmp_path, _make_nc()) is None, "no history expected"

    def test_existing_history_is_preserved_on_write_back(self, tmp_path):
        """Reading a file with a root `history` and writing it back keeps that line.

        Args:
            tmp_path: pytest temp directory.
        """
        seeded = _make_nc()
        seeded.set_global_attribute("history", EXTERNAL)
        src = str(tmp_path / "src.nc")
        seeded.to_file(src)

        nc = NetCDFBase.read_file(src, open_as_multi_dimensional=True)
        assert _written_history(tmp_path, nc, "back.nc").splitlines() == [EXTERNAL], (
            "an unmodified round-trip must preserve the single existing line"
        )

    def test_op_line_is_appended_below_the_seeded_history(self, tmp_path):
        """A mutating op after a seeded read writes its line below the existing one.

        Args:
            tmp_path: pytest temp directory.

        Test scenario:
            The file's `history` seeds the chain as line 1; a stamped op lands as a
            new, timestamped line below it.
        """
        seeded = _make_nc()
        seeded.set_global_attribute("history", EXTERNAL)
        src = str(tmp_path / "src.nc")
        seeded.to_file(src)

        nc = NetCDFBase.read_file(src, open_as_multi_dimensional=True)
        nc._stamp_history("reduce(dim='time')")
        lines = _written_history(tmp_path, nc, "appended.nc").splitlines()
        assert lines[0] == EXTERNAL, f"seed must stay line 1, got {lines}"
        assert re.match(
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z: reduce\(dim='time'\)$", lines[-1]
        ), lines[-1]

    def test_set_global_attribute_history_sets_and_takes_precedence(self, tmp_path):
        """A hand-set `history` is set immediately and written verbatim, not duplicated.

        Args:
            tmp_path: pytest temp directory.

        Test scenario:
            `set_global_attribute("history", "x")` updates `global_attributes` now,
            and overrides the auto-stamped chain on write even when an op has also
            stamped a line — the file carries exactly the hand-set value.
        """
        nc = _make_nc()
        nc._stamp_history("auto(step)")
        nc.set_global_attribute("history", "hand set value")
        assert nc.global_attributes["history"] == "hand set value", (
            "set_global_attribute must update the attribute immediately"
        )
        assert _written_history(tmp_path, nc) == "hand set value", (
            "a hand-set history overrides the chain and is not duplicated by it"
        )


class TestStreamingPathSeam:
    """The streaming `to_crs(path=)` / `resample(path=)` seam and CF history (#1706 H1)."""

    def test_streaming_path_write_preserves_source_history(self, tmp_path):
        """`to_crs(..., path=)` on a seeded read must not drop the file's `history`.

        Args:
            tmp_path: pytest temp directory.

        Test scenario:
            This seam (`_stream_root_attrs`) writes before the op's line is stamped
            on the returned object; it must still preserve the source `history`
            verbatim rather than writing a file with none (the H1 regression).
        """
        seeded = _make_nc()
        seeded.set_global_attribute("history", EXTERNAL)
        src = str(tmp_path / "src.nc")
        seeded.to_file(src)

        rd = NetCDFBase.read_file(src, open_as_multi_dimensional=True)
        out = str(tmp_path / "reproj.nc")
        rd.to_crs(3857, path=out)
        written = dict(
            NetCDFBase.read_file(out, open_as_multi_dimensional=True).global_attributes
        ).get("history")
        assert written is not None, f"streaming write dropped the history: {written!r}"
        assert EXTERNAL in written, (
            f"streaming write must preserve the source history, got {written!r}"
        )

    def test_streaming_path_write_emits_a_manual_override(self, tmp_path):
        """A hand-set `history` is written on the streaming seam too, not dropped.

        Args:
            tmp_path: pytest temp directory.
        """
        nc = _make_nc()
        nc.set_global_attribute("history", "hand set value")
        out = str(tmp_path / "reproj.nc")
        nc.to_crs(3857, path=out)
        written = dict(
            NetCDFBase.read_file(out, open_as_multi_dimensional=True).global_attributes
        ).get("history")
        assert written == "hand set value", (
            f"streaming write must emit the override, got {written!r}"
        )


class TestDeleteAndEndToEnd:
    """Delete clears the chain, and a wrapped NetCDFBase op writes its line end-to-end (#1706)."""

    def test_delete_history_clears_the_chain_so_it_is_not_resurrected(self, tmp_path):
        """`delete_global_attribute("history")` after a `set` writes no `history` (M1).

        Args:
            tmp_path: pytest temp directory.

        Test scenario:
            A set records an override; the delete must clear it so a later write does
            not resurrect the deleted value.
        """
        nc = _make_nc()
        nc.set_global_attribute("history", "X")
        nc.delete_global_attribute("history")
        assert _written_history(tmp_path, nc) is None, (
            "a deleted history must not be written back from the override"
        )

    def test_a_wrapped_netcdf_op_writes_its_line_end_to_end(self, tmp_path):
        """A wrapped NetCDFBase transform's line reaches the written file (two-step write).

        Args:
            tmp_path: pytest temp directory.

        Test scenario:
            `nc.to_crs(epsg)` stamps a `to_crs` line on the returned cube, and
            `to_file` writes it — the op→file path the `__wrapped__` checks don't cover.
        """
        reprojected = _make_nc().to_crs(3857)
        history = _written_history(tmp_path, reprojected, "e2e.nc")
        assert history is not None, "a transformed cube must carry a history line"
        assert re.match(
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z: to_crs$", history.splitlines()[-1]
        ), history.splitlines()[-1]


def _make_cube():
    """The `(time, pressure_level, lat, lon)` temperature of a file, on a 4-step time axis."""
    return NetCDFBase.read_file(CUBE).get_variable("temperature")


def _steps(cube) -> list[str]:
    """The recorded step names of a cube, without their timestamps."""
    return [line.split(": ", 1)[1] for line in cube.cf_history.splitlines()]


class TestAVariableKeepsItsHistoryOnWrite:
    """`to_file` rebuilds a variable as a container (#1860), which has to carry the history."""

    def test_the_line_of_a_transformed_variable_reaches_the_file(self, tmp_path):
        """The steps recorded on a variable are the ones its file declares.

        Args:
            tmp_path: pytest temp directory.
        """
        cube = _make_cube().diff("time").selection.reduce("time", "mean")

        history = _written_history(tmp_path, cube, "variable.nc")

        assert history == cube.cf_history
        assert _steps(cube) == ["diff", "reduce"]

    def test_an_untouched_variable_writes_no_history_key(self, tmp_path):
        """A variable with no recorded step writes no `history`, as a container does.

        Args:
            tmp_path: pytest temp directory.
        """
        assert _written_history(tmp_path, _make_cube(), "plain.nc") is None


class TestEveryNetcdfTransformIsStamped:
    """Every NetCDFBase-level data-transforming op records a provenance line (#1706)."""

    #: Each recorded op, the engine that carries it, and a call that works on `_make_cube()`.
    NETCDF_OPS = {
        "crop": ("selection", (), {"bbox": (-10.5, 39.5, -7.5, 44.5)}),
        "to_crs": ("spatial", (3857,), {}),
        "resample": ("spatial", (0.5,), {}),
        "reduce": ("selection", ("time", "mean"), {}),
        "coarsen": ("selection", ("time", 2), {}),
        "rolling": ("selection", ("time", 2), {}),
        "rolling_exp": ("selection", ("time", 0.5), {}),
        "diff": ("selection", ("time",), {}),
        "cumsum": ("selection", ("time",), {}),
        "cumprod": ("selection", ("time",), {}),
        "shift": ("selection", ("time", 1), {}),
        "rank": ("selection", ("time",), {}),
        "interpolate_na": ("selection", ("time",), {}),
        "interp": ("selection", (), {"time": [3.0]}),
        "anomaly": ("selection", ("time",), {}),
        "pad": ("selection", (), {"time": (1, 1)}),
        "bfill": ("selection", ("time",), {}),
        "ffill": ("selection", ("time",), {}),
        "dropna": ("selection", ("time",), {}),
    }

    @pytest.mark.parametrize("route", ["flat", "engine"])
    @pytest.mark.parametrize("op", sorted(NETCDF_OPS))
    def test_a_transform_records_one_line_below_the_earlier_ones(self, op, route):
        """Calling `op` adds exactly one line, flat or through its engine.

        Args:
            op: The transforming method name.
            route: `flat` for `cube.<op>`, `engine` for `cube.<engine>.<op>`.

        Test scenario:
            The engine route used to answer an empty history, dropping the lines of earlier
            steps with it (#1889). Exactly one line also rules out a flat method and the engine
            it forwards to both recording the same step.
        """
        engine, args, kwargs = self.NETCDF_OPS[op]
        cube = _make_cube()
        cube._stamp_history("earlier")
        owner = cube if route == "flat" else getattr(cube, engine)

        result = getattr(owner, op)(*args, **kwargs)

        assert _steps(result) == ["earlier", op], f"{route} {op}: {result.cf_history!r}"
        assert _steps(cube) == ["earlier"], "the source must not gain the result's line"

    @pytest.mark.parametrize("op", ["to_crs", "resample", "reduce"])
    def test_a_transform_of_a_whole_file_is_recorded(self, op):
        """A container-wide call records its line too, whatever does the work inside.

        Args:
            op: The transforming method name.

        Test scenario:
            `to_crs` and `resample` fan out over the variables from the flat method itself, so
            recording them on the engine alone would miss a container.
        """
        _, args, kwargs = self.NETCDF_OPS[op]
        container = NetCDFBase.read_file(CUBE)

        assert _steps(getattr(container, op)(*args, **kwargs)) == [op], op

    @pytest.mark.parametrize("kind", ["raster", "variable", "variable-engine", "mesh"])
    def test_the_deprecation_notice_still_names_the_caller(self, kind):
        """Recording wraps `to_crs` in one more frame, which the notice has to step over.

        Args:
            kind: Which `to_crs` to call with the deprecated `to_epsg=`.

        Test scenario:
            Python hides a `DeprecationWarning` that points inside a library, so a notice
            attributed to the recorder is one nobody sees.
        """
        owner = {
            "raster": lambda: (
                Dataset.from_array(
                    np.ones((4, 4), dtype="float32"), geo_ref=GEO, no_data_value=-9999.0
                ).spatial
            ),
            "variable": _make_cube,
            "variable-engine": lambda: _make_cube().spatial,
            "mesh": lambda: (
                MeshDataset.from_arrays(
                    node_x=np.array([0.0, 1.0, 1.0]),
                    node_y=np.array([0.0, 0.0, 1.0]),
                    face_node_connectivity=np.array([[0, 1, 2]]),
                ).spatial
            ),
        }[kind]()

        with pytest.warns(DeprecationWarning, match="to_epsg") as caught:
            owner.to_crs(to_epsg=3857)

        assert caught[0].filename == __file__

    def test_a_raster_through_the_shared_spatial_engine_is_left_alone(self):
        """`to_crs` on a plain `Dataset` has no history to record, and must still work."""
        raster = Dataset.from_array(
            np.ones((4, 4), dtype="float32"), geo_ref=GEO, no_data_value=-9999.0
        )

        assert raster.spatial.to_crs(3857).epsg == 3857
        assert not hasattr(raster, "cf_history")

    @pytest.mark.parametrize("op", ["clip", "fillna", "round", "astype", "apply"])
    def test_inherited_cellwise_raster_op_is_not_stamped(self, op):
        """A cell-wise op inherited from `Dataset` stays unstamped — raster history is out of scope.

        Args:
            op: The inherited raster cell-wise method name, on the analysis engine.
        """
        assert not hasattr(getattr(_Analysis, op), "__wrapped__"), (
            f"{op} is a raster cell-wise op inherited from Dataset; out of scope for #1706"
        )
