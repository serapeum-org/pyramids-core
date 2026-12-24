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
OWN_HISTORY = "tests/data/netcdf/cf__7v__1d3-2d3-3d1__y-asc.nc"
GROUPED = "tests/data/netcdf/none__35v__1d35__groups-nc4.nc"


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


class TestAHandSetHistoryStartsTheChain:
    """`cf_history` answers with the text set by hand, whatever the cube came from."""

    @pytest.mark.parametrize(
        "derive",
        [
            lambda c: c,
            lambda c: c.copy(),
            lambda c: c.isel(time=[0, 1]),
            lambda c: c.rename_dims(time="time_"),
            lambda c: c.diff("time"),
        ],
        ids=["as built", "copy", "isel", "rename_dims", "diff"],
    )
    def test_it_is_what_the_property_reports(self, derive):
        """A derived cube carries a chain already, which the new text replaces.

        Args:
            derive: Makes the cube the history is set on.
        """
        cube = derive(NetCDFBase.read_file(CUBE).copy())

        cube.set_global_attribute("history", EXTERNAL)

        assert cube.cf_history == EXTERNAL

    def test_using_the_cube_first_makes_no_difference(self):
        """Handing a history on reads the source's, which must not freeze what it answers."""
        cube = NetCDFBase.read_file(CUBE).copy()
        cube.isel(time=0)

        cube.set_global_attribute("history", EXTERNAL)

        assert cube.cf_history == EXTERNAL

    def test_a_later_step_goes_below_it(self):
        """The object still tells what was done after the text was set."""
        cube = NetCDFBase.read_file(CUBE).diff("time")
        cube.set_global_attribute("history", EXTERNAL)

        lines = cube.reduce("time", "mean").cf_history.splitlines()

        assert [line.split(": ", 1)[1] for line in lines] == ["external step", "reduce"]

    @pytest.mark.parametrize(
        "derive",
        [
            lambda c: c.reduce("time", "mean"),
            lambda c: c.copy().reduce("time", "mean"),
            lambda c: c.isel(time=[0, 1]).reduce("time", "mean"),
            lambda c: c.reduce("time", "mean").get_variable("temperature"),
        ],
        ids=["directly", "after copy", "after isel", "one variable"],
    )
    def test_the_file_says_what_the_property_does(self, tmp_path, derive):
        """The writer used to put down the hand-set text alone, without the later step.

        Args:
            tmp_path: pytest temp directory.
            derive: Records a step below the text.
        """
        cube = NetCDFBase.read_file(CUBE).copy()
        cube.set_global_attribute("history", EXTERNAL)

        result = derive(cube)

        assert _steps(result) == ["external step", "reduce"]
        assert _written_history(tmp_path, result) == result.cf_history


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

    def test_an_untouched_variable_with_its_own_history_writes_none_either(
        self, tmp_path
    ):
        """Its `history` attribute is about the variable, and is not made the file's.

        Args:
            tmp_path: pytest temp directory.
        """
        variable = NetCDFBase.read_file(OWN_HISTORY).get_variable("tos")

        assert "CMOR altered the data" in variable.cf_history
        assert _written_history(tmp_path, variable) is None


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


#: Operations that record nothing: each has to hand on the steps recorded before it.
UNRECORDED = {
    "argmax": lambda c: c.argmax("time"),
    "assign_coords": lambda c: c.assign_coords(time=[1.0, 2.0, 3.0]),
    "broadcast_like": lambda c: c.broadcast_like(c),
    "convert_calendar": lambda c: c.convert_calendar("noleap"),
    "copy": lambda c: c.copy(),
    "cumulative_integrate": lambda c: c.cumulative_integrate("time"),
    "differentiate": lambda c: c.differentiate("time"),
    "groupby_bins": lambda c: c.groupby_bins("time", 1),
    "idxmax": lambda c: c.idxmax("time"),
    "integrate": lambda c: c.integrate("time"),
    "interp_like": lambda c: c.interp_like(c),
    "isel": lambda c: c.isel(time=0),
    "polyfit": lambda c: c.polyfit("time", 1),
    "rename_dims": lambda c: c.rename_dims(time="step"),
    "sel": lambda c: c.sel(time=c.get_dimension_values("time")[0]),
    "squeeze": lambda c: c.squeeze(),
    "squeeze a step": lambda c: c.isel(time=[0]).squeeze("time"),
    "transpose": lambda c: c.transpose(),
    "weighted": lambda c: c.weighted(np.ones(3), "time"),
    "clip": lambda c: c.analysis.clip(0, 300),
}
UNRECORDED_ON_A_VARIABLE = {
    "drop_duplicates": lambda c: c.drop_duplicates("time"),
    "drop_isel": lambda c: c.drop_isel(time=0),
    "expand_dims": lambda c: c.expand_dims("run"),
    "head": lambda c: c.head(time=1),
    "sortby": lambda c: c.sortby("time"),
    "tail": lambda c: c.tail(time=1),
    "thin": lambda c: c.thin(time=2),
    "astype": lambda c: c.analysis.astype("float64"),
    "fillna": lambda c: c.analysis.fillna(0),
    "isnull": lambda c: c.analysis.isnull(),
    "round": lambda c: c.analysis.round(1),
    "where": lambda c: c.analysis.where(lambda values: values > 0),
    "* 2": lambda c: c * 2,
    "2 -": lambda c: 2 - c,
    "+ itself": lambda c: c + c,
    "> 0": lambda c: c > 0,
}
UNRECORDED_ON_A_FILE = {
    "drop_dims": lambda c: c.drop_dims("time"),
    "reset_coords": lambda c: c.reset_coords(),
    "get_variable": lambda c: c.get_variable("temperature"),
    "concat": lambda c: NetCDFBase.concat([c, c], "time"),
    "merge": lambda c: NetCDFBase.merge([c]),
}


class TestAnUnrecordedOperationKeepsTheHistory:
    """An operation that records no step of its own must not erase the earlier ones (#1893)."""

    @pytest.mark.parametrize("name", [*UNRECORDED, *UNRECORDED_ON_A_VARIABLE])
    def test_on_a_variable(self, name):
        """The result carries the steps of the variable it came from, and no new one.

        Args:
            name: The operation.
        """
        operation = {**UNRECORDED, **UNRECORDED_ON_A_VARIABLE}[name]
        changed = _make_cube().diff("time")

        assert _steps(operation(changed)) == ["diff"]

    @pytest.mark.parametrize("name", [*UNRECORDED, *UNRECORDED_ON_A_FILE])
    def test_on_a_whole_file(self, name):
        """The same for a container, whose results are built elsewhere.

        Args:
            name: The operation.
        """
        operation = {**UNRECORDED, **UNRECORDED_ON_A_FILE}[name]
        changed = NetCDFBase.read_file(CUBE).diff("time")

        assert _steps(operation(changed)) == ["diff"]

    def test_promoting_a_coordinate_keeps_it(self):
        """`set_coords` and `reset_coords` rewrite references on a copy of the store."""
        cube = _make_nc()
        cube.variables.set("mask", _make_nc().get_variable("temp"))
        cube._stamp_history("earlier")

        promoted = cube.set_coords("mask")

        assert _steps(promoted) == ["earlier"]
        assert _steps(promoted.reset_coords("mask")) == ["earlier"]

    @pytest.mark.parametrize(
        "combine",
        [
            lambda a, b: NetCDFBase.concat([a, b], "time"),
            lambda a, b: NetCDFBase.merge([a, b], compat="override"),
            lambda a, b: a.get_variable("temperature") + b.get_variable("temperature"),
        ],
        ids=["concat", "merge", "+"],
    )
    @pytest.mark.parametrize("swapped", [False, True], ids=["a, b", "b, a"])
    def test_two_cubes_give_the_history_of_the_first(self, combine, swapped):
        """One history cannot tell two stories, so the second cube's steps are left out.

        Args:
            combine: Puts two cubes together.
            swapped: Whether the cubes trade places.
        """
        cubes = {}
        for step in ("first", "second"):
            cubes[step] = NetCDFBase.read_file(CUBE).copy()
            cubes[step]._stamp_history(step)
        order = ["second", "first"] if swapped else ["first", "second"]

        combined = combine(*(cubes[step] for step in order))

        assert _steps(combined) == [order[0]]

    def test_a_group_view_keeps_it(self):
        """A view of one group shows the steps of the file it looks into."""
        cube = NetCDFBase.read_file(GROUPED)
        cube._stamp_history("earlier")

        assert _steps(cube.get_group(cube.group_names[0])) == ["earlier"]

    def test_a_recorded_step_after_it_is_added_once(self):
        """The kept lines are not doubled when the next operation records its own."""
        cube = _make_cube().diff("time").isel(time=[0, 1]).reduce("time", "mean")

        assert _steps(cube) == ["diff", "reduce"]

    def test_the_result_does_not_share_the_list(self):
        """A step recorded on the result must not appear on its source."""
        changed = _make_cube().diff("time")

        changed.isel(time=0)._stamp_history("later")

        assert _steps(changed) == ["diff"]

    def test_the_kept_steps_reach_the_file(self, tmp_path):
        """What the issue is about: the saved file said nothing about the `diff`.

        Args:
            tmp_path: pytest temp directory.
        """
        selected = NetCDFBase.read_file(CUBE).diff("time").isel(time=0)

        assert _written_history(tmp_path, selected) == selected.cf_history
        assert _steps(selected) == ["diff"]

    def test_the_history_a_file_came_with_reaches_the_next_file(self, tmp_path):
        """With no step recorded, the file's own history still has to survive a selection.

        Args:
            tmp_path: pytest temp directory.
        """
        source = tmp_path / "source.nc"
        cube = NetCDFBase.read_file(CUBE).diff("time")
        cube.set_global_attribute("history", EXTERNAL)
        cube.to_file(source)

        selected = NetCDFBase.read_file(source).isel(time=0)

        assert selected.cf_history == EXTERNAL
        assert _written_history(tmp_path, selected) == EXTERNAL

    def test_a_recorded_step_written_straight_to_a_path_is_in_the_file(self, tmp_path):
        """Handing on the earlier steps must not replace the one the operation just recorded.

        Args:
            tmp_path: pytest temp directory.
        """
        path = tmp_path / "moved.nc"

        _make_cube().diff("time").to_crs(3857, path=path)

        written = NetCDFBase.read_file(path)
        assert _steps(written) == ["diff", "to_crs"]

    def test_a_variable_of_an_unprocessed_file_still_has_none(self):
        """Reading a variable does not pull in the file's own history, as before."""
        cube = _make_nc()
        cube.set_global_attribute("history", EXTERNAL)

        assert cube.get_variable("temp").cf_history == ""
