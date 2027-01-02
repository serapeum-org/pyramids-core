"""Members #1840 restores to `mesh.selection` so it stops diverging from `NetCDFBase`.

Each is a capability `NetCDFBase` exposes through its own `Selection` engine and the mesh's engine
lacked. The mesh spells them without a `dim`, because time is its only non-spatial axis — the
convention #1818 established for `cumsum`/`cumprod`/`coarsen`.
"""

import numpy as np
import pytest

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
from pyramids.netcdf.ugrid import MeshDataset

NODE_X = np.array([0.0, 1.0, 1.0, 0.0])
NODE_Y = np.array([0.0, 0.0, 1.0, 1.0])
FACES = np.array([[0, 1, 2], [0, 2, 3]])


def _mesh(values, stamps=None):
    """A two-face mesh carrying one temporal variable `d` of shape (n_time, 2)."""
    data = np.asarray(values, dtype="float64")
    mesh = MeshDataset.from_arrays(
        node_x=NODE_X,
        node_y=NODE_Y,
        face_node_connectivity=FACES,
        data={"d": data},
        data_locations={"d": "face"},
    )
    var = mesh.variables["d"]
    var.attributes = {
        **var.attributes,
        "time_values": list(stamps if stamps is not None else range(len(data))),
    }
    return mesh


def _col0(mesh):
    """The first face's series, as a list."""
    return np.asarray(mesh["d"].data)[:, 0].tolist()


class TestCumulative:
    """`mesh.selection.cumulative()` — xarray's accessor spelling over cumsum/cumprod."""

    def test_sum_matches_cumsum(self):
        """`cumulative().sum()` is exactly what `cumsum()` answers."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

        assert _col0(mesh.selection.cumulative().sum()) == _col0(
            mesh.selection.cumsum()
        )

    def test_prod_matches_cumprod(self):
        """`cumulative().prod()` is exactly what `cumprod()` answers."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

        assert _col0(mesh.selection.cumulative().prod()) == _col0(
            mesh.selection.cumprod()
        )

    def test_the_running_total_is_the_expected_series(self):
        """`[1, 2, 3]` accumulates to `[1, 3, 6]`."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

        assert _col0(mesh.selection.cumulative().sum()) == [1.0, 3.0, 6.0]

    def test_skipna_reaches_the_reducer(self):
        """`skipna=False` forwards, so a gap propagates rather than being skipped."""
        mesh = _mesh([[1.0, 1.0], [np.nan, 2.0], [3.0, 3.0]])

        out = _col0(mesh.selection.cumulative().sum(skipna=False))

        assert out[0] == 1.0, out
        assert all(np.isnan(v) for v in out[1:]), out

    def test_skipna_true_is_the_default(self):
        """The default skips the gap and carries the running value across it."""
        mesh = _mesh([[1.0, 1.0], [np.nan, 2.0], [3.0, 3.0]])

        assert _col0(mesh.selection.cumulative().sum()) == _col0(
            mesh.selection.cumsum(skipna=True)
        )

    def test_the_accessor_reprs_itself(self):
        """The accessor names itself, as the NetCDF one does."""
        assert "Cumulative" in repr(
            _mesh([[1.0, 1.0], [2.0, 2.0]]).selection.cumulative()
        )

    def test_a_mesh_with_no_temporal_variable_is_refused(self):
        """Accumulating needs a time axis, so the refusal comes when the accessor is built."""
        mesh = MeshDataset.from_arrays(
            node_x=NODE_X, node_y=NODE_Y, face_node_connectivity=FACES
        )

        with pytest.raises(ValueError):
            mesh.selection.cumulative()


class TestInterp:
    """`mesh.selection.interp(time=...)` — xarray's spelling over `interp_time`."""

    def test_it_matches_interp_time(self):
        """`interp(time=targets)` is exactly what `interp_time(targets)` answers."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]], stamps=[0.0, 1.0, 2.0])

        viaspelling = mesh.selection.interp(time=[0.5, 1.5])
        direct = mesh.selection.interp_time([0.5, 1.5])

        assert _col0(viaspelling) == _col0(direct), (_col0(viaspelling), _col0(direct))

    def test_it_interpolates_onto_the_midpoints(self):
        """A linear ramp sampled between its stamps gives the midpoint values."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]], stamps=[0.0, 1.0, 2.0])

        assert _col0(mesh.selection.interp(time=[0.5, 1.5])) == [5.0, 15.0]

    def test_the_method_is_forwarded(self):
        """`method="nearest"` reaches the interpolation rather than being ignored."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]], stamps=[0.0, 1.0, 2.0])

        nearest = _col0(mesh.selection.interp("nearest", time=[0.4]))
        linear = _col0(mesh.selection.interp("linear", time=[0.4]))

        assert nearest != linear, (nearest, linear)
        assert nearest == _col0(mesh.selection.interp_time([0.4], method="nearest"))

    def test_a_dimension_other_than_time_is_refused(self):
        """Time is the mesh's only interpolable axis, so another name is an error."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)time"):
            mesh.selection.interp(face=[0.5])

    def test_no_dimension_at_all_is_refused(self):
        """Calling it with no target coordinates names what is missing."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)time"):
            mesh.selection.interp()

    def test_more_than_one_dimension_is_refused(self):
        """A mesh has one axis, so two dim=targets pairs cannot both apply."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)time"):
            mesh.selection.interp(time=[0.5], layer=[1.0])


class TestPad:
    """`mesh.selection.pad(time=...)` — extend the time axis with a constant fill."""

    def test_it_extends_the_axis_on_both_sides(self):
        """`time=1` adds one step before and one after."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        out = mesh.selection.pad(time=1)

        assert len(_col0(out)) == 4, _col0(out)

    def test_an_asymmetric_pair_is_honoured(self):
        """`time=(2, 0)` adds two steps before and none after."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        out = mesh.selection.pad(time=(2, 0))

        series = _col0(out)
        assert len(series) == 4, series
        assert series[2:] == [1.0, 2.0], series

    def test_the_fill_is_the_constant_when_given(self):
        """`constant_values=-1` fills the new steps with -1."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        series = _col0(mesh.selection.pad(time=(1, 0), constant_values=-1.0))

        assert series[0] == -1.0, series

    def test_the_original_values_are_untouched(self):
        """Padding adds steps; it does not alter the ones already there."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        series = _col0(mesh.selection.pad(time=(1, 1), constant_values=0.0))

        assert series[1:3] == [1.0, 2.0], series

    def test_a_mode_other_than_constant_is_refused(self):
        """Only a constant fill is supported, as on the NetCDF side."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)constant"):
            mesh.selection.pad(mode="reflect", time=1)

    def test_a_dimension_other_than_time_is_refused(self):
        """A mesh's element axis cannot be padded -- it would invent elements."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)time"):
            mesh.selection.pad(face=1)

    def test_a_negative_width_is_refused(self):
        """Padding cannot remove steps."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError):
            mesh.selection.pad(time=-1)


class TestRollingExp:
    """`mesh.selection.rolling_exp(alpha)` — exponentially-weighted smoothing along time."""

    def test_it_keeps_the_axis_length(self):
        """Unlike `rolling`, an infinite window costs no leading steps."""
        mesh = _mesh([[10.0, 1.0], [10.0, 1.0], [10.0, 1.0], [20.0, 1.0]])

        out = mesh.selection.rolling_exp(0.5)

        assert len(_col0(out)) == 4, _col0(out)

    def test_the_adjusted_weighting_is_used(self):
        """`[10, 10, 10, 20]` at alpha=0.5 gives pandas' ADJUSTED EWM, not the bare recursion.

        Test scenario:
            The adjusted form normalises by the weights seen so far, so the first step is the
            value itself and the last is pulled part-way toward 20. The `adjust=False`
            recursion would give a different series, which is why the shared kernel is reused
            rather than reimplemented.
        """
        mesh = _mesh([[10.0, 1.0], [10.0, 1.0], [10.0, 1.0], [20.0, 1.0]])

        series = _col0(mesh.selection.rolling_exp(0.5))

        assert series[0] == pytest.approx(10.0), series
        assert 10.0 < series[-1] < 20.0, series

    def test_alpha_one_returns_the_values_unchanged(self):
        """At alpha=1 every earlier step has zero weight, so each step is itself."""
        mesh = _mesh([[1.0, 1.0], [5.0, 1.0], [3.0, 1.0]])

        assert _col0(mesh.selection.rolling_exp(1.0)) == [1.0, 5.0, 3.0]

    @pytest.mark.parametrize("how", ["mean", "sum", "std", "var"])
    def test_the_four_reducers_are_accepted(self, how):
        """All four of the NetCDF side's reducers work.

        Args:
            how: the reducer under test.
        """
        mesh = _mesh([[10.0, 1.0], [10.0, 1.0], [20.0, 1.0]])

        assert mesh.selection.rolling_exp(0.5, how=how) is not None

    def test_a_fifth_reducer_is_refused(self):
        """Only the four are supported."""
        mesh = _mesh([[1.0, 1.0], [2.0, 1.0]])

        with pytest.raises(ValueError):
            mesh.selection.rolling_exp(0.5, how="median")

    @pytest.mark.parametrize("alpha", [0.0, -0.5, 1.5])
    def test_an_alpha_outside_the_half_open_unit_interval_is_refused(self, alpha):
        """`alpha` must be in `(0, 1]`.

        Args:
            alpha: an out-of-range smoothing factor.
        """
        mesh = _mesh([[1.0, 1.0], [2.0, 1.0]])

        with pytest.raises(ValueError):
            mesh.selection.rolling_exp(alpha)

    def test_a_non_numeric_alpha_is_refused(self):
        """A bool is not a smoothing factor."""
        mesh = _mesh([[1.0, 1.0], [2.0, 1.0]])

        with pytest.raises(TypeError):
            mesh.selection.rolling_exp(True)


class TestAssignCoords:
    """`mesh.selection.assign_coords(time=...)` — replace the time stamps in place."""

    def test_the_stamps_are_replaced(self):
        """New stamps of the same length take the place of the old ones."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], stamps=[0.0, 1.0, 2.0])

        out = mesh.selection.assign_coords(time=[10.0, 20.0, 30.0])

        assert out.variables["d"].attributes["time_values"] == [10.0, 20.0, 30.0]

    def test_the_values_are_untouched(self):
        """Re-stamping moves no data."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], stamps=[0.0, 1.0, 2.0])

        out = mesh.selection.assign_coords(time=[10.0, 20.0, 30.0])

        assert _col0(out) == [1.0, 2.0, 3.0]

    def test_the_receiver_is_not_modified(self):
        """A new dataset comes back; the original keeps its stamps."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        mesh.selection.assign_coords(time=[5.0, 6.0])

        assert mesh.variables["d"].attributes["time_values"] == [0.0, 1.0]

    def test_a_wrong_length_is_refused(self):
        """Stamps must match the axis they replace."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], stamps=[0.0, 1.0, 2.0])

        with pytest.raises(ValueError, match=r"(?i)3"):
            mesh.selection.assign_coords(time=[1.0, 2.0])

    def test_a_dimension_other_than_time_is_refused(self):
        """Element axes are not coordinates to re-stamp."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)time"):
            mesh.selection.assign_coords(face=[0.0, 1.0])

    def test_no_dimension_is_refused(self):
        """Calling it with nothing to assign names what is missing."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)time"):
            mesh.selection.assign_coords()


class TestStats:
    """`mesh.analysis.stats()` — min/max/mean/std per variable, over its elements."""

    def test_it_reports_the_four_statistics(self):
        """The frame carries min, max, mean and std."""
        mesh = _mesh([[1.0, 3.0], [2.0, 4.0]])

        frame = mesh.analysis.stats()

        assert set(frame.columns) >= {"min", "max", "mean", "std"}, list(frame.columns)

    def test_the_values_are_the_whole_variable(self):
        """Statistics span every element and every step."""
        mesh = _mesh([[1.0, 3.0], [2.0, 4.0]])

        row = mesh.analysis.stats().loc["d"]

        assert row["min"] == pytest.approx(1.0)
        assert row["max"] == pytest.approx(4.0)
        assert row["mean"] == pytest.approx(2.5)

    def test_one_row_per_variable(self):
        """Each data variable gets a row, named after it."""
        mesh = _mesh([[1.0, 3.0], [2.0, 4.0]])

        assert list(mesh.analysis.stats().index) == ["d"]

    def test_gaps_are_skipped(self):
        """A declared no-data value does not enter the statistics."""
        mesh = _mesh([[1.0, 3.0], [2.0, 4.0]])
        mesh.variables["d"].nodata = 4.0

        assert mesh.analysis.stats().loc["d"]["max"] == pytest.approx(3.0)


class TestToXyz:
    """`mesh.io.to_xyz()` — one row per element: its centre, and its value."""

    def test_it_returns_a_row_per_element_and_step(self):
        """Two faces over two steps give four rows."""
        mesh = _mesh([[1.0, 3.0], [2.0, 4.0]])

        frame = mesh.io.to_xyz()

        assert len(frame) == 4, frame

    def test_the_columns_are_x_y_and_the_value(self):
        """The frame carries the element centre and the value."""
        mesh = _mesh([[1.0, 3.0], [2.0, 4.0]])

        cols = list(mesh.io.to_xyz().columns)

        assert "x" in cols, cols
        assert "y" in cols, cols

    def test_the_centres_are_the_face_centroids(self):
        """A face's row carries that face's centroid, not a node position."""
        mesh = _mesh([[1.0, 3.0], [2.0, 4.0]])
        centroid_x = np.asarray(mesh.mesh.face_centroids)[0]

        frame = mesh.io.to_xyz()

        assert set(np.round(frame["x"].unique(), 6)) <= set(np.round(centroid_x, 6)), (
            frame["x"].unique(),
            centroid_x,
        )


class TestBroadcastEquals:
    """`mesh.analysis.broadcast_equals(other)` — equal values, ignoring axis length 1."""

    def test_two_identical_meshes_are_equal(self):
        """The same values compare equal."""
        a = _mesh([[1.0, 2.0], [3.0, 4.0]])
        b = _mesh([[1.0, 2.0], [3.0, 4.0]])

        assert a.analysis.broadcast_equals(b) is True

    def test_different_values_are_not_equal(self):
        """A changed value makes them unequal."""
        a = _mesh([[1.0, 2.0], [3.0, 4.0]])
        b = _mesh([[1.0, 2.0], [3.0, 9.0]])

        assert a.analysis.broadcast_equals(b) is False

    def test_a_single_step_broadcasts_against_many(self):
        """One step repeated compares equal to the same value at every step.

        Test scenario:
            This is what separates `broadcast_equals` from `equals` -- a length-1 axis is
            stretched rather than counted as a difference.
        """
        one = _mesh([[5.0, 5.0]])
        many = _mesh([[5.0, 5.0], [5.0, 5.0], [5.0, 5.0]])

        assert one.analysis.broadcast_equals(many) is True

    def test_a_non_mesh_is_not_equal(self):
        """Comparing against something else answers False rather than raising."""
        assert _mesh([[1.0, 2.0]]).analysis.broadcast_equals(object()) is False


class TestGroupbyBins:
    """`mesh.selection.groupby_bins(bins, how)` — bin the time axis and reduce each bin."""

    def test_it_reduces_each_bin(self):
        """Four steps in two bins give two steps out."""
        mesh = _mesh(
            [[1.0, 1.0], [3.0, 3.0], [5.0, 5.0], [7.0, 7.0]],
            stamps=[0.0, 1.0, 2.0, 3.0],
        )

        out = mesh.selection.groupby_bins(2)

        assert len(_col0(out)) == 2, _col0(out)

    def test_the_bins_are_averaged_by_default(self):
        """`[1, 3]` and `[5, 7]` average to 2 and 6."""
        mesh = _mesh(
            [[1.0, 1.0], [3.0, 3.0], [5.0, 5.0], [7.0, 7.0]],
            stamps=[0.0, 1.0, 2.0, 3.0],
        )

        assert _col0(mesh.selection.groupby_bins(2)) == [2.0, 6.0]

    def test_an_explicit_edge_sequence_is_honoured(self):
        """Edges name the bins directly."""
        mesh = _mesh(
            [[1.0, 1.0], [3.0, 3.0], [5.0, 5.0], [7.0, 7.0]],
            stamps=[0.0, 1.0, 2.0, 3.0],
        )

        out = mesh.selection.groupby_bins([-0.5, 1.5, 3.5])

        assert len(_col0(out)) == 2, _col0(out)

    def test_the_reducer_is_forwarded(self):
        """`how="max"` takes each bin's maximum."""
        mesh = _mesh(
            [[1.0, 1.0], [3.0, 3.0], [5.0, 5.0], [7.0, 7.0]],
            stamps=[0.0, 1.0, 2.0, 3.0],
        )

        assert _col0(mesh.selection.groupby_bins(2, how="max")) == [3.0, 7.0]

    def test_right_applies_to_edges_and_not_to_a_count(self):
        """`right=False` moves a step on an edge; bins made from a count always close right."""
        mesh = _mesh([[1.0, 1.0], [3.0, 3.0], [8.0, 8.0]], stamps=[0.0, 1.0, 2.0])
        groupby_bins = mesh.selection.groupby_bins

        assert _col0(groupby_bins([-1, 1, 3])) == [2.0, 8.0]
        assert _col0(groupby_bins([-1, 1, 3], right=False)) == [1.0, 5.5]
        assert (
            _col0(groupby_bins(2, right=False)) == _col0(groupby_bins(2)) == [2.0, 8.0]
        )

    def test_the_first_edge_is_left_out_as_on_netcdf(self):
        """The same call on both classes refuses, or bins, the same steps (#1923).

        Test scenario:
            Time 0 sits on the first edge, which a right-closed bin leaves out. The mesh used to
            include it by default, so one call gave two answers.
        """
        values = np.array([1.0, 2.0, 4.0])
        mesh = _mesh(np.tile(values[:, None], 2), stamps=[0.0, 1.0, 2.0])
        cube = NetCDFBase.from_array(
            values[:, None, None],
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
            variable_name="d",
            dims=ExtraDimensions(name="time", values=[0.0, 1.0, 2.0]),
        )

        with pytest.raises(ValueError, match="include_lowest=True"):
            mesh.selection.groupby_bins([0, 1, 2])
        with pytest.raises(ValueError, match="include_lowest=True"):
            cube.selection.groupby_bins("time", [0, 1, 2])
        binned = mesh.selection.groupby_bins([0, 1, 2], include_lowest=True)
        twin = cube.selection.groupby_bins("time", [0, 1, 2], include_lowest=True)
        twin_values = twin.get_variable("d").read_array().ravel().tolist()

        assert _col0(binned) == twin_values == [1.5, 4.0]

    def test_a_step_outside_every_bin_is_refused(self):
        """It was dropped without a word, so a total came out short."""
        mesh = _mesh(np.ones((3, 2)), stamps=[1.0, 2.0, 9.0])

        with pytest.raises(ValueError, match=r"outside every bin.*9\.0"):
            mesh.selection.groupby_bins([0, 5])

    def test_a_dated_step_is_named_as_a_date(self):
        """The message shows the date a caller knows, not nanoseconds."""
        stamps = list(np.array(["2020-01-01", "2021-01-01"], dtype="datetime64[ns]"))
        mesh = _mesh(np.ones((2, 2)), stamps=stamps)
        edges = np.array(["2019-06-01", "2020-06-01"], dtype="datetime64[ns]")

        with pytest.raises(ValueError, match="outside every bin.*2021-01-01"):
            mesh.selection.groupby_bins(edges)

    @pytest.mark.parametrize("bins", [[2, 1], [1, 1, 2], 1.5, True])
    def test_bins_that_make_no_sense_are_refused(self, bins):
        """The rules are the NetCDF ones, applied by the same function."""
        mesh = _mesh(np.ones((2, 2)), stamps=[1.0, 2.0])

        with pytest.raises(ValueError, match="groupby_bins"):
            mesh.selection.groupby_bins(bins)

    def test_a_bad_reducer_is_refused(self):
        """Only the reducers the shared gate admits are accepted."""
        mesh = _mesh([[1.0, 1.0], [3.0, 3.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError):
            mesh.selection.groupby_bins(1, how="nonsense")

    def test_fewer_than_one_bin_is_refused(self):
        """A bin count must be positive."""
        mesh = _mesh([[1.0, 1.0], [3.0, 3.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError):
            mesh.selection.groupby_bins(0)


class TestUpdate:
    """`mesh.selection.update(other)` — write another dataset's variables in, in place."""

    def test_a_new_variable_is_added(self):
        """A variable the receiver lacks is written in."""
        target = _mesh([[1.0, 1.0], [2.0, 2.0]])
        source = MeshDataset.from_arrays(
            node_x=NODE_X,
            node_y=NODE_Y,
            face_node_connectivity=FACES,
            data={"other": np.array([[9.0, 9.0], [9.0, 9.0]])},
            data_locations={"other": "face"},
        )

        target.selection.update(source)

        assert "other" in target.variables

    def test_an_existing_variable_is_replaced(self):
        """A name already present takes the incoming values."""
        target = _mesh([[1.0, 1.0], [2.0, 2.0]])
        source = _mesh([[9.0, 9.0], [8.0, 8.0]])

        target.selection.update(source)

        assert _col0(target) == [9.0, 8.0]

    def test_it_returns_none(self):
        """Like xarray's `Dataset.update`, it mutates and returns nothing."""
        target = _mesh([[1.0, 1.0], [2.0, 2.0]])

        assert target.selection.update(_mesh([[3.0, 3.0], [4.0, 4.0]])) is None

    def test_a_non_mesh_is_refused(self):
        """Only another mesh dataset can be merged in."""
        subject = _mesh([[1.0, 1.0]]).selection
        with pytest.raises(TypeError):
            subject.update(object())


class TestWriteArray:
    """`mesh.io.write_array(name, array)` — replace a variable's values."""

    def test_the_values_are_replaced(self):
        """The named variable takes the new array."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]])

        mesh.io.write_array("d", np.array([[7.0, 7.0], [8.0, 8.0]]))

        assert _col0(mesh) == [7.0, 8.0]

    def test_a_shape_mismatch_is_refused(self):
        """An array of the wrong shape cannot replace the values."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]])

        with pytest.raises(ValueError, match=r"(?i)shape"):
            mesh.io.write_array("d", np.array([[1.0, 2.0, 3.0]]))

    def test_an_unknown_variable_is_refused(self):
        """Writing to a name the dataset does not carry is an error."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]])

        with pytest.raises(KeyError):
            mesh.io.write_array("absent", np.array([[1.0, 1.0], [2.0, 2.0]]))


class TestDictRoundTrip:
    """`mesh.interop.to_dict()` / `MeshDataset.from_dict()` — the dict spelling."""

    def test_the_payload_carries_the_topology(self):
        """Without node coordinates and connectivity a mesh cannot be rebuilt."""
        payload = _mesh([[1.0, 1.0], [2.0, 2.0]]).interop.to_dict()

        assert "mesh" in payload, sorted(payload)
        assert set(payload["mesh"]) >= {"node_x", "node_y", "face_node_connectivity"}

    def test_the_payload_carries_the_data_variables(self):
        """Values travel in the xarray-shaped `data_vars` block."""
        payload = _mesh([[1.0, 1.0], [2.0, 2.0]]).interop.to_dict()

        assert "d" in payload["data_vars"], sorted(payload["data_vars"])

    def test_data_false_omits_the_values(self):
        """Structure without values, as the NetCDF side's `data=False` gives."""
        payload = _mesh([[1.0, 1.0], [2.0, 2.0]]).interop.to_dict(data=False)

        assert "data" not in payload["data_vars"]["d"], payload["data_vars"]["d"]

    def test_a_mesh_round_trips_through_the_dict(self):
        """`from_dict(to_dict())` reproduces the topology and the values."""
        mesh = _mesh([[1.0, 3.0], [2.0, 4.0]])

        rebuilt = MeshDataset.from_dict(mesh.interop.to_dict())

        np.testing.assert_allclose(
            np.asarray(rebuilt.mesh.node_x), np.asarray(mesh.mesh.node_x)
        )
        np.testing.assert_allclose(
            np.asarray(rebuilt["d"].data), np.asarray(mesh["d"].data)
        )

    def test_a_node_variable_stays_on_the_nodes(self):
        """The payload says where a variable lives, for a mesh with as many nodes as faces."""
        mesh = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array(
                [[0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3]]
            ),
            data={"d": np.arange(4.0)},
            data_locations={"d": "node"},
        )
        rebuilt = MeshDataset.from_dict(mesh.interop.to_dict())
        assert rebuilt["d"].location == "node"

    def test_the_face_count_survives_the_round_trip(self):
        """Connectivity is carried, not re-derived."""
        mesh = _mesh([[1.0, 3.0], [2.0, 4.0]])

        assert (
            MeshDataset.from_dict(mesh.interop.to_dict()).mesh.n_face
            == mesh.mesh.n_face
        )

    def test_a_payload_without_a_mesh_block_is_refused(self):
        """A cube payload is not a mesh payload."""
        with pytest.raises(ValueError, match=r"(?i)mesh"):
            MeshDataset.from_dict({"data_vars": {}, "attrs": {}})


class TestExtractSeries:
    """`mesh.analysis.extract_series(features)` — a series per feature, as a SamplingDataset."""

    @staticmethod
    def _gauges():
        """Two point features inside the two-triangle quad."""
        from pyramids.feature import FeatureCollection

        gauges = FeatureCollection.from_xyz([0.7, 0.3], [0.2, 0.8], crs=4326)
        gauges["name"] = ["a", "b"]
        return gauges

    def test_it_answers_a_sampling_dataset(self):
        """The return type is the one #1758 introduced."""
        from pyramids.feature.series import SamplingDataset

        mesh = _mesh([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], stamps=[0.0, 1.0, 2.0])

        out = mesh.analysis.extract_series(self._gauges(), "d")

        assert isinstance(out, SamplingDataset), type(out)

    def test_one_series_per_feature_per_step(self):
        """Two gauges over three steps give a (3, 2) block."""
        mesh = _mesh([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], stamps=[0.0, 1.0, 2.0])

        out = mesh.analysis.extract_series(self._gauges(), "d")

        assert np.asarray(out["d"].data).shape == (3, 2), np.asarray(
            out["d"].data
        ).shape

    def test_the_axis_carries_the_time_stamps(self):
        """The series axis is the mesh's own time coordinate."""
        mesh = _mesh([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], stamps=[0.0, 1.0, 2.0])

        out = mesh.analysis.extract_series(self._gauges(), "d")

        np.testing.assert_allclose(np.asarray(out.axis), [0.0, 1.0, 2.0])

    def test_the_features_become_the_stations(self):
        """The sampled geometries are carried as stations."""
        mesh = _mesh([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], stamps=[0.0, 1.0, 2.0])

        out = mesh.analysis.extract_series(self._gauges(), "d")

        assert out.stations is not None
        assert len(out.stations) == 2

    def test_an_unknown_variable_is_refused(self):
        """Extracting a name the mesh does not carry is an error."""
        mesh = _mesh([[1.0, 10.0], [2.0, 20.0]], stamps=[0.0, 1.0])

        gauges = self._gauges()

        with pytest.raises(KeyError):
            mesh.analysis.extract_series(gauges, "absent")


def _dimensioned(dims=("time", "face")):
    """A mesh whose variable declares dimension names, as a file-read one does."""
    mesh = _mesh([[1.0, 1.0], [2.0, 2.0]])
    mesh.variables["d"].dimensions = tuple(dims)
    return mesh


class TestRenameDims:
    """`mesh.selection.rename_dims(old=new)` — relabel a declared dimension."""

    def test_a_dimension_is_renamed(self):
        """The new name replaces the old in the variable's declaration.

        Test scenario:
            Renames `face`, not `time` -- `time` is refused outright, since the along-time
            members locate their axis by that name (see TestRenameDimsValidatesTheNewNames).
        """
        out = _dimensioned().selection.rename_dims(face="element")

        assert out.variables["d"].dimensions == ("time", "element")

    def test_the_other_dimensions_are_left_alone(self):
        """Only the named dimension changes."""
        out = _dimensioned().selection.rename_dims(face="element")

        assert "time" in out.variables["d"].dimensions

    def test_the_values_are_untouched(self):
        """Relabelling moves no data."""
        assert _col0(_dimensioned().selection.rename_dims(face="element")) == [1.0, 2.0]

    def test_an_unknown_dimension_is_refused(self):
        """Renaming something no variable declares is an error."""
        subject = _dimensioned().selection
        with pytest.raises(ValueError, match=r"(?i)absent"):
            subject.rename_dims(absent="x")

    def test_the_receiver_is_not_modified(self):
        """A new dataset comes back."""
        mesh = _dimensioned()

        mesh.selection.rename_dims(face="element")

        assert mesh.variables["d"].dimensions == ("time", "face")


class TestDropDims:
    """`mesh.selection.drop_dims(name)` — drop every variable spanning a dimension."""

    def test_variables_spanning_it_are_dropped(self):
        """A variable declaring the dimension goes."""
        out = _dimensioned().selection.drop_dims("time")

        assert "d" not in out.variables

    def test_a_variable_not_spanning_it_survives(self):
        """Dropping an unrelated dimension keeps the variable."""
        out = _dimensioned(("time", "face")).selection.drop_dims(
            "layer", errors="ignore"
        )

        assert "d" in out.variables

    def test_several_names_are_accepted(self):
        """A sequence drops every matching variable."""
        out = _dimensioned().selection.drop_dims(["layer", "time"], errors="ignore")

        assert "d" not in out.variables

    def test_the_receiver_is_not_modified(self):
        """A new dataset comes back."""
        mesh = _dimensioned()

        mesh.selection.drop_dims("time")

        assert "d" in mesh.variables


class TestDropDimsErrors:
    """`drop_dims`' `errors` flag, matching the NetCDF side."""

    def test_an_undeclared_dimension_raises_by_default(self):
        """The default refuses a name no variable declares."""
        subject = _dimensioned().selection
        with pytest.raises(ValueError, match=r"(?i)layer"):
            subject.drop_dims("layer")

    def test_ignore_passes_over_it(self):
        """`errors="ignore"` drops nothing and does not raise."""
        out = _dimensioned().selection.drop_dims("layer", errors="ignore")

        assert "d" in out.variables

    def test_a_bad_errors_value_is_refused(self):
        """Only the two spellings are accepted."""
        subject = _dimensioned().selection
        with pytest.raises(ValueError, match=r"(?i)errors"):
            subject.drop_dims("time", errors="warn")


class TestToXyzRefusals:
    """`to_xyz`'s two refusals, which complete coverage of its selection logic."""

    def test_a_dataset_with_no_data_variable_is_refused(self):
        """There is nothing to dump."""
        mesh = MeshDataset.from_arrays(
            node_x=NODE_X, node_y=NODE_Y, face_node_connectivity=FACES
        )

        with pytest.raises(ValueError, match=r"(?i)no data variable"):
            mesh.io.to_xyz()

    def test_several_variables_without_a_name_is_refused(self):
        """With more than one, the caller has to say which.

        Test scenario:
            A single variable is dumped without being named, so the ambiguity only arises once
            a second exists -- and the message lists what is there to choose from.
        """
        mesh = MeshDataset.from_arrays(
            node_x=NODE_X,
            node_y=NODE_Y,
            face_node_connectivity=FACES,
            data={
                "a": np.array([[1.0, 1.0], [2.0, 2.0]]),
                "b": np.array([[3.0, 3.0], [4.0, 4.0]]),
            },
            data_locations={"a": "face", "b": "face"},
        )

        with pytest.raises(ValueError, match=r"(?i)must be named") as excinfo:
            mesh.io.to_xyz()

        message = str(excinfo.value)
        assert "a" in message, message
        assert "b" in message, message

    def test_naming_one_of_several_works(self):
        """Naming the variable resolves the ambiguity."""
        mesh = MeshDataset.from_arrays(
            node_x=NODE_X,
            node_y=NODE_Y,
            face_node_connectivity=FACES,
            data={
                "a": np.array([[1.0, 1.0], [2.0, 2.0]]),
                "b": np.array([[3.0, 3.0], [4.0, 4.0]]),
            },
            data_locations={"a": "face", "b": "face"},
        )

        assert len(mesh.io.to_xyz("b")) == 4


class TestMalformedWidthsAndEdges:
    """The two refusals that complete branch coverage of `pad` and `groupby_bins`."""

    def test_a_three_element_pad_width_is_refused(self):
        """`time=` takes an int or a (before, after) pair, not a triple."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)before, after"):
            mesh.selection.pad(time=(1, 1, 1))

    def test_a_single_edge_is_refused(self):
        """One edge makes no bin, so an explicit sequence needs at least two.

        Test scenario:
            The int path refuses `bins < 1`; this is the other arm, where the caller passes
            edges directly and gives too few to enclose anything.
        """
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)two bin edges"):
            mesh.selection.groupby_bins([0.0])


class TestToXyzOnAFanMesh:
    """`to_xyz` on a mesh whose centroid table is NOT its own transpose.

    The two-face fixture's `(2, 2)` centroid table equals its transpose, so it cannot tell a
    correct read from a transposed one. A four-face fan can.
    """

    @staticmethod
    def _fan_with_values():
        """Four faces around a centre node, one value per face at one step."""
        return MeshDataset.from_arrays(
            node_x=np.array([0.0, 2.0, 2.0, 0.0, 1.0]),
            node_y=np.array([0.0, 0.0, 2.0, 2.0, 1.0]),
            face_node_connectivity=np.array(
                [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
            ),
            data={"d": np.array([[1.0, 2.0, 3.0, 4.0]])},
            data_locations={"d": "face"},
        )

    def test_it_does_not_raise_on_four_faces(self):
        """Unpacking the centre table as two arrays raised here.

        Test scenario:
            `_element_coords` answers an `(n_elements, 2)` table of rows, not a pair of arrays.
            Destructuring it raised `too many values to unpack` for any face count but two.
        """
        assert len(self._fan_with_values().io.to_xyz()) == 4

    def test_each_row_carries_its_own_face_centroid(self):
        """Row i's x and y are face i's centroid, not a transposed slice."""
        mesh = self._fan_with_values()
        centroids = np.asarray(mesh.mesh.face_centroids)

        frame = mesh.io.to_xyz()

        # `face_centroids` is (2, n_face) -- an x ROW and a y ROW -- while `_element_coords`
        # answers (n_face, 2) rows of (x, y). Two layouts for one concept in the same class,
        # which is why this assertion is written against the former's rows explicitly.
        np.testing.assert_allclose(frame["x"].to_numpy(), centroids[0])
        np.testing.assert_allclose(frame["y"].to_numpy(), centroids[1])

    def test_the_value_column_pairs_with_its_face(self):
        """Face i's value sits on face i's row."""
        frame = self._fan_with_values().io.to_xyz()

        np.testing.assert_allclose(frame["value"].to_numpy(), [1.0, 2.0, 3.0, 4.0])


class TestDictRoundTripFidelity:
    """What the dict payload must carry for `from_dict` to be a real inverse."""

    @staticmethod
    def _projected():
        """A mesh in EPSG 28992 whose variable declares a sentinel."""
        mesh = MeshDataset.from_arrays(
            node_x=NODE_X,
            node_y=NODE_Y,
            face_node_connectivity=FACES,
            data={"d": np.array([[1.0, 1.0], [2.0, 2.0]])},
            data_locations={"d": "face"},
            epsg=28992,
        )
        mesh.variables["d"].nodata = -9999.0
        return mesh

    def test_the_crs_survives(self):
        """A projected mesh does not come back as 4326.

        Test scenario:
            The payload carried no CRS, so `from_dict` fell to `from_arrays`' default and a
            Dutch RD mesh silently came back in WGS 84 -- coordinates reinterpreted, not
            reprojected.
        """
        mesh = self._projected()

        assert MeshDataset.from_dict(mesh.interop.to_dict()).epsg == 28992

    def test_the_no_data_value_survives(self):
        """A declared sentinel does not come back as None.

        Test scenario:
            Losing it turns every gap into a real value on the rebuilt mesh.
        """
        mesh = self._projected()

        rebuilt = MeshDataset.from_dict(mesh.interop.to_dict())

        assert rebuilt.variables["d"].nodata == pytest.approx(-9999.0)

    def test_the_payload_names_both(self):
        """Both travel in the payload rather than being reconstructed by guesswork."""
        payload = self._projected().interop.to_dict()

        assert payload["mesh"].get("epsg") == 28992, payload["mesh"]
        assert payload["data_vars"]["d"].get("nodata") == pytest.approx(-9999.0)


class TestRenameDimsValidatesTheNewNames:
    """`rename_dims` checks what it renames TO, not only what it renames FROM."""

    def test_colliding_with_another_dimension_is_refused(self):
        """Renaming onto a name already present produced a duplicate.

        Test scenario:
            `rename_dims(time="face")` on `("time", "face")` yielded `("face", "face")` -- two
            axes with one name, which nothing downstream can tell apart.
        """
        subject = _dimensioned().selection
        with pytest.raises(ValueError, match=r"(?i)already"):
            subject.rename_dims(time="face")

    def test_renaming_the_time_axis_away_is_refused(self):
        """The whole along-time family keys on `time`, so losing the name mutes it.

        Test scenario:
            `rename_dims(time="step")` succeeded, and the result then answered
            `cumsum needs at least one variable with a time dimension` -- a dataset made
            unusable by an operation that looked like a relabel.
        """
        subject = _dimensioned().selection
        with pytest.raises(ValueError, match=r"(?i)time"):
            subject.rename_dims(time="step")

    def test_renaming_a_non_time_dimension_still_works(self):
        """The refusals are targeted, not a blanket ban on renaming."""
        mesh = _dimensioned(("time", "face"))

        out = mesh.selection.rename_dims(face="element")

        assert out.variables["d"].dimensions == ("time", "element")

    def test_renaming_two_at_once_still_works(self):
        """A mapping of several non-colliding renames is applied together."""
        mesh = _dimensioned(("time", "face"))

        out = mesh.selection.rename_dims({"face": "element"})

        assert out.variables["d"].dimensions == ("time", "element")


class TestBroadcastEqualsComparesTheMesh:
    """`broadcast_equals` relaxes the SHAPE comparison only, not the topology one."""

    @staticmethod
    def _scaled(scale):
        """The two-triangle quad scaled, carrying identical values."""
        return MeshDataset.from_arrays(
            node_x=NODE_X * scale,
            node_y=NODE_Y * scale,
            face_node_connectivity=FACES,
            data={"d": np.array([[1.0, 1.0], [2.0, 2.0]])},
            data_locations={"d": "face"},
        )

    def test_different_geometry_is_not_equal(self):
        """A unit quad and a ten-unit quad are not equal, however their values compare.

        Test scenario:
            Only variable names and values were compared, so two geometrically different
            meshes answered True here while `equals` answered False -- an undocumented second
            relaxation on top of the broadcasting one the docstring describes.
        """
        assert self._scaled(1.0).analysis.broadcast_equals(self._scaled(10.0)) is False

    def test_it_agrees_with_equals_on_geometry(self):
        """Where `equals` rejects on topology, so does this."""
        a, b = self._scaled(1.0), self._scaled(10.0)

        assert a.analysis.equals(b) == a.analysis.broadcast_equals(b)

    def test_a_different_crs_is_not_equal(self):
        """The CRS check is kept too."""
        a = self._scaled(1.0)
        b = MeshDataset.from_arrays(
            node_x=NODE_X,
            node_y=NODE_Y,
            face_node_connectivity=FACES,
            data={"d": np.array([[1.0, 1.0], [2.0, 2.0]])},
            data_locations={"d": "face"},
            epsg=28992,
        )

        assert a.analysis.broadcast_equals(b) is False

    def test_the_broadcasting_relaxation_still_applies(self):
        """Same geometry, one step against three, still equal -- the point of the member."""
        one = _mesh([[5.0, 5.0]])
        many = _mesh([[5.0, 5.0], [5.0, 5.0], [5.0, 5.0]])

        assert one.analysis.broadcast_equals(many) is True


class TestUpdateChecksTheTopology:
    """`update` refuses a donor whose variables do not fit the receiver's elements."""

    @staticmethod
    def _four_face(value):
        """A four-face fan carrying one value per face."""
        return MeshDataset.from_arrays(
            node_x=np.array([0.0, 2.0, 2.0, 0.0, 1.0]),
            node_y=np.array([0.0, 0.0, 2.0, 2.0, 1.0]),
            face_node_connectivity=np.array(
                [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
            ),
            data={"d": np.array([[value] * 4])},
            data_locations={"d": "face"},
        )

    def test_a_donor_with_a_different_face_count_is_refused(self):
        """Writing four face values into a two-face mesh left it inconsistent.

        Test scenario:
            The receiver's variable came back with shape (1, 4) while its mesh had two faces,
            so the dataset described elements that do not exist.
        """
        target = _mesh([[1.0, 1.0]])

        donor = self._four_face(9.0)

        with pytest.raises(ValueError, match=r"(?i)face"):
            target.selection.update(donor)

    def test_the_receiver_is_untouched_when_a_donor_is_refused(self):
        """Nothing is written when any donor fails, not even the variables that fit.

        Test scenario:
            A partial write would leave the receiver half-updated, which is worse than the
            refusal -- so every donor is checked before any is written.
        """
        target = _mesh([[1.0, 1.0]])
        donor = self._four_face(9.0)
        donor._data_variables["fits"] = _mesh([[7.0, 7.0]])._data_variables["d"]

        with pytest.raises(ValueError):
            target.selection.update(donor)

        assert "fits" not in target.variables, sorted(target.variables)
        assert _col0(target) == [1.0]

    def test_a_matching_donor_still_writes(self):
        """The check is targeted: a donor that fits is written as before."""
        target = _mesh([[1.0, 1.0], [2.0, 2.0]])

        target.selection.update(_mesh([[9.0, 9.0], [8.0, 8.0]]))

        assert _col0(target) == [9.0, 8.0]


class TestRemainingBranches:
    """The arms coverage showed unreached after the review fixes."""

    def test_stats_skips_a_variable_with_no_loaded_data(self):
        """A variable holding nothing contributes no row rather than raising."""
        mesh = _mesh([[1.0, 3.0], [2.0, 4.0]])
        mesh._data_variables["empty"] = mesh._data_variables["d"].with_data(None)

        frame = mesh.analysis.stats()

        assert "empty" not in frame.index, list(frame.index)
        assert "d" in frame.index, list(frame.index)

    def test_broadcast_equals_rejects_a_different_variable_set(self):
        """Different names cannot be equal, whatever the values are."""
        a = _mesh([[1.0, 1.0], [2.0, 2.0]])
        b = MeshDataset.from_arrays(
            node_x=NODE_X,
            node_y=NODE_Y,
            face_node_connectivity=FACES,
            data={"other": np.array([[1.0, 1.0], [2.0, 2.0]])},
            data_locations={"other": "face"},
        )

        assert a.analysis.broadcast_equals(b) is False

    def test_broadcast_equals_rejects_shapes_that_cannot_broadcast(self):
        """Two and three steps do not broadcast against each other.

        Test scenario:
            Only a length-1 axis stretches. `(2, 2)` against `(3, 2)` raises inside
            `np.broadcast_arrays`, and that arm must answer False rather than propagate.
        """
        two = _mesh([[1.0, 1.0], [2.0, 2.0]])
        three = _mesh([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

        assert two.analysis.broadcast_equals(three) is False


class TestRenameDimsTargetValidation:
    """The two holes round 1's new-name check left: `time` as a target, and a shared target."""

    def test_renaming_onto_time_is_refused(self):
        """Nothing may become `time`, not just `time` may not be renamed.

        Test scenario:
            Round 1 refused `time` as a rename SOURCE but accepted it as a TARGET. On a mesh
            declaring `("step", "face")`, `rename_dims(face="time")` gave `("step", "time")`
            and `cumsum` then accumulated `[[1, 11], [2, 22]]` -- across the FACE axis. The
            correct along-time answer for those values is `[[1, 10], [3, 30]]`.
        """
        subject = _dimensioned(("step", "face")).selection
        with pytest.raises(ValueError, match=r"(?i)time"):
            subject.rename_dims(face="time")

    def test_two_sources_onto_one_target_are_refused(self):
        """Renaming two dimensions to the same name duplicates the label.

        Test scenario:
            The collision check compared the new names against the dimensions NOT being
            renamed, so two renames sharing a target slipped through: `{"a": "z", "b": "z"}`
            on `("a", "b")` gave `("z", "z")`.
        """
        subject = _dimensioned(("a", "b")).selection
        with pytest.raises(ValueError, match=r"(?i)z"):
            subject.rename_dims({"a": "z", "b": "z"})

    def test_a_distinct_pair_of_renames_still_works(self):
        """Two renames with distinct targets are applied together."""
        out = _dimensioned(("a", "b")).selection.rename_dims({"a": "y", "b": "z"})

        assert out.variables["d"].dimensions == ("y", "z")

    def test_renaming_a_dimension_to_itself_is_allowed(self):
        """A no-op rename is not a collision with itself."""
        out = _dimensioned(("a", "b")).selection.rename_dims(a="a")

        assert out.variables["d"].dimensions == ("a", "b")


class TestExtractSeriesAcceptsOrdinaryLayers:
    """`extract_series` must take the layers callers actually have."""

    @staticmethod
    def _temporal():
        """A two-face mesh with three stamped steps."""
        return _mesh([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], stamps=[0.0, 1.0, 2.0])

    def test_a_point_layer_without_a_name_column_works(self):
        """The `name` column is supplied, not demanded.

        Test scenario:
            The features were wrapped in a bare `FeatureCollection`, so any layer lacking a
            `name` column raised `the 'station' group has no 'name' column`. The branch's own
            fixture hand-added one, which is why the suite could not see it.
        """
        from pyramids.feature import FeatureCollection

        plain = FeatureCollection.from_xyz([0.7, 0.3], [0.2, 0.8], crs=4326)

        out = self._temporal().analysis.extract_series(plain, "d")

        assert np.asarray(out["d"].data).shape == (3, 2)

    def test_the_supplied_names_are_positional(self):
        """With no names given, the shared helper labels them by position."""
        from pyramids.feature import FeatureCollection

        plain = FeatureCollection.from_xyz([0.7, 0.3], [0.2, 0.8], crs=4326)

        out = self._temporal().analysis.extract_series(plain, "d")

        assert "name" in out.stations.columns, list(out.stations.columns)

    def test_a_layer_that_already_names_its_points_keeps_those_names(self):
        """An existing `name` column is not overwritten."""
        from pyramids.feature import FeatureCollection

        named = FeatureCollection.from_xyz([0.7, 0.3], [0.2, 0.8], crs=4326)
        named["name"] = ["alpha", "beta"]

        out = self._temporal().analysis.extract_series(named, "d")

        assert list(out.stations["name"]) == ["alpha", "beta"]


class TestRoundTwoMediums:
    """R2-M2, M3, M4 and M6, plus the warning the R2-H1 fix introduced."""

    def test_update_checks_the_time_length(self):
        """A donor with more steps than the receiver is refused.

        Test scenario:
            Only the element axis was checked, so a 3-step donor wrote shape (3, 2) onto a
            2-step mesh.
        """
        target = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])

        donor = _mesh([[9.0, 9.0], [8.0, 8.0], [7.0, 7.0]], stamps=[0.0, 1.0, 2.0])

        with pytest.raises(ValueError, match=r"(?i)step"):
            target.selection.update(donor)

    def test_the_payload_carries_the_dataset_attributes(self):
        """`attrs` was always empty because a non-existent field was read."""
        payload = _mesh([[1.0, 1.0], [2.0, 2.0]]).interop.to_dict()

        assert payload["attrs"], payload["attrs"]

    def test_declared_dimensions_survive_the_round_trip(self):
        """`rename_dims` and `drop_dims` both key on these, so losing them is not cosmetic."""
        mesh = _dimensioned(("time", "face"))

        rebuilt = MeshDataset.from_dict(mesh.interop.to_dict())

        assert rebuilt.variables["d"].dimensions == ("time", "face")

    def test_a_structure_only_payload_is_refused(self):
        """`data=False` records structure; rebuilding it silently gave no variables."""
        payload = _mesh([[1.0, 1.0]]).interop.to_dict(data=False)

        with pytest.raises(ValueError, match=r"(?i)no values"):
            MeshDataset.from_dict(payload)

    def test_extract_series_refuses_a_static_variable(self):
        """There is no series on a variable with no time axis."""
        from pyramids.feature import FeatureCollection

        mesh = _mesh([1.0, 2.0])
        pts = FeatureCollection.from_xyz([0.7], [0.2], crs=4326)

        with pytest.raises(ValueError, match=r"(?i)no time axis"):
            mesh.analysis.extract_series(pts, "d")

    def test_a_point_layer_raises_no_centroid_warning(self):
        """Points are read directly, so geopandas does not warn about a geographic CRS.

        Test scenario:
            The R2-H1 fix centroided unconditionally, which made every lat/lon POINT layer
            emit "Results from 'centroid' are likely incorrect" -- true for a polygon, noise
            for a point that is already its own centre.
        """
        import warnings as _warnings

        from pyramids.feature import FeatureCollection

        mesh = _mesh([[1.0, 10.0], [2.0, 20.0]], stamps=[0.0, 1.0])
        pts = FeatureCollection.from_xyz([0.7, 0.3], [0.2, 0.8], crs=4326)

        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            mesh.analysis.extract_series(pts, "d")

        assert not [w for w in caught if "geographic CRS" in str(w.message)], [
            str(w.message) for w in caught
        ]


class TestLayeredToXyzAndSelectionSpelling:
    """R2-M7 and R2-M8."""

    @staticmethod
    def _layered():
        """Three steps, two layers, two faces."""
        return MeshDataset.from_arrays(
            node_x=NODE_X,
            node_y=NODE_Y,
            face_node_connectivity=FACES,
            data={"d": np.arange(12.0).reshape(3, 2, 2)},
            data_locations={"d": "face"},
        )

    def test_a_layered_variable_gets_one_column_per_axis(self):
        """Time and layer are separate columns, not one flattened counter.

        Test scenario:
            `(time, layer, element)` was flattened into a single axis labelled `time_index`,
            so on a 3-step 2-layer variable that column ran 0..5 while there were 3 steps.
        """
        frame = self._layered().io.to_xyz()

        assert "layer_index" in frame.columns, list(frame.columns)
        assert int(frame["time_index"].max()) == 2, frame["time_index"].max()
        assert int(frame["layer_index"].max()) == 1, frame["layer_index"].max()

    def test_an_unlayered_variable_keeps_just_the_time_column(self):
        """The extra column appears only when there is an extra axis."""
        frame = _mesh([[1.0, 1.0], [2.0, 2.0]]).io.to_xyz()

        assert "layer_index" not in frame.columns, list(frame.columns)

    def test_broadcast_equals_is_reachable_on_selection(self):
        """`nc.selection.broadcast_equals` works, so the mesh's must too.

        Test scenario:
            The member sat only on `analysis`, so `mesh.selection.broadcast_equals` raised
            `AttributeError` where the NetCDF spelling works -- and the parity guard, which
            compares engine to engine, could not see it at all.
        """
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]])

        assert mesh.selection.broadcast_equals(mesh) is True

    def test_both_spellings_agree(self):
        """The `selection` spelling forwards rather than reimplementing."""
        a = _mesh([[1.0, 1.0], [2.0, 2.0]])
        b = _mesh([[1.0, 1.0], [9.0, 9.0]])

        assert a.selection.broadcast_equals(b) == a.analysis.broadcast_equals(b)


class TestLocateOnceAndStayLazy:
    """R2-M5 and R2-M9."""

    def test_extract_series_agrees_with_a_per_step_sample(self):
        """Locating once must answer exactly what sampling per step answered.

        Test scenario:
            `extract_series` called `sample` per step, rebuilding `MeshSpatialIndex` each
            time. It now locates once and gathers every step; this pins that the shortcut did
            not change a value.
        """
        from pyramids.feature import FeatureCollection

        mesh = _mesh([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], stamps=[0.0, 1.0, 2.0])
        pts = FeatureCollection.from_xyz([0.7, 0.3], [0.2, 0.8], crs=4326)

        block = np.asarray(mesh.analysis.extract_series(pts, "d")["d"].data)

        per_step = np.stack(
            [
                np.asarray(
                    mesh.analysis.sample(
                        "d", np.array([0.7, 0.3]), np.array([0.2, 0.8]), time_index=step
                    )
                ).reshape(-1)
                for step in range(3)
            ]
        )
        np.testing.assert_allclose(block, per_step)

    def test_a_point_outside_every_element_reads_as_a_gap(self):
        """A `-1` locate must not wrap round to the last element."""
        from pyramids.feature import FeatureCollection

        mesh = _mesh([[1.0, 10.0], [2.0, 20.0]], stamps=[0.0, 1.0])
        outside = FeatureCollection.from_xyz([99.0], [99.0], crs=4326)

        block = np.asarray(mesh.analysis.extract_series(outside, "d")["d"].data)

        assert np.isnan(block).all(), block

    def test_rename_dims_does_not_materialise_a_lazy_variable(self):
        """A metadata-only change must not fire the loader or drop it.

        Test scenario:
            Both impls called `with_data(var.data, ...)`. Reading `.data` fires `_loader`, and
            `with_data` returns a variable with `_data` set and NO loader -- so renaming a
            dimension read every variable of a file-backed mesh into memory.
        """
        mesh = _dimensioned(("a", "b"))
        var = mesh.variables["d"]
        fired = {"count": 0}
        payload = np.array([[1.0, 1.0], [2.0, 2.0]])

        def loader():
            fired["count"] += 1
            return payload

        var._data = None
        var._loader = loader
        var._source_path = "fake.nc"

        out = mesh.selection.rename_dims(a="z")

        assert fired["count"] == 0, fired
        assert out.variables["d"]._loader is not None
        assert out.variables["d"]._data is None
        assert out.variables["d"].dimensions == ("z", "b")

    def test_assign_coords_does_not_materialise_either(self):
        """The same holds for re-stamping, which is also metadata-only."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0]], stamps=[0.0, 1.0])
        var = mesh.variables["d"]
        fired = {"count": 0}

        def loader():
            fired["count"] += 1
            return np.array([[1.0, 1.0], [2.0, 2.0]])

        var._data = None
        var._loader = loader
        var._source_path = "fake.nc"

        out = mesh.selection.assign_coords(time=[10.0, 20.0])

        assert fired["count"] == 0, fired
        assert out.variables["d"].attributes["time_values"] == [10.0, 20.0]


class TestRoundTwoRemainingArms:
    """The two arms coverage showed unreached after round 2's fixes."""

    def test_a_polygon_layer_is_read_at_its_centroid(self):
        """Non-point geometry goes through `.centroid`, which is why `.x` was dropped.

        Test scenario:
            The R2-H1 fix added this arm so a polygon or line layer would not die on an
            attribute only `Point` carries; nothing exercised it.
        """
        import geopandas as gpd
        from shapely.geometry import box

        from pyramids.feature import FeatureCollection

        mesh = _mesh([[1.0, 10.0], [2.0, 20.0]], stamps=[0.0, 1.0])
        polygons = FeatureCollection(
            gpd.GeoDataFrame(geometry=[box(0.5, 0.0, 0.9, 0.4)], crs=4326)
        )

        out = mesh.analysis.extract_series(polygons, "d")

        assert np.asarray(out["d"].data).shape == (2, 1)

    def test_update_skips_a_donor_variable_with_no_data(self):
        """A donor holding no values has no element axis to check.

        Test scenario:
            The guard `continue`s rather than raising, so an unloaded donor variable is
            carried across untouched instead of being rejected for a shape it does not have.
        """
        target = _mesh([[1.0, 1.0], [2.0, 2.0]])
        donor = _mesh([[9.0, 9.0], [8.0, 8.0]])
        donor._data_variables["lazy"] = donor._data_variables["d"].with_data(None)

        target.selection.update(donor)

        assert "lazy" in target.variables, sorted(target.variables)
        assert _col0(target) == [9.0, 8.0]


def _two_variable_mesh():
    """A mesh carrying `d` and `depth`, both face-located over two steps."""
    return MeshDataset.from_arrays(
        node_x=NODE_X,
        node_y=NODE_Y,
        face_node_connectivity=FACES,
        data={
            "d": np.array([[1.0, 1.0], [2.0, 2.0]]),
            "depth": np.array([[5.0, 6.0], [5.0, 6.0]]),
        },
        data_locations={"d": "face", "depth": "face"},
    )


class TestSetCoords:
    """`mesh.selection.set_coords` — promote a variable to a CF auxiliary coordinate."""

    def test_the_promoted_name_lands_in_the_coordinates_attribute(self):
        """CF marks a coordinate by the OTHER variables naming it."""
        out = _two_variable_mesh().selection.set_coords("depth")

        assert "depth" in out.variables["d"].attributes.get("coordinates", "")

    def test_the_promoted_variable_is_reported_as_a_coordinate(self):
        """`coordinate_names` answers what was promoted."""
        out = _two_variable_mesh().selection.set_coords("depth")

        assert out.coordinate_names == ("depth",), out.coordinate_names

    def test_a_coordinate_does_not_name_itself(self):
        """The promoted variable carries no `coordinates` entry for itself."""
        out = _two_variable_mesh().selection.set_coords("depth")

        assert "depth" not in out.variables["depth"].attributes.get("coordinates", "")

    def test_several_names_at_once(self):
        """A sequence promotes each."""
        out = _two_variable_mesh().selection.set_coords(["depth"])

        assert out.coordinate_names == ("depth",)

    def test_an_unknown_name_is_refused(self):
        """Only an existing variable can be promoted."""
        mesh = _two_variable_mesh()

        with pytest.raises(KeyError, match=r"(?i)absent"):
            mesh.selection.set_coords("absent")

    def test_the_receiver_is_not_modified(self):
        """A new dataset comes back."""
        mesh = _two_variable_mesh()

        mesh.selection.set_coords("depth")

        assert mesh.coordinate_names == ()


class TestResetCoords:
    """`mesh.selection.reset_coords` — demote back to a data variable."""

    def test_promote_then_demote_restores_the_original_roles(self):
        """The inverse of `set_coords`, which is why that one is not a one-way door."""
        mesh = _two_variable_mesh()

        out = mesh.selection.set_coords("depth").selection.reset_coords("depth")

        assert out.coordinate_names == (), out.coordinate_names
        assert (
            "coordinates" not in out.variables["d"].attributes
            or not out.variables["d"].attributes["coordinates"]
        )

    def test_no_argument_demotes_every_coordinate(self):
        """`reset_coords()` with no name clears them all."""
        promoted = _two_variable_mesh().selection.set_coords("depth")

        assert promoted.selection.reset_coords().coordinate_names == ()

    def test_demoting_one_leaves_the_other(self):
        """Named demotion is selective."""
        mesh = MeshDataset.from_arrays(
            node_x=NODE_X,
            node_y=NODE_Y,
            face_node_connectivity=FACES,
            data={
                "d": np.array([[1.0, 1.0]]),
                "depth": np.array([[5.0, 6.0]]),
                "zone": np.array([[7.0, 8.0]]),
            },
            data_locations={"d": "face", "depth": "face", "zone": "face"},
        )
        promoted = mesh.selection.set_coords(["depth", "zone"])

        out = promoted.selection.reset_coords("depth")

        assert out.coordinate_names == ("zone",), out.coordinate_names

    def test_demoting_a_variable_that_is_not_a_coordinate_is_refused(self):
        """Demoting something never promoted is a mistake worth naming."""
        mesh = _two_variable_mesh()

        with pytest.raises(ValueError, match=r"(?i)not an auxiliary coordinate"):
            mesh.selection.reset_coords("d")
