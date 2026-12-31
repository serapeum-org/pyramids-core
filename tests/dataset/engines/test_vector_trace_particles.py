"""Tests for `Dataset.vector.trace_particles`, the unsteady flow tracer of #1909."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from geopandas import GeoDataFrame
from shapely.geometry import Point

from pyramids.base._tracing import _time_bracket
from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset.engines.vectorize import (
    _align_staggered,
)
from pyramids.feature import FeatureCollection
from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core


def _flow(steps, *, epsg: int, top_left, cell_size: float, shape=(40, 40)):
    """A raster holding one u band then one v band per time step.

    Args:
        steps: One `(u, v)` pair of constant component values per time step.
        epsg: CRS of the raster.
        top_left: Top-left corner, as `GeoReference` wants it.
        cell_size: Square cell size.
        shape: Rows and columns.

    Returns:
        Dataset: Bands ordered as all the u steps, then all the v steps.
    """
    rows, cols = shape
    u_bands = [np.full((rows, cols), u, dtype="float64") for u, _ in steps]
    v_bands = [np.full((rows, cols), v, dtype="float64") for _, v in steps]
    arr = np.stack(u_bands + v_bands)
    ref = GeoReference(top_left_corner=top_left, cell_size=cell_size, epsg=epsg)
    return Dataset.from_array(arr=arr, geo_ref=ref, no_data_value=-9999.0)


def _seed(x: float, y: float, epsg: int) -> GeoDataFrame:
    """One seed point in the raster's own CRS."""
    return GeoDataFrame(geometry=[Point(x, y)], crs=f"EPSG:{epsg}")


class TestTraceParticles:
    """Tests for the `trace_particles` method."""

    def test_a_ramping_flow_moves_a_parcel_its_average_distance(self):
        """An eastward flow growing evenly 0 to 10 m/s over an hour carries 18,000 m.

        Test scenario:
            #1909's first definition-of-done item, and the one that distinguishes this
            method from `trace_streamlines`. Tracing the first time step alone gives 0 km
            and the last alone gives 36 km; following the flow as it changes gives 18 km,
            the time-average. Verified independent of the step count -- fourth-order
            Runge-Kutta integrates a field linear in time and constant in space exactly.
        """
        flow = _flow(
            [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)],
            epsg=32633,
            top_left=(0.0, 40000.0),
            cell_size=1000.0,
        )
        out = flow.vector.trace_particles(
            u_bands=[0, 1, 2],
            v_bands=[3, 4, 5],
            times=[0.0, 1800.0, 3600.0],
            seeds=_seed(2000.0, 20000.0, 32633),
            duration=3600.0,
        )
        coords = out.geometry.iloc[0].coords
        travelled = coords[-1][0] - coords[0][0]
        assert travelled == pytest.approx(18000.0, abs=1.0), (
            f"the time-average of a 0-to-10 m/s ramp is 18,000 m, got {travelled}"
        )
        assert coords[-1][1] == pytest.approx(coords[0][1], abs=1.0), (
            f"a purely eastward flow must not move the parcel north, got {coords[-1][1]}"
        )
        assert isinstance(out, FeatureCollection), f"got {type(out).__name__}"

    def test_a_flow_that_never_changes_matches_the_steady_tracer(self):
        """The same components at every time step reproduce `trace_streamlines`.

        Test scenario:
            #1909's second definition-of-done item, and the clearest statement that the
            unsteady path is a generalisation rather than a different algorithm: when the
            flow does not change, interpolating in time must be a no-op.
        """
        flow = _flow(
            [(10.0, 0.0), (10.0, 0.0), (10.0, 0.0)],
            epsg=32633,
            top_left=(0.0, 40000.0),
            cell_size=1000.0,
        )
        seed = _seed(2000.0, 20000.0, 32633)
        unsteady = flow.vector.trace_particles(
            u_bands=[0, 1, 2],
            v_bands=[3, 4, 5],
            times=[0.0, 1800.0, 3600.0],
            seeds=seed,
            duration=3600.0,
            step=50.0,
        )
        steady = flow.vector.trace_streamlines(
            u_band=0, v_band=3, seeds=seed, duration=3600.0, step=50.0
        )
        assert unsteady.geometry.iloc[0].equals_exact(steady.geometry.iloc[0], 1e-9), (
            "an unchanging flow must trace the same path as the steady tracer"
        )
        assert list(unsteady["timestamps"].iloc[0]) == list(
            steady["timestamps"].iloc[0]
        ), "the timestamps must match too"

    def test_forwards_then_backwards_returns_to_the_start(self):
        """Following the flow out and back lands within a millimetre of the start.

        Test scenario:
            #1909's third definition-of-done item. Fourth-order Runge-Kutta is not
            time-symmetric, so the round trip closes to integration error rather than
            exactly -- measured at nanometres on a field varying in both space and time,
            which is why this asserts a tolerance instead of equality.
        """
        flow = _flow(
            [(4.0, 0.0), (12.0, 0.0)],
            epsg=32633,
            top_left=(0.0, 40000.0),
            cell_size=1000.0,
        )
        forward = flow.vector.trace_particles(
            u_bands=[0, 1],
            v_bands=[2, 3],
            times=[0.0, 3600.0],
            seeds=_seed(2000.0, 20000.0, 32633),
            duration=3600.0,
        )
        landed = forward.geometry.iloc[0].coords[-1]
        back = flow.vector.trace_particles(
            u_bands=[0, 1],
            v_bands=[2, 3],
            times=[0.0, 3600.0],
            seeds=_seed(landed[0], landed[1], 32633),
            duration=-3600.0,
        )
        returned = back.geometry.iloc[0].coords[-1]
        assert returned[0] == pytest.approx(2000.0, abs=1e-3), (
            f"the round trip must close on the start, got {returned[0]}"
        )
        assert list(back["timestamps"].iloc[0])[-1] == pytest.approx(-3600.0), (
            f"a backward path's last timestamp is negative, got "
            f"{list(back['timestamps'].iloc[0])[-1]}"
        )


class TestAlignStaggered:
    """Tests for the Arakawa-C de-staggering helper."""

    def test_it_brings_a_wrf_pair_onto_common_cells(self):
        """A pair one column and one row apart is averaged onto the shared grid.

        Test scenario:
            #1909 names the committed WRF fixture, whose `U` is (3, 27, 60, 74) and `V`
            (3, 27, 61, 73) -- the Arakawa-C stagger, with the eastward component on the
            east/west faces and the northward one on the north/south faces. The maintainer
            asked for this to be handled in the method rather than pushed onto callers, so
            the helper averages each component across the axis it is staggered on.
        """
        u_arr = np.arange(2 * 3 * 4, dtype="float64").reshape(2, 3, 4)
        v_arr = np.arange(2 * 4 * 3, dtype="float64").reshape(2, 4, 3)
        aligned_u, aligned_v = _align_staggered(u_arr, v_arr)
        assert aligned_u.shape == (2, 3, 3), (
            f"u must lose a column, got {aligned_u.shape}"
        )
        assert aligned_v.shape == (2, 3, 3), f"v must lose a row, got {aligned_v.shape}"
        assert aligned_u[0, 0, 0] == pytest.approx(0.5), (
            f"the first u cell is the mean of columns 0 and 1, got {aligned_u[0, 0, 0]}"
        )
        assert aligned_v[0, 0, 0] == pytest.approx(1.5), (
            f"the first v cell is the mean of rows 0 and 1, got {aligned_v[0, 0, 0]}"
        )

    def test_an_already_aligned_pair_is_untouched(self):
        """Components on the same grid come back unchanged.

        Test scenario:
            The common case -- a GeoTIFF or a CF file whose components already share
            cells -- must not be averaged, which would smear it.
        """
        same = np.arange(12, dtype="float64").reshape(3, 4)
        aligned_u, aligned_v = _align_staggered(same, same + 100.0)
        assert np.array_equal(aligned_u, same), (
            "an aligned u must pass through untouched"
        )
        assert np.array_equal(aligned_v, same + 100.0), "and so must v"

    def test_an_unrelated_shape_mismatch_is_refused(self):
        """Shapes differing by anything but the stagger raise `ValueError`.

        Test scenario:
            Silently averaging an arbitrary mismatch would hide a caller passing the wrong
            bands, so only the one-cell Arakawa-C offset is accepted.
        """
        with pytest.raises(ValueError, match="Arakawa-C stagger") as excinfo:
            _align_staggered(np.zeros((3, 4)), np.zeros((9, 9)))
        assert "u(3, 4)" in str(excinfo.value), (
            f"the error names the shapes: {excinfo.value}"
        )


class TestTraceParticlesDateLine:
    """Tests that a global grid lets a path cross the antimeridian."""

    def test_a_path_continues_across_the_antimeridian(self):
        """An eastward path on a global grid reappears west of the date line.

        Test scenario:
            #1909 asks for this explicitly and notes #1894 left it out. A 1-degree global
            grid spans the whole longitude axis, so the column after the last is the
            first; a parcel started just west of 180 must carry on rather than stop there.
        """
        rows, cols = 90, 360
        arr = np.stack(
            [np.full((rows, cols), 40.0), np.full((rows, cols), 40.0)]
            + [np.zeros((rows, cols)), np.zeros((rows, cols))]
        )
        flow = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(geo=(-180.0, 1.0, 0.0, 45.0, 0.0, -1.0), epsg=4326),
            no_data_value=-9999.0,
        )
        out = flow.vector.trace_particles(
            u_bands=[0, 1],
            v_bands=[2, 3],
            times=[0.0, 86400.0],
            seeds=_seed(179.0, 0.0, 4326),
            duration=86400.0,
        )
        xs = np.asarray(out.geometry.iloc[0].coords)[:, 0]
        assert len(xs) > 2, (
            f"the path must not stop at the seam, got {len(xs)} vertices"
        )
        assert xs.max() > 180.0, (
            f"an eastward path must keep counting past the seam, max longitude {xs.max()}"
        )
        # Round 1 H2. Asserting that a vertex appears WEST of the seam pinned the broken
        # shape in place: folding every vertex into the grid's window put 179.99 next to
        # -179.52, and `_paths_to_geometry` joined them into one segment running 359.5
        # degrees the wrong way round the world. The path is stored unwrapped instead, so
        # these three invariants hold and the geometry is the trajectory it claims to be.
        assert np.abs(np.diff(xs)).max() < 180.0, (
            f"no segment may jump the world; largest step {np.abs(np.diff(xs)).max()}"
        )
        assert out.geometry.iloc[0].is_simple, "a traced path must not cross itself"
        assert out.geometry.iloc[0].length < 40.0, (
            f"the line's length must be the path's, not the globe's, got "
            f"{out.geometry.iloc[0].length}"
        )

    @pytest.mark.parametrize(
        "columns, wraps",
        [(1440, True), (1436, False), (1435, False)],
        ids=["global", "four-cells-short", "five-cells-short"],
    )
    def test_wrap_auto_detection_measures_the_gap_in_cells(self, columns, wraps):
        """A near-global grid wraps only when the gap is under half a cell.

        Args:
            columns: How many 0.25-degree columns the grid has.
            wraps: Whether a path at the east edge should carry on round.

        Test scenario:
            Round 2 M3. The auto-detect compared the span against an absolute 359.0, so the
            number of CELLS it forgave grew as the grid got finer: one at 1 degree, four at
            0.25, a hundred at 0.01. On a 1436-column grid -- a full degree short of global
            -- a path seeded at 178.0 carried past the 179.0 east edge to 186.3, and the
            stencil read columns a degree of real longitude apart as adjacent, reporting a
            velocity for ground the raster does not cover.
        """
        rows = 90
        arr = np.stack(
            [
                np.full((rows, columns), 40.0),
                np.full((rows, columns), 40.0),
                np.zeros((rows, columns)),
                np.zeros((rows, columns)),
            ]
        )
        east_edge = -180.0 + 0.25 * columns
        flow = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(geo=(-180.0, 0.25, 0.0, 45.0, 0.0, -0.25), epsg=4326),
            no_data_value=-9999.0,
        )
        out = flow.vector.trace_particles(
            u_bands=[0, 1],
            v_bands=[2, 3],
            times=[0.0, 86400.0],
            seeds=_seed(east_edge - 0.4, 30.0, 4326),
            duration=86400.0,
        )
        xs = np.asarray(out.geometry.iloc[0].coords)[:, 0]
        if wraps:
            assert xs.max() > east_edge, (
                f"a global grid must carry the path past {east_edge}, reached {xs.max()}"
            )
        else:
            assert xs.max() <= east_edge + 1e-6, (
                f"a grid {columns} columns wide ends at {east_edge} and must stop the path "
                f"there, not carry it to {xs.max()}"
            )


class TestTraceParticlesValidation:
    """Tests for the time-axis arguments `trace_particles` refuses."""

    @pytest.fixture
    def flow(self):
        """A two-step eastward flow in a metre CRS."""
        return _flow(
            [(5.0, 0.0), (15.0, 0.0)],
            epsg=32633,
            top_left=(0.0, 40000.0),
            cell_size=1000.0,
        )

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            (
                {"u_bands": [0, 1], "v_bands": [2], "times": [0.0, 3600.0]},
                "must be the same length",
            ),
            (
                {"u_bands": [0], "v_bands": [2], "times": [0.0]},
                "at least two time steps",
            ),
            (
                {"u_bands": [0, 1], "v_bands": [2, 3], "times": [3600.0, 0.0]},
                "times must ascend",
            ),
        ],
        ids=["length-mismatch", "single-step", "descending-times"],
    )
    def test_a_malformed_time_axis_is_refused(self, flow, kwargs, message):
        """The three sequences must agree, hold two steps, and ascend.

        Args:
            flow: The two-step fixture.
            kwargs: The band/time arguments under test.
            message: The fragment the error must name.

        Test scenario:
            Each of these would otherwise produce a meaningless interpolation -- a missing
            component, nothing to interpolate between, or a weight outside [0, 1].
        """
        with pytest.raises(ValueError, match=message) as excinfo:
            flow.vector.trace_particles(seeds=1, duration=3600.0, **kwargs)
        assert message in str(excinfo.value), f"unexpected message: {excinfo.value}"

    def test_a_zero_duration_is_refused(self, flow):
        """`duration=0` raises, and the message explains that negative is meaningful.

        Test scenario:
            `trace_streamlines` rejects anything `<= 0`; this method accepts a negative
            duration as "trace backwards", so only zero is left to refuse -- and the
            message has to say so, or a caller reads the rejection as the old rule.
        """
        with pytest.raises(ValueError, match="must be non-zero") as excinfo:
            flow.vector.trace_particles(
                u_bands=[0, 1],
                v_bands=[2, 3],
                times=[0.0, 3600.0],
                seeds=1,
                duration=0.0,
            )
        assert "backwards" in str(excinfo.value), (
            f"the message should mention the negative case, got: {excinfo.value}"
        )

    def test_a_band_out_of_range_in_a_later_step_is_refused(self, flow):
        """A bad index in the second time step is caught, not just the first.

        Test scenario:
            The guards shared with `trace_streamlines` only see `u_bands[0]` and
            `v_bands[0]`, so every remaining band needs checking separately or a typo in
            a later step reaches the read as an IndexError.
        """
        with pytest.raises(ValueError, match="out of range") as excinfo:
            flow.vector.trace_particles(
                u_bands=[0, 9],
                v_bands=[2, 3],
                times=[0.0, 3600.0],
                seeds=1,
                duration=3600.0,
            )
        assert "a flow band" in str(excinfo.value), (
            f"the error should name the argument, got: {excinfo.value}"
        )

    def test_an_all_no_data_stack_is_refused(self):
        """A stack that is sentinel at every step raises rather than tracing nothing.

        Test scenario:
            There is no cell to seed from and nothing to interpolate, so the method says
            so instead of returning an empty collection that looks like a traced result.
        """
        ds = _flow(
            [(-9999.0, -9999.0), (-9999.0, -9999.0)],
            epsg=32633,
            top_left=(0.0, 20000.0),
            cell_size=1000.0,
            shape=(20, 20),
        )
        with pytest.raises(ValueError, match="nothing to trace") as excinfo:
            ds.vector.trace_particles(
                u_bands=[0, 1],
                v_bands=[2, 3],
                times=[0.0, 3600.0],
                seeds=1,
                duration=3600.0,
            )
        assert "no-data" in str(excinfo.value), f"unexpected message: {excinfo.value}"

    def test_an_explicit_step_over_the_ceiling_is_refused(self, flow):
        """A caller-named step needing more than `_MAX_STEPS` raises.

        Test scenario:
            The ceiling guards the step this method CHOOSES by coarsening it; a step the
            caller named is refused instead, because silently coarsening it would make the
            returned `timestamps` disagree with the request.
        """
        with pytest.raises(ValueError, match="would need") as excinfo:
            flow.vector.trace_particles(
                u_bands=[0, 1],
                v_bands=[2, 3],
                times=[0.0, 86400.0],
                seeds=1,
                duration=86400.0,
                step=0.5,
            )
        assert "step" in str(excinfo.value), f"unexpected message: {excinfo.value}"

    def test_a_motionless_flow_takes_the_whole_duration_as_one_step(self):
        """A flow that is zero at every step still returns a path.

        Test scenario:
            The default step divides half a cell by the fastest speed, which is undefined
            when nothing moves anywhere at any time. That branch falls back to a single
            step over the whole duration.
        """
        ds = _flow(
            [(0.0, 0.0), (0.0, 0.0)],
            epsg=32633,
            top_left=(0.0, 20000.0),
            cell_size=1000.0,
            shape=(20, 20),
        )
        out = ds.vector.trace_particles(
            u_bands=[0, 1],
            v_bands=[2, 3],
            times=[0.0, 600.0],
            seeds=_seed(5000.0, 10000.0, 32633),
            duration=600.0,
        )
        coords = np.asarray(out.geometry.iloc[0].coords)
        assert len(coords) == 2, (
            f"one step over the duration gives 2 vertices, got {len(coords)}"
        )
        assert coords[0] == pytest.approx(coords[1]), (
            f"a still flow must not move it: {coords}"
        )


class TestTraceParticlesStepCeiling:
    """Tests the ceiling on a step this method chooses for itself."""

    def test_a_fast_outlier_coarsens_the_default_step(self, monkeypatch):
        """One very fast cell cannot make the chosen step count unbounded.

        Test scenario:
            The default step is half a cell divided by the fastest speed across every time
            step, so a single QC spike sets the step for the whole field. A step the
            method chose is coarsened to the ceiling rather than refused -- the caller
            asked for no particular step, so they are owed a result.
        """
        monkeypatch.setattr("pyramids.dataset.engines.vectorize._MAX_STEPS", 200)
        rows = cols = 50
        fast = np.full((rows, cols), 1.0)
        fast[25, 25] = 500.0
        arr = np.stack(
            [fast, fast.copy(), np.zeros((rows, cols)), np.zeros((rows, cols))]
        )
        flow = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 50000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )
        out = flow.vector.trace_particles(
            u_bands=[0, 1],
            v_bands=[2, 3],
            times=[0.0, 86400.0],
            seeds=_seed(2000.0, 25000.0, 32633),
            duration=86400.0,
        )
        vertices = len(out.geometry.iloc[0].coords)
        assert vertices <= 201, (
            f"the chosen step count must stay bounded, got {vertices} vertices"
        )


class TestTraceParticlesPartialGaps:
    """Tests that a gap in either component stops a path."""

    @staticmethod
    def _patched(gap_in: str):
        """A uniform eastward flow with a 20x20 sentinel patch in one component."""
        shape = (40, 40)
        u = np.full(shape, 10.0)
        v = np.zeros(shape)
        target = u if gap_in == "u" else v
        target[10:30, 10:30] = -9999.0
        arr = np.stack([u, u.copy(), v, v.copy()])
        return Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 40000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )

    @pytest.mark.parametrize("gap_in", ["u", "v"], ids=["gap-in-u", "gap-in-v"])
    def test_a_gap_in_either_component_stops_the_path(self, gap_in):
        """A sentinel patch in `u` or in `v` ends a path at its edge.

        Args:
            gap_in: Which component carries the gap.

        Test scenario:
            Round 1 H1. `_read_flow_stack` bound the aligned `v` mask to `_` and dropped
            it, so only `u`'s gaps were honoured. `_domain_read` returns physical values
            with the sentinel still a real number, so `np.isfinite` does not catch it
            either: a `-9999` in `v` became a real northward velocity and dragged the
            parcel 10,500 m south through cells holding no data, while
            `np.hypot(u_stack, v_stack)` reported `fastest = 9999 m/s` and pinned the run
            to `_MAX_STEPS`. The released `trace_streamlines` ANDs both masks; these two
            must not diverge again.
        """
        out = self._patched(gap_in).vector.trace_particles(
            u_bands=[0, 1],
            v_bands=[2, 3],
            times=[0.0, 86400.0],
            seeds=_seed(2000.0, 20000.0, 32633),
            duration=86400.0,
        )
        coords = np.asarray(out.geometry.iloc[0].coords)
        assert coords[:, 0].max() <= 10000.0, (
            f"a {gap_in} gap starting at x=10000 must stop the path, "
            f"reached {coords[:, 0].max()}"
        )
        assert abs(coords[:, 1] - coords[0, 1]).max() <= 1.0, (
            f"a purely eastward flow must not drag the parcel north or south; "
            f"drift {abs(coords[:, 1] - coords[0, 1]).max()}"
        )
        assert len(coords) < 100, (
            f"the sentinel must not reach `fastest` and pin the run to the ceiling; "
            f"got {len(coords)} vertices"
        )


class TestTraceParticlesPreReadArrays:
    """Tests tracing from components read before the call."""

    def test_a_staggered_wrf_pair_traces(self):
        """The committed WRF fixture traces, staggered components and all.

        Test scenario:
            Round 1 M2. A GDAL raster has one size for every band, so a staggered pair --
            `U` at (3, 27, 60, 74) and `V` at (3, 27, 61, 73) -- can never be two bands of
            one `Dataset`, which made `_align_staggered` unreachable through the API and
            the docstring's promise untrue. Passing the components as arrays reaches it:
            the `Dataset` supplies the georeferencing and the arrays supply the field.
        """
        nc = NetCDFBase.read_file(
            str(
                Path(__file__).parents[3]
                / "examples/data/netcdf/samples/none__17v__1d1-2d5-3d6-4d5__stag-str.nc"
            )
        )
        level = 5
        u_steps = [nc.get_variable("U").read_array()[step, level] for step in range(3)]
        v_steps = [nc.get_variable("V").read_array()[step, level] for step in range(3)]
        assert u_steps[0].shape != v_steps[0].shape, (
            f"the fixture must be staggered for this test to mean anything: "
            f"{u_steps[0].shape} vs {v_steps[0].shape}"
        )
        rows, cols = u_steps[0].shape[0], v_steps[0].shape[1]
        grid = Dataset.from_array(
            arr=np.zeros((1, rows, cols)),
            geo_ref=GeoReference(
                top_left_corner=(0.0, rows * 4000.0), cell_size=4000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )
        out = grid.vector.trace_particles(
            u_bands=u_steps,
            v_bands=v_steps,
            times=[0.0, 10800.0, 21600.0],
            seeds=20,
            duration=21600.0,
            rng=0,
        )
        assert len(out) > 0, "the WRF wind must trace at least one path"
        assert (out.geometry.geom_type == "LineString").all(), (
            "every path is a LineString"
        )
        assert out.crs.to_epsg() == 32633, f"the grid's CRS, got {out.crs.to_epsg()}"


class TestTimeBracket:
    """Tests for `_time_bracket`."""

    @pytest.mark.parametrize(
        "moment, expected",
        [
            (-5.0, (0, 0, 0.0)),
            (0.0, (0, 1, 0.0)),
            (2.5, (0, 1, 0.5)),
            (5.0, (1, 2, 0.0)),
            (7.5, (1, 2, 0.5)),
            (10.0, (2, 2, 0.0)),
            (15.0, (2, 2, 0.0)),
        ],
        ids=[
            "before",
            "at-first",
            "between",
            "at-middle",
            "between-2",
            "at-last",
            "after",
        ],
    )
    def test_a_moment_is_bracketed_by_the_steps_around_it(self, moment, expected):
        """Each moment resolves to the two steps around it and the fraction between.

        Args:
            moment: The moment to locate.
            expected: The `(lower, upper, weight)` it must produce.

        Test scenario:
            Round 1 M1 replaced `_blend_in_time` with this, and took that helper's
            before-the-span test away with it, leaving the `upper <= 0` arm uncovered.
            Outside the covered span both indices must be the nearer end with weight 0.0,
            so a reader holds that end rather than extrapolating past the data.
        """
        assert _time_bracket(np.array([0.0, 5.0, 10.0]), moment) == expected, (
            f"moment {moment} must bracket as {expected}, got "
            f"{_time_bracket(np.array([0.0, 5.0, 10.0]), moment)}"
        )


class TestReadComponentWithoutSentinel:
    """Tests reading pre-read arrays from a dataset that declares no sentinel."""

    def test_arrays_are_masked_by_finiteness_alone(self):
        """With no declared no-data value, only non-finite cells fall out of the domain.

        Test scenario:
            Round 1 M2 added the array arm of `_read_component`, whose `sentinel is None`
            branch went unexercised: every fixture so far declares `-9999.0`. Here the
            dataset declares none, so the mask comes from `np.isfinite` alone and a `-9999`
            in the data is an ordinary measurement rather than a gap.
        """
        grid = Dataset.from_array(
            arr=np.zeros((1, 4, 4)),
            geo_ref=GeoReference(
                top_left_corner=(0.0, 4000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=None,
        )
        component = np.array(
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, np.nan, 7.0, 8.0],
                [9.0, 10.0, -9999.0, 12.0],
                [13.0, 14.0, 15.0, 16.0],
            ]
        )
        values, mask = grid.vector._read_component(component)
        assert not mask[1, 1], "a NaN must fall out of the domain"
        assert mask[2, 2], (
            "with no declared sentinel, -9999.0 is data, not a gap; "
            f"mask says {mask[2, 2]}"
        )
        assert mask.sum() == 15, f"15 of 16 cells hold data, got {mask.sum()}"
        assert values[2, 2] == -9999.0, f"the value is unchanged, got {values[2, 2]}"

    def test_a_value_near_the_sentinel_stays_data(self):
        """A cell merely close to the sentinel is a measurement, not a gap.

        Test scenario:
            Round 2 M2. The array arm masked with `is_no_data`, whose default `rtol=0.001`
            treats a relative band around the sentinel as no-data, while the band arm goes
            through `_domain_read` and `is_stored_no_data`. On identical numbers `-9995.0`
            was a gap in one arm and data in the other. `base/_domain.py` states the rule
            the array arm was breaking: use the storage tolerance "wherever the answer
            decides what a reader draws, counts or writes, so that cells which merely lie
            near the sentinel stay data" -- and a tracer deciding where a path ends is such
            a reader, so the near-sentinel cell truncated paths.
        """
        grid = Dataset.from_array(
            arr=np.zeros((1, 2, 4)),
            geo_ref=GeoReference(
                top_left_corner=(0.0, 2000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )
        component = np.array(
            [[-9999.0, -9995.0, -9990.0, -10005.0], [0.0, 3.0, 7.0, 9.0]]
        )
        _, mask = grid.vector._read_component(component)
        assert not mask[0, 0], "the sentinel itself is a gap"
        assert mask[0, 1], (
            f"-9995.0 is 4 away from the sentinel and is data; got {mask[0, 1]}"
        )
        assert mask[0, 2], f"-9990.0 is data; got {mask[0, 2]}"
        assert mask[0, 3], f"-10005.0 is data; got {mask[0, 3]}"
        assert mask.sum() == 7, f"7 of 8 cells hold data, got {mask.sum()}"


class TestTraceParticlesGridMismatch:
    """Tests that pre-read components must match the dataset's own grid."""

    @staticmethod
    def _carrier():
        """A 40x40 / 1000 m EPSG:32633 dataset to carry the georeferencing."""
        return Dataset.from_array(
            arr=np.zeros((1, 40, 40)),
            geo_ref=GeoReference(
                top_left_corner=(0.0, 40000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )

    @pytest.mark.parametrize(
        "shape, label",
        [
            ((80, 80), "larger"),
            ((20, 20), "smaller"),
            ((5, 40, 40), "three-dimensional"),
            ((40,), "one-dimensional"),
        ],
        ids=["larger", "smaller", "3-D", "1-D"],
    )
    def test_a_stack_that_is_not_the_dataset_grid_is_refused(self, shape, label):
        """A pre-read stack whose shape is not the carrier's grid raises.

        Args:
            shape: The shape of the arrays handed in.
            label: What is wrong with it, for the failure message.

        Test scenario:
            Round 2 H1. The array form took the field's bounds from `domain.shape` while
            positions came from the dataset's geotransform, so a mismatched stack described
            a different grid with no signal: an (80, 80) stack traced to x=79500 on a raster
            ending at 40000, and a (20, 20) stack returned an empty collection
            indistinguishable from "nothing traced". The 3-D case is one dropped index away
            from the documented `read_array()[step, level]` workflow and died on
            "too many values to unpack".
        """
        stack = [np.full(shape, 10.0), np.full(shape, 10.0)]
        # Only `trace_particles` may raise inside the block: the carrier and the seed frame
        # are built first, so a failure in either cannot be mistaken for the refusal under
        # test (python:S5778).
        engine = self._carrier().vector
        seeds = _seed(2000.0, 20000.0, 32633)
        with pytest.raises(
            ValueError, match="does not match the dataset grid"
        ) as excinfo:
            engine.trace_particles(
                u_bands=stack,
                v_bands=[np.zeros(shape), np.zeros(shape)],
                times=[0.0, 3600.0],
                seeds=seeds,
                duration=3600.0,
            )
        assert "(40, 40)" in str(excinfo.value), (
            f"the error must name the grid the dataset declares; got {excinfo.value}"
        )
        assert "step 0" in str(excinfo.value), (
            f"the error must name which step is wrong ({label}); got {excinfo.value}"
        )


class TestTraceParticlesEpochTimes:
    """Tests that an absolute time origin does not change the result."""

    # 18,000 integration steps run twice (relative origin and epoch origin) take ~40s, against
    # the `--timeout=60 --timeout-method=thread` the seven wheel-test invocations in
    # bundle-pypi-wheels.yml impose. That method kills the worker rather than failing the test,
    # so an overrun surfaces as `worker 'gwN' crashed` -- it took out musl x86_64 3.13 on two of
    # four consecutive main runs while the other nine legs passed. Each of those seven
    # invocations pairs its timeout with `-m "... not slow ..."`, so this marker deselects the
    # test exactly where the budget is 1.5x its runtime; everywhere else the project default of
    # 300s applies (pyproject.toml), which is 7.5x, and the test still runs on every PR.
    @pytest.mark.slow
    def test_an_epoch_origin_traces_the_same_path_as_a_relative_one(self):
        """`times` on a 2026 epoch gives the same path as the same span at zero.

        Test scenario:
            Round 2 M1. `covered_tolerance` scaled with the time SPAN, while the rounding of
            `moment = moment + seconds_per_step` scales with the MAGNITUDE of `moment`. On a
            CF epoch -- which is what this repo's own fixtures carry, `seconds since
            1970-01-01` -- the accumulated moment drifted +8.6e-4 s against a 3.6e-6 s
            allowance, so `reach` refused the final step: 18000 vertices ending at 3599.8 s
            and 35,997 m, against 18001 ending at 3600.0 s and 36,000 m. The drift is
            systematic, not a knife-edge, so it dropped the last step every time.
            The 300 steps traced here are enough: the last one ended at 59.8 s instead of 60.
        """
        shape = (40, 40)
        arr = np.stack(
            [
                np.full(shape, 10.0),
                np.full(shape, 10.0),
                np.zeros(shape),
                np.zeros(shape),
            ]
        )
        epoch = 1766003600.0 - 3600.0
        runs = {}
        for label, start in (("relative", 0.0), ("epoch", epoch)):
            flow = Dataset.from_array(
                arr=arr,
                geo_ref=GeoReference(
                    top_left_corner=(0.0, 40000.0), cell_size=1000.0, epsg=32633
                ),
                no_data_value=-9999.0,
            )
            out = flow.vector.trace_particles(
                u_bands=[0, 1],
                v_bands=[2, 3],
                times=[start, start + 60.0],
                seeds=_seed(1000.0, 20000.0, 32633),
                duration=60.0,
                step=0.2,
            )
            coords = np.asarray(out.geometry.iloc[0].coords)
            # `timestamps` counts from the start of the trace, not from `times[0]`.
            runs[label] = (
                len(coords),
                out["timestamps"].iloc[0][-1],
                coords[-1, 0] - coords[0, 0],
            )
        assert runs["epoch"] == runs["relative"], (
            f"an absolute time origin must not change the path: relative gave "
            f"{runs['relative']}, epoch gave {runs['epoch']}"
        )
        assert runs["epoch"][1] == pytest.approx(60.0, abs=1e-6), (
            f"the last vertex must land on `duration`; got {runs['epoch'][1]}"
        )
