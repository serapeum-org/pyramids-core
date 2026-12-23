"""Tests for `Dataset.vector.trace_particles`, the unsteady flow tracer of #1909."""

from __future__ import annotations

import numpy as np
import pytest
from geopandas import GeoDataFrame
from shapely.geometry import Point

from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset.engines.vectorize import _align_staggered
from pyramids.feature import FeatureCollection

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
        assert xs.min() < -170.0, (
            f"an eastward path must reappear west of the date line, min longitude {xs.min()}"
        )
        assert xs.max() <= 180.0, f"no vertex may sit outside the grid, max {xs.max()}"
