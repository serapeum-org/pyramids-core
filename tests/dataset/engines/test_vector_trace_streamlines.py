"""Tests for `Dataset.vector.trace_streamlines`, the u/v field tracer of #1894."""

from __future__ import annotations

import numpy as np
import pytest
from geopandas import GeoDataFrame
from shapely.geometry import Point

from pyramids.dataset import Dataset, GeoReference
from pyramids.feature import FeatureCollection


def _uniform_field(
    u: float, v: float, *, epsg: int, top_left, cell_size: float, shape=(60, 60)
):
    """Build a two-band raster whose u and v are constant everywhere."""
    rows, cols = shape
    arr = np.stack(
        [
            np.full((rows, cols), u, dtype="float64"),
            np.full((rows, cols), v, dtype="float64"),
        ]
    )
    ref = GeoReference(top_left_corner=top_left, cell_size=cell_size, epsg=epsg)
    return Dataset.from_array(arr=arr, geo_ref=ref, no_data_value=-9999.0)


def _seed(x: float, y: float, epsg: int) -> GeoDataFrame:
    """One seed point, as the caller-supplied form of the `seeds` argument."""
    return GeoDataFrame(geometry=[Point(x, y)], crs=f"EPSG:{epsg}")


class TestTraceStreamlines:
    """Tests for the `trace_streamlines` method."""

    def test_constant_eastward_in_a_projected_crs(self):
        """A 10 m/s eastward field carries a parcel 36,000 m east in 3600 s.

        Test scenario:
            DoD item 1 of #1894: in EPSG:32633 the CRS unit is the metre, so the displacement is
            the speed times the duration with no scaling at all.
        """
        ds = _uniform_field(
            10.0, 0.0, epsg=32633, top_left=(400000.0, 6700000.0), cell_size=1000.0
        )
        out = ds.vector.trace_streamlines(
            seeds=_seed(410000.0, 6680000.0, 32633), duration=3600.0
        )
        start, end = out.geometry.iloc[0].coords[0], out.geometry.iloc[0].coords[-1]
        assert end[0] - start[0] == pytest.approx(36000.0, abs=1.0), (
            f"expected 36,000 m east, got {end[0] - start[0]}"
        )
        assert end[1] == pytest.approx(start[1], abs=1.0), (
            f"northing must not drift, got {end[1]}"
        )

    def test_constant_eastward_in_a_geographic_crs(self):
        """A 10 m/s eastward field at 60 N advances 0.645 degrees of longitude in 3600 s.

        Test scenario:
            DoD item 2 of #1894. 36,000 m at 60 N is 36000/55799 = 0.6452 degrees, because one
            degree of longitude there is 55,799 m on the WGS84 ellipsoid. Do NOT "simplify" that to
            the spherical 55,660 m, which gives 0.6468 and fails this tolerance.

            The latitude stays exactly 60 because `v` is zero and this integrator scales metres to
            degrees at the parcel's own latitude. A true geodesic launched due east would curve to
            59.998425 and fail the latitude assertion -- switching to `Geod.fwd` would break this
            test for a correct-looking reason.
        """
        ds = _uniform_field(
            10.0, 0.0, epsg=4326, top_left=(-10.0, 70.0), cell_size=0.25
        )
        out = ds.vector.trace_streamlines(seeds=_seed(0.0, 60.0, 4326), duration=3600.0)
        end = out.geometry.iloc[0].coords[-1]
        assert end[0] == pytest.approx(0.645, abs=0.001), (
            f"expected 0.645 E, got {end[0]}"
        )
        assert end[1] == pytest.approx(60.0, abs=0.001), f"expected 60 N, got {end[1]}"

    def test_solid_rotation_returns_near_its_start(self):
        """A parcel in solid-body rotation comes back within a cell after one full period.

        Test scenario:
            DoD item 3 of #1894: with u = -w*y and v = w*x the flow is a circle of period 2*pi/w,
            so after that long the path closes. This is the item that actually exercises RK4 -- a
            first-order Euler step spirals outward and fails it.
        """
        omega = 2.0 * np.pi / 3600.0
        cell, rows, cols = 100.0, 81, 81
        half = (cols // 2) * cell
        xs = np.arange(cols) * cell - half
        ys = half - np.arange(rows) * cell
        xx, yy = np.meshgrid(xs, ys)
        arr = np.stack([-omega * yy, omega * xx])
        ref = GeoReference(
            top_left_corner=(-half - cell / 2, half + cell / 2),
            cell_size=cell,
            epsg=32633,
        )
        ds = Dataset.from_array(arr=arr, geo_ref=ref, no_data_value=-9999.0)

        out = ds.vector.trace_streamlines(
            seeds=_seed(2000.0, 0.0, 32633), duration=3600.0, step=10.0
        )
        start, end = out.geometry.iloc[0].coords[0], out.geometry.iloc[0].coords[-1]
        drift = float(np.hypot(end[0] - start[0], end[1] - start[1]))
        assert drift < cell, (
            f"a closed orbit must return within one cell ({cell} m), drifted {drift}"
        )

    def test_a_no_data_column_stops_the_path(self):
        """A path stops at a no-data barrier and keeps the vertices it already had.

        Test scenario:
            DoD item 4 of #1894: a uniform eastward field with one no-data column. No vertex may
            lie east of the barrier, and the path must still carry what it traced before it.
        """
        ds = _uniform_field(
            10.0, 0.0, epsg=32633, top_left=(0.0, 60000.0), cell_size=1000.0
        )
        arr = ds.io.read_array()
        arr[:, :, 30] = -9999.0
        blocked = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 60000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )
        out = blocked.vector.trace_streamlines(
            seeds=_seed(5000.0, 30000.0, 32633), duration=86400.0
        )
        xs = np.asarray(out.geometry.iloc[0].coords)[:, 0]
        assert xs.max() <= 30000.0, (
            f"no vertex may pass the barrier at x=30000, got {xs.max()}"
        )
        assert len(xs) >= 2, (
            f"the vertices traced before the barrier must be kept, got {len(xs)}"
        )

    def test_timestamps_run_one_per_vertex_from_zero(self):
        """`timestamps` holds one increasing value per vertex, starting at zero.

        Test scenario:
            DoD item 5 of #1894, and the contract `WebMap.trips()` reads.
        """
        ds = _uniform_field(
            5.0, 5.0, epsg=32633, top_left=(0.0, 60000.0), cell_size=1000.0
        )
        out = ds.vector.trace_streamlines(
            seeds=_seed(5000.0, 5000.0, 32633), duration=1800.0
        )
        times = list(out["timestamps"].iloc[0])
        coords = list(out.geometry.iloc[0].coords)
        assert len(times) == len(coords), (
            f"{len(times)} timestamps for {len(coords)} vertices"
        )
        assert times[0] == 0.0, f"the first timestamp must be 0, got {times[0]}"
        assert all(b > a for a, b in zip(times, times[1:])), (
            f"must increase, got {times[:5]}"
        )

    def test_the_same_rng_gives_the_same_geometries(self):
        """Two calls with the same `rng` place the same seeds and trace the same paths.

        Test scenario:
            DoD item 6 of #1894: random seeding must be reproducible.
        """
        ds = _uniform_field(
            8.0, 3.0, epsg=32633, top_left=(0.0, 60000.0), cell_size=1000.0
        )
        first = ds.vector.trace_streamlines(seeds=20, duration=1800.0, rng=1)
        second = ds.vector.trace_streamlines(seeds=20, duration=1800.0, rng=1)
        assert len(first) == len(second), f"{len(first)} vs {len(second)} paths"
        assert first.geometry.geom_equals_exact(second.geometry, tolerance=0.0).all(), (
            "same rng must reproduce the same geometries"
        )

    def test_a_global_geographic_field_returns_a_feature_collection(self):
        """A global 0.75-degree field returns a `FeatureCollection` in the dataset's CRS.

        Test scenario:
            DoD item 7 of #1894 in offline form. The issue's own example is the 0.75-degree
            ERA-Interim grid; this is the same shape and CRS without the network download, which
            the test suite must not do.
        """
        rng = np.random.default_rng(0)
        arr = rng.normal(0.0, 10.0, size=(2, 241, 480))
        ref = GeoReference(geo=(-180.375, 0.75, 0.0, 90.375, 0.0, -0.75), epsg=4326)
        ds = Dataset.from_array(arr=arr, geo_ref=ref, no_data_value=-9999.0)
        out = ds.vector.trace_streamlines(seeds=50, duration=86400.0, rng=7)
        assert isinstance(out, FeatureCollection), f"got {type(out).__name__}"
        assert out.crs.to_epsg() == 4326, f"expected EPSG:4326, got {out.crs.to_epsg()}"
        assert (out.geometry.geom_type == "LineString").all(), (
            "every path must be a LineString"
        )
