"""Tests for `Dataset.vector.trace_streamlines`, the u/v field tracer of #1894."""

from __future__ import annotations

import numpy as np
import pytest
from geopandas import GeoDataFrame
from osgeo import gdal
from pyproj import CRS
from shapely.geometry import LineString, Point

from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset.engines._validate import world_to_pixel
from pyramids.dataset.engines.vectorize import (
    _sample_bilinear,
    _world_to_fractional_cell,
)
from pyramids.feature import FeatureCollection

# Core dependencies only (numpy, geopandas, shapely, osgeo), so this module belongs in
# the bare-wheel gate, which selects positively with -m "core and not vfs and not live".
pytestmark = pytest.mark.core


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


class TestTraceStreamlinesValidation:
    """Tests for the arguments `trace_streamlines` refuses."""

    @pytest.fixture
    def field(self):
        """A small uniform eastward field in a metre CRS."""
        return _uniform_field(
            10.0,
            0.0,
            epsg=32633,
            top_left=(0.0, 20000.0),
            cell_size=1000.0,
            shape=(20, 20),
        )

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"duration": 0.0}, "duration must be positive"),
            ({"duration": -1.0}, "duration must be positive"),
            ({"duration": 60.0, "step": 0.0}, "step must be positive"),
            ({"duration": 60.0, "step": -5.0}, "step must be positive"),
            ({"duration": 60.0, "seeds": 0}, "seeds must be a positive count"),
            ({"duration": 60.0, "seeds": -3}, "seeds must be a positive count"),
        ],
    )
    def test_a_non_positive_argument_is_refused(self, field, kwargs, message):
        """Zero and negative durations, steps and seed counts raise `ValueError`.

        Args:
            field: The uniform-field fixture.
            kwargs: The call arguments under test.
            message: The fragment the error must name.

        Test scenario:
            Each of these would otherwise produce an empty or non-terminating integration,
            so the method refuses them before reading a band.
        """
        with pytest.raises(ValueError, match=message) as excinfo:
            field.vector.trace_streamlines(**kwargs)
        assert message in str(excinfo.value), f"unexpected message: {excinfo.value}"

    @pytest.mark.parametrize("band_kwarg", ["u_band", "v_band"])
    def test_a_band_outside_the_raster_is_refused(self, field, band_kwarg):
        """A `u_band` or `v_band` beyond the raster's bands raises `ValueError`.

        Args:
            field: The uniform-field fixture.
            band_kwarg: Which of the two band arguments to push out of range.

        Test scenario:
            The field has two bands, so index 5 is out of range on either argument, and the
            error names the argument the caller actually passed.
        """
        with pytest.raises(ValueError, match="out of range") as excinfo:
            field.vector.trace_streamlines(duration=60.0, **{band_kwarg: 5})
        assert band_kwarg in str(excinfo.value), (
            f"the error should name {band_kwarg}, got: {excinfo.value}"
        )

    def test_a_dataset_without_a_crs_is_refused(self):
        """A raster carrying no projection raises `ValueError`.

        Test scenario:
            Metres per second cannot be turned into ground movement without knowing the
            units, so a projectionless raster is refused rather than silently treated as
            metres. Built through a bare GDAL MEM raster, which is the only way to get a
            `Dataset` whose `crs` is empty -- a `GeoReference` with no `epsg` still
            defaults to WGS84.
        """
        raster = gdal.GetDriverByName("MEM").Create("", 5, 5, 2, gdal.GDT_Float64)
        raster.SetGeoTransform((0.0, 1.0, 0.0, 5.0, 0.0, -1.0))
        for band in (1, 2):
            raster.GetRasterBand(band).WriteArray(
                np.full((5, 5), 10.0 if band == 1 else 0.0)
            )
            raster.GetRasterBand(band).SetNoDataValue(-9999.0)

        engine = Dataset(raster).vector
        with pytest.raises(ValueError, match="needs a CRS") as excinfo:
            engine.trace_streamlines(duration=60.0)
        assert "declares none" in str(excinfo.value), (
            f"unexpected message: {excinfo.value}"
        )

    def test_an_all_no_data_pair_is_refused(self):
        """A u/v pair that is no-data everywhere raises `ValueError`.

        Test scenario:
            There is no cell to seed from and nothing to interpolate, so the method says so
            instead of returning an empty collection that looks like a traced result.
        """
        ds = _uniform_field(
            -9999.0,
            -9999.0,
            epsg=32633,
            top_left=(0.0, 20000.0),
            cell_size=1000.0,
            shape=(20, 20),
        )
        with pytest.raises(ValueError, match="nothing to trace") as excinfo:
            ds.vector.trace_streamlines(duration=60.0)
        assert "no-data" in str(excinfo.value), f"unexpected message: {excinfo.value}"

    @pytest.mark.parametrize(
        "frame",
        [
            GeoDataFrame(geometry=[], crs="EPSG:32633"),
            GeoDataFrame(
                geometry=[LineString([(0.0, 0.0), (1.0, 1.0)])], crs="EPSG:32633"
            ),
        ],
        ids=["empty", "lines-not-points"],
    )
    def test_a_seeds_frame_without_points_is_refused(self, field, frame):
        """An empty seeds frame, or one holding lines, raises `ValueError`.

        Args:
            field: The uniform-field fixture.
            frame: The unusable seeds frame under test.

        Test scenario:
            `seeds` is either a count or point geometry; anything else cannot say where a
            parcel starts.
        """
        with pytest.raises(ValueError, match="point geometries") as excinfo:
            field.vector.trace_streamlines(seeds=frame, duration=60.0)
        assert "positive count" in str(excinfo.value), (
            f"unexpected message: {excinfo.value}"
        )


class TestTraceStreamlinesEdgeCases:
    """Tests for the paths that produce no line, or no movement."""

    def test_a_seed_outside_the_raster_yields_no_path(self):
        """A seed whose stencil is already invalid is dropped, leaving an empty result.

        Test scenario:
            A path needs at least two vertices to be a line; a parcel that cannot take its
            first step has only its start, so it is dropped rather than emitted as a
            degenerate one-point geometry.
        """
        ds = _uniform_field(
            10.0,
            0.0,
            epsg=32633,
            top_left=(0.0, 20000.0),
            cell_size=1000.0,
            shape=(20, 20),
        )
        out = ds.vector.trace_streamlines(
            seeds=_seed(-5000.0, -5000.0, 32633), duration=600.0
        )
        assert len(out) == 0, (
            f"a seed outside the raster must yield no path, got {len(out)}"
        )
        assert isinstance(out, FeatureCollection), (
            f"still a FeatureCollection, got {type(out)}"
        )

    def test_a_motionless_field_still_returns_a_path(self):
        """A field that is zero everywhere takes the whole duration as one step.

        Test scenario:
            The default step divides half a cell by the fastest speed, which is undefined
            when nothing moves. That branch falls back to a single step over the whole
            duration, so the parcel stays where it started.
        """
        ds = _uniform_field(
            0.0,
            0.0,
            epsg=32633,
            top_left=(0.0, 20000.0),
            cell_size=1000.0,
            shape=(20, 20),
        )
        out = ds.vector.trace_streamlines(
            seeds=_seed(5000.0, 15000.0, 32633), duration=600.0
        )
        coords = np.asarray(out.geometry.iloc[0].coords)
        assert len(coords) == 2, (
            f"one step over the whole duration gives 2 vertices, got {len(coords)}"
        )
        assert coords[0] == pytest.approx(coords[1]), (
            f"a still field must not move the parcel: {coords}"
        )
        assert list(out["timestamps"].iloc[0]) == [0.0, 600.0], (
            f"the single step must span the duration, got {list(out['timestamps'].iloc[0])}"
        )

    def test_an_explicit_step_sets_the_vertex_spacing(self):
        """Passing `step` fixes how many vertices a path carries.

        Test scenario:
            3600 s at a 600 s step is six steps, so a path that stays inside has seven
            vertices and the timestamps advance by exactly 600 s.
        """
        ds = _uniform_field(
            1.0,
            0.0,
            epsg=32633,
            top_left=(0.0, 40000.0),
            cell_size=1000.0,
            shape=(40, 40),
        )
        out = ds.vector.trace_streamlines(
            seeds=_seed(5000.0, 20000.0, 32633), duration=3600.0, step=600.0
        )
        times = list(out["timestamps"].iloc[0])
        assert times == [0.0, 600.0, 1200.0, 1800.0, 2400.0, 3000.0, 3600.0], (
            f"expected seven vertices 600 s apart, got {times}"
        )


class TestSampleBilinear:
    """Tests for the `_sample_bilinear` helper."""

    def test_it_interpolates_between_cell_centres(self):
        """Halfway between two cell centres returns the mean of their values.

        Test scenario:
            A field whose value equals its column index is linear, so the reading at a
            half-cell offset is the midpoint of the two neighbouring centres.
        """
        field = np.tile(np.arange(4, dtype="float64"), (4, 1))
        domain = np.ones((4, 4), dtype=bool)
        values, _, usable = _sample_bilinear(
            (field, field), domain, np.array([1.0]), np.array([1.5])
        )
        assert usable.all(), (
            "a stencil wholly inside a full-domain raster must be usable"
        )
        assert values[0] == pytest.approx(1.5), (
            f"expected the midpoint 1.5, got {values[0]}"
        )

    @pytest.mark.parametrize(
        "row, col, reason",
        [
            (-0.5, 1.0, "above the top edge"),
            (1.0, 3.5, "past the right edge"),
            (9.0, 1.0, "below the bottom edge"),
        ],
    )
    def test_it_reports_a_stencil_outside_the_raster(self, row, col, reason):
        """A position off the grid is reported unusable, whatever value comes back.

        Args:
            row: Fractional row position.
            col: Fractional column position.
            reason: Which edge the position falls outside.

        Test scenario:
            Out-of-range indices are clamped before the arithmetic, so the returned values
            are meaningless by design -- the contract is that a caller reads the mask, and
            this pins that the mask is False ({reason}).
        """
        domain = np.ones((4, 4), dtype=bool)
        field = np.zeros((4, 4), dtype="float64")
        _, _, usable = _sample_bilinear(
            (field, field), domain, np.array([row]), np.array([col])
        )
        assert not usable.any(), f"a stencil {reason} must be reported unusable"

    def test_it_reports_a_stencil_touching_no_data(self):
        """A stencil with any no-data corner is unusable, even inside the raster.

        Test scenario:
            Bilinear interpolation reads four cells, so one gap among them taints the
            reading -- this is what stops a path one cell short of a barrier rather than
            interpolating across it.
        """
        domain = np.ones((4, 4), dtype=bool)
        domain[1, 2] = False
        field = np.zeros((4, 4), dtype="float64")
        _, _, usable = _sample_bilinear(
            (field, field), domain, np.array([1.0]), np.array([1.5])
        )
        assert not usable.any(), (
            "a stencil covering a no-data cell must be reported unusable"
        )


def _packed_field(u: float, v: float, *, scale: float, no_data: int, shape=(20, 20)):
    """A two-band int16 raster carrying scale-packed u/v, written through GDAL."""
    rows, cols = shape
    raster = gdal.GetDriverByName("MEM").Create("", cols, rows, 2, gdal.GDT_Int16)
    raster.SetGeoTransform((0.0, 1000.0, 0.0, rows * 1000.0, 0.0, -1000.0))
    raster.SetProjection(CRS.from_epsg(32633).to_wkt())
    for index, value in enumerate((u, v), start=1):
        band = raster.GetRasterBand(index)
        band.WriteArray(np.full((rows, cols), round(value / scale)).astype("int16"))
        band.SetNoDataValue(no_data)
        band.SetScale(scale)
    return raster


class TestTraceStreamlinesPackedBands:
    """Tests that the no-data domain is judged where the sentinel actually lives."""

    def test_a_packed_no_data_column_still_stops_a_path(self):
        """A gap in a scale-packed band ends a path instead of being read as data.

        Test scenario:
            Round 1 H1. `read_array` answers in physical units but `no_data_value` is a
            stored value, so comparing them matches nothing on a packed band: a `-9999`
            sentinel at `scale=0.01` reads back as `-99.99` and every gap cell is promoted
            to a real -99.99 m/s measurement. The path must stop at the barrier.
        """
        raster = _packed_field(10.0, 0.0, scale=0.01, no_data=-9999)
        raster.GetRasterBand(1).WriteArray(
            np.full((20, 1), -9999, dtype="int16"), xoff=12, yoff=0
        )
        out = Dataset(raster).vector.trace_streamlines(
            seeds=_seed(2000.0, 10000.0, 32633), duration=86400.0
        )
        xs = np.asarray(out.geometry.iloc[0].coords)[:, 0]
        assert xs.max() <= 12000.0, (
            f"the packed gap at x=12000 must stop the path, reached {xs.max()}"
        )
        # `xs.max()` alone passes for the wrong reason: with the gap in-domain the parcel
        # stalls just short of the barrier in a blended 10 / -99.99 m/s velocity instead of
        # ending there. These two pin the cause rather than the symptom -- the sentinel must
        # not reach `fastest` (which collapsed the step to 50 m) and the path must terminate
        # rather than creep (it emitted 17,280 vertices before the fix).
        assert float(np.diff(xs)[0]) == pytest.approx(500.0), (
            f"the step must come from the real 10 m/s max, not the -99.99 sentinel; "
            f"first spacing {np.diff(xs)[0]}"
        )
        assert len(xs) < 100, (
            f"a terminated path must not creep; got {len(xs)} vertices"
        )

    def test_an_all_no_data_packed_pair_is_refused(self):
        """A packed raster that is sentinel everywhere raises, as the contract says.

        Test scenario:
            Round 1 H1. The documented `ValueError` for an all-no-data pair was simply
            false for a packed band: every cell unpacked to -99.99, so the domain looked
            full and paths were traced through a raster holding no measurement at all.
        """
        raster = _packed_field(10.0, 0.0, scale=0.01, no_data=-9999)
        for index in (1, 2):
            raster.GetRasterBand(index).WriteArray(
                np.full((20, 20), -9999, dtype="int16")
            )
        engine = Dataset(raster).vector
        with pytest.raises(ValueError, match="nothing to trace") as excinfo:
            engine.trace_streamlines(duration=60.0)
        assert "no-data" in str(excinfo.value), f"unexpected message: {excinfo.value}"


class TestTraceStreamlinesSeedCrs:
    """Tests that a seeds frame is read in the CRS it declares."""

    def test_seeds_in_another_crs_are_reprojected(self):
        """A seed declared in a different CRS lands where it actually is.

        Test scenario:
            Round 1 H2, the same defect `tests/dataset/engines/test_sample_points_crs.py`
            records for `sample`. The policy `_resolve_points_crs` implements is to adopt
            the features' declared CRS and reproject into the raster's. Before the fix the
            frame's CRS was discarded and the numbers were read as if they were already the
            raster's, putting the path hundreds of kilometres from the seed.
        """
        ds = _uniform_field(
            10.0, 0.0, epsg=32633, top_left=(400000.0, 6700000.0), cell_size=1000.0
        )
        here = Point(410000.0, 6680000.0)
        elsewhere = (
            GeoDataFrame(geometry=[here], crs="EPSG:32633")
            .to_crs("EPSG:4326")
            .geometry.iloc[0]
        )
        out = ds.vector.trace_streamlines(
            seeds=GeoDataFrame(geometry=[elsewhere], crs="EPSG:4326"), duration=600.0
        )
        assert len(out) == 1, (
            f"the reprojected seed must fall inside the raster, got {len(out)}"
        )
        start = out.geometry.iloc[0].coords[0]
        assert start[0] == pytest.approx(here.x, abs=1.0), (
            f"the path must start where the seed really is: {start[0]} vs {here.x}"
        )
        assert start[1] == pytest.approx(here.y, abs=1.0), (
            f"the path must start where the seed really is: {start[1]} vs {here.y}"
        )

    def test_a_crs_less_seeds_frame_is_taken_as_the_rasters(self):
        """A frame declaring no CRS is read in the raster's own, unchanged.

        Test scenario:
            Round 1 H2. `_resolve_points_crs` leaves a CRS-less frame alone, so the numbers
            are taken at face value -- the behaviour callers relied on before.
        """
        ds = _uniform_field(
            10.0, 0.0, epsg=32633, top_left=(400000.0, 6700000.0), cell_size=1000.0
        )
        out = ds.vector.trace_streamlines(
            seeds=GeoDataFrame(geometry=[Point(410000.0, 6680000.0)]), duration=600.0
        )
        start = out.geometry.iloc[0].coords[0]
        assert start[0] == pytest.approx(410000.0, abs=1e-6), (
            f"a CRS-less frame must be read as-is, got {start[0]}"
        )


class TestTraceStreamlinesRotatedGrid:
    """Tests that a rotated geotransform is inverted, not divided through."""

    def test_a_rotated_grid_samples_the_cells_the_shared_inverse_names(self):
        """On a sheared grid the tracer reads the cell `world_to_pixel` names.

        Test scenario:
            Round 1 M1. Dividing by `gt[1]`/`gt[5]` ignores the `gt[2]`/`gt[4]` rotation
            terms, so a rotated raster was sampled about eight rows away from the right
            cell. Rotated grids are a tested invariant across this repo, not a corner
            case. The oracle is `world_to_pixel`, the shared affine inverse that
            `_validate` exposes and `sample` uses.
        """
        angle = np.radians(30.0)
        cell = 1000.0
        geo = (
            0.0,
            cell * np.cos(angle),
            -cell * np.sin(angle),
            30000.0,
            -cell * np.sin(angle),
            -cell * np.cos(angle),
        )
        arr = np.stack([np.full((30, 30), 10.0), np.zeros((30, 30))])
        ds = Dataset.from_array(
            arr=arr, geo_ref=GeoReference(geo=geo, epsg=32633), no_data_value=-9999.0
        )
        probe_x, probe_y = 10000.0, 20000.0
        expected_col, expected_row = world_to_pixel(ds.geotransform, probe_x, probe_y)
        cols_f, rows_f = _world_to_fractional_cell(
            ds.geotransform, np.array([probe_x]), np.array([probe_y])
        )
        assert cols_f[0] == pytest.approx(expected_col - 0.5, abs=1e-6), (
            f"column must match the shared inverse: {cols_f[0]} vs {expected_col - 0.5}"
        )
        assert rows_f[0] == pytest.approx(expected_row - 0.5, abs=1e-6), (
            f"row must match the shared inverse: {rows_f[0]} vs {expected_row - 0.5}"
        )

    def test_random_seeds_land_on_data_cells_of_a_rotated_grid(self):
        """Every random seed on a rotated grid starts inside the raster.

        Test scenario:
            Round 2 H1. Round 1's M1 fix corrected the affine *inverse* -- how the field is
            read -- and left the *forward* map that places random seeds still dividing by
            `gt[1]`/`gt[5]`. Cell (10, 10) was placed where `world_to_pixel` resolves to
            pixel (12.4, 3.3), so seeds drawn from data cells landed outside the raster and
            were dropped: 29 paths from 50 seeds, silently.

            This test is END-TO-END on purpose. The sibling above exercises
            `_world_to_fractional_cell` in isolation, which is exactly why a defect in the
            other direction survived a whole review round.
        """
        angle = np.radians(30.0)
        cell = 1000.0
        geo = (
            0.0,
            cell * np.cos(angle),
            -cell * np.sin(angle),
            30000.0,
            -cell * np.sin(angle),
            -cell * np.cos(angle),
        )
        arr = np.stack([np.full((30, 30), 10.0), np.zeros((30, 30))])
        ds = Dataset.from_array(
            arr=arr, geo_ref=GeoReference(geo=geo, epsg=32633), no_data_value=-9999.0
        )
        out = ds.vector.trace_streamlines(seeds=30, duration=600.0, rng=0)
        starts = np.asarray([path.coords[0] for path in out.geometry])
        cols_f, rows_f = _world_to_fractional_cell(
            ds.geotransform, starts[:, 0], starts[:, 1]
        )
        assert np.allclose(rows_f, np.round(rows_f), atol=1e-9), (
            f"each path must start at a cell centre of the rotated grid, rows {rows_f[:4]}"
        )
        assert np.allclose(cols_f, np.round(cols_f), atol=1e-9), (
            f"each path must start at a cell centre of the rotated grid, cols {cols_f[:4]}"
        )
        # 6 of the 30 drawn cells sit on the outermost row or column, which cannot carry a
        # full 2x2 stencil, so they trace nothing by design. Before the fix 15 were lost --
        # seeds placed by the rotation-blind forward map landed outside the raster.
        assert len(out) == 24, (
            f"expected the 24 interior seeds to trace, got {len(out)}"
        )


class TestTraceStreamlinesNaN:
    """Tests that NaN inside a float band's declared domain is treated as a gap."""

    def test_a_nan_cell_does_not_crash_the_default_step(self):
        """A NaN inside the domain is a gap, not a crash.

        Test scenario:
            Round 1 M2. `is_no_data` compares a non-NaN sentinel with `np.isclose`, which
            never matches NaN, so a float band holding NaN with a `-9999` sentinel keeps
            those cells inside the domain. `fastest` then became NaN and
            `int(np.ceil(duration / NaN))` raised `ValueError: cannot convert float NaN to
            integer` -- a message naming nothing the caller can act on, from a line the
            `Raises` contract does not mention. The histogram and `to_image` both fold
            `~np.isnan` into their masks for exactly this reason.
        """
        ds = _uniform_field(
            10.0,
            0.0,
            epsg=32633,
            top_left=(0.0, 20000.0),
            cell_size=1000.0,
            shape=(20, 20),
        )
        arr = ds.io.read_array()
        arr[0, 10, 10] = np.nan
        with_nan = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 20000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )
        out = with_nan.vector.trace_streamlines(
            seeds=_seed(2000.0, 10000.0, 32633), duration=600.0
        )
        assert len(out) == 1, (
            f"a NaN cell must not stop the whole trace, got {len(out)}"
        )
        spacing = float(np.diff(np.asarray(out.geometry.iloc[0].coords)[:, 0])[0])
        assert spacing == pytest.approx(500.0), (
            f"NaN must not poison the default step; first spacing {spacing}"
        )

    def test_a_nan_barrier_terminates_a_path(self):
        """A column of NaN ends a path the way a sentinel column does.

        Test scenario:
            Round 1 M2. Once NaN is part of the domain mask, a NaN gap terminates a path
            for the documented reason instead of silently stopping it one cell early with
            a bare `RuntimeWarning: invalid value encountered in cast`.
        """
        ds = _uniform_field(
            10.0,
            0.0,
            epsg=32633,
            top_left=(0.0, 20000.0),
            cell_size=1000.0,
            shape=(20, 20),
        )
        arr = ds.io.read_array()
        arr[0, :, 10] = np.nan
        with_nan = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 20000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )
        out = with_nan.vector.trace_streamlines(
            seeds=_seed(2000.0, 10000.0, 32633), duration=86400.0
        )
        xs = np.asarray(out.geometry.iloc[0].coords)[:, 0]
        assert xs.max() <= 10000.0, (
            f"the NaN barrier at x=10000 must stop the path, got {xs.max()}"
        )

    @pytest.mark.parametrize("value", [np.inf, -np.inf], ids=["posinf", "neginf"])
    def test_an_inf_cell_is_a_gap_too(self, value):
        """An infinite cell of either sign is excluded from the domain, like a NaN.

        Test scenario:
            Round 2 M1. `~np.isnan` admits `inf`, so an infinite cell stayed in the domain,
            `fastest` became `inf`, the requested step became `0.0`, and the step count
            divided by zero -- the same defect shape, from the same line, that round 1's M2
            was filed for. `_sample_bilinear` already used `np.isfinite` for positions, so
            the method had drawn this distinction correctly one level down.

        Args:
            value: The non-finite value to plant, positive or negative infinity. Coverage
                cannot distinguish these -- `np.isfinite` is vectorised, not a branch -- so
                both signs are asserted explicitly.
        """
        ds = _uniform_field(
            10.0,
            0.0,
            epsg=32633,
            top_left=(0.0, 20000.0),
            cell_size=1000.0,
            shape=(20, 20),
        )
        arr = ds.io.read_array()
        arr[0, 10, 10] = value
        with_inf = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 20000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )
        out = with_inf.vector.trace_streamlines(
            seeds=_seed(2000.0, 10000.0, 32633), duration=600.0
        )
        assert len(out) == 1, (
            f"an inf cell must not sink the whole trace, got {len(out)}"
        )
        spacing = float(np.diff(np.asarray(out.geometry.iloc[0].coords)[:, 0])[0])
        assert spacing == pytest.approx(500.0), (
            f"inf must not reach `fastest`; first spacing {spacing}"
        )


class TestTraceStreamlinesStepBound:
    """Tests that a single fast cell cannot make the step count unbounded."""

    def test_a_single_fast_cell_does_not_explode_the_vertex_count(self, monkeypatch):
        """One outlier cell must not multiply every path's vertex count.

        Test scenario:
            Round 1 M3. The default step is half a cell divided by the *global* maximum
            speed, so a QC spike sets the step for the whole field: a 50x50 raster of
            1 m/s with one 500 m/s cell produced 49,001 vertices per path over a day, for
            parcels that only ever move at 1 m/s. The cap keeps the step count bounded and
            says so rather than silently returning ten million coordinates.
        """
        monkeypatch.setattr("pyramids.dataset.engines.vectorize._MAX_STEPS", 200)
        arr = np.stack([np.full((50, 50), 1.0), np.zeros((50, 50))])
        arr[0, 25, 25] = 500.0
        ds = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 50000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )
        out = ds.vector.trace_streamlines(
            seeds=_seed(2000.0, 25000.0, 32633), duration=86400.0
        )
        vertices = len(out.geometry.iloc[0].coords)
        assert vertices <= 201, (
            f"the step count must stay bounded, got {vertices} vertices"
        )

    def test_an_explicit_step_is_still_honoured_past_the_cap(self):
        """A caller who names a step gets it, cap or no cap.

        Test scenario:
            Round 1 M3. The cap guards the *default* step, which the method chooses. An
            explicit `step` is the caller's own decision and is refused loudly if it would
            exceed the cap rather than being silently coarsened.
        """
        ds = _uniform_field(
            1.0,
            0.0,
            epsg=32633,
            top_left=(0.0, 50000.0),
            cell_size=1000.0,
            shape=(50, 50),
        )
        engine = ds.vector
        seed = _seed(2000.0, 25000.0, 32633)
        with pytest.raises(ValueError, match="would need") as excinfo:
            engine.trace_streamlines(seeds=seed, duration=86400.0, step=0.5)
        assert "step" in str(excinfo.value), f"unexpected message: {excinfo.value}"


class TestTraceStreamlinesProjectedUnits:
    """Tests the documented grid-unit semantics on a projected CRS."""

    def test_components_are_applied_in_grid_units_not_ground_metres(self):
        """On a projected CRS the components move the parcel in grid units.

        Test scenario:
            Round 1 M4. A projected CRS's grid unit is not a ground metre: at 60 N the
            point scale factor is 0.9997 for EPSG:32633 and 1.9950 for EPSG:3857, so the
            same 10 m/s field covers different ground distances in each. This method
            applies the components in grid units and documents that.

            Do NOT "fix" this by scaling with the point scale factor: #1894's own
            definition of done asserts 36,000 m +/- 1 m in EPSG:32633, and the corrected
            figure there is 35,989 grid units, which fails that tolerance. The issue pins
            grid units, so this test pins them too.
        """
        displacement = {}
        for epsg, origin in ((32633, (400000.0, 6700000.0)), (3857, (0.0, 8500000.0))):
            ds = _uniform_field(10.0, 0.0, epsg=epsg, top_left=origin, cell_size=1000.0)
            start_x = origin[0] + 10000.0
            start_y = origin[1] - 20000.0
            out = ds.vector.trace_streamlines(
                seeds=_seed(start_x, start_y, epsg), duration=3600.0
            )
            coords = out.geometry.iloc[0].coords
            displacement[epsg] = coords[-1][0] - coords[0][0]
        assert displacement[32633] == pytest.approx(36000.0, abs=1.0), (
            f"EPSG:32633 must move 36,000 grid units, got {displacement[32633]}"
        )
        assert displacement[3857] == pytest.approx(36000.0, abs=1.0), (
            f"EPSG:3857 must move the same 36,000 grid units, got {displacement[3857]}"
        )


class TestTraceStreamlinesSmallRasters:
    """Tests the refusal of a raster too small for a bilinear stencil."""

    @pytest.mark.parametrize(
        "shape", [(1, 20), (20, 1), (1, 1)], ids=["one-row", "one-col", "one-cell"]
    )
    def test_a_raster_smaller_than_two_by_two_is_refused(self, shape):
        """A raster without a 2x2 stencil raises `ValueError`, not `IndexError`.

        Args:
            shape: The degenerate raster shape under test.

        Test scenario:
            Round 1 L1. The `max(rows - 2, 0)` clamp was written for this and did not
            achieve it: `row_0` was clamped to 0 but the stencil still read `row_0 + 1`,
            so a 1x20 field raised a bare `IndexError: index 1 is out of bounds for axis
            0 with size 1` -- numpy internals rather than the `ValueError` the `Raises`
            contract leads a caller to expect.
        """
        arr = np.stack([np.full(shape, 10.0), np.zeros(shape)])
        ds = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, shape[0] * 1000.0), cell_size=1000.0, epsg=32633
            ),
            no_data_value=-9999.0,
        )
        with pytest.raises(ValueError, match="2x2 stencil") as excinfo:
            ds.vector.trace_streamlines(duration=60.0)
        assert f"{shape[0]}x{shape[1]}" in str(excinfo.value), (
            f"the error should name the shape, got: {excinfo.value}"
        )

    def test_a_numpy_integer_seed_count_is_accepted(self):
        """`seeds` accepts a numpy integer, not only a Python `int`.

        Test scenario:
            Round 1 N1. `isinstance(seeds, int)` is False for `np.int64`, so a count that
            came out of numpy fell through to the frame branch and raised the
            point-geometry error instead of seeding.
        """
        ds = _uniform_field(
            10.0,
            0.0,
            epsg=32633,
            top_left=(0.0, 20000.0),
            cell_size=1000.0,
            shape=(20, 20),
        )
        out = ds.vector.trace_streamlines(seeds=np.int64(5), duration=600.0, rng=0)
        assert len(out) > 0, "a numpy integer count must seed paths"
        assert (out.geometry.geom_type == "LineString").all(), (
            "every path is a LineString"
        )


class TestTraceStreamlinesAnisotropicCells:
    """Tests the default step on a grid whose cells are not square."""

    def test_a_tall_thin_field_still_traces(self):
        """A 1000 m x 10 m grid with a northward field traces rather than returning empty.

        Test scenario:
            Round 2 H2. The default step took half a cell from `abs(cell_x)` alone, so on
            a grid 100x wider than it is tall the step moved a parcel 500 m -- 50 rows --
            on its first attempt. Every parcel left the 400 m-tall raster immediately and
            was dropped for having one vertex, and the whole call returned an empty
            collection with no error. `GeoTransform.cell_size`'s own docstring warns that
            the scalar "reports the x term alone"; this took that scalar and made a
            physical claim on it.
        """
        arr = np.stack([np.zeros((40, 40)), np.full((40, 40), 10.0)])
        ds = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(geo=(0.0, 1000.0, 0.0, 400.0, 0.0, -10.0), epsg=32633),
            no_data_value=-9999.0,
        )
        out = ds.vector.trace_streamlines(
            seeds=_seed(20000.0, 200.0, 32633), duration=3600.0
        )
        assert len(out) == 1, f"a tall thin grid must still trace, got {len(out)} paths"
        ys = np.asarray(out.geometry.iloc[0].coords)[:, 1]
        assert len(ys) >= 3, (
            f"the path needs more than a single step, got {len(ys)} vertices"
        )
        assert float(np.diff(ys)[0]) == pytest.approx(5.0, abs=1e-6), (
            f"the step must be half the SHORTER cell extent (5 m), got {np.diff(ys)[0]}"
        )


class TestTraceStreamlinesSingularTransform:
    """Tests that a non-invertible geotransform is refused, not worked around."""

    def test_a_singular_geotransform_raises(self):
        """A geotransform with a zero determinant raises the shared `ValueError`.

        Test scenario:
            Round 2 M2. `_world_to_fractional_cell` re-derived `GeoTransform.invert` and
            dropped its `determinant == 0` guard, so a singular transform produced four
            `RuntimeWarning`s and an empty collection instead of saying what was wrong.
            `GeoReference(geo=...)` accepts such a transform, so the path is reachable
            through the public API.
        """
        arr = np.stack([np.full((20, 20), 10.0), np.zeros((20, 20))])
        ds = Dataset.from_array(
            arr=arr,
            geo_ref=GeoReference(geo=(0.0, 1.0, 1.0, 0.0, 1.0, 1.0), epsg=32633),
            no_data_value=-9999.0,
        )
        with pytest.raises(ValueError, match="not invertible") as excinfo:
            ds.vector.trace_streamlines(seeds=5, duration=60.0, rng=0)
        assert "geotransform" in str(excinfo.value), (
            f"unexpected message: {excinfo.value}"
        )
