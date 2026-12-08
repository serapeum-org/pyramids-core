"""`cube.analysis.extract_series(features)` -> SamplingDataset (issue #1778, B1).

The issue's motivating case: N daily rainfall rasters and a handful of gauges should give one
series per gauge, each still knowing which gauge it is. `_ColSeries` only does time *reductions*,
and the collection had no feature extraction at all.

Polygon features are **delegated** to the existing `ops/_zonal.zonal_stats` per timestep -- the
collection's own deprecated zonal alias already tells callers to loop per dataset, and
reimplementing zonal maths here would be a layering defect.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon

from pyramids.dataset.collection import DatasetCollection
from pyramids.feature import CROSS_SECTION, ZONE, FeatureCollection, SamplingDataset

STACK = "tests/data/geotiff/rhine"


@pytest.fixture(scope="module")
def cube() -> DatasetCollection:
    """The three-raster daily rainfall stack from the test data."""
    return DatasetCollection.from_files(STACK)


@pytest.fixture
def gauges(cube: DatasetCollection) -> FeatureCollection:
    """Three named points inside the stack's extent."""
    x0, y0, x1, y1 = cube.iloc(0).total_bounds
    xs = [x0 + (x1 - x0) * f for f in (0.3, 0.5, 0.7)]
    ys = [y0 + (y1 - y0) * f for f in (0.3, 0.5, 0.7)]
    collection = FeatureCollection.from_xyz(xs, ys, crs=cube.iloc(0).epsg)
    collection["name"] = ["g0", "g1", "g2"]
    return collection


@pytest.fixture
def catchments(cube: DatasetCollection) -> FeatureCollection:
    """Two named polygons covering parts of the stack's extent."""
    x0, y0, x1, y1 = cube.iloc(0).total_bounds
    mid_x = x0 + (x1 - x0) * 0.5
    frame = gpd.GeoDataFrame(
        {"name": ["west", "east"]},
        geometry=[
            Polygon([(x0, y0), (mid_x, y0), (mid_x, y1), (x0, y1)]),
            Polygon([(mid_x, y0), (x1, y0), (x1, y1), (mid_x, y1)]),
        ],
        crs=cube.iloc(0).epsg,
    )
    return FeatureCollection(frame)


class TestExtractSeriesAtPoints:
    """Point features read the pixel, one value per timestep."""

    def test_it_returns_a_sampling_dataset(self, cube, gauges):
        """The capability the collection had none of."""
        series = cube.analysis.extract_series(gauges)
        assert isinstance(series, SamplingDataset), type(series)

    def test_the_shape_is_timesteps_by_gauges(self, cube, gauges):
        """3 rasters x 3 gauges."""
        series = cube.analysis.extract_series(gauges)
        assert series["value"].shape == (len(cube), 3), series["value"].shape

    def test_the_gauge_names_survive(self, cube, gauges):
        """Identity is the whole point of the return type."""
        series = cube.analysis.extract_series(gauges)
        assert series.station_names == ["g0", "g1", "g2"], series.station_names

    def test_the_axis_is_time(self, cube, gauges):
        """A cube's leading axis is time, unlike a single Dataset's bands."""
        series = cube.analysis.extract_series(gauges)
        assert series.series_axis.name == "time", series.series_axis.name
        assert len(series.series_axis) == len(cube), len(series.series_axis)

    def test_points_become_stations(self, cube, gauges):
        """A pixel read at a point is a point sample."""
        series = cube.analysis.extract_series(gauges)
        assert series.n_station == 3, series.n_station
        assert series.n_zone == 0, series.n_zone

    def test_each_value_matches_a_direct_per_timestep_sample(self, cube, gauges):
        """The series must be the same numbers a caller would get looping by hand."""
        series = cube.analysis.extract_series(gauges)
        expected = np.vstack(
            [
                np.asarray(cube.iloc(i).analysis.sample(gauges, bands=[0]))
                for i in range(len(cube))
            ]
        )
        np.testing.assert_allclose(np.asarray(series["value"].data), expected)

    def test_one_gauge_can_be_selected_by_name(self, cube, gauges):
        """The series is usable, not just correctly shaped."""
        series = cube.analysis.extract_series(gauges)
        assert series.sel(names=["g1"]).station_names == ["g1"]

    def test_the_crs_survives(self, cube, gauges):
        """The bare-array path drops this."""
        series = cube.analysis.extract_series(gauges)
        assert series.epsg == cube.iloc(0).epsg, series.epsg


class TestExtractSeriesOverPolygons:
    """Polygon features reduce over the pixels inside -- zonal statistics over time."""

    def test_polygons_become_zones_not_stations(self, cube, catchments):
        """A catchment's area-mean is an aggregate over an area, so it is a `zone`."""
        series = cube.analysis.extract_series(catchments)
        assert series.n_zone == 2, series.n_zone
        assert series.n_station == 0, series.n_station
        assert series.zone_names == ["west", "east"], series.zone_names

    def test_the_shape_is_timesteps_by_zones(self, cube, catchments):
        """One reduced value per zone per timestep."""
        series = cube.analysis.extract_series(catchments)
        assert series["value"].shape == (len(cube), 2), series["value"].shape

    def test_the_variable_is_located_on_zone(self, cube, catchments):
        """The variable's `location` must name the group it actually describes."""
        series = cube.analysis.extract_series(catchments)
        assert series["value"].location == ZONE, series["value"].location

    def test_the_values_match_zonal_stats_called_per_timestep(self, cube, catchments):
        """Delegation, proven: the numbers are `zonal_stats`'s, not a reimplementation's."""
        series = cube.analysis.extract_series(catchments, reducer="mean")
        expected = np.vstack(
            [
                np.asarray(
                    cube.iloc(i).analysis.zonal_stats(catchments, stats=("mean",))[
                        "mean"
                    ]
                )
                for i in range(len(cube))
            ]
        )
        np.testing.assert_allclose(np.asarray(series["value"].data), expected)

    def test_a_different_reducer_changes_the_values(self, cube, catchments):
        """`reducer=` must actually reach `zonal_stats`, not be ignored."""
        mean = cube.analysis.extract_series(catchments, reducer="mean")
        maximum = cube.analysis.extract_series(catchments, reducer="max")
        assert not np.allclose(
            np.asarray(mean["value"].data), np.asarray(maximum["value"].data)
        ), "mean and max came back identical, so `reducer` was not applied"

    def test_the_geometry_stays_polygon(self, cube, catchments):
        """A zone is an area and must not be degraded to a point."""
        series = cube.analysis.extract_series(catchments)
        assert series.zones.geometry.geom_type.unique().tolist() == ["Polygon"]

    def test_a_zone_series_can_be_reduced_to_a_feature_collection(
        self, cube, catchments
    ):
        """End to end: zonal statistics over time, collapsed back to one row per catchment."""
        collection = cube.analysis.extract_series(catchments).reduce(how=np.mean)
        assert len(collection) == 2, len(collection)
        assert "value" in collection.columns, list(collection.columns)


class TestExtractSeriesRefusals:
    """What it will not do."""

    def test_a_mixed_geometry_input_is_refused(self, cube, gauges, catchments):
        """Points and polygons reduce differently, so one call cannot mean both."""
        mixed = gpd.GeoDataFrame(
            {"name": ["g0", "west"]},
            geometry=[gauges.geometry.iloc[0], catchments.geometry.iloc[0]],
            crs=cube.iloc(0).epsg,
        )
        with pytest.raises(ValueError, match="(?i)mixed|single geometry"):
            cube.analysis.extract_series(FeatureCollection(mixed))

    def test_an_unknown_reducer_is_refused(self, cube, catchments):
        """A typo must not silently fall back to the mean."""
        with pytest.raises(ValueError, match="(?i)reducer|stat"):
            cube.analysis.extract_series(catchments, reducer="maen")

    def test_a_linestring_input_is_refused_by_name(self, cube):
        """A polyline is a cross-section, whose flux this does not compute."""
        from shapely.geometry import LineString

        x0, y0, x1, y1 = cube.iloc(0).total_bounds
        frame = gpd.GeoDataFrame(
            {"name": ["x0"]},
            geometry=[LineString([(x0, y0), (x1, y1)])],
            crs=cube.iloc(0).epsg,
        )
        with pytest.raises(ValueError, match=CROSS_SECTION):
            cube.analysis.extract_series(FeatureCollection(frame))


class TestTheAxisUsesTheCollectionsTimeCoordinate:
    """`_series_axis_values`' stamps branch (review round 1: M5).

    The only cube fixture here is built by `from_files` from names like
    `0_Rainfall_MSWEP_mm_daily_1979_1_1.tif`, which do not match that method's default date
    regex -- so `cube.time` is `None` and every existing test exercised only the positional
    fallback. The branch that uses real timestamps had zero coverage.
    """

    def test_the_fixture_really_has_no_time_of_its_own(self, cube):
        """Stated rather than assumed, since it is why the other branch was never reached."""
        assert cube.time is None, cube.time

    def test_assigned_timestamps_become_the_axis(self, cube, gauges):
        """`time` is assignable, so the stamps branch is reachable and now covered."""
        stamps = ["1979-01-01", "1979-01-02", "1979-01-03"]
        cube.time = stamps
        try:
            series = cube.analysis.extract_series(gauges)
            assert [str(value) for value in series.series_axis.values] == stamps
        finally:
            cube.time = None

    def test_the_axis_is_still_named_time(self, cube, gauges):
        """A cube's axis is time whether or not the stamps are labelled."""
        cube.time = ["1979-01-01", "1979-01-02", "1979-01-03"]
        try:
            assert cube.analysis.extract_series(gauges).series_axis.name == "time"
        finally:
            cube.time = None

    def test_without_timestamps_the_axis_is_positional(self, cube, gauges):
        """The fallback, pinned explicitly so the two branches cannot be confused.

        Positional indices are still the time axis -- just an unlabelled one -- which is better
        than inventing dates the files never carried.
        """
        series = cube.analysis.extract_series(gauges)
        np.testing.assert_array_equal(
            np.asarray(series.series_axis.values), np.arange(len(cube))
        )
