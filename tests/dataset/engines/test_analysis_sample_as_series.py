"""`ds.analysis.sample(..., as_series=True)` returns a SamplingDataset (issue #1778, B3).

`sample`'s array return drops feature identity, coordinates, CRS and units -- the caller has to
remember separately which row was which gauge. `as_series=True` returns the type that carries them.

The axis here is **bands**, not time: a single `Dataset` has no time, which is why `SeriesAxis`
takes a generic `name` rather than hard-coding `"time"`.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection, SamplingDataset

RASTER = "tests/data/geotiff/S2A_MSIL2A_20200215T082021_N0214_R121_T36SXA_20200215T110825_image_0_0.tif"


@pytest.fixture(scope="module")
def raster() -> Dataset:
    """A real 12-band Sentinel-2 subset from the test data."""
    return Dataset.read_file(RASTER)


@pytest.fixture
def gauges(raster: Dataset) -> FeatureCollection:
    """Three named points inside the raster's extent."""
    x0, y0, x1, y1 = raster.total_bounds
    xs = [x0 + (x1 - x0) * f for f in (0.25, 0.5, 0.75)]
    ys = [y0 + (y1 - y0) * f for f in (0.25, 0.5, 0.75)]
    collection = FeatureCollection.from_xyz(xs, ys, crs=raster.epsg)
    collection["name"] = ["g0", "g1", "g2"]
    return collection


class TestSampleAsSeries:
    """The `as_series=True` return."""

    def test_it_returns_a_sampling_dataset(self, raster, gauges):
        """The whole point: a type that carries identity, not a bare array."""
        series = raster.analysis.sample(gauges, as_series=True)
        assert isinstance(series, SamplingDataset), type(series)

    def test_the_station_names_survive(self, raster, gauges):
        """`sample`'s array return drops these, which is the defect B3 names."""
        series = raster.analysis.sample(gauges, as_series=True)
        assert series.station_names == ["g0", "g1", "g2"], series.station_names

    def test_the_values_match_the_array_return_exactly(self, raster, gauges):
        """`as_series=True` must change the packaging, never the numbers."""
        array = np.asarray(raster.analysis.sample(gauges))
        series = raster.analysis.sample(gauges, as_series=True)
        name = next(iter(series.variables))
        np.testing.assert_allclose(np.asarray(series[name].data), array)

    def test_the_axis_is_bands_not_time(self, raster, gauges):
        """A single Dataset has no time; its leading axis is bands."""
        series = raster.analysis.sample(gauges, as_series=True)
        assert series.series_axis.name == "band", series.series_axis.name
        np.testing.assert_array_equal(
            np.asarray(series.series_axis.values), np.arange(raster.band_count)
        )

    def test_the_crs_survives(self, raster, gauges):
        """The array return has no CRS at all."""
        series = raster.analysis.sample(gauges, as_series=True)
        assert series.epsg == raster.epsg, (series.epsg, raster.epsg)

    def test_the_locations_are_stations_not_cross_sections(self, raster, gauges):
        """Points sampled at a pixel are point samples, which is what `station` means."""
        series = raster.analysis.sample(gauges, as_series=True)
        assert series.n_station == 3, series.n_station
        assert series.n_section == 0, series.n_section

    def test_one_gauge_can_be_selected_by_name(self, raster, gauges):
        """Selection by name is the capability the type exists for."""
        series = raster.analysis.sample(gauges, as_series=True)
        picked = series.sel(names=["g1"])
        assert picked.station_names == ["g1"], picked.station_names

    def test_the_default_return_is_still_a_bare_array(self, raster, gauges):
        """`as_series` is additive: existing callers must see no change."""
        out = raster.analysis.sample(gauges)
        assert isinstance(out, np.ndarray), type(out)
        assert out.shape == (raster.band_count, 3), out.shape

    def test_features_without_a_name_column_get_positional_names(self, raster):
        """`SamplingDataset` requires a `name` column, so one is supplied positionally.

        Row order is information the caller already has; labelling by it is not inventing data.
        """
        x0, y0, x1, y1 = raster.total_bounds
        frame = gpd.GeoDataFrame(
            geometry=[Point(x0 + (x1 - x0) * 0.5, y0 + (y1 - y0) * 0.5)],
            crs=raster.epsg,
        )
        series = raster.analysis.sample(FeatureCollection(frame), as_series=True)
        assert series.station_names == ["station_0"], series.station_names

    def test_a_band_subset_shortens_the_axis(self, raster, gauges):
        """`bands=` already subsets the array; the axis must follow it."""
        series = raster.analysis.sample(gauges, bands=[0, 2], as_series=True)
        assert series[next(iter(series.variables))].shape == (2, 3)
        np.testing.assert_array_equal(np.asarray(series.series_axis.values), [0, 2])


class TestTheActiveMaskMarksOutOfBoundsPoints:
    """`_sample_as_series`' `active` mask (review round 1: M6).

    The mask is the only thing `as_series=True` adds beyond repackaging -- out-of-extent points
    are kept in row order and marked inactive rather than dropped, so a caller's rows still line
    up with what they passed in. Nothing asserted it, so it could have been inverted, constant,
    or the wrong shape without a single test noticing.
    """

    @staticmethod
    def _mixed_points(raster: Dataset) -> FeatureCollection:
        """Three points: inside, far outside, inside."""
        x0, y0, x1, y1 = raster.total_bounds
        inside_x, inside_y = x0 + (x1 - x0) * 0.37, y0 + (y1 - y0) * 0.37
        collection = FeatureCollection.from_xyz(
            [inside_x, x0 - 10.0, inside_x],
            [inside_y, y0 - 10.0, inside_y],
            crs=raster.epsg,
        )
        collection["name"] = ["in_a", "out", "in_b"]
        return collection

    def test_the_mask_exists(self, raster):
        """It is built unconditionally, so its absence would be a silent regression."""
        series = raster.analysis.sample(self._mixed_points(raster), as_series=True)
        assert series["value"].active is not None

    def test_the_mask_matches_the_data_shape(self, raster):
        """A drifted mask shape is refused by a constructor invariant, so this pins it early."""
        series = raster.analysis.sample(self._mixed_points(raster), as_series=True)
        assert series["value"].active.shape == series["value"].data.shape

    def test_the_out_of_bounds_point_is_marked_inactive(self, raster):
        """The mask's whole purpose, and the direction it must point."""
        series = raster.analysis.sample(self._mixed_points(raster), as_series=True)
        active = np.asarray(series["value"].active)
        assert not active[:, 1].any(), "the out-of-extent point is marked active"

    def test_the_in_bounds_points_stay_active(self, raster):
        """An inverted mask would pass the previous test and fail this one."""
        series = raster.analysis.sample(self._mixed_points(raster), as_series=True)
        active = np.asarray(series["value"].active)
        assert active[:, 0].all(), "an in-extent point is marked inactive"
        assert active[:, 2].all(), "an in-extent point is marked inactive"

    def test_the_out_of_bounds_row_is_kept_not_dropped(self, raster):
        """Row order must survive, which is why they are masked instead of removed."""
        series = raster.analysis.sample(self._mixed_points(raster), as_series=True)
        assert series.station_names == ["in_a", "out", "in_b"], series.station_names
        assert series["value"].shape == (raster.band_count, 3), series["value"].shape
