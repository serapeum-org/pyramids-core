"""`nc.analysis.extract_series(features)` -> SamplingDataset (issue #1778, B2).

A NetCDF variable's bands *are* its timesteps, so the read is the same one a plain raster does --
only the axis label differs. `extract_series` labels it from the file's own time coordinate rather
than calling it "band".
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon

from pyramids.feature import ZONE, FeatureCollection, SamplingDataset
from pyramids.netcdf import NetCDF

NC = "tests/data/netcdf/cf__20v__1d3-3d17__y-desc.nc"


@pytest.fixture(scope="module")
def variable():
    """A 12-band NetCDF variable whose band dimension is time."""
    return NetCDF.read_file(NC).variables["tcw"]


@pytest.fixture
def gauges(variable) -> FeatureCollection:
    """Three named points inside the variable's extent."""
    x0, y0, x1, y1 = variable.total_bounds
    xs = [x0 + (x1 - x0) * f for f in (0.3, 0.5, 0.7)]
    ys = [y0 + (y1 - y0) * f for f in (0.3, 0.5, 0.7)]
    collection = FeatureCollection.from_xyz(xs, ys, crs=variable.epsg)
    collection["name"] = ["g0", "g1", "g2"]
    return collection


@pytest.fixture
def catchments(variable) -> FeatureCollection:
    """Two named polygons over the variable's extent."""
    x0, y0, x1, y1 = variable.total_bounds
    mid = x0 + (x1 - x0) * 0.5
    frame = gpd.GeoDataFrame(
        {"name": ["west", "east"]},
        geometry=[
            Polygon([(x0, y0), (mid, y0), (mid, y1), (x0, y1)]),
            Polygon([(mid, y0), (x1, y0), (x1, y1), (mid, y1)]),
        ],
        crs=variable.epsg,
    )
    return FeatureCollection(frame)


class TestNetCDFExtractSeries:
    """Points and polygons, with the axis read off the file."""

    def test_it_returns_a_sampling_dataset(self, variable, gauges):
        """The capability B2 adds."""
        series = variable.analysis.extract_series(gauges)
        assert isinstance(series, SamplingDataset), type(series)

    def test_the_shape_is_timesteps_by_gauges(self, variable, gauges):
        """12 timesteps x 3 gauges."""
        series = variable.analysis.extract_series(gauges)
        assert series["value"].shape == (variable.band_count, 3), series["value"].shape

    def test_the_axis_is_named_time_not_band(self, variable, gauges):
        """The file has a real time coordinate, so the axis must say so."""
        series = variable.analysis.extract_series(gauges)
        assert series.series_axis.name == "time", series.series_axis.name

    def test_the_axis_carries_the_files_own_time_values(self, variable, gauges):
        """The axis must EQUAL the file's time coordinate, value for value.

        This test used to compute `expected` and then assert only that the axis was not
        `arange(n)`. That would have passed on any non-positional values at all -- a reversed
        coordinate, a different variable's, or arithmetic garbage -- so it did not verify the
        thing its name claimed. Comparing against `expected` is the assertion that can fail.
        """
        series = variable.analysis.extract_series(gauges)
        expected = np.asarray(variable.get_time_values())
        np.testing.assert_allclose(
            np.asarray(series.series_axis.values, dtype="float64"),
            np.asarray(expected, dtype="float64"),
        )

    def test_the_gauge_names_survive(self, variable, gauges):
        """Identity is why the type exists."""
        series = variable.analysis.extract_series(gauges)
        assert series.station_names == ["g0", "g1", "g2"], series.station_names

    def test_the_values_match_a_per_band_sample(self, variable, gauges):
        """Same numbers a caller would get looping bands by hand."""
        series = variable.analysis.extract_series(gauges)
        expected = np.vstack(
            [
                np.asarray(variable.analysis.sample(gauges, bands=[band]))
                for band in range(variable.band_count)
            ]
        )
        np.testing.assert_allclose(np.asarray(series["value"].data), expected)

    def test_polygons_become_zones(self, variable, catchments):
        """An area-aggregate is a zone here too, not a station."""
        series = variable.analysis.extract_series(catchments)
        assert series.n_zone == 2, series.n_zone
        assert series.n_station == 0, series.n_station
        assert series["value"].location == ZONE, series["value"].location

    def test_the_zone_values_match_zonal_stats_per_band(self, variable, catchments):
        """Delegation, proven against the owner of zonal maths."""
        series = variable.analysis.extract_series(catchments, reducer="mean")
        expected = np.vstack(
            [
                np.asarray(
                    variable.analysis.zonal_stats(
                        catchments, stats=("mean",), band=band
                    )["mean"]
                )
                for band in range(variable.band_count)
            ]
        )
        np.testing.assert_allclose(np.asarray(series["value"].data), expected)

    def test_a_gauge_can_be_selected_by_name(self, variable, gauges):
        """The result is a usable dataset."""
        series = variable.analysis.extract_series(gauges)
        assert series.sel(names=["g2"]).station_names == ["g2"]

    def test_a_container_is_refused(self):
        """A container holds variables, not values -- the guarded facade must still guard."""
        container = NetCDF.read_file(NC)
        collection = FeatureCollection.from_xyz([0.0], [0.0], crs=4326)
        collection["name"] = ["g0"]
        with pytest.raises(Exception, match="(?i)container|variable"):
            container.extract_series(collection)


class TestPlainRasterKeepsABandAxis:
    """The same engine method on a plain Dataset must not claim a time axis."""

    def test_a_geotiff_series_axis_is_named_band(self):
        """A plain raster has no time; calling its axis `time` would be a fabrication."""
        from pyramids.dataset import Dataset

        raster = Dataset.read_file(
            "tests/data/geotiff/"
            "S2A_MSIL2A_20200215T082021_N0214_R121_T36SXA_20200215T110825_image_0_0.tif"
        )
        x0, y0, x1, y1 = raster.total_bounds
        points = FeatureCollection.from_xyz(
            [x0 + (x1 - x0) * 0.5], [y0 + (y1 - y0) * 0.5], crs=raster.epsg
        )
        points["name"] = ["g0"]
        series = raster.analysis.extract_series(points)
        assert series.series_axis.name == "band", series.series_axis.name
        np.testing.assert_array_equal(
            np.asarray(series.series_axis.values), np.arange(raster.band_count)
        )
