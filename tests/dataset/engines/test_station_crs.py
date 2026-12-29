"""Stations read from a raster carry its CRS, also when the CRS has no EPSG code (#2113)."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from pyproj import CRS
from shapely.geometry import Point

from pyramids.dataset import Dataset, DatasetCollection, GeoReference

pytestmark = pytest.mark.core

NO_CODE = CRS.from_proj4(
    "+proj=tmerc +lat_0=10 +lon_0=20 +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m"
)


@pytest.fixture
def raster() -> Dataset:
    """Two bands of four cells in a CRS without a code."""
    geo_ref = GeoReference(
        top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=NO_CODE.to_wkt()
    )
    raster = Dataset.from_array(np.arange(8.0).reshape(2, 2, 2), geo_ref=geo_ref)
    assert raster.epsg is None
    return raster


@pytest.fixture
def gauge() -> gpd.GeoDataFrame:
    """A gauge that declares no CRS, so it is in the coordinates of the raster."""
    return gpd.GeoDataFrame({"name": ["a"]}, geometry=[Point(0.5, 0.5)])


def test_a_series_over_the_bands(raster, gauge):
    """`Dataset.analysis.extract_series` lost the CRS."""
    series = raster.analysis.extract_series(gauge)
    assert CRS.from_wkt(series.crs_wkt) == series.stations.crs == NO_CODE


def test_a_sample_as_a_series(raster, gauge):
    """`Dataset.analysis.sample(as_series=True)` lost it too."""
    series = raster.analysis.sample(gauge, as_series=True)
    assert CRS.from_wkt(series.crs_wkt) == series.stations.crs == NO_CODE


def test_a_series_over_a_collection(raster, gauge, tmp_path):
    """And so did `DatasetCollection.extract_series`."""
    paths = [str(tmp_path / f"{step}.tif") for step in range(2)]
    for path in paths:
        raster.io.to_file(path)
    series = DatasetCollection.from_files(paths).extract_series(gauge)
    assert CRS.from_wkt(series.crs_wkt) == series.stations.crs == NO_CODE
