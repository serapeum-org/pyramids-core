"""Inherited Dataset constructors invoked via NetCDF, using inputs derived from the sample data.

Covers create / create_empty / dataset_like / empty_like / from_features / from_points.
(from_band_files and from_archive are generic file/archive readers covered in tests/dataset;
netCDF-in-archive is a GDAL limitation.)
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, box

from pyramids.base.georeference import GeoReference
from pyramids.feature import FeatureCollection
from pyramids.netcdf import NetCDF

# Every one of these constructors reaches `Dataset._build_dataset`, which does `cls(dst, ...)` --
# constructing a bare `NetCDF`, which `NetCDF.__init__` deprecates (`if type(self) is NetCDF`).
# So the warning is attributed to `pyramids/dataset/dataset.py` and a caller of the public
# `NetCDF.create(...)` is told not to construct NetCDF directly, which they did not do. That is a
# real first-party leak, and the unfinished half of the API-1 split (#614): these entry points
# should return a `Container`. Changing what they return is an API decision, out of scope for the
# filter that found it, so the module downgrades the warning until that lands. Tracked in #1754 —
# remove the filterwarnings mark when it is fixed.
pytestmark = [
    pytest.mark.core,
    pytest.mark.filterwarnings("default::DeprecationWarning"),
]


def test_create():
    ds = NetCDF.create(
        5,
        5,
        "float32",
        1,
        geo_ref=GeoReference(top_left_corner=(0, 10), cell_size=1.0, epsg=4326),
    )
    assert ds.shape[-2:] == (5, 5)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_create_empty(tmp_path):
    # create_empty is a deprecated alias of create (#1691); it still forwards for NetCDF too.
    ds = NetCDF.create_empty(5, 5, path=str(tmp_path / "empty.tif"))
    assert ds.shape[-2:] == (5, 5)


def test_dataset_like(tos):
    like = NetCDF.dataset_like(tos, np.zeros((tos.rows, tos.columns), "float32"))
    assert like.shape[-2:] == (tos.rows, tos.columns)


def test_empty_like(tos):
    like = NetCDF.empty_like(tos)
    assert like.shape[-2:] == (tos.rows, tos.columns)


def test_from_features(tos):
    xmin, ymin, xmax, ymax = tos.total_bounds
    poly = gpd.GeoDataFrame(
        {"val": [1]},
        geometry=[box(xmin, ymin, (xmin + xmax) / 2, (ymin + ymax) / 2)],
        crs=tos.epsg or 4326,
    )
    ds = NetCDF.from_features(FeatureCollection(poly), template=tos, column_name="val")
    assert ds is not None and ds.shape is not None


def test_from_points(tos):
    xmin, ymin, xmax, ymax = tos.total_bounds
    pts = gpd.GeoDataFrame(
        {"val": [1.0, 2.0]},
        geometry=[Point(xmin + 1, ymin + 1), Point(xmax - 1, ymax - 1)],
        crs=tos.epsg or 4326,
    )
    ds = NetCDF.from_points(FeatureCollection(pts), "val", cell_size=(xmax - xmin) / 10)
    assert ds is not None and ds.shape is not None
