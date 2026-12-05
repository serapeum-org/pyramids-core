"""Inherited Dataset constructors invoked via NetCDF, using inputs derived from the sample data.

Covers create / create_empty / dataset_like / empty_like / from_features / from_points.
(from_band_files and from_archive are generic file/archive readers covered in tests/dataset;
netCDF-in-archive is a GDAL limitation.)

Each inherited creation entry point must return the concrete ``Container`` (not a bare ``NetCDF``)
and must not emit the "Directly constructing NetCDF" deprecation that the API-1 split (#614) attaches
to genuinely-direct ``NetCDF(...)`` construction (#1754).
"""

import contextlib
import warnings

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, box

from pyramids.base.georeference import GeoReference
from pyramids.feature import FeatureCollection
from pyramids.netcdf import Container, NetCDF, Variable

pytestmark = pytest.mark.core

_DIRECT_CONSTRUCTION = "Directly constructing NetCDF"


@contextlib.contextmanager
def no_direct_construction_warning():
    """Assert the enclosed call emits no "Directly constructing NetCDF" deprecation.

    Other deprecations (e.g. the ``create_empty`` alias of #1691) are ignored — only the
    direct-construction warning, which an inherited constructor must never trip, is checked.
    """
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        yield
    leaked = [
        str(w.message)
        for w in rec
        if issubclass(w.category, DeprecationWarning)
        and _DIRECT_CONSTRUCTION in str(w.message)
    ]
    assert not leaked, (
        f"inherited constructor warned about direct construction: {leaked}"
    )


def test_concrete_cls_only_rewrites_the_base_netcdf():
    """`_concrete_cls` maps base `NetCDF` to `Container` but leaves subclasses alone (#1754).

    A `Variable` operation that builds through `_build_dataset` (the scalar operators,
    `resample`) must keep yielding a `Variable`, not a `Container` — so the hook rewrites
    only the base class, never a concrete subclass.
    """
    assert NetCDF._concrete_cls() is Container, "base NetCDF must build a Container"
    assert Variable._concrete_cls() is Variable, "a Variable must stay a Variable"
    assert Container._concrete_cls() is Container, "a Container must stay a Container"


def test_create():
    with no_direct_construction_warning():
        ds = NetCDF.create(
            5,
            5,
            "float32",
            1,
            geo_ref=GeoReference(top_left_corner=(0, 10), cell_size=1.0, epsg=4326),
        )
    assert type(ds) is Container, f"expected Container, got {type(ds).__name__}"
    assert ds.shape[-2:] == (5, 5)


def test_create_empty(tmp_path):
    # create_empty is a deprecated alias of create (#1691); it still forwards for NetCDF too.
    with no_direct_construction_warning():
        ds = NetCDF.create_empty(5, 5, path=str(tmp_path / "empty.tif"))
    assert type(ds) is Container, f"expected Container, got {type(ds).__name__}"
    assert ds.shape[-2:] == (5, 5)


def test_dataset_like(tos):
    with no_direct_construction_warning():
        like = NetCDF.dataset_like(tos, np.zeros((tos.rows, tos.columns), "float32"))
    assert type(like) is Container, f"expected Container, got {type(like).__name__}"
    assert like.shape[-2:] == (tos.rows, tos.columns)


def test_empty_like(tos):
    with no_direct_construction_warning():
        like = NetCDF.empty_like(tos)
    assert type(like) is Container, f"expected Container, got {type(like).__name__}"
    assert like.shape[-2:] == (tos.rows, tos.columns)


def test_from_features(tos):
    xmin, ymin, xmax, ymax = tos.total_bounds
    poly = gpd.GeoDataFrame(
        {"val": [1]},
        geometry=[box(xmin, ymin, (xmin + xmax) / 2, (ymin + ymax) / 2)],
        crs=tos.epsg or 4326,
    )
    with no_direct_construction_warning():
        ds = NetCDF.from_features(
            FeatureCollection(poly), template=tos, column_name="val"
        )
    assert type(ds) is Container, f"expected Container, got {type(ds).__name__}"
    assert ds.shape is not None


def test_from_points(tos):
    xmin, ymin, xmax, ymax = tos.total_bounds
    pts = gpd.GeoDataFrame(
        {"val": [1.0, 2.0]},
        geometry=[Point(xmin + 1, ymin + 1), Point(xmax - 1, ymax - 1)],
        crs=tos.epsg or 4326,
    )
    with no_direct_construction_warning():
        ds = NetCDF.from_points(
            FeatureCollection(pts), "val", cell_size=(xmax - xmin) / 10
        )
    assert type(ds) is Container, f"expected Container, got {type(ds).__name__}"
    assert ds.shape is not None
