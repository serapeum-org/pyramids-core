"""`crop(..., all_touched=True)` keeps every cell that a polygon overlaps (#2145).

Without it a polygon keeps the cells whose centre it holds. The rule is the same on a raster, a variable, a
whole store and a collection, so the tests ask each of them for the same cells.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.affinity import affine_transform
from shapely.geometry import MultiPolygon, Point, Polygon, box

from pyramids.dataset import Dataset, DatasetCollection, GeoReference
from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.core

_NORTH_UP = (0.0, 1.0, 0.0, 4.0, 0.0, -1.0)
_NO_DATA = -9999.0
# It overlaps nine cells of a four by four raster and holds the centre of one, which is 10.
_CORNER = box(0.6, 0.6, 2.4, 2.4)
_NINE = [5.0, 6.0, 7.0, 9.0, 10.0, 11.0, 13.0, 14.0, 15.0]


def _frame(shape, epsg: int = 4326) -> gpd.GeoDataFrame:
    """A table with one shape in WGS 84, in the CRS asked for."""
    return gpd.GeoDataFrame(geometry=[shape], crs=4326).to_crs(epsg)


def _cells(raster) -> list[float]:
    """The values of the cells that hold data, in order."""
    return sorted(np.ma.compressed(raster._read_array(masked=True)).tolist())


def _raster(geo=_NORTH_UP, size: int = 4) -> Dataset:
    """A square raster whose cells are numbered from one."""
    values = np.arange(1.0, size * size + 1).reshape(size, size)
    geo_ref = GeoReference(geo=geo, epsg=4326)
    return Dataset.from_array(values, geo_ref=geo_ref, no_data_value=_NO_DATA)


def _store() -> NetCDF:
    """The same raster as the variable `v` of a store."""
    return NetCDF.from_array(
        np.arange(1.0, 17.0).reshape(4, 4),
        geo_ref=GeoReference(geo=_NORTH_UP, epsg=4326),
        variable_name="v",
        no_data_value=_NO_DATA,
    )


def _collection_crop(mask=None, **kwargs) -> Dataset:
    """The second time step of a collection of that raster, cropped."""
    steps = [_raster(), _raster()]
    collection = DatasetCollection(steps[0], time_length=2, datasets=steps)
    return collection.crop(mask, **kwargs).datasets[1]


# How each kind of source is cropped, down to one raster of the result.
_SOURCES = {
    "raster": lambda mask=None, **kwargs: _raster().spatial.crop(mask, **kwargs),
    "variable": lambda mask=None, **kwargs: (
        _store().get_variable("v").crop(mask, **kwargs)
    ),
    "store": lambda mask=None, **kwargs: (
        _store().crop(mask, **kwargs).get_variable("v")
    ),
    "collection": _collection_crop,
}
_every_source = pytest.mark.parametrize("source", list(_SOURCES))


@_every_source
@pytest.mark.parametrize("epsg", [4326, 3857])
def test_every_overlapped_cell_is_kept(source, epsg):
    """Nine cells instead of one, also when the polygon is in another CRS."""
    mask = _frame(_CORNER, epsg)
    assert _cells(_SOURCES[source](mask)) == [10.0]
    assert _cells(_SOURCES[source](mask, all_touched=True)) == _NINE


@_every_source
def test_a_polygon_smaller_than_a_cell_keeps_that_cell(source):
    """It holds no centre, so without the keyword there is nothing to crop to."""
    mask = _frame(box(1.1, 1.1, 1.3, 1.3))
    with pytest.raises(ValueError, match="no valid pixels"):
        _SOURCES[source](mask)
    assert _cells(_SOURCES[source](mask, all_touched=True)) == [10.0]


def test_a_store_that_is_written_to_a_file(tmp_path):
    """The file has the cells that the store in memory has."""
    path = tmp_path / "cropped.nc"
    written = _store().crop(_frame(_CORNER), all_touched=True, path=path)
    assert _cells(written.get_variable("v")) == _NINE
    assert _cells(NetCDF.read_file(path).get_variable("v")) == _NINE


@pytest.mark.parametrize(
    "geo",
    [
        (0.0, 1.0, 0.0, 12.0, 0.0, -1.0),
        (0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0, 6.0, 0.0, -0.5),
    ],
    ids=["north up", "south up", "flat cells"],
)
@pytest.mark.parametrize(
    "shape",
    [
        Polygon([(1.3, 1.2), (10.7, 2.9), (4.1, 9.6)]),
        Polygon([(1, 1), (11, 1), (11, 1.7), (1.7, 1.7), (1.7, 11), (1, 11)]),
        box(1.2, 1.2, 10.8, 10.8).difference(box(3.1, 3.1, 8.9, 8.9)),
        MultiPolygon([box(1.2, 1.2, 2.8, 2.8), box(7.7, 7.7, 7.9, 7.9)]),
    ],
    ids=["triangle", "angle", "hole", "two parts"],
)
def test_the_kept_cells_are_the_overlapped_ones(geo, shape):
    """Every cell that shares area with the polygon is kept, and no other."""
    raster = _raster(geo, size=12)
    grid = (geo[1], 0.0, 0.0, geo[5], geo[0], geo[3])
    on_the_map = affine_transform(shape, grid)
    cells = {
        float(row * 12 + column + 1): box(column, row, column + 1, row + 1)
        for row in range(12)
        for column in range(12)
    }
    touched = [v for v, cell in cells.items() if cell.intersection(shape).area > 1e-9]
    centred = [
        v for v, cell in cells.items() if shape.contains(Point(cell.centroid.coords))
    ]
    assert _cells(raster.spatial.crop(_frame(on_the_map))) == centred
    kept = raster.spatial.crop(_frame(on_the_map), all_touched=True)
    assert _cells(kept) == touched


def test_every_band_is_cropped():
    """The bands keep the same cells, each with its own values."""
    values = np.arange(1.0, 17.0).reshape(4, 4)
    raster = Dataset.from_array(
        np.stack([values, values + 100]),
        geo_ref=GeoReference(geo=_NORTH_UP, epsg=4326),
        no_data_value=_NO_DATA,
    )
    cropped = raster.spatial.crop(_frame(_CORNER), all_touched=True)
    bands = cropped.io.read_array()
    assert sorted(bands[0].ravel()) == _NINE
    np.testing.assert_array_equal(bands[1], bands[0] + 100)
    assert cropped.geotransform == (0.0, 1.0, 0.0, 3.0, 0.0, -1.0)


@_every_source
def test_a_box_keeps_every_overlapped_cell(source):
    """A raster does so with any box, and the others do with the keyword."""
    cropped = _SOURCES[source](bbox=_CORNER.bounds, all_touched=True)
    assert _cells(cropped) == _NINE


def test_a_box_over_the_seam():
    """The keyword reaches both halves of a box that crosses 180 degrees."""
    store = NetCDF.from_array(
        np.arange(1.0, 4 * 36 + 1).reshape(4, 36),
        geo_ref=GeoReference(geo=(-180.0, 10.0, 0.0, 20.0, 0.0, -10.0), epsg=4326),
        variable_name="v",
        no_data_value=_NO_DATA,
    )
    bbox = (164.0, -4.0, -164.0, 4.0)
    for source in (store.get_variable("v"), store):
        cropped = source.crop(bbox=bbox, all_touched=True)
        variable = cropped if source is not store else cropped.get_variable("v")
        assert variable.read_array().tolist() == [
            [71.0, 72.0, 37.0, 38.0],
            [107.0, 108.0, 73.0, 74.0],
        ]


@_every_source
def test_what_it_refuses(source):
    """`touch=False` leaves cells out, and a raster mask says itself which cells stay."""
    crop = _SOURCES[source]
    for selection in ({"mask": _frame(_CORNER)}, {"bbox": _CORNER.bounds}):
        with pytest.raises(ValueError, match="contradict"):
            crop(**selection, touch=False, all_touched=True)
    raster_mask = _raster()
    with pytest.raises(ValueError, match="needs a polygon"):
        crop(raster_mask, all_touched=True)


def test_a_deferred_crop_is_refused_at_once():
    """The mistake is reported by the call, and not by the graph it would have built."""
    steps = [_raster(), _raster()]
    collection = DatasetCollection(steps[0], time_length=2, datasets=steps)
    mask = _frame(_CORNER)
    with pytest.raises(ValueError, match="contradict"):
        collection.crop(mask, touch=False, all_touched=True, compute=False)
