"""A box keeps the same cells of a raster, a NetCDF store, its variable and a collection (#2159).

A raster kept every cell that the box overlaps. The others made a polygon of the box and went by the
centres of the cells, so they kept fewer, or refused a box that holds no centre.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.dataset import Dataset, DatasetCollection
from pyramids.netcdf import GeoReference, NetCDF
from pyramids.netcdf.netcdf import NetCDFBase

pytestmark = pytest.mark.core

VALUES = np.arange(1.0, 17.0).reshape(4, 4)
GRID = GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326)
#: `(west, south, east, north)`, and the rows and columns that it overlaps.
BOXES = {
    "cuts cells on all sides": ((0.6, 0.6, 3.4, 3.4), (slice(0, 4), slice(0, 4))),
    "holds no centre": ((1.6, 1.6, 2.4, 2.4), (slice(1, 3), slice(1, 3))),
    "follows the edges": ((1.0, 1.0, 3.0, 3.0), (slice(1, 3), slice(1, 3))),
    "in one cell": ((1.1, 1.1, 1.2, 1.2), (slice(2, 3), slice(1, 2))),
    "off the centre": ((0.2, 2.7, 1.3, 3.1), (slice(0, 2), slice(0, 2))),
}


def _raster() -> Dataset:
    return Dataset.from_array(VALUES, geo_ref=GRID, no_data_value=-9999.0)


def _store() -> NetCDF:
    return NetCDF.from_array(VALUES, geo_ref=GRID, variable_name="t")


def _collection() -> DatasetCollection:
    collection = DatasetCollection.from_dataset(_raster(), 2)
    collection.values = np.stack([VALUES, VALUES])
    return collection


#: Each crops, and gives the cells of the result.
CROPS = {
    "raster": lambda **how: _raster().spatial.crop(**how).io.read_array(),
    "variable": lambda **how: _store().get_variable("t").crop(**how).read_array(),
    "store": lambda **how: _store().crop(**how).get_variable("t").read_array(),
    "collection": lambda **how: _collection().crop(**how).values[0],
}


@pytest.mark.parametrize("kind", CROPS)
class TestABoxKeepsWhatItOverlaps:
    """The rule of a raster holds for all."""

    @pytest.mark.parametrize("box", BOXES)
    def test_the_cells(self, box, kind):
        """The values say which cells they are."""
        bbox, (rows, columns) = BOXES[box]
        cells = np.asarray(CROPS[kind](bbox=bbox)).squeeze()
        np.testing.assert_array_equal(cells, VALUES[rows, columns].squeeze())

    def test_a_box_in_another_crs(self, kind):
        """It is a polygon there, and the cells that this one touches are kept."""
        metres = (66800.0, 66800.0, 378400.0, 378400.0)
        cells = np.asarray(CROPS[kind](bbox=metres, epsg=3857)).squeeze()
        np.testing.assert_array_equal(cells, VALUES)

    def test_touch_false_asks_for_less(self, kind):
        """The cells whose centre the box holds and that do not stick out of it."""
        cells = np.asarray(CROPS[kind](bbox=(0.6, 0.6, 3.4, 3.4), touch=False))
        np.testing.assert_array_equal(cells.squeeze(), VALUES[1:3, 1:3])


def test_the_file_of_a_store_has_the_same_cells(tmp_path):
    """`path=` writes each variable as it is cropped."""
    made = _store().crop(bbox=(0.6, 0.6, 3.4, 3.4), path=tmp_path / "crop.nc")
    np.testing.assert_array_equal(made.get_variable("t").read_array().squeeze(), VALUES)


@pytest.mark.parametrize("kind", ["raster", "variable", "store"])
def test_a_box_across_the_antimeridian(kind):
    """Each half keeps what it overlaps: columns 170 to 180 and -180 to -170."""
    grid = GeoReference(geo=(-180.0, 10.0, 0.0, 20.0, 0.0, -10.0), epsg=4326)
    values = np.arange(144.0).reshape(4, 36)
    bbox = (176.0, -4.0, -176.0, 4.0)
    if kind == "raster":
        made = Dataset.from_array(values, geo_ref=grid).spatial.crop(bbox=bbox)
    else:
        store = NetCDF.from_array(values, geo_ref=grid, variable_name="t")
        made = (
            store.crop(bbox=bbox).get_variable("t")
            if kind == "store"
            else store.get_variable("t").crop(bbox=bbox)
        )
    cells = np.asarray(
        NetCDFBase.read_array(made) if kind != "raster" else made.io.read_array()
    )
    np.testing.assert_array_equal(cells.squeeze(), values[1:3][:, [35, 0]])
