"""What lies along the latitude of a store reads the same after an operation that makes a new grid (#2170).

`crop`, `resample`, `to_crs` and `align` copied such a table onto a dimension without labels. Nothing
said then which way its rows run, so those of a file that is stored from the north were turned over.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.dataset import Dataset, GeoReference
from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.core

NORTH_FIRST = [40.0, 30.0, 20.0, 10.0]
SOUTH_FIRST = NORTH_FIRST[::-1]
#: As they read: the first column of each, from the north.
TABLES = {"lat_bnds": [45.0, 35.0, 25.0, 15.0], "zonal_mean": NORTH_FIRST}


def _write(
    path: Path, latitudes: list[float], names=("lat", "lon"), band: str | None = None
) -> Path:
    """A grid `t` of 4 by 3, two tables along its latitude, one along its longitude, and weights.

    With `band`, the grid has two steps along a dimension of that name.
    """
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    numbers = gdal.ExtendedDataType.Create(gdal.GDT_Float64)

    def axis(name, labels, unit):
        dimension = root.CreateDimension(name, None, None, len(labels))
        array = root.CreateMDArray(name, [dimension], numbers)
        array.SetUnit(unit)
        array.Write(np.array(labels))
        return dimension

    lat = axis(names[0], latitudes, "degrees_north")
    lon = axis(names[1], [0.0, 10.0, 20.0], "degrees_east")
    side = root.CreateDimension("nv", None, None, 2)
    basin = root.CreateDimension("basin", None, None, 2)
    rows = np.array(latitudes)[:, None]
    bands = [] if band is None else [axis(band, [1.0, 2.0], "m")]
    for name, dimensions, cells in (
        ("t", [*bands, lat, lon], np.tile(rows, (*[2] * len(bands), 1, 3))),
        ("lat_bnds", [lat, side], rows + np.array([5.0, -5.0])),
        ("zonal_mean", [lat, basin], np.repeat(rows, 2, 1)),
        ("lon_bnds", [lon, side], np.array([[-5.0, 5.0], [5.0, 15.0], [15.0, 25.0]])),
        ("weight", [lat], np.array(latitudes) * 2),
    ):
        root.CreateMDArray(name, dimensions, numbers).Write(cells)
    return path


@pytest.fixture(
    params=[NORTH_FIRST, SOUTH_FIRST], ids=["from the north", "from the south"]
)
def store(request, tmp_path) -> NetCDF:
    return NetCDF.read_file(_write(tmp_path / "source.nc", request.param))


def _target() -> Dataset:
    """A raster on other cells than the store, and as many of them."""
    grid = GeoReference(geo=(-4.0, 10.0, 0.0, 44.0, 0.0, -10.0), epsg=4326)
    return Dataset.from_array(np.zeros((4, 3)), geo_ref=grid)


OPERATIONS = {
    "crop": lambda nc, **to: nc.crop(bbox=(-5, 5, 25, 45), epsg=4326, **to),
    "crop of a part": lambda nc, **to: nc.crop(bbox=(-5, 16, 25, 34), epsg=4326, **to),
    "resample": lambda nc, **to: nc.resample(5.0, **to),
    "to_crs": lambda nc, **to: nc.to_crs(3857, **to),
    "align": lambda nc: nc.align(_target()),
}


def _first_columns(store: NetCDF, names) -> dict[str, list[float]]:
    return {
        name: store.get_variable(name).read_array()[:, 0].tolist() for name in names
    }


@pytest.mark.filterwarnings("ignore:.*is carrying.*:UserWarning")
class TestTheTables:
    """They read as they do in the source, for they are still those of its rows."""

    @pytest.mark.parametrize("name", OPERATIONS)
    def test_in_memory(self, store, name):
        """The result itself, and a copy of it."""
        made = OPERATIONS[name](store)
        assert _first_columns(made, TABLES) == TABLES
        assert _first_columns(made.copy(), TABLES) == TABLES

    @pytest.mark.parametrize("name", OPERATIONS)
    def test_in_a_file(self, store, name, tmp_path):
        """Written by the operation, and written from its result. `align` takes no path."""
        OPERATIONS[name](store).to_file(tmp_path / "saved.nc")
        assert _first_columns(NetCDF.read_file(tmp_path / "saved.nc"), TABLES) == TABLES
        if name != "align":
            written = OPERATIONS[name](store, path=tmp_path / "written.nc")
            assert _first_columns(written, TABLES) == TABLES

    def test_after_two_operations(self, store):
        """The second one carries what the first one carried."""
        made = store.crop(bbox=(-5, 16, 25, 34), epsg=4326).to_crs(3857)
        assert _first_columns(made, TABLES) == TABLES

    @pytest.mark.parametrize("names", [("y", "x"), ("latitude", "longitude")])
    @pytest.mark.parametrize("latitudes", [NORTH_FIRST, SOUTH_FIRST])
    @pytest.mark.parametrize("to_a_file", [False, True])
    def test_axes_with_other_names(self, tmp_path, names, latitudes, to_a_file):
        """`y` is also what the rows of the result are called, and a part has fewer of them."""
        nc = NetCDF.read_file(_write(tmp_path / "source.nc", latitudes, names))
        path = {"path": tmp_path / "crop.nc"} if to_a_file else {}
        for name in ("crop", "crop of a part"):
            assert _first_columns(OPERATIONS[name](nc, **path), TABLES) == TABLES


@pytest.mark.filterwarnings("ignore:.*is carrying.*:UserWarning")
class TestTheAxis:
    """A table has an axis of its own, with the labels of the source."""

    @pytest.mark.parametrize("to_a_file", [False, True])
    def test_it_says_which_rows_they_are(self, store, tmp_path, to_a_file):
        """In the order of the cells, so that other software reads them right too."""
        path = {"path": tmp_path / "crop.nc"} if to_a_file else {}
        made = store.crop(bbox=(-5, 16, 25, 34), epsg=4326, **path)
        labels = np.asarray(made.get_dimension_values("lat_4"))
        np.testing.assert_array_equal(labels, store.get_dimension_values("lat"))
        group = made._working_group()
        bounds = group.OpenMDArray("lat_bnds").ReadAsArray()
        np.testing.assert_array_equal(bounds.mean(axis=1), labels)
        np.testing.assert_array_equal(
            group.OpenMDArray("weight").ReadAsArray(), labels * 2
        )
        np.testing.assert_array_equal(
            made.get_dimension_values("lon_3"), [0.0, 10.0, 20.0]
        )

    @pytest.mark.parametrize("to_a_file", [False, True])
    def test_the_grid_of_the_result_is_not_taken_from_it(
        self, store, tmp_path, to_a_file
    ):
        """Metres of the result, beside degrees of the source."""
        path = {"path": tmp_path / "metres.nc"} if to_a_file else {}
        made = store.to_crs(3857, **path)
        assert made.epsg == 3857
        # A table that the operation left alone is not in EPSG:4326 for the degrees beside it.
        assert made.get_variable("lat_bnds").epsg != 4326
        assert made.geotransform == pytest.approx(made.get_variable("t").geotransform)
        assert abs(made.geotransform[5]) > 1e5

    @pytest.mark.parametrize("to_a_file", [False, True])
    def test_beside_a_band_dimension_called_y(self, tmp_path, to_a_file):
        """The rows are then called `yc`, and every latitude is asked whether it places the grid."""
        nc = NetCDF.read_file(_write(tmp_path / "source.nc", NORTH_FIRST, band="y"))
        path = {"path": tmp_path / "metres.nc"} if to_a_file else {}
        made = nc.to_crs(3857, **path)
        grid = made.get_variable("t").geotransform
        assert made.geotransform == pytest.approx(grid)
        assert abs(grid[5]) > 1e5
        assert _first_columns(made, TABLES) == TABLES

    def test_a_variable_that_is_added_goes_on_the_grid(self, store):
        """The axes of the tables have the labels of the grid as well, and are not taken for it."""
        made = store.crop(bbox=(-5, 5, 25, 45), epsg=4326)
        made.variables.set("twice", made.get_variable("t") * 2)
        group = made._working_group()
        names = [one.GetName() for one in group.OpenMDArray("twice").GetDimensions()]
        assert names == ["y", "x"]
