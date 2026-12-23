"""Classic mode returns the longitudes the file stores (#1891).

GDAL's classic netCDF driver moves longitudes by -360 degrees when it judges them to lie past
the antimeridian. The multidimensional reader does not, so the two open modes disagreed about
where a cell is.
"""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf import GeoReference, NetCDF

pytestmark = pytest.mark.core

DATA = "tests/data/netcdf/"
OPTION = "GDAL_NETCDF_CENTERLONG_180"
SHIFTED = [
    ("none__4v__1d1-2d2-3d1__curv.nc", "xc"),
    ("none__5v__1d2-2d2-3d1__curv.nc", "longitude"),
]


def _stored(file: str, variable: str) -> tuple[np.ndarray, np.ndarray]:
    """The values in the file, north-up like every pyramids read, and which are not fill."""
    store = gdal.OpenEx(DATA + file, gdal.OF_MULTIDIM_RASTER)
    values = store.GetRootGroup().OpenMDArray(variable).ReadAsArray()[::-1]
    return values, np.abs(values) < 1e6


@pytest.mark.parametrize("multidimensional", [True, False], ids=["default", "classic"])
@pytest.mark.parametrize(("file", "variable"), SHIFTED)
class TestStoredLongitudes:
    """A 2-D longitude array reads as stored in either open mode."""

    def test_a_variable_reads_as_stored(self, file, variable, multidimensional):
        """`get_variable(...).read_array()` is the file's own array.

        Args:
            file: The fixture.
            variable: Its 2-D longitude.
            multidimensional: The open mode.
        """
        stored, valid = _stored(file, variable)
        nc = NetCDF.read_file(DATA + file, open_as_multi_dimensional=multidimensional)

        values = nc.get_variable(variable).read_array()

        np.testing.assert_array_equal(values[valid], stored[valid])

    def test_a_direct_read_is_as_stored(self, file, variable, multidimensional):
        """`_read_variable`, which `lon` and the plot coordinates go through, agrees.

        Args:
            file: The fixture.
            variable: Its 2-D longitude.
            multidimensional: The open mode.
        """
        stored, valid = _stored(file, variable)
        nc = NetCDF.read_file(DATA + file, open_as_multi_dimensional=multidimensional)

        values = np.squeeze(nc._read_variable(variable))

        np.testing.assert_array_equal(values[valid], stored[valid])


def test_the_grid_of_a_regular_file_does_not_depend_on_the_open_mode(tmp_path):
    """The driver moved the origin of a grid on a 1-D longitude axis past 180 as well.

    Args:
        tmp_path: pytest temp directory.
    """
    grid = GeoReference(geo=(200.0, 1.0, 0.0, 44.0, 0.0, -1.0), epsg=4326)
    cube = NetCDF.from_array(np.zeros((4, 5)), geo_ref=grid, variable_name="a")
    other = NetCDF.from_array(np.ones((4, 5)), geo_ref=grid, variable_name="b")
    cube.variables.set("b", other.get_variable("b"))
    path = tmp_path / "east_of_the_antimeridian.nc"
    cube.to_file(path)

    origins = [
        NetCDF.read_file(path, open_as_multi_dimensional=mode)
        .get_variable("a")
        .geotransform[0]
        for mode in (True, False)
    ]

    assert origins == [200.0, 200.0]


@pytest.mark.parametrize("before", [None, "YES"])
def test_the_driver_option_is_left_as_it_was(before):
    """Reading a classic variable does not change the caller's GDAL configuration.

    Args:
        before: The option's value when the read starts.
    """
    file, variable = SHIFTED[0]
    with gdal.config_options({OPTION: before}):
        nc = NetCDF.read_file(DATA + file, open_as_multi_dimensional=False)
        nc.get_variable(variable)
        nc._read_variable(variable)

        assert gdal.GetConfigOption(OPTION) == before
