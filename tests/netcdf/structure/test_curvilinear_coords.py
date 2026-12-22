"""`curvilinear_coords()`: the public route to a variable's 2-D coordinate arrays (#1857).

`lon` / `lat` are 1-D axes on every grid, so a curvilinear variable's per-cell coordinates had no
public accessor. The oracle here is a raw GDAL multidim read, in file order, so a coordinate pair
that did not follow the north-up flip `read_array` applies would fail.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core

DATA = Path(__file__).parents[2] / "data" / "netcdf"
RASM = DATA / "none__4v__1d1-2d2-3d1__curv.nc"
ROMS = DATA / "cf__8v__1d3-2d3-3d1-4d1__curv-stag.nc"
WRF = DATA / "none__17v__1d1-2d5-3d6-4d5__stag-str.nc"
UNDECLARED = DATA / "none__5v__1d2-2d2-3d1__curv.nc"
REGULAR = DATA / "cf__5v__1d4-4d1__y-asc.nc"


def _variable(path: Path, name: str) -> NetCDFBase:
    """Open one variable of a fixture."""
    return NetCDFBase.read_file(str(path)).get_variable(name)


def _as_stored(path: Path, name: str) -> np.ndarray:
    """Read an array in file order, bypassing pyramids; the first plane of a stack."""
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    values = root.OpenMDArray(name).ReadAsArray()
    return values.reshape((-1, *values.shape[-2:]))[0]


@pytest.mark.parametrize(
    "path, name, lon_name, lat_name",
    [(RASM, "Tair", "xc", "yc"), (ROMS, "salt", "lon_rho", "lat_rho")],
)
def test_the_pair_lines_up_with_read_array(path, name, lon_name, lat_name):
    """Both arrays carry the cell order of the data, which `read_array` turns north-up."""
    variable = _variable(path, name)
    data = np.asarray(variable.io.read_array(band=0, unpack=False))
    np.testing.assert_array_equal(data[::-1], _as_stored(path, name))

    lon, lat = variable.curvilinear_coords()

    assert lon.shape == lat.shape == data.shape
    np.testing.assert_array_equal(lon[::-1], _as_stored(path, lon_name))
    np.testing.assert_array_equal(lat[::-1], _as_stored(path, lat_name))


@pytest.mark.parametrize("path, name", [(REGULAR, "temperature"), (UNDECLARED, "data")])
def test_none_without_declared_2d_coordinates(path, name):
    """A regular grid, and a store that never says which arrays are its coordinates."""
    assert _variable(path, name).curvilinear_coords() is None


def test_a_crop_answers_for_its_own_window():
    """The cropped variable reports the window's coordinates, not the source's."""
    source = _variable(ROMS, "zeta")
    cropped = source.crop(bbox=(-92, 28, -90, 29))
    lon, lat = cropped.curvilinear_coords()
    assert lon.shape == lat.shape == (cropped.rows, cropped.columns)
    assert lon.size < source.curvilinear_coords()[0].size


def test_the_arrays_are_the_callers_to_change():
    """Writing into the result does not reach the coordinates a crop keeps."""
    cropped = _variable(ROMS, "zeta").crop(bbox=(-92, 28, -90, 29))
    lon, _ = cropped.curvilinear_coords()
    lon[:] = 0.0
    assert not np.any(cropped.curvilinear_coords()[0] == 0.0)


def test_a_container_is_refused_by_name():
    """Each variable has its own grid, so a container has no single answer."""
    container = NetCDFBase.read_file(str(ROMS))
    with pytest.raises(ValueError, match=r"get_variable\('salt'\)\.curvilinear_coords"):
        container.curvilinear_coords()


def test_a_name_match_warns_at_the_caller():
    """The deprecated WRF-name fallback blames this file, where a user can see it."""
    variable = _variable(WRF, "IVGTYP")
    with pytest.warns(DeprecationWarning, match="XLONG") as caught:
        lon, _ = variable.curvilinear_coords()
    assert lon.shape == (60, 73)
    assert Path(caught[0].filename) == Path(__file__)


def test_set_coords_declares_the_pair_without_the_warning(recwarn):
    """Declaring the coordinates is the supported route for a store that omits them."""
    container = NetCDFBase.read_file(str(WRF)).set_coords(["XLONG", "XLAT"])
    lon, lat = container.get_variable("IVGTYP").curvilinear_coords()
    assert lon.shape == lat.shape == (60, 73)
    assert lon.max() < 0 < lat.min()
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def _write_packed_store(path: Path, *, fill: bool = True) -> None:
    """Write a 3x4 grid whose 2-D `lon` / `lat` are int16 counts of 0.01 degree.

    `lat` runs 40, 41, 42 up the file. With `fill`, its first cell is a declared fill value.
    """
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    dims = [
        root.CreateDimension("j", None, None, 3),
        root.CreateDimension("i", None, None, 4),
    ]
    text = gdal.ExtendedDataType.CreateString()
    col, row = np.meshgrid(np.arange(4), np.arange(3))
    lat = (row * 100 + 4000).astype("int16")
    if fill:
        lat[0, 0] = -32768
    counts = {"lon": (col * 100 + 1000).astype("int16"), "lat": lat}
    int16 = gdal.ExtendedDataType.Create(gdal.GDT_Int16)
    for name, units in (("lon", "degrees_east"), ("lat", "degrees_north")):
        array = root.CreateMDArray(name, dims, int16)
        array.SetScale(0.01)
        if fill:
            array.SetNoDataValueDouble(-32768)
        array.CreateAttribute("units", [], text).Write(units)
        array.Write(counts[name])
    float64 = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    field = root.CreateMDArray("field", dims, float64)
    field.CreateAttribute("coordinates", [], text).Write("lon lat")
    field.Write((row * 10.0 + col).copy())


@pytest.mark.parametrize("fill, corner", [(True, np.nan), (False, 40.0)])
def test_packed_coordinates_come_back_in_degrees(tmp_path, fill, corner):
    """Packed arrays are unpacked, and their fill value is a gap rather than a place."""
    _write_packed_store(tmp_path / "packed.nc", fill=fill)
    lon, lat = _variable(tmp_path / "packed.nc", "field").curvilinear_coords()
    np.testing.assert_allclose(lon, np.tile([10.0, 11.0, 12.0, 13.0], (3, 1)))
    np.testing.assert_allclose(
        lat, [[42.0] * 4, [41.0] * 4, [corner, 40.0, 40.0, 40.0]]
    )


def test_packed_coordinates_place_the_variable(tmp_path):
    """The geotransform is measured over the same arrays, so it is in degrees too."""
    _write_packed_store(tmp_path / "packed.nc")
    variable = _variable(tmp_path / "packed.nc", "field")
    assert variable.geotransform == pytest.approx((9.5, 1.0, 0.0, 42.5, 0.0, -1.0))
    np.testing.assert_allclose(variable.lat, [42.0, 41.0, 40.0])


def test_a_crop_masks_packed_coordinates_in_degrees(tmp_path):
    """`crop` shares the arrays, so a box in degrees finds the cells it covers."""
    _write_packed_store(tmp_path / "packed.nc")
    cropped = _variable(tmp_path / "packed.nc", "field").crop(
        bbox=(10.5, 40.5, 12.5, 42.5)
    )
    assert cropped.io.read_array().tolist() == [[21.0, 22.0], [11.0, 12.0]]


def test_a_classic_handle_gives_the_same_pair():
    """A store opened without the multidimensional API is read through its subdatasets."""
    pairs = []
    for multidimensional in (True, False):
        store = NetCDFBase.read_file(
            str(WRF), open_as_multi_dimensional=multidimensional
        )
        variable = store.get_variable("IVGTYP")
        with pytest.warns(DeprecationWarning, match="XLONG"):
            pair = variable.curvilinear_coords()
        pairs.append(pair)
    np.testing.assert_array_equal(pairs[0], pairs[1])
