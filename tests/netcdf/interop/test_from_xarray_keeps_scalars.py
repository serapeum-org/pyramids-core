"""`from_xarray` writes what has no dimension: a mean, the member of an ensemble, a chosen date (#2139)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from osgeo import gdal

try:
    import xarray as xr
except ImportError:  # the `interop` marker skips the tests that need it
    xr = None

from pyramids.base.crs import sr_from_epsg
from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.interop


@pytest.fixture
def cube():
    """Two steps of a small grid."""
    return xr.Dataset(
        {"v": (("time", "y", "x"), np.arange(24.0).reshape(2, 3, 4))},
        coords={
            "time": np.array(["2020-01-01", "2020-01-02"], "datetime64[ns]"),
            "y": [3.0, 2.0, 1.0],
            "x": [1.0, 2.0, 3.0, 4.0],
        },
    )


def _read(path, name: str) -> tuple:
    """`(value, unit, number of dimensions)` of a variable in a file."""
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    array = root.OpenMDArray(name)
    is_text = array.GetDataType().GetClass() == gdal.GEDTC_STRING
    value = array.Read()[0] if is_text else array.ReadAsArray().tolist()
    return value, array.GetUnit(), len(array.GetDimensions())


@pytest.mark.parametrize("written", ["at once", "from the store"])
@pytest.mark.parametrize("add", ["assign", "assign_coords"])
@pytest.mark.parametrize(
    "given, expected",
    [
        (7, (7, "", 0)),
        (1.5, (1.5, "", 0)),
        (((), 1.5, {"units": "K"}), (1.5, "K", 0)),
        ("Delft", ("Delft", "", 0)),
        (np.timedelta64(36, "h"), (129600.0, "seconds", 0)),
    ],
    ids=["integer", "number", "with a unit", "text", "duration"],
)
def test_a_value_is_in_the_file(cube, add, given, expected, written, tmp_path):
    """As a variable and as a coordinate, and after the store is saved once more."""
    dataset = getattr(cube, add)(one=given)
    if written == "at once":
        NetCDF.from_xarray(dataset, path=tmp_path / "out.nc")
    else:
        NetCDF.from_xarray(dataset).to_file(tmp_path / "out.nc")
    assert _read(tmp_path / "out.nc", "one") == expected


def test_the_date_of_a_chosen_step_is_kept(cube, tmp_path):
    """`isel(time=1)` leaves `time` without a dimension, with the units that it is written in."""
    NetCDF.from_xarray(cube.isel(time=1), path=tmp_path / "out.nc")
    value, units, dimensions = _read(tmp_path / "out.nc", "time")
    assert (value, units[:24], dimensions) == (
        1577923200,
        "seconds since 1970-01-01",
        0,
    )


def test_a_mean_is_a_variable(cube, tmp_path):
    """A dataset whose variables have no dimension at all beside one that has."""
    dataset = cube.assign(mean=cube["v"].mean())
    nc = NetCDF.from_xarray(dataset, path=tmp_path / "out.nc")
    assert _read(tmp_path / "out.nc", "mean") == (11.5, "", 0)
    assert nc.variable_names == ["v"]


@pytest.mark.lazy
def test_a_lazy_value_is_written(cube, tmp_path):
    """One that dask has not computed yet."""
    lazy = cube.chunk({"time": 1})
    NetCDF.from_xarray(lazy.assign(mean=lazy["v"].mean()), path=tmp_path / "out.nc")
    assert _read(tmp_path / "out.nc", "mean") == (11.5, "", 0)


def test_the_grid_mapping_is_written_once(cube, tmp_path):
    """The scalar that holds the CRS is not written beside the one that GDAL makes of it."""
    crs = {"crs_wkt": sr_from_epsg(4326).ExportToWkt()}
    dataset = cube.assign_coords(spatial_ref=((), 0, crs), number=7)
    nc = NetCDF.from_xarray(dataset, path=tmp_path / "out.nc")
    root = gdal.OpenEx(str(tmp_path / "out.nc"), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    names = root.GetMDArrayNames(["SHOW_ZERO_DIM=YES"])
    scalars = {name for name in names if not root.OpenMDArray(name).GetDimensions()}
    assert (nc.epsg, scalars) == (4326, {"crs", "number"})


def test_a_coordinate_that_cannot_be_written_is_named(cube, tmp_path):
    """GDAL has no type for a flag. The data beside it are written, and the caller hears of it."""
    dataset = cube.assign_coords(valid=True, number=7)
    with pytest.warns(UserWarning, match="'valid' is left out.*bool") as caught:
        NetCDF.from_xarray(dataset, path=tmp_path / "out.nc")
    assert caught[0].filename == __file__
    assert _read(tmp_path / "out.nc", "number") == (7, "", 0)


@pytest.mark.parametrize(
    "add, flag",
    [
        ("assign", True),
        ("assign", ("time", [True, False])),
        ("assign_coords", ("time", [True, False])),
    ],
    ids=["single variable", "variable", "coordinate"],
)
def test_what_belongs_to_the_data_is_refused(cube, add, flag):
    """A variable is what the caller wants written, and a coordinate of each step labels it."""
    dataset = getattr(cube, add)(valid=flag)
    with pytest.raises(ValueError, match="not supported: bool"):
        NetCDF.from_xarray(dataset)


def test_nothing_is_said(cube):
    """Since nothing is lost."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        NetCDF.from_xarray(cube.assign_coords(number=7))
