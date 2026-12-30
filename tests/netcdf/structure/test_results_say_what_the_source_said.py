"""An operation that keeps the values of a variable keeps what the file says about them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.core

DATA = Path(__file__).resolve().parents[2] / "data" / "netcdf"
#: One file of ERA5 with 17 variables that have units, and one whose `t2m` names its coordinates.
MANY = DATA / "cf__20v__1d3-3d17__y-desc.nc"

#: Each operation in memory, and written slab by slab.
OPERATIONS = {
    "crop": lambda nc, **to: nc.crop(bbox=_inner(nc), **to),
    "to_crs": lambda nc, **to: nc.to_crs(3857, **to),
    "resample": lambda nc, **to: nc.resample(_twice_as_coarse(nc), **to),
}


def _grid(nc: NetCDF) -> NetCDF:
    """The first variable that lies on the map."""
    return nc.get_variable(nc._spatial_variable_names()[0])


def _inner(nc: NetCDF) -> list[float]:
    """The box one cell inside the grid."""
    grid = _grid(nc)
    left, width, _, top, _, height = grid.geotransform
    right, bottom = left + width * grid.columns, top + height * grid.rows
    return [left + width, bottom - height, right - width, top + height]


def _twice_as_coarse(nc: NetCDF) -> float:
    """A cell size that the grid does not have."""
    return 2 * abs(_grid(nc).geotransform[1])


def _written(name: str, source: Path, folder: Path, streamed: bool) -> Path:
    """The file of an operation, written in one step or in two."""
    path = folder / "result.nc"
    nc = NetCDF.read_file(source)
    if streamed:
        made = OPERATIONS[name](nc, path=path)
    else:
        made = OPERATIONS[name](nc)
        made.to_file(path)
    made.close()
    return path


def _units(path) -> dict[str, str]:
    """The units of the variables on three dimensions or on two."""
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    arrays = {name: root.OpenMDArray(name) for name in root.GetMDArrayNames()}
    return {
        name: array.GetUnit()
        for name, array in arrays.items()
        if len(array.GetDimensions()) >= 2
    }


@pytest.fixture
def temperature(tmp_path) -> Path:
    """`t2m` in kelvin, and `index`, which has no unit."""
    path = tmp_path / "source.nc"
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = []
    for name, values, unit in (
        ("latitude", [4.7, 4.6, 4.5, 4.4], "degrees_north"),
        ("longitude", [-75.5, -75.4, -75.3, -75.2], "degrees_east"),
    ):
        axes.append(root.CreateDimension(name, None, None, 4))
        axis = root.CreateMDArray(name, axes[-1:], number)
        axis.SetUnit(unit)
        axis.Write(np.array(values))
    for name, unit in (("t2m", "K"), ("index", None)):
        array = root.CreateMDArray(name, axes, number)
        if unit:
            array.SetUnit(unit)
        array.Write(np.full((4, 4), 290.0))
    return path


@pytest.mark.parametrize("streamed", [False, True], ids=["in memory", "to a path"])
@pytest.mark.parametrize("operation", OPERATIONS)
class TestTheUnitsOfTheData:
    """GDAL keeps `units` apart from the other attributes, and it was not asked for (#2144)."""

    def test_a_variable_keeps_its_unit(
        self, operation, streamed, temperature, tmp_path
    ):
        """And one without a unit gets none."""
        path = _written(operation, temperature, tmp_path, streamed)
        assert _units(path) == {"t2m": "K", "index": ""}


@pytest.mark.parametrize("streamed", [False, True], ids=["in memory", "to a path"])
@pytest.mark.parametrize("operation", ["crop", "resample"])
def test_so_do_the_variables_of_an_era5_file(operation, streamed, tmp_path):
    """All 17 of them. The grid has the poles, which no projection takes with their cells."""
    kept = _units(_written(operation, MANY, tmp_path, streamed))
    assert kept == _units(MANY)
    assert len(list(filter(None, kept.values()))) == 17


@pytest.mark.parametrize(
    "make",
    [
        lambda nc: nc.copy(),
        lambda nc: nc.crop(bbox=_inner(nc)),
        lambda nc: nc.resample(_twice_as_coarse(nc)),
        lambda nc: nc.to_crs(3857),
    ],
    ids=["copy", "crop", "resample", "to_crs"],
)
def test_the_metadata_in_memory_have_the_unit(make, temperature):
    """In the place where a file has it, before the result is saved."""
    variables = make(NetCDF.read_file(temperature)).metadata.variables
    assert (variables["t2m"].unit, variables["index"].unit or "") == ("K", "")
    assert "units" not in variables["t2m"].attributes


def test_so_has_a_variable_that_is_set(temperature):
    """Taken from another store, or with attributes of the caller's."""
    nc = NetCDF.read_file(temperature)
    raster = nc.get_variable("t2m")
    nc.variables.set("again", raster)
    nc.variables.set("celsius", raster, attrs={"units": "degC", "long_name": "warmth"})
    variables = nc.metadata.variables
    assert [variables[name].unit for name in ("again", "celsius")] == ["K", "degC"]
    assert variables["celsius"].attributes["long_name"] == "warmth"


def test_a_variable_saved_alone_keeps_its_unit(temperature, tmp_path):
    """Once, and not as an attribute beside the unit as well."""
    variable = NetCDF.read_file(temperature).get_variable("t2m")
    variable.to_file(tmp_path / "one.nc")
    assert _units(tmp_path / "one.nc") == {"t2m": "K"}
    variable.crop(bbox=[-75.45, 4.45, -75.25, 4.65]).to_file(tmp_path / "cut.nc")
    assert _units(tmp_path / "cut.nc") == {"t2m": "K"}


def test_a_result_in_another_unit_does_not_claim_the_old_one(temperature):
    """What an operation computes has no unit, for `K` is wrong for a square or a count."""
    variable = NetCDF.read_file(temperature).get_variable("t2m")
    for result in (variable * variable, variable > 280):
        assert "units" not in (result._variable_attrs or {})
