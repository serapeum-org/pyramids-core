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


def test_nor_does_one_whose_values_are_changed_in_place(temperature):
    """What else is known of the variable stays, and so does the unit when no value changes."""
    nc = NetCDF.read_file(temperature)
    variable = nc.get_variable("t2m")
    said = dict(variable._variable_attrs)
    variable.bands.change_no_data_value(-1.0, inplace=True)
    assert variable._variable_attrs == said
    variable.analysis.apply(lambda kelvin: kelvin - 273.15, inplace=True)
    assert said.pop("units") == "K"
    assert variable._variable_attrs == said
    nc.variables.set("celsius", variable)
    assert nc.metadata.variables["celsius"].unit in (None, "")


#: `t2m` says `coordinates = "number valid_time latitude longitude expver"`.
ERA5 = DATA / "cf__5v__1d4-3d1__geog__y-desc.nc"


def _attribute(path, variable: str, name: str) -> str | None:
    """An attribute of a variable in a file."""
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    attributes = {
        one.GetName(): one for one in root.OpenMDArray(variable).GetAttributes()
    }
    return attributes[name].Read() if name in attributes else None


def _listed(path) -> set[str]:
    """All the variables in a file."""
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    return set(root.GetMDArrayNames(["SHOW_ZERO_DIM=YES"]))


@pytest.fixture(params=[1, -1], ids=["north first", "south first"])
def transposed(request, tmp_path) -> Path:
    """Two variables on `(time, lon, lat)`, whose attributes name their dimensions."""
    path = tmp_path / "transposed.nc"
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    text = gdal.ExtendedDataType.CreateString()
    axes = []
    for name, values, unit in (
        ("time", [0, 1], "days since 2001-01-01"),
        ("lon", [1, 2, 3, 4, 5], "degrees_east"),
        ("lat", [4, 3, 2, 1][:: request.param], "degrees_north"),
    ):
        axes.append(root.CreateDimension(name, None, None, len(values)))
        axis = root.CreateMDArray(name, axes[-1:], number)
        axis.SetUnit(unit)
        axis.Write(np.array(values, float))
    for variable in ("v", "w"):
        array = root.CreateMDArray(variable, axes, number)
        for name, value in (
            ("coordinates", "lat lon"),
            ("cell_methods", "time: mean lat: maximum (lat of the platform)"),
            ("long_name", "lat by lon"),
        ):
            array.CreateAttribute(name, [], text).Write(value)
        array.Write(np.arange(40.0).reshape(2, 5, 4))
    return path


@pytest.mark.parametrize("streamed", [False, True], ids=["in memory", "to a path"])
@pytest.mark.parametrize("operation", OPERATIONS)
class TestTheNamesOfTheAxes:
    """The axes of these results are called `y` and `x`, and so do the attributes (#2138)."""

    def test_coordinates_names_what_is_there(self, operation, streamed, tmp_path):
        """In the order of the source, with the other names left alone."""
        path = _written(operation, ERA5, tmp_path, streamed)
        named = _attribute(path, "t2m", "coordinates")
        assert named == "number valid_time y x expver"
        assert set(named.split()) <= _listed(path)

    def test_rows_are_rows(self, operation, streamed, transposed, tmp_path):
        """Whichever comes first in the source; and prose is no list of names."""
        path = _written(operation, transposed, tmp_path, streamed)
        for name in ("v", "w"):
            methods = _attribute(path, name, "cell_methods")
            assert _attribute(path, name, "coordinates") == "y x"
            assert methods.startswith("time: mean y: maximum")
            assert _attribute(path, name, "long_name") == "lat by lon"


def test_a_variable_saved_alone_names_its_axes(tmp_path):
    """They are called `y` and `x` in its file as well."""
    NetCDF.read_file(ERA5).get_variable("t2m").to_file(tmp_path / "one.nc")
    named = _attribute(tmp_path / "one.nc", "t2m", "coordinates")
    assert named == "number valid_time y x expver"


def _axes(path, variable: str) -> list[str]:
    """What a file calls the rows and the columns of a variable."""
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    return [one.GetName() for one in root.OpenMDArray(variable).GetDimensions()][-2:]


def test_a_variable_that_was_cut_names_its_axes(transposed, tmp_path):
    """Saved alone after two operations."""
    variable = NetCDF.read_file(transposed).get_variable("v")
    variable.crop(bbox=[1.5, 1.5, 4.5, 3.5]).isel(time=0).to_file(tmp_path / "one.nc")
    named = _attribute(tmp_path / "one.nc", "v", "coordinates")
    assert named.split() == _axes(tmp_path / "one.nc", "v") == ["y", "x"]


def test_so_does_one_that_is_put_into_another_store(transposed, tmp_path):
    """The store has a `lat` and a `lon`, but of another length."""
    nc = NetCDF.read_file(transposed)
    nc.variables.set("cut", nc.get_variable("v").crop(bbox=[1.5, 1.5, 4.5, 3.5]))
    nc.to_file(tmp_path / "both.nc")
    for name in ("v", "cut"):
        named = _attribute(tmp_path / "both.nc", name, "coordinates")
        assert named.split() == sorted(
            _axes(tmp_path / "both.nc", name), key=_rows_first
        )
    assert _axes(tmp_path / "both.nc", "cut") != _axes(tmp_path / "both.nc", "v")


@pytest.mark.parametrize(
    "member, given", [("resample_variable", 2.0), ("reproject_variable", 3857)]
)
def test_so_does_one_that_is_replaced_in_its_store(member, given, transposed, tmp_path):
    """The other variable keeps the axes of the store, and their names."""
    nc = NetCDF.read_file(transposed)
    getattr(nc, member)("v", given)
    nc.to_file(tmp_path / "both.nc")
    named = _attribute(tmp_path / "both.nc", "v", "coordinates")
    assert set(named.split()) == set(_axes(tmp_path / "both.nc", "v"))
    assert _axes(tmp_path / "both.nc", "v") != _axes(tmp_path / "both.nc", "w")
    assert _attribute(tmp_path / "both.nc", "w", "coordinates") == "lat lon"


def _rows_first(name: str) -> bool:
    """The order in which the source names its axes."""
    return name.startswith(("lon", "x"))


def test_attributes_that_the_caller_gives_are_not_changed(transposed):
    """Only the ones that a variable brings are."""
    nc = NetCDF.read_file(transposed)
    cut = nc.get_variable("v").crop(bbox=[1.5, 1.5, 4.5, 3.5])
    nc.variables.set("cut", cut, attrs={"coordinates": "lat lon"})
    attributes = nc.metadata.variables["cut"].attributes
    assert attributes["coordinates"] == "lat lon"


@pytest.mark.parametrize("operation", OPERATIONS)
def test_a_list_of_names_is_left_as_it_is(operation, transposed):
    """CF asks for one text, and a store that has a list instead is still read and cut."""
    nc = NetCDF.read_file(transposed).copy()
    text = gdal.ExtendedDataType.CreateString()
    array = nc._raster.GetRootGroup().OpenMDArray("v")
    array.DeleteAttribute("coordinates")
    array.CreateAttribute("coordinates", [2], text).Write(["lat", "lon"])
    result = OPERATIONS[operation](nc).get_variable("v")
    assert "lat" in str(result._variable_attrs["coordinates"])


def test_axes_that_keep_their_names_are_named_as_before(tmp_path):
    """After saving the store."""
    nc = NetCDF.read_file(ERA5)
    nc.to_file(tmp_path / "all.nc")
    named = _attribute(tmp_path / "all.nc", "t2m", "coordinates")
    assert named == "number valid_time latitude longitude expver"
