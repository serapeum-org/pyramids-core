"""A variable without a dimension is in the saved file, as it was in the source (#2130).

GDAL lists such a variable only when it is asked to, and `CreateCopy` leaves it out of a copy made
from a file. The ensemble member `number` of an ERA5 file was lost that way.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF, NetCDFBase
from pyramids.netcdf.utils import _scalar_names

pytestmark = pytest.mark.core

DATA = Path(__file__).resolve().parents[2] / "data" / "netcdf"
ERA5 = DATA / "cf__5v__1d4-3d1__geog__y-desc.nc"
SHOW = ["SHOW_ZERO_DIM=YES"]


def _scalars(path, group: str = "") -> dict[str, tuple]:
    """The variables without a dimension: `{name: (value, unit, attributes)}`."""
    store = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    root = store.GetRootGroup()
    root = root.OpenGroup(group) if group else root
    found = {}
    for name in root.GetMDArrayNames(SHOW):
        array = root.OpenMDArray(name)
        if not array.GetDimensions():
            is_text = array.GetDataType().GetClass() == gdal.GEDTC_STRING
            value = array.Read() if is_text else array.ReadAsArray().tolist()
            attributes = {one.GetName(): one.Read() for one in array.GetAttributes()}
            found[name] = (value, array.GetUnit(), attributes)
    return found


@pytest.fixture
def store(tmp_path) -> Path:
    """A file with scalars at the root and in a group, and with a grid mapping variable."""
    path = tmp_path / "source.nc"
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    whole = gdal.ExtendedDataType.Create(gdal.GDT_Int16)
    axes = []
    for name, values in (("time", [0, 1]), ("lat", [3, 2, 1]), ("lon", [1, 2, 3, 4])):
        axes.append(root.CreateDimension(name, None, None, len(values)))
        root.CreateMDArray(name, axes[-1:], number).Write(np.array(values, float))
    root.CreateMDArray("v", axes, number).Write(np.arange(24.0).reshape(2, 3, 4))
    gain = root.CreateMDArray("gain", [], whole)
    gain.SetUnit("K")
    gain.SetNoDataValueDouble(-1)
    gain.Write(np.array(7, "int16"))
    root.CreateMDArray("site", [], gdal.ExtendedDataType.CreateString()).Write(
        ["Delft"]
    )
    mapping = root.CreateMDArray("my_crs", [], whole)
    text = gdal.ExtendedDataType.CreateString()
    mapping.CreateAttribute("grid_mapping_name", [], text).Write("latitude_longitude")
    group = root.CreateGroup("sensor")
    group.CreateMDArray("w", axes, number).Write(np.ones((2, 3, 4)))
    group.CreateMDArray("offset", [], number).Write(np.array(2.5))
    return path


WAYS = {
    "to_file": lambda nc, path: nc.to_file(path),
    "copy to a path": lambda nc, path: nc.copy(path),
    "copy, then to_file": lambda nc, path: nc.copy().to_file(path),
    "the fallback of to_file": lambda nc, path: nc._manual_netcdf_copy(path),
    "rename a variable": lambda nc, path: _renamed(nc).to_file(path),
    "rename a dimension": lambda nc, path: nc.rename_dims(valid_time="t").to_file(path),
    "crop": lambda nc, path: nc.crop(bbox=_inner(nc)).to_file(path),
    "crop to a path": lambda nc, path: nc.crop(bbox=_inner(nc), path=path),
    "to_crs": lambda nc, path: nc.to_crs(3857).to_file(path),
    "to_crs to a path": lambda nc, path: nc.to_crs(3857, path=path),
    "isel": lambda nc, path: nc.isel(valid_time=[0]).to_file(path),
    "reduce": lambda nc, path: nc.reduce("valid_time", "mean").to_file(path),
}


def _saved(nc: NetCDF, folder: Path) -> Path:
    """The file that the store is saved to."""
    nc.to_file(folder / "saved.nc")
    return folder / "saved.nc"


def _renamed(nc: NetCDF) -> NetCDF:
    """The store with its variable renamed, which happens in memory."""
    nc.variables.rename("t2m", "t")
    return nc


def _inner(nc: NetCDF) -> list[float]:
    """A box inside the store."""
    variable = nc.get_variable("t2m")
    left, width, _, top, _, height = variable.geotransform
    right, bottom = left + width * variable.columns, top + height * variable.rows
    return [left + width, bottom - height, right - width, top + height]


@pytest.mark.parametrize("way", WAYS)
def test_the_member_of_an_era5_file_is_saved(way, tmp_path):
    """`number` keeps its value, its unit and its attributes."""
    saved = tmp_path / "saved.nc"
    made = WAYS[way](NetCDF.read_file(ERA5), saved)
    del made
    assert _scalars(saved)["number"] == _scalars(ERA5)["number"]


@pytest.mark.parametrize("way", ["to_file", "copy to a path", "copy, then to_file"])
class TestAWholeCopy:
    """A copy of the store, on every kind of scalar."""

    def test_numbers_and_text(self, store, tmp_path, way):
        """The value, the unit and the type of attributes come across."""
        saved = tmp_path / "saved.nc"
        made = WAYS[way](NetCDF.read_file(store), saved)
        del made
        before, after = _scalars(store), _scalars(saved)
        assert after["gain"] == before["gain"]
        assert after["site"] == before["site"] == (["Delft"], "", {})

    def test_a_scalar_in_a_group(self, store, tmp_path, way):
        """It stays in its group."""
        saved = tmp_path / "saved.nc"
        made = WAYS[way](NetCDF.read_file(store), saved)
        del made
        assert _scalars(saved, "sensor")["offset"][0] == 2.5
        assert "offset" not in _scalars(saved)

    def test_the_grid_mapping_is_not_copied(self, store, tmp_path, way):
        """GDAL writes the one that it links to the variables."""
        saved = tmp_path / "saved.nc"
        made = WAYS[way](NetCDF.read_file(store), saved)
        del made
        assert "my_crs" not in _scalars(saved)


def test_an_operation_keeps_those_of_each_group(store):
    """Each stays in the group where the source has it."""
    root = NetCDF.read_file(store).isel(time=[0])._working_group()
    assert sorted(_scalar_names(root)) == ["gain", "site"]
    assert root.OpenMDArray("gain").ReadAsArray() == 7
    assert root.OpenGroup("sensor").OpenMDArray("offset").ReadAsArray() == 2.5


def test_a_variable_is_copied_alone(tmp_path):
    """It is a raster without groups, which has none to bring along."""
    variable = NetCDF.read_file(ERA5).get_variable("t2m")
    expected = variable.read_array()
    np.testing.assert_array_equal(variable.copy().read_array(), expected)
    np.testing.assert_array_equal(
        variable.copy(tmp_path / "one.nc").read_array(), expected
    )


def test_a_projected_file_has_one_grid_mapping(tmp_path):
    """The variable that GDAL writes, and no second one beside it."""
    saved = tmp_path / "saved.nc"
    NetCDF.read_file(DATA / "cf__4v__1d3-3d1__proj__y-desc.nc").to_file(saved)
    mappings = [
        name for name, one in _scalars(saved).items() if "grid_mapping_name" in one[2]
    ]
    assert len(mappings) == 1


def test_a_scalar_is_no_data_variable(store):
    """Carrying it in memory does not list it beside the rasters."""
    nc = NetCDF.read_file(store)
    assert nc.copy().variable_names == nc.variable_names == ["v", "sensor/w"]


@pytest.fixture
def station(tmp_path) -> Path:
    """A grid in metres, with the position of a station beside it."""
    path = tmp_path / "station.nc"
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    text = gdal.ExtendedDataType.CreateString()
    axes = []
    for name, values in (("t", [0, 1]), ("y", [50, 40, 30]), ("x", [10, 20, 30, 40])):
        axes.append(root.CreateDimension(name, None, None, len(values)))
        root.CreateMDArray(name, axes[-1:], number).Write(np.array(values, float))
    grid = root.CreateMDArray("v", axes, number)
    grid.Write(np.arange(24.0).reshape(2, 3, 4))
    grid.CreateAttribute("coordinates", [], text).Write("latitude longitude")
    for name, unit in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
        point = root.CreateMDArray(name, [], number)
        point.SetUnit(unit)
        point.CreateAttribute("standard_name", [], text).Write(name)
        point.Write(np.array(5.0))
    return path


@pytest.mark.parametrize(
    "make",
    [
        lambda nc, path: nc,
        lambda nc, path: nc.copy(),
        lambda nc, path: nc.isel(t=[0]),
        lambda nc, path: nc.rename_dims(t="when"),
        lambda nc, path: (nc.to_file(path), NetCDF.read_file(path))[1],
    ],
    ids=["the file", "copy", "isel", "rename_dims", "saved"],
)
def test_the_position_of_a_station_is_no_axis(make, station, tmp_path):
    """A scalar `longitude` in degrees moves neither the grid nor its CRS."""
    nc = make(NetCDF.read_file(station), tmp_path / "saved.nc")
    assert (nc.epsg, nc.crs) == (None, "")
    assert nc.x.tolist() == [10, 20, 30, 40]
    assert nc.y.tolist() == [50, 40, 30]
    assert nc.geotransform == (5.0, 10.0, 0, 55.0, 0, -10.0)
    assert "longitude" not in nc.metadata.variables


@pytest.mark.parametrize("make", [lambda nc: nc, lambda nc: nc.copy()])
def test_a_store_without_an_axis_gives_its_position(make):
    """A flight has no longitudes but the one of its airport, in a file with a group for each."""
    flights = make(NetCDF.read_file(DATA / "none__35v__1d35__groups-nc4.nc"))
    flight = flights.get_group("mozaic_flight_2012030403540535_ascent")
    np.testing.assert_allclose(flight.lon, [34.886665], rtol=1e-6)
    np.testing.assert_allclose(flight.y, [32.011391], rtol=1e-6)


def test_the_position_is_not_the_grid_of_a_store_without_axes(tmp_path):
    """No name leads to its axes, so it has GDAL's grid, wherever the station is."""
    path = tmp_path / "unnamed.nc"
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = [root.CreateDimension(n, None, None, k) for n, k in (("row", 3), ("col", 4))]
    root.CreateMDArray("v", axes, number).Write(np.ones((3, 4)))
    for name in ("lat", "lon"):
        root.CreateMDArray(name, [], number).Write(np.array(5.0))
    del root, axes, dataset
    nc = NetCDF.read_file(path)
    assert nc.lon.tolist() == nc.lat.tolist() == [5.0]
    assert nc.geotransform == (0.0, 1.0, 0, 512.0, 0, -1.0)


def test_a_variable_can_take_the_name_of_a_scalar(tmp_path):
    """Setting, renaming or adding one replaces the scalar, as when that was lost."""
    nc = NetCDF.read_file(ERA5)
    raster = nc.get_variable("t2m")
    nc.variables.set("number", raster)
    assert nc.get_variable("number").shape == raster.shape
    renamed = NetCDF.read_file(ERA5)
    renamed.variables.rename("t2m", "number")
    assert renamed.get_variable("number").shape == raster.shape
    added = NetCDF.read_file(ERA5)
    added.variables.add(renamed, "number")
    assert added.get_variable("number").shape == raster.shape
    assert "number" not in _scalars(_saved(added, tmp_path))


def _members() -> NetCDF:
    """Another variable, on three members."""
    return NetCDF.from_array(
        np.ones((3, 4, 5)),
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326),
        variable_name="ensemble",
        dims=ExtraDimensions(name="number", values=[0, 1, 2]),
    )


def _lifted(nc: NetCDF, label) -> NetCDF:
    """The store with its variable on a dimension named like the scalar."""
    nc.variables.set("t2m", nc.get_variable("t2m").expand_dims("number", label))
    return nc


def _with_members(nc: NetCDF) -> NetCDF:
    """The store with the variable of another one that has such a dimension."""
    nc.variables.add(_members())
    return nc


@pytest.mark.parametrize(
    "make, size",
    [
        (lambda nc: _lifted(nc, 0), 1),
        (lambda nc: _lifted(nc, None), 1),
        (_with_members, 3),
        (lambda nc: nc.rename_dims(valid_time="number"), 12),
        (lambda nc: nc.copy().rename_dims(valid_time="number"), 12),
    ],
    ids=["labelled", "without labels", "added", "renamed", "renamed in memory"],
)
def test_a_dimension_can_take_the_name_of_a_scalar(make, size, tmp_path):
    """The scalar gives way, for one name in a file is a dimension or a scalar."""
    make(NetCDF.read_file(ERA5)).to_file(tmp_path / "saved.nc")
    assert "number" not in _scalars(tmp_path / "saved.nc")
    saved = NetCDF.read_file(tmp_path / "saved.nc")
    assert saved.dimension_sizes["number"] == size
    for name in saved.variable_names:
        assert saved.get_variable(name).read_array().size


def test_one_that_cannot_be_copied_is_named(store, tmp_path, monkeypatch):
    """The rest of the file is written, and the warning says what is missing."""
    original = NetCDFBase._recreate_md_array

    def refuse(group, name, *args, **kwargs):
        if name == "gain":
            raise RuntimeError("no such type")
        return original(group, name, *args, **kwargs)

    monkeypatch.setattr(NetCDFBase, "_recreate_md_array", staticmethod(refuse))
    saved = tmp_path / "saved.nc"
    nc = NetCDF.read_file(store)
    with pytest.warns(UserWarning, match="'gain'.*no such type"):
        nc.to_file(saved)
    assert "site" in _scalars(saved)


def test_a_store_without_scalars_is_written_once(tmp_path, monkeypatch):
    """Nothing is added, and nothing is said."""
    monkeypatch.setattr(NetCDFBase, "_recreate_md_array", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        NetCDF.read_file(DATA / "cf__5v__1d4-4d1__y-asc.nc").to_file(tmp_path / "s.nc")
