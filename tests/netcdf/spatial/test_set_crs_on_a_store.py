"""A CRS that is set on a store reaches its variables (#2155).

Only the store object had it. A variable, a copy and the result of any operation had the CRS from
before, or none. So a store whose CRS is set has to be the same as one that is made with it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base._errors import ReadOnlyError
from pyramids.base.crs import sr_from_epsg
from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF

pytestmark = pytest.mark.core

DATA = Path(__file__).parents[2] / "data" / "netcdf"
METRES = (500000.0, 1000.0, 0.0, 4000000.0, 0.0, -1000.0)


def _store(epsg: int | None, geo: tuple = METRES, name: str = "t") -> NetCDF:
    """Two dates of a small grid, and a series beside it."""
    store = NetCDF.from_array(
        np.arange(32.0).reshape(2, 4, 4),
        geo_ref=GeoReference(geo=geo, epsg=epsg),
        variable_name=name,
        dims=ExtraDimensions(name="time", values=[0.0, 1.0]),
    )
    root = store._raster.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    time = root.OpenMDArray(name).GetDimensions()[:1]
    root.CreateMDArray("level", time, number).Write(np.array([1.0, 2.0]))
    store._invalidate_caches()
    return store


def _set_epsg(store: NetCDF, epsg: int) -> None:
    store.epsg = epsg


#: The ways to declare a CRS on a store.
WAYS = {
    "set_crs(epsg)": lambda store, epsg: store.spatial.set_crs(epsg=epsg),
    "set_crs(crs)": lambda store, epsg: store.spatial.set_crs(
        crs=sr_from_epsg(epsg).ExportToWkt()
    ),
    "epsg": _set_epsg,
}


def _told(store: NetCDF) -> dict:
    """What GDAL tells of each array: its unit, its attributes, its CRS and the axes of that."""
    root = store._raster.GetRootGroup()
    told = {}
    for name in root.GetMDArrayNames(["SHOW_ZERO_DIM=YES"]):
        array = root.OpenMDArray(name)
        srs = array.GetSpatialRef()
        attributes = {one.GetName(): one.Read() for one in array.GetAttributes()}
        told[name] = (
            array.GetUnit() or attributes.pop("units", ""),
            attributes,
            srs and (srs.GetAuthorityCode(None), srs.GetDataAxisToSRSAxisMapping()),
        )
    return told


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("before", [None, 32637, 4326])
class TestASetCrsReachesTheVariables:
    """On a store without a CRS, and on one with another."""

    def test_the_store_is_as_one_that_is_made_with_it(self, before, way):
        """In the arrays, the grid mapping and the axes, with nothing left of the CRS before."""
        store = _store(before)
        WAYS[way](store, 32636)
        assert _told(store) == _told(_store(32636))

    def test_all_that_is_made_from_it_has_it(self, before, way, tmp_path):
        """It is why one sets it."""
        store = _store(before)
        WAYS[way](store, 32636)
        store.to_file(tmp_path / "store.nc")
        made = {
            "the store": store,
            "a variable": store.get_variable("t"),
            "a copy": store.copy(),
            "a step": store.isel(time=0),
            "a mean": store.reduce("time", "mean"),
            "the mean of a variable": store.get_variable("t").reduce("time", "mean"),
            "a file": NetCDF.read_file(tmp_path / "store.nc"),
            "a variable of the file": NetCDF.read_file(
                tmp_path / "store.nc"
            ).get_variable("t"),
        }
        assert {name: one.epsg for name, one in made.items()} == dict.fromkeys(
            made, 32636
        )
        assert store.to_crs(4326).epsg == 4326


@pytest.mark.parametrize("change", ["replaced", "removed"])
@pytest.mark.parametrize("after", [32637, None])
def test_after_a_variable_was_changed(change, after, tmp_path):
    """`variables.set` leaves the old grid mapping, which nothing names any more."""
    store = _store(32636)
    store.variables.set("u", store.get_variable("t") + 1.0)
    if change == "replaced":
        store.variables.set("t", store.get_variable("t") - 1.0)
    else:
        store.variables.remove("t")
    store.spatial.set_crs(crs=sr_from_epsg(after).ExportToWkt() if after else "")
    store.to_file(tmp_path / "store.nc")
    for one in (store, NetCDF.read_file(tmp_path / "store.nc")):
        assert one.get_variable("u").epsg == after


@pytest.mark.parametrize("before", [None, 32637])
def test_a_cleared_crs_is_gone_everywhere(before, tmp_path):
    """An empty string declares that there is none."""
    store = _store(before)
    store.spatial.set_crs(crs="")
    store.to_file(tmp_path / "store.nc")
    saved = NetCDF.read_file(tmp_path / "store.nc")
    for one in (
        store,
        store.get_variable("t"),
        store.copy(),
        store.isel(time=0),
        saved,
    ):
        assert (one.epsg, one.crs) == (None, "")
    assert "spatial_ref" not in _told(store)


def test_geographic_axes_are_told_in_degrees():
    """The metres of the axes would contradict the CRS."""
    degrees = (10.0, 1.0, 0.0, 50.0, 0.0, -1.0)
    store = _store(32636, geo=degrees)
    store.spatial.set_crs(epsg=4326)
    assert _told(store) == _told(_store(4326, geo=degrees))
    assert store.get_variable("t").geotransform == degrees


@pytest.mark.parametrize(
    "before, after, unit", [(4326, 32636, "m"), (32636, 4326, "deg")]
)
def test_the_axes_of_a_file_follow_the_crs(before, after, unit, tmp_path):
    """GDAL keeps the unit of an axis beside its attributes there, and it would stay behind."""
    _store(before).to_file(tmp_path / "store.nc")
    store = NetCDF.read_file(tmp_path / "store.nc").copy()
    store.spatial.set_crs(epsg=after)
    store.to_file(tmp_path / "result.nc")
    told = _told(NetCDF.read_file(tmp_path / "result.nc"))
    assert [told[axis][0].startswith(unit) for axis in "xy"] == [True, True]
    names = {told[axis][1]["standard_name"] for axis in "xy"}
    assert len({name.startswith("projection_") for name in names}) == 1
    assert NetCDF.read_file(tmp_path / "result.nc").epsg == after


def test_what_a_file_says_of_its_axes_is_kept(tmp_path):
    """Kilometres stay kilometres, for the CRS says nothing else of them."""
    path = tmp_path / "store.nc"
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = []
    for name, values in (("y", [3.0, 2.0, 1.0]), ("x", [1.0, 2.0, 3.0])):
        axes.append(root.CreateDimension(name, None, None, 3))
        axis = root.CreateMDArray(name, axes[-1:], number)
        axis.SetUnit("km")
        axis.Write(np.array(values))
    for group, name in ((root, "t"), (root.CreateGroup("sensor"), "w")):
        group.CreateMDArray(name, axes, number).Write(np.ones((3, 3)))
    del dataset, root, axes, axis, group
    store = NetCDF.read_file(path).copy()
    store.spatial.set_crs(epsg=32636)
    assert [_told(store)[axis][0] for axis in "xy"] == ["km", "km"]
    assert {store.get_variable(name).epsg for name in ("t", "sensor/w")} == {32636}


@pytest.mark.parametrize(
    "file, on_the_map, not_on_it",
    [
        (
            "none__17v__1d1-2d5-3d6-4d5__stag-str.nc",
            ("T", "W", "U", "V", "MAPFAC_U", "MAPFAC_V", "XLAT"),
            ("ZNU",),
        ),
        ("cf__8v__1d3-2d3-3d1-4d1__curv-stag.nc", ("salt", "zeta", "h", "lat_rho"), ()),
    ],
    ids=["WRF", "ROMS"],
)
def test_variables_on_staggered_axes_have_it_too(file, on_the_map, not_on_it):
    """The wind of WRF lies on `west_east_stag`, a name that no list of axes has."""
    store = NetCDF.read_file(DATA / file).copy()
    store.spatial.set_crs(epsg=32636)
    root = store._raster.GetRootGroup()
    assert {
        name: store.get_variable(name).epsg for name in on_the_map
    } == dict.fromkeys(on_the_map, 32636)
    for name in not_on_it:
        assert root.OpenMDArray(name).GetSpatialRef() is None


def test_bounds_have_no_crs():
    """They are numbers of the axis, although they have two dimensions."""
    store = _store(None)
    root = store._raster.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    rows = root.OpenMDArray("t").GetDimensions()[1]
    pair = root.CreateDimension("bnds", None, None, 2)
    root.CreateMDArray("y_bnds", [rows, pair], number).Write(np.ones((4, 2)))
    store._invalidate_caches()
    store.spatial.set_crs(epsg=32636)
    assert store._raster.GetRootGroup().OpenMDArray("y_bnds").GetSpatialRef() is None


def test_the_crs_among_the_global_attributes_does_not_come_back():
    """`DatasetCollection.to_netcdf` writes it there, and a store without a CRS is read by it."""
    store = _store(None)
    root = store._raster.GetRootGroup()
    text = gdal.ExtendedDataType.CreateString()
    for name, value in (
        ("GeoTransform", " ".join(map(str, METRES))),
        ("epsg", "32637"),
        ("crs_wkt", sr_from_epsg(32637).ExportToWkt()),
    ):
        root.CreateAttribute(name, [], text).Write(value)
    store._invalidate_caches()
    store.spatial.set_crs(crs="")
    assert (store.epsg, store.copy().epsg) == (None, None)


def test_a_read_only_file_is_refused(tmp_path):
    """Before anything is changed."""
    _store(32637).to_file(tmp_path / "store.nc")
    store = NetCDF.read_file(tmp_path / "store.nc")
    with pytest.raises(ReadOnlyError):
        store.spatial.set_crs(epsg=32636)
    assert store.get_variable("t").epsg == 32637
