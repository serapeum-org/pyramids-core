"""A band dimension may have the name of a map axis: `lat`, `lon`, `y`, `x` (#2123)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from osgeo import gdal, osr
from shapely.geometry import box

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF
from pyramids.netcdf.engines.interop import write_multidim_netcdf

VALUES = np.arange(60.0).reshape(3, 4, 5)
LABELS = [1.0, 2.0, 3.0]
CORNER = (30.0, 20.0)
NAMES = ["lat", "lon", "latitude", "longitude", "y", "x", "Lat", "level", "northing"]


def _built(name: str, epsg: int = 4326, **how) -> NetCDF:
    """`v` on `(name, rows, columns)`, with its corner at `(30, 20)`."""
    return NetCDF.from_array(
        VALUES,
        geo_ref=GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=epsg),
        variable_name="v",
        dims=ExtraDimensions(name=name, values=LABELS),
        **how,
    )


def _attributes(path: Path, name: str) -> set[str]:
    """The attributes of an array in a file, its unit included."""
    store = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    array = store.GetRootGroup().OpenMDArray(name)
    found = {one.GetName() for one in array.GetAttributes()}
    return found | ({"units"} if array.GetUnit() else set())


def _check(store: NetCDF, name: str) -> None:
    """The values, the labels and the place are those that :func:`_built` was given."""
    variable = store.get_variable("v")
    np.testing.assert_array_equal(variable.read_array(), VALUES)
    assert variable._band_dim_names == (name,)
    assert list(variable._band_dim_values_map[name]) == LABELS
    assert (variable.geotransform[0], variable.geotransform[3]) == CORNER
    assert (store.geotransform[0], store.geotransform[3]) == CORNER


@pytest.mark.parametrize("epsg", [4326, 32636], ids=["degrees", "metres"])
@pytest.mark.parametrize("name", NAMES)
def test_an_array_is_read_back_as_it_was_given(tmp_path, name, epsg):
    """`lat` gave `(4, 3, 5)`, and `y` raised `A dimension with same name already exists`."""
    built = _built(name, epsg)
    _check(built, name)
    built.to_file(tmp_path / "saved.nc")
    _check(NetCDF.read_file(tmp_path / "saved.nc"), name)


@pytest.mark.parametrize("name", NAMES)
def test_an_array_written_straight_to_a_file(tmp_path, name):
    """`path=` does not go through memory, and GDAL gives the attributes there too."""
    _built(name, path=tmp_path / "direct.nc")
    _check(NetCDF.read_file(tmp_path / "direct.nc"), name)


@pytest.mark.parametrize("save", ["to_file", "copy", "path"])
@pytest.mark.parametrize("name", ["lat", "lon", "y", "x"])
def test_a_band_axis_says_nothing_of_the_map(tmp_path, name, save):
    """GDAL gives anything called `lat` the standard name `latitude` as it writes the CRS."""
    path = tmp_path / "saved.nc"
    epsg = 4326 if name in ("lat", "lon") else 32636
    if save == "path":
        _built(name, epsg, path=path)
    else:
        getattr(_built(name, epsg), save)(path)
    assert _attributes(path, name) == set()


def test_the_attributes_that_the_caller_gives_are_kept(tmp_path):
    """Only what GDAL adds is taken off."""
    given = {"standard_name": "grid_latitude", "units": "degrees", "note": "stations"}
    NetCDF.from_array(
        VALUES,
        geo_ref=GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=4326),
        variable_name="v",
        dims=ExtraDimensions(name="lat", values=LABELS, attrs={"lat": given}),
    ).to_file(tmp_path / "saved.nc")
    store = gdal.OpenEx(str(tmp_path / "saved.nc"), gdal.OF_MULTIDIM_RASTER)
    array = store.GetRootGroup().OpenMDArray("lat")
    read = {one.GetName(): one.Read() for one in array.GetAttributes()}
    assert {**read, "units": array.GetUnit()} == given
    _check(NetCDF.read_file(tmp_path / "saved.nc"), "lat")


def test_a_band_axis_without_labels(tmp_path):
    """There is no array to take an attribute off."""
    unlabelled = _built("lat").get_variable("v")
    unlabelled._band_axes = unlabelled._band_axes.labelled({"lat": None})
    store = NetCDF.from_array(
        np.zeros((4, 5)),
        geo_ref=GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=4326),
        variable_name="other",
    )
    store.variables.set("v", unlabelled)
    store.to_file(tmp_path / "saved.nc")
    again = NetCDF.read_file(tmp_path / "saved.nc").get_variable("v")
    np.testing.assert_array_equal(again.read_array(), VALUES)
    assert again._band_dim_values_map == {"lat": None}


def test_a_raster_axis_keeps_its_attributes(tmp_path):
    """A store on `(time, lat, lon)` has no other rows and columns than `lat` and `lon`."""
    _built("time", spatial_names=("lat", "lon")).to_file(tmp_path / "saved.nc")
    assert {"standard_name", "units"} <= _attributes(tmp_path / "saved.nc", "lat")
    assert {"standard_name", "units"} <= _attributes(tmp_path / "saved.nc", "lon")


def test_raster_axes_that_gdal_does_not_know_by_name(tmp_path):
    """The rows are `northing` here, and only `lat` looked like rows."""
    built = _built("lat", spatial_names=("northing", "easting"))
    _check(built, "lat")
    built.to_file(tmp_path / "saved.nc")
    _check(NetCDF.read_file(tmp_path / "saved.nc"), "lat")


def test_a_raster_axis_and_a_band_axis_of_one_name_are_refused():
    """The caller named both, so neither can be given another name."""
    with pytest.raises(ValueError, match="'lat'.*band dimension"):
        _built("lat", spatial_names=("lat", "lon"))


def _uneven(path: Path, dims: tuple[str, ...], south_first: bool) -> Path:
    """`v` on `dims`, with coordinates that are not evenly spaced, as Gaussian latitudes."""
    sizes = {"t": 2, "y": 4, "x": 5, "lat": 4, "lon": 5}
    north, east = np.array([88.572, 86.723, 84.862, 82.999]), 30.0 + np.arange(5) ** 1.1
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    real = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = {}
    for name in dict.fromkeys(dims):
        axes[name] = root.CreateDimension(name, None, None, sizes[name])
        axis = root.CreateMDArray(name, [axes[name]], real)
        if name in ("y", "lat"):
            axis.SetUnit("degrees_north")
            axis.Write(np.ascontiguousarray(north[::-1] if south_first else north))
        elif name in ("x", "lon"):
            axis.SetUnit("degrees_east")
            axis.Write(east)
        else:
            axis.Write(np.arange(2.0))
    shape = [sizes[name] for name in dims]
    array = root.CreateMDArray("v", [axes[name] for name in dims], real)
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(4326)
    array.SetSpatialRef(crs)
    array.Write(np.arange(np.prod(shape), dtype="float64").reshape(shape))
    return path


@pytest.mark.parametrize("south_first", [False, True], ids=["north up", "south up"])
@pytest.mark.parametrize(
    "dims",
    ["lat lat lon", "t lat lat lon", "t y y x", "t lon lat lon", "t x y x"],
)
def test_a_variable_that_uses_its_rows_twice_keeps_its_place(
    tmp_path, dims, south_first
):
    """The rows' own coordinate places it, although a band dimension has the same name."""
    names = tuple(dims.split())
    plain = _uneven(tmp_path / "plain.nc", ("t", *names[-2:]), south_first)
    twice = _uneven(tmp_path / "twice.nc", names, south_first)
    expected = NetCDF.read_file(plain).get_variable("v").geotransform
    variable = NetCDF.read_file(twice).get_variable("v")
    assert variable.geotransform == pytest.approx(expected)


def _file(path: Path, dims: tuple[str, ...]) -> Path:
    """`v` on `dims`, where `lat` and `lon` are the only axes that say what they are."""
    sizes = {"t": 2, "y": 4, "x": 5, "lat": 4, "lon": 5}
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    real = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = {
        name: root.CreateDimension(name, None, None, sizes[name])
        for name in dict.fromkeys(dims)
    }
    for name, dimension in axes.items():
        axis = root.CreateMDArray(name, [dimension], real)
        axis.Write((10.0 if name in ("lat", "lon") else 0.0) + np.arange(sizes[name]))
        if name in ("lat", "lon"):
            axis.SetUnit("degrees_north" if name == "lat" else "degrees_east")
    shape = [sizes[name] for name in dims]
    array = root.CreateMDArray("v", [axes[name] for name in dims], real)
    array.Write(np.arange(np.prod(shape), dtype="float64").reshape(shape))
    return path


@pytest.mark.parametrize(
    "dims",
    [("y", "lat", "lon"), ("x", "lat", "lon"), ("t", "y", "lat", "lon")],
    ids=" ".join,
)
def test_a_variable_with_such_a_band_axis_is_saved(tmp_path, dims):
    """`to_file` raised `A dimension with same name already exists`."""
    variable = NetCDF.read_file(_file(tmp_path / "in.nc", dims)).get_variable("v")
    variable.to_file(tmp_path / "out.nc")
    again = NetCDF.read_file(tmp_path / "out.nc").get_variable("v")
    np.testing.assert_array_equal(again.read_array(), variable.read_array())
    assert again.geotransform == pytest.approx(variable.geotransform)
    assert again._band_dim_names == variable._band_dim_names


def test_a_repeated_dimension_with_the_name_of_the_rows_is_saved(tmp_path):
    """`v` on `(t, y, y, x)` has two axes on `y`: a band axis, and the rows."""
    variable = NetCDF.read_file(_file(tmp_path / "in.nc", ("t", "y", "y", "x")))
    variable = variable.get_variable("v")
    variable.to_file(tmp_path / "out.nc")
    again = NetCDF.read_file(tmp_path / "out.nc").get_variable("v")
    np.testing.assert_array_equal(again.read_array(), variable.read_array())
    assert again._band_dim_names == ("t", "y")


@pytest.mark.parametrize("name", ["lat", "lon", "y", "x"])
def test_an_operation_that_writes_its_result_to_a_file(tmp_path, name):
    """`path=` writes slab by slab, on the names `y` and `x`, for most stores."""
    built = _built(name)
    area = gpd.GeoDataFrame(geometry=[box(31.0, 17.0, 34.0, 19.0)], crs=4326)
    built.crop(area, path=tmp_path / "part.nc")
    part = NetCDF.read_file(tmp_path / "part.nc").get_variable("v")
    kept = built.crop(area).get_variable("v")
    np.testing.assert_array_equal(part.read_array(), VALUES[:, 1:3, 1:4])
    np.testing.assert_array_equal(kept.read_array(), VALUES[:, 1:3, 1:4])
    assert part._band_dim_names == (name,)
    assert part.geotransform == pytest.approx(kept.geotransform)


@pytest.mark.parametrize("wkt", [None, 4326], ids=["no CRS", "CRS"])
@pytest.mark.parametrize(
    "dims",
    [("lat", "y", "x"), ("lon", "y", "x"), ("y", "lat", "lon"), ("t", "lat", "lon")],
    ids=" ".join,
)
def test_a_store_written_from_a_specification(tmp_path, dims, wkt):
    """`from_xarray` builds its store in this way, and it called both `lat` and `y` the rows."""
    crs = None
    if wkt:
        crs = osr.SpatialReference()
        crs.ImportFromEPSG(wkt)
        crs = crs.ExportToWkt()
    band, rows, columns = dims
    write_multidim_netcdf(
        tmp_path / "written.nc",
        dict(zip(dims, VALUES.shape)),
        {
            band: (np.array(LABELS), {}),
            rows: (19.5 - np.arange(4.0), {}),
            columns: (30.5 + np.arange(5.0), {}),
        },
        {"v": (dims, VALUES, {})},
        {},
        crs_wkt=crs,
    )
    _check(NetCDF.read_file(tmp_path / "written.nc"), band)
    assert _attributes(tmp_path / "written.nc", band) == set()


@pytest.mark.parametrize("beside", [("lat",), ("lat", "month"), ("month", "lat")])
def test_another_variable_on_the_band_axis_changes_nothing(tmp_path, beside):
    """A `weight(lat)` made `lat` the rows of the whole store, and `(3, 4, 5)` came back `(4, 3, 5)`."""
    sizes = {"lat": 3, "y": 4, "x": 5, "month": 2}
    write_multidim_netcdf(
        tmp_path / "written.nc",
        sizes,
        {
            "lat": (np.array(LABELS), {}),
            "y": (19.5 - np.arange(4.0), {}),
            "x": (30.5 + np.arange(5.0), {}),
        },
        {
            "weight": (beside, np.ones([sizes[name] for name in beside]), {}),
            "v": (("lat", "y", "x"), VALUES, {}),
        },
        {},
    )
    _check(NetCDF.read_file(tmp_path / "written.nc"), "lat")


def test_a_store_with_two_grids(tmp_path):
    """`lat` is the bands of one variable and the rows of another, so it stays a map axis."""
    write_multidim_netcdf(
        tmp_path / "written.nc",
        {"lat": 3, "lon": 2, "y": 4, "x": 5},
        {
            "lat": (np.array([12.5, 11.5, 10.5]), {}),
            "lon": (np.array([40.5, 41.5]), {}),
            "y": (19.5 - np.arange(4.0), {}),
            "x": (30.5 + np.arange(5.0), {}),
        },
        {
            "other": (("lat", "lon"), np.arange(6.0).reshape(3, 2), {}),
            "v": (("lat", "y", "x"), VALUES, {}),
        },
        {},
    )
    store = NetCDF.read_file(tmp_path / "written.nc")
    other = store.get_variable("other")
    assert (other.geotransform[0], other.geotransform[3]) == (40.0, 13.0)
    assert "axis" in _attributes(tmp_path / "written.nc", "lat")
    variable = store.get_variable("v")
    np.testing.assert_array_equal(variable.read_array(), VALUES)
    assert (variable.geotransform[0], variable.geotransform[3]) == CORNER


def _beside(name: str) -> NetCDF:
    """`v` on `(name, rows, columns)`, and before it a variable of the same grid without bands."""
    plain = NetCDF.from_array(
        np.zeros((4, 5)),
        geo_ref=GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=4326),
        variable_name="plain",
    )
    store = _built(name)
    store.variables.set("plain", plain.get_variable("plain"))
    assert store.variable_names[0] == "plain"
    return store


@pytest.mark.parametrize(
    "operation",
    [
        lambda store, name: store.reduce(name, "mean"),
        lambda store, name: store.cumsum(name),
        lambda store, name: store.reduce(name, "mean", groupby=[0, 0, 1]),
        lambda store, name: NetCDF.from_dict(store.to_dict()),
        lambda store, name: NetCDF.merge([store]),
    ],
    ids=["reduce", "cumsum", "groups", "dictionary", "merge"],
)
@pytest.mark.parametrize("build", [_built, _beside], ids=["alone", "beside"])
@pytest.mark.parametrize("name", ["y", "x", "lat", "level"])
def test_a_store_keeps_its_place_through_an_operation(tmp_path, name, build, operation):
    """The rows `yc` lost their attributes, and the store was at `(30, 512)` or `(30, 3.5)`."""
    result = operation(build(name), name)
    result.to_file(tmp_path / "saved.nc")
    for store in (result, NetCDF.read_file(tmp_path / "saved.nc")):
        assert (store.geotransform[0], store.geotransform[3]) == CORNER
        assert store.lat.tolist() == [19.5, 18.5, 17.5, 16.5]
        assert store.lon.tolist() == [30.5, 31.5, 32.5, 33.5, 34.5]
        place = store.get_variable("v").geotransform
        assert (place[0], place[3]) == CORNER


@pytest.mark.parametrize("name", ["y", "x", "level"])
@pytest.mark.parametrize(
    "compute",
    [
        lambda v: v,
        lambda v: v * 1.0,
        lambda v: v.isel(**{v._band_dim_names[0]: [0, 1, 2]}),
    ],
    ids=["read", "computed", "cut"],
)
def test_the_cells_of_the_map_are_weighted(name, compute):
    """A computed variable took the band dimension `y` for its rows, and refused."""
    variable = compute(_built(name).get_variable("v"))
    weights = np.arange(1.0, 21.0).reshape(4, 5)
    expected = [np.average(plane, weights=weights) for plane in VALUES]
    np.testing.assert_allclose(
        variable.weighted(weights).read_array().ravel(), expected
    )
