"""The result of an operation has its variables in the groups where the source has them (#2140).

It had a variable at its root whose name was `sensor/w`, and netCDF allows no `/` in a name. So all
was well in memory, and the result could not be saved.
"""

from __future__ import annotations

import shutil
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base.crs import sr_from_epsg
from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF

DATA = Path(__file__).parents[2] / "data" / "netcdf"

pytestmark = pytest.mark.core

NAMES = {"v", "sensor/w", "sensor/deep/w", "other/w"}


def _store(path: Path, *, at_the_root: bool) -> Path:
    """A `w` in each of three groups, one of them in another, and maybe a `v` at the root."""
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = []
    for name, values, unit in (
        ("time", [0, 1, 2], "days since 2001-01-01"),
        ("lat", [4, 3, 2, 1], "degrees_north"),
        ("lon", [1, 2, 3, 4, 5], "degrees_east"),
    ):
        axes.append(root.CreateDimension(name, None, None, len(values)))
        axis = root.CreateMDArray(name, axes[-1:], number)
        axis.SetUnit(unit)
        axis.Write(np.array(values, float))
    sensor = root.CreateGroup("sensor")
    places = {
        "v": root,
        "sensor/w": sensor,
        "sensor/deep/w": sensor.CreateGroup("deep"),
        "other/w": root.CreateGroup("other"),
    }
    for step, (name, group) in enumerate(places.items()):
        if group is root and not at_the_root:
            continue
        array = group.CreateMDArray(name.rpartition("/")[2], axes, number)
        array.SetUnit("K")
        array.SetSpatialRef(sr_from_epsg(4326))
        array.Write(100.0 * step + np.arange(60.0).reshape(3, 4, 5))
    sensor.CreateMDArray("offset", [], number).Write(np.array(2.5))
    sensor.CreateMDArray("quality", axes[:1], number).Write(np.array([1.0, 2.0, 3.0]))
    return path


@pytest.fixture
def grouped(tmp_path) -> Path:
    """The store with a grid at the root as well."""
    return _store(tmp_path / "source.nc", at_the_root=True)


@pytest.fixture(params=[True, False], ids=["a grid at the root", "all in groups"])
def either(request, tmp_path) -> Path:
    """Both stores. In the second one only the groups use the `time` of the root."""
    return _store(tmp_path / "source.nc", at_the_root=request.param)


BOX = [1.5, 1.5, 4.5, 3.5]
#: `(operation on a store or on a variable, whether it can write to a path itself)`
OPERATIONS = {
    "isel": (lambda one, **to: one.isel(time=[0, 2]), False),
    "reduce": (lambda one, **to: one.reduce("time", "mean"), False),
    "crop": (lambda one, **to: one.crop(bbox=BOX, **to), True),
    "to_crs": (lambda one, **to: one.to_crs(3857, **to), True),
    "resample": (lambda one, **to: one.resample(2.0, **to), True),
}
WAYS = [
    pytest.param(name, streamed, id=f"{name}{' to a path' if streamed else ''}")
    for name, (_, writes) in OPERATIONS.items()
    for streamed in ([False, True] if writes else [False])
]


def _written(name: str, streamed: bool, source: Path, folder: Path) -> Path:
    """The file of an operation on the store."""
    path = folder / "result.nc"
    operation = OPERATIONS[name][0]
    if streamed:
        operation(NetCDF.read_file(source), path=path).close()
    else:
        operation(NetCDF.read_file(source)).to_file(path)
    return path


@pytest.mark.parametrize("name, streamed", WAYS)
class TestAnOperationOnAStoreWithGroups:
    """Each variable is where it was, with what the operation gives for it alone."""

    def test_the_file_has_the_groups(self, name, streamed, grouped, tmp_path):
        """GDAL finds them, and no name has a `/` in it."""
        path = _written(name, streamed, grouped, tmp_path)
        root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
        assert set(root.GetGroupNames()) == {"sensor", "other"}
        sensor = root.OpenGroup("sensor")
        assert "w" in sensor.GetMDArrayNames()
        assert "w" in sensor.OpenGroup("deep").GetMDArrayNames()
        assert not any("/" in one for one in root.GetMDArrayNames())

    def test_the_values_are_those_of_each_variable(
        self, name, streamed, grouped, tmp_path
    ):
        """Three groups have a `w`, and none gets the cells of another."""
        path = _written(name, streamed, grouped, tmp_path)
        source, saved = NetCDF.read_file(grouped), NetCDF.read_file(path)
        assert NAMES <= set(saved.variable_names)
        for variable in NAMES:
            alone = OPERATIONS[name][0](source.get_variable(variable))
            np.testing.assert_allclose(
                saved.get_variable(variable).read_array().squeeze(),
                alone.read_array().squeeze(),
            )

    def test_each_has_the_crs_and_the_unit(self, name, streamed, grouped, tmp_path):
        """A variable in a group is placed and described as one at the root is."""
        saved = NetCDF.read_file(_written(name, streamed, grouped, tmp_path))
        places = {
            (one.epsg, one.geotransform, one._variable_attrs.get("units"))
            for one in map(saved.get_variable, NAMES)
        }
        assert len(places) == 1


@pytest.mark.parametrize("name, streamed", WAYS)
def test_what_else_is_in_a_group_stays_there(name, streamed, grouped, tmp_path):
    """The value without a dimension, and the series beside the grid where time is not changed."""
    path = _written(name, streamed, grouped, tmp_path)
    sensor = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    sensor = sensor.OpenGroup("sensor")
    names = set(sensor.GetMDArrayNames(["SHOW_ZERO_DIM=YES"]))
    assert sensor.OpenMDArray("offset").ReadAsArray() == 2.5
    assert ("quality" in names) == (name not in ("isel", "reduce"))


RELABELLED = {
    "convert_calendar": lambda one, **to: one.convert_calendar("noleap"),
    "assign_coords": lambda one, **to: one.assign_coords(time=[100.0, 101.0, 102.0]),
    "cumsum": lambda one, **to: one.cumsum("time"),
}
KEEPS_TIME = [
    *(way for way in WAYS if way.values[0] not in ("isel", "reduce")),
    *(pytest.param(name, False, id=name) for name in RELABELLED),
]


@pytest.mark.parametrize("name, streamed", KEEPS_TIME)
def test_a_series_shares_the_dates_of_the_grid_beside_it(
    name, streamed, either, tmp_path
):
    """There is one `time`, with a unit, also where the operation gave it other labels."""
    path = tmp_path / "result.nc"
    operation = RELABELLED.get(name) or OPERATIONS[name][0]
    if streamed:
        operation(NetCDF.read_file(either), path=path).close()
    else:
        operation(NetCDF.read_file(either)).to_file(path)
    dataset = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    root = dataset.GetRootGroup()
    sensor = root.OpenGroup("sensor")
    axes = {
        sensor.OpenMDArray(one).GetDimensions()[0].GetFullName()
        for one in ("w", "quality")
    }
    assert axes == {"/time"}
    assert root.OpenMDArray("time").GetUnit().startswith("days since 2001-01-01")


def test_a_selection_keeps_the_unit_of_the_dates(either, tmp_path):
    """The groups use the `time` of the root, whether or not a grid of the root does."""
    path = _written("isel", False, either, tmp_path)
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    assert root.OpenMDArray("time").GetUnit() == "days since 2001-01-01"


@pytest.mark.parametrize("name", ["crop", "to_crs", "resample"])
def test_a_store_with_groups_is_written_in_slabs(name, either, tmp_path, monkeypatch):
    """With `path=` it is not built in memory first, so the cases above do test that writer."""
    written = []
    stream = NetCDF._stream_apply_to_file

    def recorded(self, *args):
        written.append(stream(self, *args))
        return written[-1]

    monkeypatch.setattr(NetCDF, "_stream_apply_to_file", recorded)
    _written(name, True, either, tmp_path)
    assert len(written) == 1
    assert written[0] is not None


@pytest.mark.parametrize("name, streamed", WAYS)
def test_single_values_are_kept_in_every_group(name, streamed, either, tmp_path):
    """Also in a group that has no grid, and in one that has nothing else."""
    store = gdal.OpenEx(str(either), gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
    root = store.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    station = root.CreateGroup("station")
    time = root.OpenMDArray("time").GetDimensions()
    station.CreateMDArray("level", time, number).Write(np.array([1.0, 2.0, 3.0]))
    station.CreateMDArray("height", [], number).Write(np.array(7.0))
    alone = root.CreateGroup("setup").CreateGroup("first")
    alone.CreateMDArray("gain", [], number).Write(np.array(8.0))
    del store, root, station, time, alone
    path = _written(name, streamed, either, tmp_path)
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    assert root.OpenMDArrayFromFullname("/sensor/offset").ReadAsArray() == 2.5
    assert root.OpenMDArrayFromFullname("/station/height").ReadAsArray() == 7
    assert root.OpenMDArrayFromFullname("/setup/first/gain").ReadAsArray() == 8


def _two_instruments(
    path: Path, depths: dict, *, text: bool = False, bare: str = ""
) -> Path:
    """A grid, and in each group a series on a `depth` of its own, without labels in `bare`."""
    dataset = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    kind = gdal.ExtendedDataType.CreateString() if text else number
    for name, values in depths.items():
        group = root.CreateGroup(name)
        depth = group.CreateDimension("depth", None, None, len(values))
        if name != bare:
            axis = group.CreateMDArray("depth", [depth], kind)
            axis.SetUnit("m")
            axis.Write(values if text else np.array(values, float))
        series = group.CreateMDArray("salt", [depth], number)
        series.Write(np.arange(len(values)) + 10.0)
    return path


def _depths(path: Path) -> dict[str, tuple]:
    """The labels that the series of each group lies on, and their unit."""
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    axes = {
        name: root.OpenGroup(name).OpenMDArray("salt").GetDimensions()[0]
        for name in ("a", "b")
    }
    labels = {name: axis.GetIndexingVariable() for name, axis in axes.items()}
    return {
        name: (list(one.Read() if one.GetDataType().GetClass() else one.ReadAsArray()),)
        + (one.GetUnit(),)
        for name, one in labels.items()
    }


@pytest.mark.parametrize("name, streamed", WAYS)
@pytest.mark.parametrize(
    "a, b, text",
    [
        ([1.0, 2.0], [8.0, 9.0], False),
        ([1.0, 2.0], [2.0, 1.0], False),
        ([1.0, 2.0], [8.0, 9.0, 10.0], False),
        (["near", "far"], ["low", "high"], True),
    ],
    ids=["other labels", "another order", "another length", "text"],
)
def test_a_series_keeps_the_labels_of_its_group(
    a, b, text, name, streamed, grouped, tmp_path
):
    """The two were on one axis, so one series had the labels of the other (#2153)."""
    _two_instruments(grouped, {"a": a, "b": b}, text=text)
    with (
        pytest.warns(UserWarning, match="depth_") if len(a) == len(b) else nullcontext()
    ):
        path = _written(name, streamed, grouped, tmp_path)
    assert _depths(path) == {"a": (a, "m"), "b": (b, "m")}


@pytest.mark.parametrize("name, streamed", WAYS)
def test_equal_labels_share_one_axis(name, streamed, grouped, tmp_path):
    """There is nothing to tell apart, and nothing to say."""
    _two_instruments(grouped, {"a": [1.0, 2.0], "b": [1.0, 2.0]})
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*depth")
        path = _written(name, streamed, grouped, tmp_path)
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    assert [one for one in root.GetMDArrayNames() if "depth" in one] == ["depth"]
    assert _depths(path) == {"a": ([1.0, 2.0], "m"), "b": ([1.0, 2.0], "m")}


@pytest.mark.parametrize("name, streamed", WAYS)
@pytest.mark.parametrize("labels", [None, [101.0, 102.0, 103.0]])
def test_an_axis_whose_name_is_free_keeps_it(name, streamed, labels, grouped, tmp_path):
    """`station` is not `station_id`, whether that has the same labels or none."""
    dataset = gdal.OpenEx(str(grouped), gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    for axis, series, values in (
        ("station_id", "moisture", labels),
        ("station", "wind", [101.0, 102.0, 103.0]),
    ):
        dimension = root.CreateDimension(axis, None, None, 3)
        if values:
            root.CreateMDArray(axis, [dimension], number).Write(np.array(values))
        root.CreateMDArray(series, [dimension], number).Write(np.ones(3))
    del dataset, root, dimension
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*station")
        path = _written(name, streamed, grouped, tmp_path)
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    axis = root.OpenMDArray("wind").GetDimensions()[0]
    assert axis.GetName() == "station"
    assert axis.GetIndexingVariable().ReadAsArray().tolist() == [101.0, 102.0, 103.0]
    assert root.OpenMDArray("moisture").GetDimensions()[0].GetName() == "station_id"


@pytest.mark.parametrize("name, streamed", WAYS)
@pytest.mark.parametrize("bare", ["a", "b"])
def test_an_axis_without_labels_gets_none_of_another_group(
    bare, name, streamed, grouped, tmp_path
):
    """Nobody said at what depths that series is."""
    _two_instruments(grouped, {"a": [1.0, 2.0], "b": [8.0, 9.0]}, bare=bare)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        path = _written(name, streamed, grouped, tmp_path)
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    axes = {
        group: root.OpenGroup(group).OpenMDArray("salt").GetDimensions()[0]
        for group in ("a", "b")
    }
    # GDAL may call the series itself the coordinate of an axis that has none.
    labels = axes[bare].GetIndexingVariable()
    assert labels is None or labels.GetName() == "salt"
    other = axes["b" if bare == "a" else "a"].GetIndexingVariable()
    assert other.ReadAsArray().tolist() == ([8.0, 9.0] if bare == "a" else [1.0, 2.0])


def test_so_does_one_that_is_added_from_another_store(grouped, tmp_path):
    """`variables.add` copies in the same way."""
    other = tmp_path / "other.nc"
    shutil.copy(grouped, other)
    _two_instruments(grouped, {"a": [1.0, 2.0]})
    _two_instruments(other, {"b": [8.0, 9.0]})
    store = NetCDF.read_file(grouped).copy()
    store.variables.add(NetCDF.read_file(grouped), "a/salt")
    with pytest.warns(UserWarning, match="depth_2"):
        store.variables.add(NetCDF.read_file(other), "b/salt")
    root = store._raster.GetRootGroup()
    axis = root.OpenMDArray("salt-new").GetDimensions()[0]
    assert axis.GetIndexingVariable().ReadAsArray().tolist() == [8.0, 9.0]


@pytest.mark.parametrize("file", ["stag-str", "curv"])
@pytest.mark.parametrize("onto", ["the source", "the result"])
def test_a_variable_that_is_added_goes_on_the_grid_of_the_store(file, onto):
    """These files have no labels on their axes, and the result of an operation has them."""
    path, name, along = {
        "stag-str": ("none__17v__1d1-2d5-3d6-4d5__stag-str.nc", "T", "Time"),
        "curv": ("none__4v__1d1-2d2-3d1__curv.nc", "Tair", "time"),
    }[file]
    source = NetCDF.read_file(DATA / path)
    store, other = source.copy(), source.cumsum(along)
    if onto == "the result":
        store, other = other, store
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*written as")
        store.variables.add(other, name)
    root = store._raster.GetRootGroup()
    axes = {
        one: [axis.GetName() for axis in root.OpenMDArray(one).GetDimensions()]
        for one in (name, f"{name}-new")
    }
    assert axes[name] == axes[f"{name}-new"]
    assert store.get_variable(f"{name}-new").geotransform == (
        store.get_variable(name).geotransform
    )


def test_a_mask_on_plain_axes_keeps_its_place_on_the_map():
    """`y` and `x` are those of the store, also when nobody gave them labels."""
    grid = GeoReference(geo=(10.0, 1.0, 0.0, 44.0, 0.0, -1.0), epsg=4326)
    store = NetCDF.from_array(np.ones((4, 4)), geo_ref=grid, variable_name="t")
    plain = gdal.GetDriverByName("MEM").CreateMultiDimensional("")
    root = plain.GetRootGroup()
    axes = [root.CreateDimension(name, None, None, 4) for name in ("y", "x")]
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    root.CreateMDArray("mask", axes, number).Write(np.eye(4))
    store.variables.add(NetCDF(plain), "mask")
    assert store.get_variable("mask").geotransform == grid.geo
    np.testing.assert_array_equal(
        store.get_variable("mask").read_array(),
        NetCDF(plain).get_variable("mask").read_array(),
    )
    assert "mask" in store._spatial_variable_names()


@pytest.mark.parametrize(
    "calculate, expected",
    [
        (lambda one: one * 2.0, lambda cells: cells * 2.0),
        (lambda one: one - one, lambda cells: cells * 0.0),
        (lambda one: one.analysis.clip(0.0, 150.0), lambda cells: cells.clip(0, 150)),
        (lambda one: one.analysis.fillna(0.0), lambda cells: cells),
    ],
    ids=["times", "two stores", "clip", "fillna"],
)
@pytest.mark.parametrize("at_the_root", [True, False])
def test_an_operation_on_the_values_reaches_the_groups(
    calculate, expected, at_the_root, tmp_path
):
    """Three variables have the name `w`, and one of them is told from the others by its group."""
    store = NetCDF.read_file(_store(tmp_path / "in.nc", at_the_root=at_the_root))
    made = calculate(store)
    names = {"sensor/w", "sensor/deep/w", "other/w"} | ({"v"} if at_the_root else set())
    for name in names:
        np.testing.assert_allclose(
            made.get_variable(name).read_array(),
            expected(store.get_variable(name).read_array()),
        )
    assert made.get_variable("sensor/quality").values.tolist() == [1.0, 2.0, 3.0]


def test_names_are_the_same_in_memory_and_in_the_file(grouped, tmp_path):
    """And as in the source."""
    result = NetCDF.read_file(grouped).reduce("time", "mean")
    result.to_file(tmp_path / "result.nc")
    saved = NetCDF.read_file(tmp_path / "result.nc")
    assert set(result.variable_names) == set(saved.variable_names) == NAMES


def test_a_variable_in_a_group_can_be_replaced(grouped, tmp_path):
    """The one at the root and the ones in other groups are left alone."""
    nc = NetCDF.read_file(grouped)
    nc.variables.set("sensor/w", nc.get_variable("other/w"))
    nc.variables.set("new/group/w", nc.get_variable("v"))
    nc.to_file(tmp_path / "result.nc")
    saved = NetCDF.read_file(tmp_path / "result.nc")
    first = {
        name: saved.get_variable(name).read_array().flat[0]
        for name in saved.variable_names
        if name.rpartition("/")[2] in "vw"
    }
    assert first == {
        "v": 0,
        "sensor/w": 300,
        "sensor/deep/w": 200,
        "other/w": 300,
        "new/group/w": 0,
    }


def test_variables_with_times_and_levels_stay_in_their_groups(tmp_path):
    """Each is taken apart into bands and put together again, the first one and a later one."""
    values = np.arange(96.0).reshape(2, 3, 4, 4)
    source = NetCDF.from_array(
        values,
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326),
        variable_name="model/t",
        dims=ExtraDimensions(dims=[("time", [0, 1]), ("level", [10, 20, 30])]),
    )
    source.variables.set("other/t", source.get_variable("model/t"))
    source.crop(bbox=[1, 1, 3, 3]).to_file(tmp_path / "result.nc")
    saved = NetCDF.read_file(tmp_path / "result.nc")
    assert set(saved.variable_names) == {"model/t", "other/t"}
    for variable in map(saved.get_variable, saved.variable_names):
        assert list(variable._band_dim_names) == ["time", "level"]
        cut = np.asarray(variable.read_array()).reshape(2, 3, 2, 2)
        np.testing.assert_array_equal(cut, values[:, :, 1:3, 1:3])


@pytest.mark.parametrize("direct", [True, False], ids=["to a path", "in memory"])
def test_an_array_can_be_put_into_a_group(direct, tmp_path):
    """`from_array` takes the path of a variable as its name."""
    path = tmp_path / "array.nc"
    place = GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326)
    made = NetCDF.from_array(
        np.arange(4.0).reshape(2, 2),
        geo_ref=place,
        variable_name="a/b/c",
        path=path if direct else None,
    )
    if direct:
        made.close()
    else:
        made.to_file(path)
    saved = NetCDF.read_file(path)
    assert saved.variable_names == ["a/b/c"]
    assert saved.get_variable("a/b/c").read_array().tolist() == [[0, 1], [2, 3]]
    assert saved.get_variable("a/b/c").epsg == 4326
