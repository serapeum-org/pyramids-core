"""A variable's dates survive every operation that rebuilds or extends a container (#2030)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF
from pyramids.netcdf.utils import decode_cf_time, same_time_axis

pytestmark = pytest.mark.core

DATA = Path(__file__).parents[2] / "data" / "netcdf"
DAYS = ("days since 2000-01-01", "standard")
HOURS = ("hours since 2000-01-01", "standard")
NOLEAP = ("days since 2000-01-01", "noleap")
GRID = GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326)


def _dates(values, pair) -> list[str]:
    """The instants `values` stand for, to the hour."""
    return [str(one)[:13] for one in decode_cf_time(np.asarray(values, float), *pair)]


def _cube(name: str, values: list[float], pair: tuple[str, str] | None) -> NetCDF:
    """A container of one `(time, y, x)` variable."""
    attrs = {"time": {"units": pair[0], "calendar": pair[1]}} if pair else None
    return NetCDF.from_array(
        np.arange(len(values) * 4.0).reshape(len(values), 2, 2),
        geo_ref=GRID,
        variable_name=name,
        dims=ExtraDimensions(name="time", values=values, attrs=attrs),
    )


def _read_dates(container: NetCDF, name: str) -> list[str]:
    """The dates of variable `name`, through its own time dimension."""
    variable = container.get_variable(name)
    (dim,) = variable._band_dim_names
    return _dates(
        variable._band_dim_values_map[dim],
        variable._resolved_band_dim_time_attrs()[dim],
    )


def _stored_dates(container: NetCDF, name: str) -> list[str]:
    """The dates of array `name` as the store itself declares them."""
    time = container._raster.GetRootGroup().OpenMDArray(name).GetDimensions()[0]
    indexing = time.GetIndexingVariable()
    attrs = {a.GetName(): a.ReadAsString() for a in indexing.GetAttributes()}
    units = attrs.get("units") or indexing.GetUnit()
    return _dates(indexing.ReadAsArray(), (units, attrs.get("calendar", "standard")))


def _grouped(path: Path, second: list[float], pair: tuple[str, str]) -> str:
    """A file whose `x/a` counts days on its own `time`, and whose `y/b` counts as `pair` says."""
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    kind = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    text = gdal.ExtendedDataType.CreateString()
    for group_name, name, stamps, (units, calendar) in (
        ("x", "a", [0.0, 1.0, 2.0, 3.0], DAYS),
        ("y", "b", second, pair),
    ):
        group = store.GetRootGroup().CreateGroup(group_name)
        axes = []
        for dim, values, unit in (
            ("time", stamps, units),
            ("lat", [1.5, 0.5], "degrees_north"),
            ("lon", [0.5, 1.5], "degrees_east"),
        ):
            axis = group.CreateDimension(dim, None, None, len(values))
            array = group.CreateMDArray(dim, [axis], kind)
            array.SetUnit(unit)
            if dim == "time":
                array.CreateAttribute("calendar", [], text).Write(calendar)
            array.Write(np.asarray(values))
            axes.append(axis)
        group.CreateMDArray(name, axes, kind).Write(np.ones((4, 2, 2)))
    return str(path)


WHOLE_FILE = {
    "cumsum": lambda c: c.cumsum("time"),
    "shift": lambda c: c.shift("time", 1),
    "pad": lambda c: c.pad(lat=1),
    "transpose": lambda c: c.transpose(),
    "weighted": lambda c: c.weighted(np.ones((2, 2))),
    "to_crs": lambda c: c.to_crs(3857),
}


@pytest.mark.filterwarnings("ignore:the axis holds")
@pytest.mark.parametrize("operation", WHOLE_FILE)
@pytest.mark.parametrize(
    "stamps, pair",
    [
        ([0.0, 1.0, 2.0, 3.0], HOURS),
        ([0.0, 24.0, 48.0, 72.0], HOURS),
        ([57.0, 58.0, 59.0, 60.0], NOLEAP),
        ([0.0, 1.0, 2.0, 3.0], NOLEAP),
    ],
    ids=["same-numbers", "other-numbers", "other-calendar", "same-numbers-noleap"],
)
def test_two_time_axes_keep_their_own_dates(operation, stamps, pair, tmp_path):
    """`b` took `a`'s units, or none, when the groups were flattened into one result."""
    source = NetCDF.read_file(_grouped(tmp_path / "two.nc", stamps, pair))
    result = WHOLE_FILE[operation](source)
    assert _stored_dates(result, "x/a") == _dates([0.0, 1.0, 2.0, 3.0], DAYS)
    assert _stored_dates(result, "y/b") == _dates(stamps, pair)
    assert result._band_dim_time_attrs.get("time", DAYS) == DAYS


@pytest.mark.filterwarnings("ignore:the axis holds")
def test_streaming_two_time_axes_keeps_both(tmp_path):
    """The streamed file has one `time`, so two of them go through memory instead."""
    streamed = NetCDF._stream_feasible
    stamps = [0.0, 1.0, 2.0, 3.0]
    source = NetCDF.read_file(_grouped(tmp_path / "two.nc", stamps, HOURS))
    names = ["x/a", "y/b"]
    variables = {name: source.get_variable(name) for name in names}
    assert not streamed(source._working_group(), variables, names, [])
    assert streamed(source._working_group(), variables, names[:1], [])


FIXTURE = DATA / "cf__5v__1d4-4d1__y-asc.nc"


@pytest.mark.parametrize("to_file", [False, True], ids=["memory", "path"])
def test_reprojecting_a_file_keeps_its_dates(to_file, tmp_path):
    """`time_stamp` came back `None`, in memory and on disk."""
    source = NetCDF.read_file(FIXTURE)
    target = {"path": tmp_path / "out.nc"} if to_file else {}
    result = source.to_crs(3857, **target)
    assert source.time_stamp is not None
    assert result.time_stamp == source.time_stamp


def test_reprojected_dates_survive_a_save(tmp_path):
    """The units are in the store, not only on the Python object."""
    source = NetCDF.read_file(FIXTURE)
    source.to_crs(3857).to_file(tmp_path / "out.nc")
    assert NetCDF.read_file(tmp_path / "out.nc").time_stamp == source.time_stamp


@pytest.mark.parametrize("operation", ["resample", "crop"])
def test_the_other_grid_operations_keep_the_dates(operation):
    """`resample` and `crop` share the fan-out `to_crs` uses."""
    cube = _cube("a", [0.0, 24.0], HOURS)
    cube.update({"b": _cube("b", [0.0, 24.0], HOURS).get_variable("b")})
    argument = 2.0 if operation == "resample" else cube.get_variable("a")
    result = getattr(cube, operation)(argument)
    for name in ("a", "b"):
        assert _read_dates(result, name) == ["2000-01-01T00", "2000-01-02T00"]
    assert result.dimension_names.count("time") == 1


ENTRIES = {
    "update": lambda c, donor: c.update(donor),
    "set": lambda c, donor: c.variables.set("b", donor.get_variable("b")),
    "add": lambda c, donor: c.variables.add(donor),
}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "stamps, pair",
    [
        ([0.0, 24.0], HOURS),
        ([5.0, 6.0], DAYS),
        ([5.0, 6.0], HOURS),
        ([0.0, 24.0], NOLEAP),
    ],
    ids=["other-units", "other-numbers", "both", "other-calendar"],
)
def test_a_donor_keeps_its_own_dates(entry, stamps, pair):
    """2000-01-02 became 2000-01-25, or lost its units, or took the receiver's stamps."""
    receiver = _cube("a", [0.0, 24.0], DAYS)
    donor = _cube("b", stamps, pair)
    with pytest.warns(UserWarning, match="'time_2'"):
        ENTRIES[entry](receiver, donor)
    assert _read_dates(receiver, "b") == _dates(stamps, pair)
    assert _read_dates(receiver, "a") == _dates([0.0, 24.0], DAYS)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "pair",
    [HOURS, ("hours since 2000-01-01 00:00:00", "gregorian"), None],
    ids=["same", "same-instants-spelled-otherwise", "no-units"],
)
def test_a_donor_on_the_same_axis_shares_it(entry, pair):
    """No second axis, and no warning, for a donor that does not contradict the receiver."""
    receiver = _cube("a", [0.0, 24.0], HOURS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ENTRIES[entry](receiver, _cube("b", [0.0, 24.0], pair))
    assert receiver.get_variable("b")._band_dim_names == ("time",)


def test_a_second_donor_joins_the_axis_the_first_one_made():
    """Two hourly donors land on one `time_2`, not on `time_2` and `time_2_2`."""
    receiver = _cube("a", [0.0, 24.0], DAYS)
    for name in ("b", "c"):
        donor = _cube(name, [0.0, 24.0], HOURS)
        with pytest.warns(UserWarning, match="'time_2'"):
            receiver.update(donor)
    assert receiver.get_variable("c")._band_dim_names == ("time_2",)


def _with_an_auxiliary(name: str, pair: tuple[str, str]) -> NetCDF:
    """`name(time, y, x)` beside a flag that has only `time`."""
    cube = _cube(name, [58.0, 59.0], pair)
    group = cube._raster.GetRootGroup()
    flag = group.CreateMDArray(
        f"{name}_flag",
        [group.OpenMDArray(name).GetDimensions()[0]],
        gdal.ExtendedDataType.Create(gdal.GDT_Float64),
    )
    flag.Write(np.array([1.0, 2.0]))
    cube._invalidate_caches()
    return cube


def test_an_auxiliary_follows_a_relabelled_axis():
    """Its two steps are the converted ones, so it stays on `time` and says nothing."""
    cube = _with_an_auxiliary("a", DAYS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moved = cube.assign_coords(time=[7.0, 8.0])
    dims = moved._raster.GetRootGroup().OpenMDArray("a_flag").GetDimensions()
    assert [one.GetName() for one in dims] == ["time"]
    assert _stored_dates(moved, "a_flag") == _dates([7.0, 8.0], DAYS)


@pytest.mark.filterwarnings("ignore:the axis holds")
def test_an_auxiliary_stays_with_the_axis_it_describes():
    """With two time axes in the container, the flag goes where its own dates are."""
    cube = _with_an_auxiliary("a", DAYS)
    cube.variables.add(_with_an_auxiliary("b", HOURS))
    moved = cube.cumsum("time")
    for name, pair in (("a_flag", DAYS), ("b_flag", HOURS)):
        assert _stored_dates(moved, name) == _dates([58.0, 59.0], pair)


def _with_a_grouped_flag(path: Path, stamps: list[float]) -> str:
    """`x/a` on days, and in `y` only a flag, on a `time` of its own in hours."""
    _grouped(path, [0.0, 1.0, 2.0, 3.0], HOURS)
    store = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
    group = store.GetRootGroup().CreateGroup("z")
    axis = group.CreateDimension("time", None, None, len(stamps))
    kind = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    time = group.CreateMDArray("time", [axis], kind)
    time.SetUnit(HOURS[0])
    time.Write(np.asarray(stamps))
    group.CreateMDArray("flag", [axis], kind).Write(np.arange(float(len(stamps))))
    return str(path)


@pytest.mark.filterwarnings("ignore:the axis holds")
@pytest.mark.parametrize("operation", ["cumsum", "pad", "weighted", "to_crs"])
def test_an_auxiliary_on_an_axis_of_its_own_keeps_its_dates(operation, tmp_path):
    """No gridded variable uses its `time`, so nothing relabelled it: it became `a`'s days."""
    stamps = [240.0, 241.0, 242.0, 243.0]
    source = NetCDF.read_file(_with_a_grouped_flag(tmp_path / "flag.nc", stamps))
    result = WHOLE_FILE[operation](source)
    assert _stored_dates(result, "flag") == _dates(stamps, HOURS)


def test_a_flag_on_its_own_axis_is_not_streamed(tmp_path):
    """The streamed file would write it on the gridded variable's `time`."""
    source = NetCDF.read_file(
        _with_a_grouped_flag(tmp_path / "flag.nc", [240.0, 241.0, 242.0, 243.0])
    )
    variables = {"x/a": source.get_variable("x/a")}
    group = source._working_group()
    assert not NetCDF._stream_feasible(group, variables, ["x/a"], ["z/flag"])
    assert NetCDF._stream_feasible(group, variables, ["x/a"], [])


def test_adding_a_longer_axis_brings_its_dates():
    """It took a `time_3` of the right length: another donor's dates, or none at all."""
    receiver = _cube("a", [0.0, 24.0], DAYS)
    hourly = _cube("b", [0.0, 1.0, 2.0], HOURS)
    daily = _cube("c", [100.0, 101.0, 102.0], DAYS)
    with pytest.warns(UserWarning, match="'time_3'"):
        receiver.variables.add(hourly)
    with pytest.warns(UserWarning, match="'time_3_2'"):
        receiver.variables.add(daily)
    assert _read_dates(receiver, "b") == _dates([0.0, 1.0, 2.0], HOURS)
    assert _read_dates(receiver, "c") == _dates([100.0, 101.0, 102.0], DAYS)


def test_new_labels_do_not_take_the_old_units():
    """Coordinates the caller passes are the caller's, so the donor's units do not describe them."""
    receiver = _cube("a", [0.0, 24.0], DAYS)
    donor = _cube("b", [0.0, 24.0], HOURS).get_variable("b")
    with pytest.warns(UserWarning, match="'time_2'"):
        receiver.variables.set("b", donor, band_dim_values=[7.0, 8.0])
    assert receiver.get_variable("b")._resolved_band_dim_time_attrs() == {}


@pytest.mark.parametrize(
    "values, left, right, expected",
    [
        ([0.0, 24.0], HOURS, HOURS, True),
        ([0.0, 24.0], HOURS, DAYS, False),
        ([0.0], HOURS, DAYS, True),
        ([0.0, 24.0], DAYS, NOLEAP, False),
        ([0.0, 24.0], NOLEAP, ("days since 2000-01-01 00:00", "365_day"), True),
        ([0.0, 24.0], DAYS, ("days since 2000-01-01", "no_such_calendar"), False),
        (["early", "late"], HOURS, DAYS, False),
    ],
)
def test_same_time_axis(values, left, right, expected):
    """Whether two unit pairs give one row of numbers the same meaning, either way round."""
    assert same_time_axis(values, left, right) is expected
    assert same_time_axis(values, right, left) is expected
