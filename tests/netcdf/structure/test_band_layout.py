"""Which dimensions a variable's bands run over, after each operation (#2034).

The layout is the names, the lengths and the labels of the band dimensions, with the time units of
the labels. Eleven modules read it, and it decides what `sel` finds and what is written to a file.
"""

from __future__ import annotations

import pickle

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF

pytestmark = pytest.mark.core

DAYS = [0.0, 31.0, 59.0, 90.0]
LEVELS = [1000.0, 850.0, 500.0]
UNITS = {"time": ("days since 2001-01-01", "noleap")}
PLACE = GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=4326)
#: The layout of the variable that every operation starts from.
WHOLE = {"time": DAYS, "level": LEVELS}


def _store() -> NetCDF:
    """`v` on `(time, level, y, x)`."""
    values = np.random.default_rng(1).normal(size=(4, 3, 4, 5))
    units, calendar = UNITS["time"]
    return NetCDF.from_array(
        values,
        geo_ref=PLACE,
        variable_name="v",
        dims=ExtraDimensions(
            dims=[("time", DAYS), ("level", LEVELS)],
            attrs={"time": {"units": units, "calendar": calendar}},
        ),
    )


def _west(one) -> object:
    """The western half of the map."""
    area = gpd.GeoDataFrame(geometry=[box(30.0, 16.0, 32.0, 20.0)], crs=4326)
    return one.crop(area)


def _in_place(change):
    """An operation that edits a copy of its variable in place."""

    def run(one):
        copied = one.isel(level=slice(None))
        change(copied)
        return copied

    return run


#: Operation: what it does, and the layout it gives, `{name: labels}` in storage order.
ON_BOTH = {
    "isel, one step": (lambda v: v.isel(time=2), {**WHOLE, "time": [59.0]}),
    "isel, dropped": (lambda v: v.isel(time=2, drop=True), {"level": LEVELS}),
    "isel, two at once": (
        lambda v: v.isel(time=[0, 3], level=1),
        {"time": [0.0, 90.0], "level": [850.0]},
    ),
    "isel, reversed": (
        lambda v: v.isel(level=slice(None, None, -1)),
        {"time": DAYS, "level": LEVELS[::-1]},
    ),
    "sel": (lambda v: v.sel(level=850.0), {**WHOLE, "level": [850.0]}),
    "squeeze": (lambda v: v.isel(level=0).squeeze(), {"time": DAYS}),
    "reduce": (lambda v: v.reduce("level", "mean"), {"time": DAYS}),
    "reduce, by group": (
        lambda v: v.reduce("time", "mean", groupby=[0, 0, 1, 1]),
        {**WHOLE, "time": [0.0, 59.0]},
    ),
    "coarsen": (
        lambda v: v.coarsen("time", 2),
        {**WHOLE, "time": [15.5, 74.5]},
    ),
    "argmax": (lambda v: v.argmax("time"), {"level": LEVELS}),
    "diff": (lambda v: v.diff("time"), {**WHOLE, "time": DAYS[1:]}),
    "cumsum": (lambda v: v.cumsum("time"), WHOLE),
    "integrate": (lambda v: v.integrate("level"), {"time": DAYS}),
    "polyfit": (
        lambda v: v.polyfit("time", 1),
        {"degree": [1, 0], "level": LEVELS},
    ),
    "interp": (
        lambda v: v.interp(level=[900.0, 600.0]),
        {"time": DAYS, "level": [900.0, 600.0]},
    ),
    "transpose": (
        lambda v: v.transpose("level", "time"),
        {"level": LEVELS, "time": DAYS},
    ),
    "rename_dims": (
        lambda v: v.rename_dims({"time": "day"}),
        {"day": DAYS, "level": LEVELS},
    ),
    "assign_coords": (
        lambda v: v.assign_coords(level=[1.0, 2.0, 3.0]),
        {"time": DAYS, "level": [1.0, 2.0, 3.0]},
    ),
    "crop": (_west, WHOLE),
    "to_crs": (lambda v: v.to_crs(3857), WHOLE),
    "copy": (lambda v: v.copy(), WHOLE),
}
ON_A_VARIABLE = {
    "sortby": (
        lambda v: v.sortby("level"),
        {"time": DAYS, "level": LEVELS[::-1]},
    ),
    "expand_dims": (
        lambda v: v.isel(level=0, drop=True).expand_dims("member", 7.0),
        {"member": [7.0], "time": DAYS},
    ),
    "arithmetic": (lambda v: v * 2.0 + v, WHOLE),
    "arithmetic, other labels": (
        lambda v: v + v.assign_coords(level=[1.0, 2.0, 3.0]),
        {"time": DAYS, "level": None},
    ),
    "arithmetic, labels on one side": (
        lambda v: (v + v.assign_coords(level=[1.0, 2.0, 3.0])) + v,
        WHOLE,
    ),
    # A copy has every band and no labels. In place the variable keeps its own.
    "apply": (lambda v: v.analysis.apply(np.abs), {}),
    "apply, in place": (
        _in_place(lambda v: v.analysis.apply(np.abs, inplace=True)),
        WHOLE,
    ),
    "one band, in place": (
        _in_place(lambda v: v.analysis.apply(np.abs, band=0, inplace=True)),
        {},
    ),
    "epsg, in place": (_in_place(lambda v: setattr(v, "epsg", 4326)), WHOLE),
}


def _check(result, expected: dict) -> None:
    """The layout of `result` is `expected`, and a step can be found by its label."""
    names = tuple(expected)
    assert result._band_dim_names == names
    labels = result._band_dim_values_map
    assert {name: labels[name] for name in names} == expected
    sizes = dict(zip(names, result._band_dim_sizes))
    for name, stamps in expected.items():
        assert stamps is None or sizes[name] == len(stamps)
    if names:
        assert int(np.prod(result._band_dim_sizes)) == result.band_count
    primary = names[0] if names else None
    assert result._band_dim_name == primary
    assert result._band_dim_values == (expected[primary] if names else None)
    for name, stamps in expected.items():
        if stamps is not None:
            step = result.sel(**{name: stamps[-1]})
            assert step._band_dim_values_map[name] == [stamps[-1]]


@pytest.mark.parametrize("on", ["variable", "store"])
@pytest.mark.parametrize("name", ON_BOTH)
def test_the_layout_after_an_operation(name, on):
    """On a variable by itself, and on the variable of a store that was operated on."""
    operation, expected = ON_BOTH[name]
    store = _store()
    if on == "store":
        result = operation(store).get_variable("v")
    else:
        result = operation(store.get_variable("v"))
    _check(result, expected)


@pytest.mark.parametrize("name", ON_A_VARIABLE)
def test_the_layout_after_an_operation_on_a_variable_only(name):
    """A store refuses these."""
    operation, expected = ON_A_VARIABLE[name]
    _check(operation(_store().get_variable("v")), expected)


@pytest.mark.parametrize("name", ["copy", "crop", "isel, one step", "transpose"])
def test_the_time_units_follow_their_dimension(name):
    """Without them `sel(time="2001-02-01")` could not read the labels as dates."""
    result = ON_BOTH[name][0](_store().get_variable("v"))
    assert result._resolved_band_dim_time_attrs() == UNITS


def test_the_time_units_follow_a_new_name():
    """`rename_dims` renames the units' key too."""
    renamed = _store().get_variable("v").rename_dims({"time": "day"})
    assert renamed._resolved_band_dim_time_attrs() == {"day": UNITS["time"]}


def test_the_layout_after_a_file_and_after_a_pickle(tmp_path):
    """The labels are written to the file, and read again by the unpickled variable."""
    _store().to_file(tmp_path / "saved.nc")
    variable = NetCDF.read_file(tmp_path / "saved.nc").get_variable("v")
    _check(variable, WHOLE)
    _check(pickle.loads(pickle.dumps(variable)), WHOLE)


def test_two_stores_joined():
    """`concat` puts the labels of both one after another."""
    store = _store()
    later = store.assign_coords(time=[120.0, 151.0, 181.0, 212.0])
    joined = NetCDF.concat([store, later], "time").get_variable("v")
    _check(joined, {"time": [*DAYS, 120.0, 151.0, 181.0, 212.0], "level": LEVELS})


def test_a_band_added_in_place_has_no_label():
    """Storing the variable raised `arrayStartIdx[0] + (count[0]-1) * arrayStep[0] >= 4`."""
    grown = _store().get_variable("v").isel(level=0, drop=True)
    grown.bands.add_band(np.zeros((4, 5)), inplace=True)
    assert (grown.band_count, grown._band_dim_values) == (5, None)
    assert grown._band_dim_values_map["time"] == DAYS
    store = NetCDF.from_array(np.zeros((4, 5)), geo_ref=PLACE, variable_name="other")
    store.variables.set("grown", grown)
    np.testing.assert_array_equal(
        store.get_variable("grown").read_array(), grown.read_array()
    )


def test_the_layout_is_read_only():
    """A result shares it with its source, so nothing may edit it in place."""
    variable = _store().get_variable("v")
    with pytest.raises(TypeError, match="item assignment"):
        variable._band_dim_values_map["time"] = None
    with pytest.raises(AttributeError):
        variable._band_dim_names = ("day", "level")


def test_editing_a_result_leaves_its_source_alone():
    """A result has labels of its own."""
    variable = _store().get_variable("v")
    variable.copy().assign_coords(level=[1.0, 2.0, 3.0])
    variable.isel(time=[0])
    _check(variable, WHOLE)
