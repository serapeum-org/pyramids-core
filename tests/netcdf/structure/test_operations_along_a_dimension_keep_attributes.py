"""What the result of an operation along a dimension says of its variables (#2152).

It said nothing: `isel` on a store gave a `t2m` without its unit and its `long_name`. A selection
holds the values of the source, so all that is known of them holds. A mean has other values in the
same unit, and a count has another unit.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF

pytestmark = pytest.mark.core

DATA = Path(__file__).parents[2] / "data" / "netcdf"

#: What the source says of its variable.
NAMES = {
    "long_name": "Air temperature",
    "standard_name": "air_temperature",
    "comment": "at 2 m",
}
OF_VALUES = {"cell_methods": "time: point", "valid_range": [200.0, 400.0]}
SAID = {"units": "K", **NAMES, **OF_VALUES}


def _cube(name: str = "t", **said) -> NetCDF:
    """Six dates of a small grid, with a time axis that has dates."""
    cube = NetCDF.from_array(
        280 + np.arange(96.0).reshape(6, 4, 4),
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326),
        variable_name=name,
        dims=ExtraDimensions(
            name="time",
            values=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            attrs={"time": {"units": "days since 2001-01-01"}},
        ),
    )
    cube.variables.set(name, cube.get_variable(name), attrs={**SAID, **said})
    return cube


def _said(result: NetCDF) -> dict:
    """What a store or a variable says of `t`, without what the grid needs."""
    variable = result.get_variable("t") if result._is_root_container else result
    said = dict(variable._variable_attrs)
    said.pop("grid_mapping", None)
    if "valid_range" in said:
        said["valid_range"] = list(said["valid_range"])
    return said


#: The values are those of the source: chosen, moved or labelled anew.
SAME_VALUES = {
    "isel": lambda one: one.isel(time=[0, 1]),
    "isel of one": lambda one: one.isel(time=0),
    "sel": lambda one: one.sel(time=[1.0]),
    "dropna": lambda one: one.dropna("time"),
    "ffill": lambda one: one.ffill("time"),
    "bfill": lambda one: one.bfill("time"),
    "shift": lambda one: one.shift("time", 1),
    "assign_coords": lambda one: one.assign_coords(time=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    "convert_calendar": lambda one: one.convert_calendar("noleap"),
    "transpose": lambda one: one.transpose("time"),
}
#: Other values of the same quantity.
SAME_UNIT = {
    **{
        how: lambda one, how=how: one.reduce("time", how)
        for how in ("mean", "sum", "min", "max", "median", "std")
    },
    "quantile": lambda one: one.reduce("time", "quantile", q=0.5),
    "coarsen": lambda one: one.coarsen("time", 2),
    "rolling": lambda one: one.rolling("time", 2),
    "rolling_exp": lambda one: one.rolling_exp("time", 0.5),
    "cumsum": lambda one: one.cumsum("time"),
    "diff": lambda one: one.diff("time"),
    "interpolate_na": lambda one: one.interpolate_na("time"),
    "interp": lambda one: one.interp(time=[0.5]),
    "pad": lambda one: one.pad(time=1),
    "pad of the grid": lambda one: one.pad(x=1),
    "departure": lambda one: one.anomaly("time", z=False),
    "weighted mean": lambda one: one.weighted([1.0] * 6, "time"),
}
#: Another quantity.
ANOTHER_UNIT = {
    **{
        how: lambda one, how=how: one.reduce("time", how)
        for how in ("var", "prod", "count", "any", "all")
    },
    # In the unit of the data times that of the weights, such as cell areas.
    "weighted sum": lambda one: one.weighted([1.0] * 6, "time", how="sum"),
    "rolling variance": lambda one: one.rolling("time", 2, how="var"),
    "cumprod": lambda one: one.cumprod("time"),
    "rank": lambda one: one.rank("time"),
    "argmax": lambda one: one.argmax("time"),
    "idxmin": lambda one: one.idxmin("time"),
    "differentiate": lambda one: one.differentiate("time"),
    "integrate": lambda one: one.integrate("time"),
    "polyfit": lambda one: one.polyfit("time", 1),
    "score": lambda one: one.anomaly("time"),
}


@pytest.fixture(params=["store", "variable"])
def source(request) -> NetCDF:
    """The operations are the same on both, and so is what they say."""
    cube = _cube()
    return cube if request.param == "store" else cube.get_variable("t")


class TestWhatAResultSays:
    """On a store and on a variable."""

    @pytest.mark.parametrize("operation", SAME_VALUES)
    def test_the_same_values_keep_all(self, operation, source):
        """Nothing that was true of them is false now."""
        assert _said(SAME_VALUES[operation](source)) == SAID

    @pytest.mark.parametrize("operation", SAME_UNIT)
    def test_values_in_the_same_unit_keep_unit_and_names(self, operation, source):
        """A sum leaves the valid range, and a mean over time is no point in time."""
        assert _said(SAME_UNIT[operation](source)) == {"units": "K", **NAMES}

    @pytest.mark.parametrize("operation", ANOTHER_UNIT)
    def test_another_quantity_does_not_claim_the_unit(self, operation, source):
        """Nor the standard name, which stands for a unit. The `long_name` says what it is of."""
        said = _said(ANOTHER_UNIT[operation](source))
        assert said == {name: NAMES[name] for name in ("long_name", "comment")}


@pytest.mark.parametrize("operation", ["isel", "mean", "count"])
def test_the_file_says_it_too(operation, tmp_path):
    """The unit is the unit of the variable there."""
    made = {**SAME_VALUES, **SAME_UNIT, **ANOTHER_UNIT}[operation](_cube())
    made.to_file(tmp_path / "result.nc")
    root = gdal.OpenEx(
        str(tmp_path / "result.nc"), gdal.OF_MULTIDIM_RASTER
    ).GetRootGroup()
    assert root.OpenMDArray("t").GetUnit() == ("" if operation == "count" else "K")
    saved = NetCDF.read_file(tmp_path / "result.nc")
    assert saved.get_variable("t")._variable_attrs["long_name"] == "Air temperature"


def test_a_packed_store_leaves_what_describes_the_counts():
    """The result has physical values, and `valid_range` is in counts."""
    cube = _cube(valid_range=[0, 100])
    array = cube._raster.GetRootGroup().OpenMDArray("t")
    array.SetScale(0.5)
    cube._invalidate_caches()
    result = cube.isel(time=[0])
    assert result.get_variable("t").read_array().flat[0] == 140
    assert "valid_range" not in _said(result)
    assert _said(result)["units"] == "K"


@pytest.mark.parametrize("operation", SAME_VALUES)
def test_the_range_of_all_values_is_not_that_of_some(operation):
    """`actual_range` is the least and the greatest value, and those may be left out."""
    made = SAME_VALUES[operation](_cube(actual_range=[280.0, 375.0]))
    assert "actual_range" not in _said(made)


class TestJoinedStores:
    """`concat` and `merge` say what all the parts say."""

    def test_parts_that_agree(self):
        """Then there is nothing to choose."""
        later = _cube().assign_coords(time=[6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
        assert _said(NetCDF.concat([_cube(), later], "time")) == SAID
        merged = NetCDF.merge([_cube(), _cube("u", units="m s-1")])
        assert _said(merged) == SAID
        assert merged.get_variable("u")._variable_attrs["units"] == "m s-1"

    def test_parts_that_do_not(self):
        """A unit of one part would be wrong for the cells of the other."""
        other = _cube(units="degC", comment="at 10 m")
        said = _said(NetCDF.concat([_cube(), other], "time"))
        assert said == {k: v for k, v in SAID.items() if k not in ("units", "comment")}


def test_a_reduced_variable_does_not_name_the_axis_that_is_gone():
    """GDAL warns of it when the file is read."""
    variable = _cube(coordinates="time y x").get_variable("t")
    assert variable.reduce("time", "mean")._variable_attrs["coordinates"] == "y x"
    assert variable.cumsum("time")._variable_attrs["coordinates"] == "time y x"


ERA5 = DATA / "cf__5v__1d4-3d1__geog__y-desc.nc"


@pytest.mark.parametrize(
    "operation",
    [
        lambda nc: nc.isel(valid_time=[0]),
        lambda nc: nc.reduce("valid_time", "mean"),
        lambda nc: nc.cumsum("valid_time"),
        lambda nc: nc.weighted("area"),
        lambda nc: NetCDF.merge([nc]),
    ],
    ids=["isel", "mean", "cumsum", "weighted", "merge"],
)
def test_coordinates_names_only_what_is_there(operation, tmp_path):
    """`expver` lies along time, so it does not survive a mean, and GDAL warns of such a name."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        operation(NetCDF.read_file(ERA5)).to_file(tmp_path / "result.nc")
        saved = NetCDF.read_file(tmp_path / "result.nc")
        named = saved.get_variable("t2m")._variable_attrs.get("coordinates", "")
    root = gdal.OpenEx(
        str(tmp_path / "result.nc"), gdal.OF_MULTIDIM_RASTER
    ).GetRootGroup()
    assert not [one for one in caught if "Cannot find" in str(one.message)]
    # `weighted` leaves one cell of the map, whose axes are `y` and `x`.
    assert {"latitude", "y"} & set(named.split())
    assert set(named.split()) <= set(root.GetMDArrayNames(["SHOW_ZERO_DIM=YES"]))
    about = saved.metadata.variables["t2m"]
    assert about.attributes["long_name"] == "2 metre temperature"
    assert about.unit == "K"
