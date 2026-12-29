"""`apply(band=, inplace=True)` leaves one band, so the variable drops its band labels (#2103)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyramids.dataset import GeoReference
from pyramids.netcdf import ExtraDimensions, NetCDF

pytestmark = pytest.mark.core

FIXTURE = Path(__file__).parents[2] / "data" / "netcdf" / "cf__5v__1d4-4d1__y-asc.nc"


def _seven(values: np.ndarray) -> np.ndarray:
    return values * 0 + 7


@pytest.fixture(params=["as read", "copied", "computed"])
def made(request):
    """How the variable was made: only the first kind is a view of its file."""
    return {
        "as read": lambda variable: variable,
        "copied": lambda variable: variable.copy(),
        "computed": lambda variable: variable + 1,
    }[request.param]


@pytest.fixture(params=["one band dimension", "two band dimensions"])
def variable(request, made, tmp_path):
    """A variable of 3 steps, or `temperature` on 4 times and 3 levels."""
    if request.param == "two band dimensions":
        return made(NetCDF.read_file(FIXTURE).get_variable("temperature"))
    path = tmp_path / "steps.nc"
    NetCDF.from_array(
        np.arange(3 * 4 * 5.0).reshape(3, 4, 5),
        geo_ref=GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=4326),
        variable_name="v",
        dims=ExtraDimensions(name="step", values=[1.0, 2.0, 3.0]),
    ).to_file(str(path))
    return made(NetCDF.read_file(path).get_variable("v"))


def test_the_variable_is_what_the_call_returns_when_not_in_place(variable):
    """It kept the labels of the bands that were gone, and could not be read."""
    expected = variable.analysis.apply(_seven, band=1)
    assert variable.analysis.apply(_seven, band=1, inplace=True) is variable
    plane = (variable.rows, variable.columns)
    assert variable.shape == expected.shape == (1, *plane)
    np.testing.assert_array_equal(variable.read_array(), expected.read_array())
    assert variable.read_array().shape == plane
    assert variable.read_array(window=[0, 0, 2, 3]).shape == (3, 2)
    assert variable._band_dim_names == expected._band_dim_names == ()
    assert variable._band_dim_sizes == expected._band_dim_sizes == ()
    assert variable.dimension_names == expected.dimension_names
    with pytest.raises(ValueError, match="at least one non-spatial dimension"):
        variable.isel(time=0)


def test_what_follows_works_on_the_one_band(variable, tmp_path):
    """Each of these raised `cannot reshape array`, or named a step that was gone."""
    variable.analysis.apply(_seven, band=1, inplace=True)
    assert np.nanmax(variable.copy().read_array()) == 7
    assert np.nanmax(variable.to_crs(3857).read_array()) == 7
    assert np.nanmax(variable.resample(2.0).read_array()) == 7
    path = tmp_path / "saved.nc"
    variable.to_file(str(path))
    container = NetCDF.read_file(path)
    saved = container.get_variable(container.variable_names[0])
    assert np.nanmax(saved.read_array()) == 7


def test_the_band_that_is_left_can_be_labelled(variable):
    """It was refused: `time` was taken for an axis of the grid, because it was still listed."""
    variable.analysis.apply(_seven, band=1, inplace=True)
    labelled = variable.expand_dims("time")
    assert labelled._band_dim_names == ("time",)
    assert labelled.read_array(squeeze=False).shape[0] == 1


def test_the_labels_stay_when_every_band_does(variable):
    """All bands are changed, so each one still is the step it says."""
    names, sizes = variable._band_dim_names, variable._band_dim_sizes
    variable.analysis.apply(_seven, inplace=True)
    assert (variable._band_dim_names, variable._band_dim_sizes) == (names, sizes)
    assert variable.read_array(squeeze=False).shape[: len(sizes)] == sizes
    assert variable.isel(**{names[0]: 1}).read_array().max() == 7


@pytest.mark.parametrize("names", [("step",), ()], ids=["one", "two"])
def test_a_band_added_in_place_leaves_the_labels_that_still_hold(names):
    """One label per band names the first bands still. Two per band cannot shape one band more."""
    values = np.arange(3 * 4 * 5.0).reshape((3, 4, 5) if names else (3, 1, 4, 5))
    dims = [("step", [1.0, 2.0, 3.0]), ("level", [500.0])][: 1 if names else 2]
    variable = (
        NetCDF.from_array(
            values,
            geo_ref=GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=4326),
            variable_name="v",
            dims=ExtraDimensions(dims=dims),
        )
        .get_variable("v")
        .copy()
    )
    variable.bands.add_band(np.full((4, 5), 7.0), inplace=True)
    assert variable._band_dim_names == names
    assert variable.read_array().shape == (4, 4, 5)
    if names:
        np.testing.assert_array_equal(
            variable.isel(step=1).read_array().squeeze(), values[1]
        )


def test_a_variable_of_one_step_keeps_the_label_of_that_step():
    """The band that is left is the one that the label names."""
    path = FIXTURE.with_name("none__4v__1d3-3d1__geog__y-asc.nc")
    variable = NetCDF.read_file(path).get_variable("precipitation")
    names, sizes = variable._band_dim_names, variable._band_dim_sizes
    assert (names, sizes) == (("t",), (1,))
    variable.analysis.apply(_seven, band=0, inplace=True)
    assert (variable._band_dim_names, variable._band_dim_sizes) == (names, sizes)
    assert np.nanmax(variable.isel(t=0).read_array()) == 7
