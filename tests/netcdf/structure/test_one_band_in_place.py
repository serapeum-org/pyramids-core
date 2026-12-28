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


@pytest.fixture(params=["one band dimension", "two band dimensions"])
def variable(request, tmp_path):
    """A variable of 3 steps, or `temperature` on 4 times and 3 levels, read from a file."""
    if request.param == "two band dimensions":
        return NetCDF.read_file(FIXTURE).get_variable("temperature")
    path = tmp_path / "steps.nc"
    NetCDF.from_array(
        np.arange(3 * 4 * 5.0).reshape(3, 4, 5),
        geo_ref=GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=4326),
        variable_name="v",
        dims=ExtraDimensions(name="step", values=[1.0, 2.0, 3.0]),
    ).to_file(str(path))
    return NetCDF.read_file(path).get_variable("v")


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
    saved = NetCDF.read_file(path).get_variable(variable._source_var_name)
    assert np.nanmax(saved.read_array()) == 7


def test_the_labels_stay_when_every_band_does(variable):
    """All bands are changed, so each one still is the step it says."""
    names, sizes = variable._band_dim_names, variable._band_dim_sizes
    variable.analysis.apply(_seven, inplace=True)
    assert (variable._band_dim_names, variable._band_dim_sizes) == (names, sizes)
    assert variable.read_array(squeeze=False).shape[: len(sizes)] == sizes
    assert variable.isel(**{names[0]: 1}).read_array().max() == 7
