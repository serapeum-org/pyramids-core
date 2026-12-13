"""`isel(drop=True)` removes the point-selected axis (#1193).

pyramids and xarray model a scalar `isel` differently -- xarray drops the dimension and keeps a
scalar coordinate, pyramids keeps a length-one dimension -- but `drop=True` must agree on the
outcome that matters: the selected axis is gone. What is pinned below is the *dimension* half,
because that is all pyramids exposes here -- measured on this fixture, a variable subset carries
no coordinate surface at all (neither `coordinate_names` nor `coordinates` exists on it) and its
`dimension_names` is `None` both with and without `drop`. Only `_band_dim_names` moves, and it
is what the assertions read.

That xarray half used to be *asserted* here, by calling `da.isel(..., drop=True)` on an export
and checking xarray's own `dims` / `coords`. It is recorded as prose instead (#1798), because
asserting it made an upstream change to xarray's `drop=` semantics fail this file with pyramids
untouched. For the record, as measured on xarray 2026.7.0: a scalar `isel(drop=True)` removes
the dimension *and* its coordinate; without `drop` the coordinate survives as a scalar; and a
length-one list is not dimension-reducing, so the axis stays either way. What pyramids does is
what the assertions below pin.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pyramids.netcdf.netcdf import NetCDFBase

pytestmark = pytest.mark.core

CF_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "netcdf"
    / "cf__5v__1d4-4d1__y-asc.nc"
)


def _variable() -> NetCDFBase:
    """The `temperature` variable of the CF cube.

    Returns:
        NetCDFBase: The variable to select from.
    """
    return NetCDFBase.read_file(str(CF_PATH)).get_variable("temperature")


def test_drop_true_removes_the_axis():
    """With `drop=True`, `time` is gone from the dimensions (see the module docstring on why
    the coordinate half is not assertable here)."""
    pyr = _variable().isel(time=0, drop=True)
    assert "time" not in pyr._band_dim_names, pyr._band_dim_names


def test_without_drop_the_axis_is_kept():
    """Without `drop`, `time` stays -- a length-one dimension on the pyramids side."""
    pyr = _variable().isel(time=0)
    assert "time" in pyr._band_dim_names, pyr._band_dim_names


def test_a_length_one_list_keeps_the_axis():
    """A length-one list is not dimension-reducing, so `drop=True` keeps `time` (#1201 M1).

    Test scenario:
        Only a scalar index collapses a dimension, so `isel(time=[0], drop=True)` must leave
        the axis in place rather than dropping it for being length one.
    """
    pyr = _variable().isel(time=[0], drop=True)
    assert "time" in pyr._band_dim_names, pyr._band_dim_names
