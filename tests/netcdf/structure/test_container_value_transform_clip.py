"""Regression tests for #1858 — container-wide value transforms (clip) via the fan-out.

`_apply_to_all_variables` reads each per-variable result and re-stamps the source's
scale/offset onto the rebuild — correct for value-*preserving* ops (crop/to_crs/resample),
but a value *transform* like `clip` works in physical space and drops the packing, so
re-stamping the source recipe corrupts it. On `cf__20v__…`, `blh` is CF-packed
(`scale≈0.10873938, offset≈3570.14`); routing `clip(0, 1)` through the fan-out returned
`blh` as `3570.2524…` (`1.0 × scale + offset`) instead of `1.0`, which is why `clip` refused
a container. The fan-out now takes a `value_preserving` flag; `clip` fans out with it
`False`, skipping the re-stamp, so a container clamps every variable correctly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core

DATA = Path(__file__).parents[2] / "data" / "netcdf"
# `blh` in this file is CF-packed, so it is the case the re-stamp corrupted.
STORE = DATA / "cf__20v__1d3-3d17__y-desc.nc"
# `ua` here has two band dimensions ('time', 'plev'), so a container clip exercises
# the fan-out's first-variable multi-band arm (#1862) with a value transform.
TWO_BAND_STORE = DATA / "cf__12v__1d4-2d5-3d2-4d1__y-asc.nc"


class TestContainerClip:
    """A container-wide `clip` clamps every variable instead of refusing (#1858)."""

    def test_clip_clamps_a_packed_variable_to_the_upper_bound(self):
        """`blh` (CF-packed) comes back clamped to 1.0, not the re-stamped 3570.25."""
        nc = NetCDFBase.read_file(str(STORE))
        clipped = nc.analysis.clip(min=0, max=1)
        blh = np.asarray(clipped.get_variable("blh").io.read_array())
        assert float(np.nanmax(blh)) == pytest.approx(1.0)

    def test_container_clip_matches_the_per_variable_clip(self):
        """Every cell of the fan-out result equals the single-variable clip (value fidelity)."""
        nc = NetCDFBase.read_file(str(STORE))
        per_variable = np.asarray(
            nc.get_variable("blh").analysis.clip(min=0, max=1).io.read_array()
        )
        via_container = np.asarray(
            nc.analysis.clip(min=0, max=1).get_variable("blh").io.read_array()
        )
        np.testing.assert_allclose(via_container, per_variable, equal_nan=True)

    def test_container_clip_preserves_every_variable(self):
        """The clamped container still holds every variable the source did."""
        nc = NetCDFBase.read_file(str(STORE))
        expected = set(nc.variables)
        clipped = nc.analysis.clip(min=0, max=1)
        assert expected <= set(clipped.variables)

    def test_container_clip_a_two_band_dim_variable(self):
        """A variable with two band dims is clamped and keeps its band layout.

        `ua` is the fan-out's first-variable multi-band arm (#1862); clipping the
        container must match its single-variable clip cell for cell and leave the
        `('time', 'plev')` layout intact.
        """
        nc = NetCDFBase.read_file(str(TWO_BAND_STORE))
        per_variable = np.asarray(
            nc.get_variable("ua").analysis.clip(min=0, max=1).io.read_array()
        )
        clipped = nc.analysis.clip(min=0, max=1)
        ua = clipped.get_variable("ua")
        np.testing.assert_allclose(
            np.asarray(ua.io.read_array()), per_variable, equal_nan=True
        )
        assert ua._band_dim_names == ("time", "plev")
        assert ua._band_dim_sizes == (1, 17)
