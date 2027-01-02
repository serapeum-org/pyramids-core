"""Regression tests for #1862.

A container-wide spatial op (``crop``) on a CF file holding a variable with two
or more band dimensions used to raise ``ValueError: expected array of dim 2``
from GDAL. The eager fan-out un-flattened the band axes back to one axis per
band dimension, producing a 4-D ``(1, 17, 15, 15)`` array, then handed it to
``Dataset.from_array``, which reads only a 3-D ``(bands, rows, cols)`` layout.
The single-variable ``crop`` never hit this because ``read_array`` keeps the
band dims flattened (``ua`` reads back 3-D). The fan-out now keeps the rebuild
3-D for a variable with more than one band dim and lets ``extra_dims`` restore
the multi-axis layout on write.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pyramids.netcdf.netcdf import NetCDFBase

pytestmark = pytest.mark.core

DATA = Path(__file__).parents[2] / "data" / "netcdf"
# A variable with two band dimensions: ``ua`` has dims ('time', 'plev').
TWO_BAND_DIM_FILE = DATA / "cf__12v__1d4-2d5-3d2-4d1__y-asc.nc"
# 31 spatial variables, several with multiple band dimensions.
MANY_VARIABLE_FILE = DATA / "cf__48v__1d17-3d21-4d10__y-asc.nc"
_BBOX = (-20.0, -10.0, 20.0, 10.0)


class TestContainerCropTwoBandDims:
    """A container-wide crop must not raise on a variable with two band dims (#1862)."""

    def test_container_crop_returns_and_preserves_every_variable(self):
        """Cropping the container returns, keeping all five spatial variables.

        The rebuilt result may additionally surface coordinate variables the
        input did not expose, so the check is that every original variable
        survives, not that the two sets are identical.
        """
        nc = NetCDFBase.read_file(str(TWO_BAND_DIM_FILE))
        expected = set(nc.variables)
        assert expected == {"area", "msk_rgn", "pr", "tas", "ua"}
        result = nc.crop(bbox=_BBOX)
        assert expected <= set(result.variables)

    def test_container_crop_keeps_the_two_band_dimensions(self):
        """The 2-band-dim variable comes back with band dims ('time', 'plev') sizes (1, 17)."""
        nc = NetCDFBase.read_file(str(TWO_BAND_DIM_FILE))
        result = nc.crop(bbox=_BBOX)
        ua = result.get_variable("ua")
        assert ua._band_dim_names == ("time", "plev")
        assert ua._band_dim_sizes == (1, 17)

    def test_container_crop_restores_the_first_variable_band_dims(self):
        """The 2-band variable the fan-out builds FIRST keeps its full layout.

        ``U`` is ``_spatial_variable_names()[0]`` for this fixture, so it is
        rebuilt by the container-building first-variable arm — the one that
        silently collapsed a multi-band variable to a single axis before this
        fix (the store dropped ``lev`` and ``sel(lev=...)`` then raised). Assert
        its band dims survive exactly and that selecting on ``lev`` still
        resolves, which pins the first arm, not merely that the crop stopped
        raising.
        """
        nc = NetCDFBase.read_file(str(MANY_VARIABLE_FILE))
        assert nc._spatial_variable_names()[0] == "U"
        lev0 = nc.get_variable("U")._band_dim_values_map["lev"][0]
        result = nc.crop(bbox=_BBOX)
        u = result.get_variable("U")
        assert u._band_dim_names == ("time", "lev")
        assert u._band_dim_sizes == (1, 6)
        # Before the fix the store lost `lev`, so this raised
        # "Dimension 'lev' does not match any band dimension".
        assert u.sel(lev=lev0) is not None

    def test_container_crop_on_many_variable_file_returns(self):
        """Cropping a many-variable container returns and keeps a later var's layout.

        ``T`` is a subsequent-arm variable (index 2); asserting it round-trips
        its two band dims guards the subsequent arm alongside the first-variable
        arm checked above. Its first axis may be a disambiguated ``time_N`` when
        several variables carry differing ``time`` coordinates one netCDF
        dimension cannot hold at once — the container writer's rename,
        independent of #1862 — so assert the structure, not the exact spelling.
        """
        nc = NetCDFBase.read_file(str(MANY_VARIABLE_FILE))
        expected = set(nc.variables)
        result = nc.crop(bbox=_BBOX)
        assert expected <= set(result.variables)
        temperature = result.get_variable("T")
        assert len(temperature._band_dim_names) == 2
        assert temperature._band_dim_names[0].startswith("time")
        assert temperature._band_dim_names[1] == "lev"
        assert temperature._band_dim_sizes == (1, 6)

    def test_single_variable_crop_is_unchanged(self):
        """A lone 2-band-dim variable still crops to flattened levels.

        The box goes as far to the north as to the south, and so do the 16 rows.
        """
        nc = NetCDFBase.read_file(str(TWO_BAND_DIM_FILE))
        cropped = nc.get_variable("ua").crop(bbox=_BBOX)
        assert cropped.io.read_array().shape == (17, 16, 15)
