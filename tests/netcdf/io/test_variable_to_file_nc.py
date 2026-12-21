"""Regression tests for #1860.

Writing a single NetCDF variable to a ``.nc`` file used to go through the
inherited classic-raster writer, which hands GDAL an N-band raster; the netCDF
driver then names those bands ``Band1 … BandN``, dropping the variable's own
name and flattening its band dimensions. The written file could not be re-read
by name. A variable write to ``.nc`` now routes through the multidim container
writer (which keeps the name and the band dimensions); a ``.tif`` write stays on
the raster path.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pyramids.dataset import Dataset
from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core

DATA = Path(__file__).parents[2] / "data" / "netcdf"
# `temperature` is (12, 5, 6) with band dims ('time', 'pressure_level') sizes (4, 3).
FIXTURE = DATA / "cf__5v__1d4-4d1__y-asc.nc"


class TestVariableToFileNetcdf:
    """A single variable written to ``.nc`` keeps its name and band dims (#1860)."""

    def test_io_to_file_nc_preserves_name_and_band_dims(self, tmp_path):
        """`variable.io.to_file(out.nc)` round-trips the name, shape and band dims."""
        out = tmp_path / "via_io.nc"
        NetCDFBase.read_file(str(FIXTURE)).get_variable("temperature").io.to_file(
            str(out)
        )
        rb = NetCDFBase.read_file(str(out))
        assert list(rb.variables) == ["temperature"]
        written = rb.get_variable("temperature")
        assert written.io.read_array().shape == (12, 5, 6)
        assert written._band_dim_names == ("time", "pressure_level")
        assert written._band_dim_sizes == (4, 3)

    def test_facade_to_file_nc_matches_the_io_accessor(self, tmp_path):
        """`variable.to_file(out.nc)` is fixed the same way as the `.io` accessor."""
        out = tmp_path / "via_facade.nc"
        NetCDFBase.read_file(str(FIXTURE)).get_variable("temperature").to_file(str(out))
        assert list(NetCDFBase.read_file(str(out)).variables) == ["temperature"]

    def test_to_file_tif_still_writes_a_12_band_raster(self, tmp_path):
        """Writing the same variable to `.tif` keeps the classic raster path (no regression)."""
        out = tmp_path / "via_variable.tif"
        NetCDFBase.read_file(str(FIXTURE)).get_variable("temperature").io.to_file(
            str(out)
        )
        assert Dataset.read_file(str(out)).band_count == 12
