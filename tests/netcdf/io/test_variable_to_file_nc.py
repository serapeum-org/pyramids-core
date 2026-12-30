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

import numpy as np
import pytest

from pyramids.dataset import Dataset
from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase

pytestmark = pytest.mark.core

DATA = Path(__file__).parents[2] / "data" / "netcdf"
# `temperature` is (12, 5, 6) with band dims ('time', 'pressure_level') sizes (4, 3).
FIXTURE = DATA / "cf__5v__1d4-4d1__y-asc.nc"
# `blh` here is CF-packed (scale/offset), so it exercises the wrap's packing re-stamp.
PACKED_FIXTURE = DATA / "cf__20v__1d3-3d17__y-desc.nc"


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

    def test_io_to_file_nc_preserves_packing_and_physical_values(self, tmp_path):
        """A CF-packed variable round-trips its physical values and its packing recipe.

        Covers the wrap's `_carry_variable_attrs` re-stamp branch (the other `.nc`
        tests use an unpacked variable), so a `scale_factor`/`add_offset` loss here
        would surface as either wrong values or a dropped recipe.
        """
        out = tmp_path / "packed.nc"
        source = NetCDFBase.read_file(str(PACKED_FIXTURE)).get_variable("blh")
        expected = np.asarray(source.io.read_array())
        source.io.to_file(str(out))
        written = NetCDFBase.read_file(str(out)).get_variable("blh")
        np.testing.assert_allclose(
            np.asarray(written.io.read_array()), expected, equal_nan=True
        )
        assert written._scale == source._scale
        assert written._offset == source._offset

    def test_a_single_step_variable_keeps_its_time_dimension(self, tmp_path):
        """One time step reads back 2-D, and is still written with its `time` axis."""
        out = tmp_path / "one_step.nc"
        cube = NetCDFBase.from_array(
            np.arange(20.0).reshape(1, 4, 5),
            geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
            variable_name="t",
            dims=ExtraDimensions(dims=[("time", [7.0])]),
        )
        cube.get_variable("t").io.to_file(str(out))
        written = NetCDFBase.read_file(str(out)).get_variable("t")
        assert written._band_dim_names == ("time",)
        assert written._band_dim_values_map["time"] == [7.0]
        np.testing.assert_array_equal(
            np.squeeze(written.io.read_array()), np.arange(20.0).reshape(4, 5)
        )

    def test_to_file_tif_still_writes_a_12_band_raster(self, tmp_path):
        """Writing the same variable to `.tif` keeps the classic raster path (no regression)."""
        out = tmp_path / "via_variable.tif"
        NetCDFBase.read_file(str(FIXTURE)).get_variable("temperature").io.to_file(
            str(out)
        )
        assert Dataset.read_file(str(out)).band_count == 12


def _write_via_io(variable, path, **options):
    """Write through the `.io` accessor."""
    return variable.io.to_file(path, **options)


def _write_via_facade(variable, path, **options):
    """Write through the `NetCDFBase.to_file` facade."""
    return variable.to_file(path, **options)


@pytest.mark.parametrize("write", [_write_via_io, _write_via_facade])
class TestVariableToFileNetcdfOptions:
    """A `.nc` write honours an option or refuses it; it never drops one silently."""

    @pytest.mark.parametrize(
        "option",
        [
            {"compute": False},
            {"creation_options": ["COMPRESS=DEFLATE"]},
        ],
    )
    def test_an_option_the_writer_cannot_honour_is_refused(
        self, write, option, tmp_path
    ):
        """The refusal names the option, and nothing is written."""
        out = tmp_path / "refused.nc"
        variable = NetCDFBase.read_file(str(FIXTURE)).get_variable("temperature")
        with pytest.raises(ValueError, match=next(iter(option))):
            write(variable, str(out), **option)
        assert not out.exists()

    def test_an_unknown_option_is_a_type_error(self, write, tmp_path):
        """A misspelt option raises as it does for every other format."""
        variable = NetCDFBase.read_file(str(FIXTURE)).get_variable("temperature")
        with pytest.raises(TypeError, match="bogus"):
            write(variable, str(tmp_path / "unknown.nc"), bogus=1)

    def test_tile_length_logs_that_it_is_ignored(self, write, tmp_path, caplog):
        """The same warning every other non-GeoTIFF format gives, and the file is written."""
        out = tmp_path / "tiled.nc"
        variable = NetCDFBase.read_file(str(FIXTURE)).get_variable("temperature")
        with caplog.at_level("WARNING", logger="pyramids.dataset"):
            write(variable, str(out), tile_length=256)
        assert "tile_length is a GeoTIFF-only option" in caplog.text
        assert list(NetCDFBase.read_file(str(out)).variables) == ["temperature"]

    def test_options_without_effect_on_netcdf_are_accepted(self, write, tmp_path):
        """`DatasetCollection.to_file` passes `band` and `reopen=False` for any format."""
        out = tmp_path / "accepted.nc"
        variable = NetCDFBase.read_file(str(FIXTURE)).get_variable("temperature")
        write(variable, str(out), band=0, reopen=False, driver="netCDF")
        assert list(NetCDFBase.read_file(str(out)).variables) == ["temperature"]

    def test_an_explicit_driver_beats_the_extension(self, write, tmp_path):
        """`driver="GTiff"` writes a GeoTIFF even to a `.nc` path."""
        out = tmp_path / "really_a_tiff.nc"
        variable = NetCDFBase.read_file(str(FIXTURE)).get_variable("temperature")
        write(variable, str(out), driver="GTiff")
        assert out.read_bytes()[:2] in (b"II", b"MM")


def test_positional_options_reach_the_netcdf_check(tmp_path):
    """`io.to_file` takes its options positionally too; they are not dropped."""
    variable = NetCDFBase.read_file(str(FIXTURE)).get_variable("temperature")
    with pytest.raises(ValueError, match="creation_options"):
        variable.io.to_file(
            str(tmp_path / "positional.nc"), 0, None, ["COMPRESS=DEFLATE"]
        )


@pytest.mark.parametrize(
    "name, variable, dimension",
    [
        ("cf__7v__1d3-2d3-3d1__y-asc.nc", "tos", "time"),
        ("coards__4v__1d3-3d1__y-desc.nc", "air", "time"),
        ("cf__5v__1d4-3d1__geog__y-desc.nc", "t2m", "valid_time"),
    ],
)
def test_a_saved_variable_keeps_its_dates(name, variable, dimension, tmp_path):
    """The units and the calendar of its time axis are in the file, so the steps have dates."""
    source = NetCDFBase.read_file(DATA / name).get_variable(variable)
    source.to_file(tmp_path / "one.nc")
    saved = NetCDFBase.read_file(tmp_path / "one.nc").get_variable(variable)
    units, calendar = source._resolved_band_dim_time_attrs()[dimension]
    assert units
    assert saved._resolved_band_dim_time_attrs()[dimension] == (units, calendar)
    assert saved._band_dim_values_map == source._band_dim_values_map
