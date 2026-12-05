"""Cross-exporter contract tests for the shared `_flatten_cells` core (issue #1666).

`to_dataframe`, `to_xyz` and `to_geodataframe` are rerouted onto one internal cell
flattener. These tests pin the behaviour that must survive the refactor verbatim:

- `to_xyz` stays byte-identical to GDAL's `gdal2xyz` (raw stored dtype, cell-centre
  lon/lat, and the drop-if-every-selected-band-is-nodata skip rule);
- `from_dataframe(to_dataframe(ds))` round-trips a raster byte-for-byte;
- `to_geodataframe`'s tiled and whole-array value tables stay identical (the #969 guard);
- CF-packing: the two physical exporters unpack, `to_xyz` does not.

They are characterization tests for a behaviour-preserving refactor, so they pass on the
pre-refactor code (establishing the oracle) and must stay green after it.
"""

import numpy as np
import pandas as pd
import pytest
from osgeo_utils import gdal2xyz

from pyramids.dataset import Dataset, GeoReference


def _ds(arr, *, cell_size=0.05, epsg=4326, no_data_value=None, geo=None):
    """Build an in-memory `Dataset` from a numpy array for the exporter tests."""
    if geo is not None:
        ref = GeoReference(geo=geo, epsg=epsg)
    else:
        ref = GeoReference(top_left_corner=(0, 0), cell_size=cell_size, epsg=epsg)
    return Dataset.from_array(arr, geo_ref=ref, no_data_value=no_data_value)


def _gdal2xyz_frame(ds, bands):
    """Produce the exact DataFrame GDAL's `gdal2xyz` yields — the `to_xyz` oracle."""
    selected = range(ds.band_count) if bands is None else np.atleast_1d(bands)
    band_nums = [int(b) + 1 for b in selected]
    arr = gdal2xyz.gdal2xyz(
        ds.raster,
        None,
        skip_nodata=True,
        return_np_arrays=True,
        band_nums=band_nums,
    )
    names = [ds.band_names[int(b)] for b in selected]
    frame = pd.DataFrame(columns=["lon", "lat"] + names)
    frame["lon"] = arr[0]
    frame["lat"] = arr[1]
    frame[names] = arr[2].transpose()
    return frame


class TestToXyzMatchesGdal2xyz:
    """`to_xyz` must stay byte-identical to GDAL's `gdal2xyz` across raster shapes."""

    def test_single_band_with_nodata(self):
        """A single-band raster drops its nodata cell, exactly as gdal2xyz does."""
        ds = _ds(
            np.array([[1, -9999], [3, 4]], dtype="int16"),
            no_data_value=-9999,
        )
        got = ds.io.to_xyz()
        expected = _gdal2xyz_frame(ds, None)
        pd.testing.assert_frame_equal(got, expected)

    def test_multiband_skips_only_all_nodata_cells(self):
        """Multi-band: a cell is dropped only when every selected band is nodata."""
        arr = np.array(
            [[[1, -9999], [3, 4]], [[5, -9999], [7, 8]]], dtype="int16"
        )  # cell (0,1) is -9999 in BOTH bands -> dropped; others kept
        ds = _ds(arr, no_data_value=-9999)
        got = ds.io.to_xyz()
        expected = _gdal2xyz_frame(ds, None)
        pd.testing.assert_frame_equal(got, expected)
        assert len(got) == 3

    def test_band_subset(self):
        """A `bands=` subset matches gdal2xyz on just the selected band columns."""
        arr = np.array([[[1, 2], [3, 4]], [[10, -9999], [30, 40]]], dtype="int16")
        ds = _ds(arr, no_data_value=-9999)
        got = ds.io.to_xyz(bands=1)
        expected = _gdal2xyz_frame(ds, 1)
        pd.testing.assert_frame_equal(got, expected)

    def test_no_nodata_keeps_every_cell(self):
        """With no nodata value, gdal2xyz skips nothing — and neither may to_xyz."""
        ds = _ds(np.array([[1, 2], [3, 4]], dtype="int16"))
        got = ds.io.to_xyz()
        expected = _gdal2xyz_frame(ds, None)
        pd.testing.assert_frame_equal(got, expected)
        assert len(got) == 4

    def test_packed_values_stay_raw(self):
        """A CF-packed raster still exports stored counts (native dtype), not physical."""
        ds = _ds(np.array([[1, 2], [3, 4]], dtype="int16"))
        ds.bands.scale = [0.1]
        got = ds.io.to_xyz()
        assert got["Band_1"].tolist() == [1, 2, 3, 4]  # raw, not 0.1..0.4
        assert got["Band_1"].dtype == np.dtype("int16")
        pd.testing.assert_frame_equal(got, _gdal2xyz_frame(ds, None))

    def test_rotated_geotransform_coordinates(self):
        """Cell-centre lon/lat honour a rotated geotransform, as gdal2xyz does."""
        ds = _ds(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            geo=(10.0, 1.0, 0.2, 20.0, 0.1, -1.0),  # row/col rotation terms set
        )
        got = ds.io.to_xyz()
        expected = _gdal2xyz_frame(ds, None)
        pd.testing.assert_frame_equal(got, expected)

    def test_all_nodata_returns_empty_frame(self):
        """A raster that is entirely nodata exports an empty frame with the right columns."""
        ds = _ds(
            np.array([[-9999, -9999], [-9999, -9999]], dtype="int16"),
            no_data_value=-9999,
        )
        got = ds.io.to_xyz()
        assert len(got) == 0
        assert list(got.columns) == ["lon", "lat", "Band_1"]
        pd.testing.assert_frame_equal(got, _gdal2xyz_frame(ds, None))


class TestNetcdfToXyzMatchesHandle:
    """The inherited `NetCDFBase.to_xyz` reads the same GDAL handle `gdal2xyz` used (M1)."""

    @pytest.mark.parametrize(
        "fixture, variable",
        [
            ("cf__7v__1d3-2d3-3d1__y-asc.nc", "tos"),  # y-ascending, 24 time bands
            ("cf__5v__1d4-3d1__geog__y-desc.nc", "t2m"),  # y-descending, 12 time bands
        ],
    )
    def test_variable_view_matches_gdal2xyz(self, fixture, variable):
        """A NetCDFBase variable view (y-asc and y-desc) exports exactly gdal2xyz(raster)'s rows."""
        from pathlib import Path

        from pyramids.netcdf import NetCDFBase

        path = Path(__file__).resolve().parents[2] / "data" / "netcdf" / fixture
        nc = NetCDFBase.read_file(str(path))
        try:
            view = nc.get_variable(variable)
            got = view.io.to_xyz()
            expected = _gdal2xyz_frame(view, None)
        finally:
            nc.close()
        assert list(got.columns) == list(expected.columns)
        pd.testing.assert_frame_equal(
            got.reset_index(drop=True), expected.reset_index(drop=True)
        )


class TestToXyzFileWrite:
    """`to_xyz(path=...)` still delegates to gdal2xyz's `.xyz` writer and returns None."""

    def test_writes_file_and_returns_none(self, tmp_path):
        """A path argument writes the .xyz file and returns None, not a DataFrame."""
        ds = _ds(np.array([[1, -9999], [3, 4]], dtype="int16"), no_data_value=-9999)
        out = tmp_path / "grid.xyz"
        result = ds.io.to_xyz(path=out)
        assert result is None
        assert out.exists()
        assert out.stat().st_size > 0
        # The written rows carry the same raw values the DataFrame path yields.
        written = np.loadtxt(out)
        np.testing.assert_allclose(written[:, 2], ds.io.to_xyz()["Band_1"].to_numpy())


class TestToDataframeRoundTrip:
    """`from_dataframe(to_dataframe(ds))` round-trips the raster byte-for-byte."""

    def test_multiband_roundtrip(self):
        """A 2-band float raster survives the dataframe round-trip exactly."""
        arr = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
        ds = _ds(arr)
        frame = ds.io.to_dataframe()
        back = Dataset.from_dataframe(frame)
        np.testing.assert_array_equal(
            np.asarray(back.io.read_array(squeeze=True), dtype="float64"),
            np.asarray(ds.io.read_array(squeeze=True), dtype="float64"),
        )

    def test_long_multiindex_shape(self):
        """The long `(band, y, x)` MultiIndex shape is preserved."""
        ds = _ds(np.array([[1.0, 2.0], [3.0, 4.0]]))
        frame = ds.io.to_dataframe()
        assert list(frame.index.names) == ["band", "y", "x"]
        assert list(frame.columns) == ["values"]
        assert len(frame) == 4


class TestToGeodataframeTiledEqualsFull:
    """The #969 guard: tiled and whole-array value tables are identical."""

    def test_tiled_matches_full(self):
        """A raster read in small tiles yields the same rows as a whole-array read."""
        rng = np.random.default_rng(0)
        arr = rng.integers(0, 100, size=(2, 8, 8)).astype("float64")
        ds = _ds(arr, cell_size=1.0)
        full = ds.vector.to_geodataframe(geometry="point", tile=False)
        tiled = ds.vector.to_geodataframe(geometry="point", tile=True, tile_size=3)
        pd.testing.assert_frame_equal(
            full.reset_index(drop=True), tiled.reset_index(drop=True)
        )

    def test_packed_values_are_physical(self):
        """A CF-packed band exports physical values through to_geodataframe."""
        ds = _ds(
            np.array([[100, -9999], [300, 400]], dtype="int16"),
            cell_size=1.0,
            no_data_value=-9999,
        )
        ds.bands.scale = [0.01]
        got = ds.vector.to_geodataframe(geometry="point")["Band_1"].tolist()
        assert got == [1.0, 3.0, 4.0]  # physical, gap dropped

    def test_tiled_matches_full_with_nodata_gaps_across_tiles(self):
        """Multi-tile reads with per-band nodata gaps still match the whole-array result.

        This is the real #969 property: `_CELL_ORDER` is computed before the band-0
        drop, so rows survive the drop in the right order across several tiles.
        """
        rng = np.random.default_rng(1)
        arr = rng.integers(0, 50, size=(2, 7, 9)).astype("float64")
        arr[0, 2, 5] = -9999.0  # a band-0 gap mid-raster, inside an interior tile
        arr[0, 5, 1] = -9999.0
        # a band-1-only gap: its cell must survive (the drop is keyed on band 0)
        arr[1, 0, 8] = -9999.0
        ds = _ds(arr, cell_size=1.0, no_data_value=-9999.0)
        full = ds.vector.to_geodataframe(geometry="point", tile=False)
        tiled = ds.vector.to_geodataframe(geometry="point", tile=True, tile_size=3)
        pd.testing.assert_frame_equal(
            full.reset_index(drop=True), tiled.reset_index(drop=True)
        )
        assert len(full) == 7 * 9 - 2  # the two band-0 gaps dropped, band-1 gap kept
