"""Tests for Dataset.to_terrain_rgb (terrain-RGB encoding + XYZ tiling)."""

from __future__ import annotations

import glob
import inspect
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base._errors import FailedToSaveError
from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.dataset.engines.terrain import (
    _encode_terrain_rgb,
    _overview_levels_for_tiling,
    _Terrain,
    _terrain_rgba_stack,
)
from pyramids.dataset.terrain_options import TerrainEncoding, TilePyramidSpec

pytestmark = pytest.mark.core

# A north-up EPSG:3857 geotransform (30 m pixels) reused across the DEM fixtures.
_GEO_3857 = (0.0, 30.0, 0.0, 6000000.0, 0.0, -30.0)


def _dem_3857(no_data_value=None):
    """A small DEM already in EPSG:3857 (so no reprojection on encode)."""
    arr = np.array([[0.0, 100.0], [2000.0, 8848.0]], dtype="float32")
    return Dataset.from_array(
        arr=arr,
        no_data_value=no_data_value,
        geo_ref=GeoReference(geo=_GEO_3857, epsg=3857),
    )


def _decode_mapbox(r, g, b, base_val=-10000.0, interval=0.1):
    """Mapbox Terrain-RGB decoder (inverse of the encoder)."""
    return base_val + (r * 65536 + g * 256 + b) * interval


def _read_bands(path):
    """Return the per-band int arrays of a raster on disk."""
    ds = gdal.Open(str(path))
    bands = [ds.GetRasterBand(i + 1).ReadAsArray() for i in range(ds.RasterCount)]
    return ds.RasterCount, bands


class TestToTerrainRgbRoundtrip:
    """Decoding a written raster recovers the source elevation."""

    def test_mapbox_roundtrip_within_interval(self, tmp_path):
        """Mapbox decode recovers each height to within one ``interval``."""
        dem = _dem_3857()
        out = dem.io.to_terrain_rgb(
            tmp_path / "dem.png", tiles=False, encoding="mapbox"
        )
        count, (r, g, b) = _read_bands(out)
        assert count == 3, f"no-nodata source must yield 3-band RGB, got {count}"
        decoded = _decode_mapbox(
            r.astype("int64"), g.astype("int64"), b.astype("int64")
        )
        source = np.array([[0.0, 100.0], [2000.0, 8848.0]])
        assert np.max(np.abs(decoded - source)) <= 0.1, (
            f"decode must be within 0.1 m, got {np.abs(decoded - source)}"
        )

    def test_terrarium_roundtrip_within_quantum(self, tmp_path):
        """Terrarium decode recovers each height to within 1/256 m."""
        dem = _dem_3857()
        out = dem.io.to_terrain_rgb(
            tmp_path / "t.png", tiles=False, encoding="terrarium"
        )
        _, (r, g, b) = _read_bands(out)
        decoded = (r.astype("int64") * 256 + g + b / 256.0) - 32768
        source = np.array([[0.0, 100.0], [2000.0, 8848.0]])
        assert np.max(np.abs(decoded - source)) <= 1 / 256, "terrarium within 1/256 m"

    def test_encoding_is_case_insensitive(self, tmp_path):
        """``encoding`` is normalised, so upper-case names are accepted."""
        out = _dem_3857().io.to_terrain_rgb(
            tmp_path / "u.png", tiles=False, encoding="MapBox"
        )
        assert out.exists(), "upper-case encoding name must be accepted"


class TestToTerrainRgbNoData:
    """No-data handling: transparent alpha where the source is masked."""

    def test_nodata_becomes_transparent(self, tmp_path):
        """A nodata cell becomes alpha 0; valid cells alpha 255 (RGBA output)."""
        arr = np.array([[0.0, -9999.0], [2000.0, 8848.0]], dtype="float32")
        dem = Dataset.from_array(
            arr=arr,
            no_data_value=-9999.0,
            geo_ref=GeoReference(geo=_GEO_3857, epsg=3857),
        )
        out = dem.io.to_terrain_rgb(tmp_path / "n.png", tiles=False)
        count, bands = _read_bands(out)
        assert count == 4, f"nodata source must yield 4-band RGBA, got {count}"
        alpha = bands[3]
        assert alpha[0, 1] == 0, "nodata cell must be transparent"
        assert alpha[0, 0] == 255, "valid cell must be opaque"

    def test_no_nodata_yields_rgb(self, tmp_path):
        """A source without a nodata value yields a 3-band RGB raster."""
        out = _dem_3857(no_data_value=None).io.to_terrain_rgb(
            tmp_path / "r.png", tiles=False
        )
        count, _ = _read_bands(out)
        assert count == 3, f"expected 3-band RGB without nodata, got {count}"

    def test_reproject_preserves_nodata_transparency(self, tmp_path):
        """A 4326 source with nodata stays transparent after the warp to 3857."""
        arr = np.array([[100.0, -9999.0], [2000.0, 3000.0]], dtype="float32")
        dem = Dataset.from_array(
            arr=arr,
            no_data_value=-9999.0,
            geo_ref=GeoReference(geo=(10.0, 0.01, 0.0, 47.0, 0.0, -0.01), epsg=4326),
        )
        out = dem.io.to_terrain_rgb(tmp_path / "rn.png", tiles=False)
        count, bands = _read_bands(out)
        assert count == 4, f"reprojected nodata source must be RGBA, got {count}"
        assert (bands[3] == 0).any(), "nodata cell must survive reprojection as alpha 0"


class TestToTerrainRgbOutputs:
    """File-format and reprojection behaviour."""

    def test_geotiff_when_not_png(self, tmp_path):
        """A non-``.png`` suffix writes a GeoTIFF carrying the 3857 projection."""
        out = _dem_3857().io.to_terrain_rgb(tmp_path / "dem.tif", tiles=False)
        ds = gdal.Open(str(out))
        assert ds.GetDriver().ShortName == "GTiff", "non-png suffix must write GeoTIFF"
        assert "3857" in ds.GetProjection(), "output must be Web Mercator"

    def test_reprojects_4326_source(self, tmp_path):
        """A non-3857 source is reprojected, not rejected."""
        arr = np.ones((4, 4), dtype="float32") * 500.0
        dem = Dataset.from_array(
            arr=arr,
            no_data_value=None,
            geo_ref=GeoReference(geo=(10.0, 0.01, 0.0, 47.0, 0.0, -0.01), epsg=4326),
        )
        out = dem.io.to_terrain_rgb(tmp_path / "w.tif", tiles=False)
        assert "3857" in gdal.Open(str(out)).GetProjection(), "must reproject to 3857"


class TestToTerrainRgbTiles:
    """XYZ ``{z}/{x}/{y}.png`` pyramid output."""

    def test_writes_xyz_layout(self, tmp_path):
        """``tiles=True`` writes valid 256x256 RGBA PNGs under ``{z}/{x}/{y}.png``."""
        root = _dem_3857(no_data_value=None).io.to_terrain_rgb(
            tmp_path / "tiles", tiles=True, min_zoom=4, max_zoom=6
        )
        pngs = glob.glob(os.path.join(str(root), "**", "*.png"), recursive=True)
        assert pngs, "at least one tile must be written"
        for png in pngs:
            rel = os.path.relpath(png, str(root)).replace(os.sep, "/")
            z, x, name = rel.split("/")
            assert name.endswith(".png") and z.isdigit() and x.isdigit(), (
                f"tile path must be z/x/y.png, got {rel}"
            )
            tile = gdal.Open(png)
            assert (tile.RasterXSize, tile.RasterYSize) == (256, 256), "256x256 tiles"

    def test_zoom_levels_span_min_to_max(self, tmp_path):
        """Every requested zoom level produces a directory."""
        root = _dem_3857(no_data_value=None).io.to_terrain_rgb(
            tmp_path / "z", tiles=True, min_zoom=3, max_zoom=5
        )
        zooms = {int(d) for d in os.listdir(root) if d.isdigit()}
        assert {3, 4, 5} <= zooms, f"zooms 3-5 must be written, got {zooms}"


class TestToTerrainRgbErrors:
    """Input validation."""

    def test_invalid_encoding_raises(self, tmp_path):
        """An unknown encoding name raises ValueError."""
        dem = _dem_3857()
        out = tmp_path / "x.png"
        with pytest.raises(ValueError, match="encoding must be one of"):
            dem.io.to_terrain_rgb(out, encoding="rainbow")

    def test_invalid_resampling_raises(self, tmp_path):
        """An unknown resampling name raises ValueError."""
        dem = _dem_3857()
        out = tmp_path / "x.png"
        with pytest.raises(ValueError, match="does not exist|resampling"):
            dem.io.to_terrain_rgb(out, resampling="bogus")

    def test_max_zoom_below_min_zoom_raises(self, tmp_path):
        """``max_zoom < min_zoom`` raises ValueError."""
        dem = _dem_3857(no_data_value=None)
        out = tmp_path / "t"
        with pytest.raises(ValueError, match="max_zoom"):
            dem.io.to_terrain_rgb(out, tiles=True, min_zoom=8, max_zoom=4)

    def test_non_positive_interval_raises(self, tmp_path):
        """A non-positive mapbox ``interval`` raises instead of dividing by zero."""
        dem = _dem_3857()
        out = tmp_path / "x.png"
        with pytest.raises(ValueError, match="interval must be positive"):
            dem.io.to_terrain_rgb(out, tiles=False, interval=0.0)

    def test_negative_min_zoom_raises(self, tmp_path):
        """A negative ``min_zoom`` raises ValueError."""
        dem = _dem_3857(no_data_value=None)
        out = tmp_path / "t"
        with pytest.raises(ValueError, match="min_zoom must be >= 0"):
            dem.io.to_terrain_rgb(out, tiles=True, min_zoom=-1)

    @pytest.mark.parametrize("tiles", [False, True])
    def test_out_of_range_band_raises(self, tmp_path, tiles):
        """A band index past the source band count raises a clear ValueError."""
        dem = _dem_3857()
        out = tmp_path / "x.png"
        with pytest.raises(ValueError, match="is out of range for a"):
            dem.io.to_terrain_rgb(out, tiles=tiles, band=5)


class TestEncodeTerrainRgb:
    """Unit tests for the pure ``_encode_terrain_rgb`` packer."""

    def test_mapbox_known_value(self):
        """0 m with the default base/interval packs to the spec's R, G, B bytes."""
        rgb = _encode_terrain_rgb(
            np.array([[0.0]]), encoding="mapbox", base_val=-10000.0, interval=0.1
        )
        # v = (0 - -10000)/0.1 = 100000 -> R=1, G=134, B=160
        assert rgb.shape == (3, 1, 1), f"expected (3,1,1), got {rgb.shape}"
        assert rgb.dtype == np.uint8, f"expected uint8, got {rgb.dtype}"
        assert tuple(rgb[:, 0, 0]) == (1, 134, 160), f"wrong bytes: {rgb[:, 0, 0]}"

    @pytest.mark.parametrize(
        "elevation, expected",
        [(1e12, (255, 255, 255)), (-1e9, (0, 0, 0))],
    )
    def test_mapbox_clamps_out_of_range(self, elevation, expected):
        """Out-of-range elevations clamp to the encodable extremes, not wrap.

        Args:
            elevation: An elevation far outside the encodable window.
            expected: The clamped ``(R, G, B)`` byte triple.
        """
        rgb = _encode_terrain_rgb(
            np.array([[elevation]]), encoding="mapbox", base_val=-10000.0, interval=0.1
        )
        assert tuple(rgb[:, 0, 0]) == expected, f"clamp failed: {rgb[:, 0, 0]}"

    def test_terrarium_known_value(self):
        """0 m terrarium-encodes to (128, 0, 0) and decodes back to 0."""
        rgb = _encode_terrain_rgb(
            np.array([[0.0]]), encoding="terrarium", base_val=0.0, interval=1.0
        )
        r, g, b = (int(v) for v in rgb[:, 0, 0])
        assert (r, g, b) == (128, 0, 0), f"terrarium 0 m wrong: {(r, g, b)}"
        decoded = (r * 256 + g + b / 256.0) - 32768
        assert abs(decoded) < 1e-9, f"terrarium decode of 0 m must be 0, got {decoded}"

    def test_terrarium_fractional_metre(self):
        """The terrarium blue byte carries the sub-metre fraction (1/256 m)."""
        rgb = _encode_terrain_rgb(
            np.array([[0.5]]), encoding="terrarium", base_val=0.0, interval=1.0
        )
        b = int(rgb[2, 0, 0])
        assert b == 128, f"0.5 m must encode B=128 (0.5*256), got {b}"


class TestTerrainRgbaStack:
    """Unit tests for the ``_terrain_rgba_stack`` band-count / alpha logic."""

    def test_no_nodata_returns_three_bands(self):
        """Without a nodata value the stack is plain 3-band RGB."""
        stack = _terrain_rgba_stack(
            np.array([[100.0]]),
            None,
            encoding="mapbox",
            base_val=-10000.0,
            interval=0.1,
        )
        assert stack.shape[0] == 3, f"expected 3 bands, got {stack.shape[0]}"

    def test_nodata_adds_transparent_alpha(self):
        """A nodata cell yields a 4th alpha band that is 0 there and 255 elsewhere."""
        elev = np.array([[100.0, -9999.0]])
        stack = _terrain_rgba_stack(
            elev, -9999.0, encoding="mapbox", base_val=-10000.0, interval=0.1
        )
        assert stack.shape[0] == 4, f"expected RGBA, got {stack.shape[0]} bands"
        assert stack[3, 0, 0] == 255 and stack[3, 0, 1] == 0, (
            f"alpha must be 255 valid / 0 nodata, got {stack[3, 0]}"
        )


class TestTerrainTileMath:
    """Unit tests for the slippy-tile index and native-zoom helpers."""

    def test_zoom_zero_is_single_tile(self):
        """At zoom 0 the whole world is a single tile (0, 0)."""
        r = 20037508.34
        tiles = list(_Terrain._terrain_tile_indices(0, -r, -r, r, r))
        assert tiles == [(0, 0)], f"zoom 0 must be one tile (0,0), got {tiles}"

    def test_indices_stay_in_range(self):
        """Every emitted tile index is within ``[0, 2**zoom)``."""
        tiles = list(
            _Terrain._terrain_tile_indices(5, 0.0, 0.0, 1_000_000.0, 1_000_000.0)
        )
        assert tiles, "a covered region must yield at least one tile"
        assert all(0 <= x < 32 and 0 <= y < 32 for x, y in tiles), (
            f"indices out of [0, 32) at zoom 5: {tiles}"
        )

    def test_native_zoom_floored_at_min_zoom(self):
        """A coarse pixel size would give a low zoom; ``min_zoom`` is the floor."""
        # huge pixel size -> computed zoom is small/negative -> min_zoom wins
        assert _Terrain._native_terrain_zoom(1e7, 256, min_zoom=3) == 3, (
            "min_zoom must floor"
        )

    def test_native_zoom_matches_resolution(self):
        """A finer pixel size yields a higher zoom than a coarser one."""
        fine = _Terrain._native_terrain_zoom(30.0, 256, 0)
        coarse = _Terrain._native_terrain_zoom(1000.0, 256, 0)
        assert fine > coarse, f"finer pixels need a higher zoom: {fine} <= {coarse}"


class TestToTerrainRgbClamping:
    """End-to-end clamping through the public method."""

    def test_extreme_elevation_clamps_to_max(self, tmp_path):
        """An elevation above the encodable range writes the max RGB, not garbage."""
        arr = np.array([[1e9, 0.0]], dtype="float64").astype("float32")
        dem = Dataset.from_array(
            arr=arr,
            no_data_value=None,
            geo_ref=GeoReference(geo=_GEO_3857, epsg=3857),
        )
        out = dem.io.to_terrain_rgb(tmp_path / "c.png", tiles=False)
        _, (r, g, b) = _read_bands(out)
        assert (r[0, 0], g[0, 0], b[0, 0]) == (
            255,
            255,
            255,
        ), f"clamped cell must be (255,255,255), got {(r[0, 0], g[0, 0], b[0, 0])}"


class TestTilingSourcePreparation:
    """ARC-51: tiling reads a staged, pyramided source rather than the original."""

    @staticmethod
    def _capture_source(monkeypatch) -> list:
        """Record what `_terrain_rgb_tiles` is handed, without tiling.

        Inspects the dataset inside the spy rather than storing it: the staged
        source is closed and deleted by the time `to_terrain_rgb` returns, so a
        stored handle would be dead when the assertions run.

        Args:
            monkeypatch: pytest's monkeypatch fixture.

        Returns:
            list: filled with one `(overview_count, raster_handle)` tuple once
            `to_terrain_rgb(tiles=True)` runs.
        """
        seen: list = []

        def spy(self, source, path, **kwargs):
            seen.append(
                (source.raster.GetRasterBand(1).GetOverviewCount(), source.raster)
            )
            return path

        monkeypatch.setattr(_Terrain, "_terrain_rgb_tiles", spy)
        return seen

    def test_a_reprojected_source_is_staged_with_overviews(self, tmp_path, monkeypatch):
        """A source needing reprojection reaches the tiler with a pyramid.

        Test scenario:
            `to_crs` hands back a warped VRT that re-warps from the original on
            every read, and a source without overviews makes every low-zoom tile
            resample full-resolution pixels. The staged GTiff carries the
            overviews the tiler needs.
        """
        seen = self._capture_source(monkeypatch)
        dem = Dataset.from_array(
            arr=np.linspace(0.0, 8848.0, 600 * 600, dtype="float32").reshape(600, 600),
            geo_ref=GeoReference(top_left_corner=(0.0, 6.0), cell_size=0.01, epsg=4326),
        )
        dem.io.to_terrain_rgb(tmp_path / "tiles", tiles=True, min_zoom=3, max_zoom=5)
        assert len(seen) == 1, f"expected one tiling call, got {len(seen)}"
        assert seen[0][0] > 0, "the staged tiling source must carry overviews"

    def test_a_source_already_in_3857_is_staged_too(self, tmp_path, monkeypatch):
        """The common pre-prepared case gets the pyramid as well.

        Test scenario:
            The preparation used to be gated on whether a reprojection happened,
            so a dataset already in EPSG:3857 -- the usual input for tiling --
            got neither the staging nor the overviews and kept paying
            full-resolution reads per tile.
        """
        seen = self._capture_source(monkeypatch)
        dem = Dataset.from_array(
            arr=np.linspace(0.0, 8848.0, 600 * 600, dtype="float32").reshape(600, 600),
            geo_ref=GeoReference(geo=_GEO_3857, epsg=3857),
        )
        dem.io.to_terrain_rgb(tmp_path / "tiles", tiles=True, min_zoom=3, max_zoom=5)
        assert len(seen) == 1, f"expected one tiling call, got {len(seen)}"
        assert seen[0][1] is not dem.raster, (
            "a source already in EPSG:3857 must still be staged, not read directly"
        )
        assert seen[0][0] > 0, (
            "a source already in EPSG:3857 must be staged with overviews too"
        )

    def test_the_untiled_path_does_not_stage_anything(self, tmp_path, monkeypatch):
        """`tiles=False` reads once, so it keeps the original source.

        Test scenario:
            The staging exists to amortise repeated reads across tiles and zoom
            levels. A single encode has nothing to amortise, so it must not pay
            for a GTiff copy -- the encoder receives the caller's own dataset
            handle, not a staged duplicate.
        """
        seen: list = []

        def spy(self, source, path, **kwargs):
            seen.append(source)
            return path

        monkeypatch.setattr(_Terrain, "_terrain_rgb_single", spy)
        dem = _dem_3857()
        dem.io.to_terrain_rgb(tmp_path / "dem.png", tiles=False)
        assert len(seen) == 1, f"expected one encode call, got {len(seen)}"
        assert seen[0].raster is dem.raster, (
            "the untiled path must hand the encoder the original raster handle"
        )
        assert seen[0].raster.GetRasterBand(1).GetOverviewCount() == 0, (
            "the untiled path must not build overviews"
        )


class TestOverviewLevelsForTiling:
    """The pyramid depth follows the raster size, not a fixed ladder."""

    def test_a_raster_inside_one_tile_gets_no_levels(self):
        """Nothing to decimate when the whole raster fits in a tile.

        Test scenario:
            The fixed ladder built five levels regardless, the coarsest of them
            smaller than a single pixel of the output.
        """
        assert _overview_levels_for_tiling(200, 200, 256) == (), (
            "a raster smaller than one tile needs no pyramid"
        )

    def test_the_ladder_reaches_roughly_one_tile(self):
        """The coarsest level is about tile-sized, whatever the raster's size.

        Test scenario:
            A 4096-pixel raster tiled at 256 needs decimations up to 16x; the
            old fixed ladder stopped at 32x for every raster, so a continental
            source's lowest zoom levels still resampled a level far finer than
            they needed.
        """
        assert _overview_levels_for_tiling(4096, 4096, 256) == (2, 4, 8, 16), (
            f"got {_overview_levels_for_tiling(4096, 4096, 256)}"
        )
        deep = _overview_levels_for_tiling(65536, 65536, 256)
        assert deep[-1] == 256, f"a large raster must decimate further, got {deep}"

    def test_the_longer_edge_drives_the_depth(self):
        """A wide, short raster still gets levels for its width.

        Test scenario:
            Taking the shorter edge would stop the pyramid early and leave the
            long axis resampling full-resolution pixels.
        """
        assert _overview_levels_for_tiling(4096, 300, 256) == (2, 4, 8, 16), (
            f"got {_overview_levels_for_tiling(4096, 300, 256)}"
        )


class TestTilingScratchCleanup:
    """H3/M2: the staged source lives on disk and is removed on every path."""

    @staticmethod
    def _scratch_dirs() -> set[str]:
        """Temp directories this method has staged into.

        Returns:
            set[str]: full paths of every live staging directory.
        """
        root = Path(tempfile.gettempdir())
        return {str(p) for p in root.glob("pyramids_terrain_rgb_*")}

    @pytest.fixture(scope="function")
    def dem(self) -> Dataset:
        """A 600x600 EPSG:3857 DEM, big enough to warrant a pyramid."""
        return Dataset.from_array(
            arr=np.linspace(0.0, 8848.0, 600 * 600, dtype="float32").reshape(600, 600),
            geo_ref=GeoReference(geo=_GEO_3857, epsg=3857),
        )

    def test_the_staged_source_is_removed_after_a_successful_run(self, dem, tmp_path):
        """Tiling leaves no temp directory behind.

        Test scenario:
            The staging exists only for the duration of the tiling; keeping it
            would leak a full copy of the reprojected raster per call.
        """
        before = self._scratch_dirs()
        dem.io.to_terrain_rgb(tmp_path / "tiles", tiles=True, min_zoom=3, max_zoom=4)
        assert self._scratch_dirs() == before, (
            f"tiling left a staging directory behind: {self._scratch_dirs() - before}"
        )

    def test_a_failure_during_staging_is_cleaned_up(self, dem, tmp_path, monkeypatch):
        """A raise between the copy and the tiling still removes the scratch.

        Test scenario:
            The staging used to sit outside the try/finally that cleans it up,
            so an allocation failure in CreateCopy or an unsupported
            BuildOverviews stranded a copy of the whole raster for the lifetime
            of the process -- the same defect the orthorectify cleanup was filed
            for, one function over.
        """
        before = self._scratch_dirs()

        def explode(self, *args, **kwargs):
            raise RuntimeError("synthetic BuildOverviews failure")

        monkeypatch.setattr(gdal.Dataset, "BuildOverviews", explode)
        with pytest.raises(RuntimeError, match="synthetic BuildOverviews failure"):
            dem.io.to_terrain_rgb(
                tmp_path / "tiles", tiles=True, min_zoom=3, max_zoom=4
            )
        assert self._scratch_dirs() == before, (
            f"a failed staging left {self._scratch_dirs() - before} behind"
        )

    def test_the_source_is_staged_on_disk_not_in_memory(
        self, dem, tmp_path, monkeypatch
    ):
        """The intermediate is a real file, so a continental DEM streams.

        Test scenario:
            /vsimem and MEM are both process heap, so staging into either holds
            the whole reprojected raster in memory -- on the continental DEMs
            this method targets that is an allocation failure, not a slowdown.
            Captures the path the staged dataset was opened from.
        """
        seen: list = []

        def spy(self, source, path, **kwargs):
            seen.append(source.raster.GetDescription())
            return path

        monkeypatch.setattr(_Terrain, "_terrain_rgb_tiles", spy)
        dem.io.to_terrain_rgb(tmp_path / "tiles", tiles=True, min_zoom=3, max_zoom=4)
        assert len(seen) == 1, f"expected one tiling call, got {len(seen)}"
        assert not seen[0].startswith("/vsimem"), (
            f"the staged source must not live in process memory, got {seen[0]!r}"
        )
        assert "pyramids_terrain_rgb_" in seen[0], (
            f"expected an on-disk staging path, got {seen[0]!r}"
        )


class TestTerrainEncoding:
    """The encoding settings travel as one validated object."""

    def test_the_name_is_normalised(self):
        """Case and surrounding spaces do not matter, as `to_terrain_rgb` always allowed."""
        assert TerrainEncoding(" Terrarium ").encoding == "terrarium"

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"encoding": "rainbow"}, "encoding must be one of"),
            ({"interval": 0.0}, "interval must be positive"),
            ({"interval": -0.1}, "interval must be positive"),
        ],
    )
    def test_unusable_settings_are_refused(self, kwargs, message):
        """An unknown encoding, or a mapbox interval that cannot divide, raises on construction."""
        with pytest.raises(ValueError, match=message):
            TerrainEncoding(**kwargs)

    def test_terrarium_ignores_the_interval(self):
        """Terrarium has no interval, so a value mapbox would refuse is accepted."""
        assert TerrainEncoding("terrarium", interval=0.0).interval == 0.0


class TestTilePyramidSpec:
    """The tile pyramid settings travel as one validated object."""

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"min_zoom": -1}, "min_zoom must be >= 0"),
            (
                {"min_zoom": 8, "max_zoom": 4},
                r"max_zoom \(4\) must be >= min_zoom \(8\)",
            ),
        ],
    )
    def test_an_impossible_zoom_range_is_refused(self, kwargs, message):
        """A range that cannot produce a tile raises on construction."""
        with pytest.raises(ValueError, match=message):
            TilePyramidSpec(**kwargs)

    def test_a_single_zoom_level_is_allowed(self):
        """Equal bounds describe one level, not an empty range."""
        spec = TilePyramidSpec(min_zoom=5, max_zoom=5)
        assert (spec.min_zoom, spec.max_zoom) == (5, 5)


class TestIoAndTerrainSpellingsAgree:
    """`ds.io` keeps its keyword methods; `ds.terrain` owns the implementation."""

    def test_the_io_keyword_defaults_match_the_option_objects(self):
        """A default changed on one side only would change what a bare call writes."""
        keywords = inspect.signature(_dem_3857().io.to_terrain_rgb)
        defaults = {name: p.default for name, p in keywords.parameters.items()}
        encoding, pyramid = TerrainEncoding(), TilePyramidSpec()
        for name in ("encoding", "base_val", "interval"):
            assert defaults[name] == getattr(encoding, name), name
        for name in ("tile_size", "min_zoom", "max_zoom"):
            assert defaults[name] == getattr(pyramid, name), name

    def test_a_single_raster_is_byte_identical(self, tmp_path):
        """`pyramid=None` writes the same file as `tiles=False`."""
        dem = _dem_3857(no_data_value=2000.0)
        by_io = dem.io.to_terrain_rgb(
            tmp_path / "io.png", tiles=False, base_val=-500.0, interval=0.5
        )
        by_terrain = dem.terrain.to_terrain_rgb(
            tmp_path / "terrain.png",
            encoding=TerrainEncoding(base_val=-500.0, interval=0.5),
            pyramid=None,
        )
        assert by_io.read_bytes() == by_terrain.read_bytes()

    def test_a_tile_pyramid_is_byte_identical(self, tmp_path):
        """Both spellings write the same tiles with the same bytes."""
        dem = _dem_3857()
        by_io = dem.io.to_terrain_rgb(
            tmp_path / "io", encoding="terrarium", min_zoom=9, max_zoom=10, tile_size=64
        )
        by_terrain = dem.terrain.to_terrain_rgb(
            tmp_path / "terrain",
            encoding=TerrainEncoding("terrarium"),
            pyramid=TilePyramidSpec(tile_size=64, min_zoom=9, max_zoom=10),
        )
        written = [
            {
                f.relative_to(root).as_posix(): f.read_bytes()
                for f in root.rglob("*.png")
            }
            for root in (by_io, by_terrain)
        ]
        assert written[0], "the pyramid must hold at least one tile"
        assert written[0] == written[1]

    def test_the_xyz_table_is_identical(self):
        """`ds.terrain.to_xyz` returns the table `ds.io.to_xyz` does."""
        dem = _dem_3857(no_data_value=100.0)
        table = dem.terrain.to_xyz()
        assert len(table) == 3, "the no-data cell is dropped"
        assert table.equals(dem.io.to_xyz())


class TestDerivedZoom:
    """`max_zoom=None` takes the top level from the source's pixel size."""

    def test_the_top_level_matches_the_pixel_size(self, tmp_path):
        """A 30 m raster tops out at zoom 12, so starting there writes one level."""
        root = _dem_3857().io.to_terrain_rgb(tmp_path / "tiles", min_zoom=12)
        assert [p.name for p in root.iterdir()] == ["12"]

    @pytest.mark.parametrize(
        "tile_size, min_zoom", [(512, 11), (256, 13)], ids=["tile size", "floor"]
    )
    def test_the_tile_size_and_the_floor_move_the_top_level(
        self, tmp_path, tile_size, min_zoom
    ):
        """Doubling the tile edge lowers the top level by one, and `min_zoom` is never above it."""
        root = _dem_3857().io.to_terrain_rgb(
            tmp_path / "tiles", tile_size=tile_size, min_zoom=min_zoom
        )
        assert [p.name for p in root.iterdir()] == [str(min_zoom)]


class TestResamplingReachesBothWarps:
    """`resampling` governs the reprojection to EPSG:3857 and the warp of each tile."""

    @staticmethod
    def _heights(out):
        """Every height encoded in one raster, or in all the tiles under a root."""
        found = set()
        for file in [out] if out.is_file() else out.rglob("*.png"):
            r, g, b = (band.astype("int64") for band in _read_bands(file)[1][:3])
            found |= set(np.round(_decode_mapbox(r, g, b), 1).ravel().tolist())
        return found

    @pytest.mark.parametrize(
        "geo_ref, kwargs",
        [
            (
                GeoReference(top_left_corner=(5.0, 48.0), cell_size=0.01, epsg=4326),
                {"tiles": False},
            ),
            (
                GeoReference(geo=_GEO_3857, epsg=3857),
                {"tile_size": 64, "min_zoom": 14, "max_zoom": 14},
            ),
        ],
        ids=["reprojection", "tile"],
    )
    def test_nearest_keeps_the_heights_that_bilinear_blends(
        self, tmp_path, geo_ref, kwargs
    ):
        """Only `"nearest"` writes nothing but the source's own heights and its no-data value."""
        heights = np.array([[0.0, 100.0], [2000.0, 8848.0]], dtype="float32")
        dem = Dataset.from_array(heights, geo_ref=geo_ref)
        own = {*heights.ravel().tolist(), *dem.no_data_value}
        nearest, bilinear = (
            self._heights(
                dem.io.to_terrain_rgb(
                    tmp_path / f"{method}.png", resampling=method, **kwargs
                )
            )
            for method in ("nearest", "bilinear")
        )
        assert nearest <= own, f"nearest invented {nearest - own}"
        assert bilinear - own, "bilinear must blend neighbouring heights"


class TestGdalRefusals:
    """GDAL answering with nothing is an error, never a silently missing file."""

    @staticmethod
    def _refuse_png(monkeypatch):
        """Make every PNG write return `None`, leaving the staging copy alone."""
        create_copy = gdal.Driver.CreateCopy

        def refuse(self, path, *args, **kwargs):
            if str(path).endswith(".png"):
                return None
            return create_copy(self, path, *args, **kwargs)

        monkeypatch.setattr(gdal.Driver, "CreateCopy", refuse)

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"tiles": False}, "could not write the terrain-RGB raster"),
            ({"min_zoom": 12}, "could not write terrain-RGB tile 12/"),
        ],
    )
    def test_a_refused_write_raises(self, tmp_path, monkeypatch, kwargs, message):
        """Both the single raster and a tile report the file GDAL did not write."""
        self._refuse_png(monkeypatch)
        dem = _dem_3857()
        with pytest.raises(FailedToSaveError, match=message):
            dem.io.to_terrain_rgb(tmp_path / "out.png", **kwargs)

    def test_a_refused_warp_raises(self, tmp_path, monkeypatch):
        """A tile GDAL cannot warp is reported by its zoom, column and row."""
        monkeypatch.setattr(gdal, "Warp", lambda *args, **kwargs: None)
        dem = _dem_3857()
        with pytest.raises(FailedToSaveError, match="could not warp .* tile 12/"):
            dem.io.to_terrain_rgb(tmp_path / "tiles", min_zoom=12)

    def test_a_failed_staging_copy_leaves_nothing_behind(self, tmp_path, monkeypatch):
        """The scratch directory goes even when the copy into it never happened."""
        scratch = tmp_path / "scratch"
        monkeypatch.setattr(
            tempfile, "mkdtemp", lambda prefix: str(scratch.mkdir() or scratch)
        )

        def explode(self, *args, **kwargs):
            raise RuntimeError("synthetic CreateCopy failure")

        monkeypatch.setattr(gdal.Driver, "CreateCopy", explode)
        dem = _dem_3857()
        with pytest.raises(RuntimeError, match="synthetic CreateCopy failure"):
            dem.io.to_terrain_rgb(tmp_path / "tiles", min_zoom=12)
        assert not scratch.exists()
