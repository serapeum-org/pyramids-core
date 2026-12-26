"""Terrain engine.

Owns the DEM-derivative family -- `slope`, `aspect`, `hillshade` -- and the terrain
exports -- `to_terrain_rgb`, `to_xyz` -- on a Dataset. Accessed as `ds.terrain`; the
same-named facades on `Dataset` were removed at 0.90.0 (#1645). The two exports are
also reachable as `ds.io.to_terrain_rgb` and `ds.io.to_xyz`, which delegate here.

These derivatives technically fit the `analysis` family, but they form a
cohesive DEM sub-domain, so grouping them under their own accessor keeps
`analysis` from swelling and makes them discoverable as `ds.terrain.<TAB>`.
"""

from __future__ import annotations

import math
import shutil
import tempfile
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from osgeo import gdal
from osgeo_utils import gdal2xyz
from pandas import DataFrame

from pyramids.base._domain import is_no_data
from pyramids.base._errors import FailedToSaveError
from pyramids.base._utils import (
    apply_unpack,
    normalize_band_selection,
    resolve_resampling,
)
from pyramids.dataset._driver import resolve_output_driver
from pyramids.dataset.engines._base import _Engine
from pyramids.dataset.engines._validate import validate_band_index
from pyramids.dataset.engines.cog import (
    _WEB_MERCATOR_HALF_EXTENT,
    _xyz_bounds_3857,
)
from pyramids.dataset.ops._focal import aspect, hillshade, slope
from pyramids.dataset.terrain_options import TerrainEncoding, TilePyramidSpec

if TYPE_CHECKING:
    import dask.array as da

    from pyramids.dataset.dataset import Dataset

# Tiling reads the reprojected source once per tile per zoom level. Building a
# pyramid on it lets GDAL answer a low-zoom tile from a decimated level instead
# of resampling full-resolution pixels every time. "average" suits the
# continuous elevation data terrain-RGB encodes.
_OVERVIEW_RESAMPLING_FOR_TILES = "average"


def _overview_levels_for_tiling(
    width: int, height: int, tile_size: int
) -> tuple[int, ...]:
    """Decimation factors covering a raster down to roughly one tile.

    A fixed ladder is either too short or too long: it bottoms out on a
    continental raster -- the lowest zoom levels still resample from a level far
    finer than they need -- and builds levels smaller than a single tile on a
    small one. Halving until the coarsest level is about tile-sized gives each
    zoom a level near its own resolution, whatever the raster's size.

    Args:
        width: Raster width in pixels.
        height: Raster height in pixels.
        tile_size: Edge of the output tiles, in pixels.

    Returns:
        tuple[int, ...]: Powers of two to hand to `BuildOverviews`, empty when
            the raster's longer side is under two tiles.
    """
    levels: list[int] = []
    factor = 2
    while max(width, height) // factor >= tile_size:
        levels.append(factor)
        factor *= 2
    return tuple(levels)


def _encode_terrain_rgb(
    elevation: np.ndarray,
    *,
    encoding: str,
    base_val: float,
    interval: float,
) -> np.typing.NDArray:
    """Pack a float elevation grid (metres) into a `(3, rows, cols)` uint8 RGB stack.

    Mirrors the Mapbox Terrain-RGB and Mapzen Terrarium specs. Out-of-range
    elevations are clamped to the encodable range rather than wrapping.

    Args:
        elevation: 2-D float array of heights in metres.
        encoding: `"mapbox"` or `"terrarium"`.
        base_val: Mapbox base elevation that maps to RGB `(0, 0, 0)`.
        interval: Mapbox metres-per-encoded-unit (ignored for terrarium).

    Returns:
        np.ndarray: `(3, rows, cols)` `uint8` array of the R, G, B channels.

    Examples:
        - Mapbox-pack a single elevation and read back the byte triple:
            ```python
            >>> import numpy as np
            >>> rgb = _encode_terrain_rgb(
            ...     np.array([[0.0]]), encoding="mapbox",
            ...     base_val=-10000.0, interval=0.1,
            ... )
            >>> rgb.shape
            (3, 1, 1)
            >>> tuple(int(v) for v in rgb[:, 0, 0])
            (1, 134, 160)

            ```
        - Elevations above the encodable range clamp to white, not wrap:
            ```python
            >>> import numpy as np
            >>> rgb = _encode_terrain_rgb(
            ...     np.array([[1e12]]), encoding="mapbox",
            ...     base_val=-10000.0, interval=0.1,
            ... )
            >>> tuple(int(v) for v in rgb[:, 0, 0])
            (255, 255, 255)

            ```
        - Terrarium packs sea level as `(128, 0, 0)`:
            ```python
            >>> import numpy as np
            >>> rgb = _encode_terrain_rgb(
            ...     np.array([[0.0]]), encoding="terrarium", base_val=0.0, interval=1.0
            ... )
            >>> tuple(int(v) for v in rgb[:, 0, 0])
            (128, 0, 0)

            ```
    """
    if encoding == "mapbox":
        rounded = np.round((np.asarray(elevation, dtype=float) - base_val) / interval)
        packed = cast(
            "np.typing.NDArray[np.uint32]",
            np.clip(rounded, 0, 2**24 - 1).astype(np.uint32),
        )
        red = ((packed >> 16) & 0xFF).astype(np.uint8)
        green = ((packed >> 8) & 0xFF).astype(np.uint8)
        blue = (packed & 0xFF).astype(np.uint8)
    else:
        # Terrarium: v = height + 32768, split into integer hi/lo bytes plus a
        # 1/256-metre fractional byte. Clamp to the representable [-32768, 32768).
        shifted = np.clip(
            np.asarray(elevation, dtype=float) + 32768.0, 0.0, 65536.0 - 1.0 / 256.0
        )
        floor_shifted = np.floor(shifted)
        red = np.floor(shifted / 256.0).astype(np.uint8)
        green = (floor_shifted % 256.0).astype(np.uint8)
        blue = np.floor((shifted - floor_shifted) * 256.0).astype(np.uint8)
    return np.stack([red, green, blue], axis=0)


def _terrain_rgba_stack(
    elevation: np.ndarray,
    nodata: float | None,
    *,
    encoding: str,
    base_val: float,
    interval: float,
) -> np.typing.NDArray:
    """Build the terrain-RGB(A) byte stack, adding an alpha band only when needed.

    No-data pixels become fully transparent (alpha 0); when the source declares
    no no-data value a plain 3-band RGB stack is returned.

    Args:
        elevation: 2-D float array of heights in metres.
        nodata: The source no-data marker, or `None` when unset.
        encoding: `"mapbox"` or `"terrarium"`.
        base_val: Mapbox base elevation (see `_encode_terrain_rgb`).
        interval: Mapbox metres-per-encoded-unit.

    Returns:
        np.ndarray: `(3, rows, cols)` RGB, or `(4, rows, cols)` RGBA when a
        no-data value is present.

    Examples:
        - Without a no-data value the stack is plain 3-band RGB:
            ```python
            >>> import numpy as np
            >>> stack = _terrain_rgba_stack(
            ...     np.array([[100.0]]), None,
            ...     encoding="mapbox", base_val=-10000.0, interval=0.1,
            ... )
            >>> stack.shape[0]
            3

            ```
        - A no-data cell adds a 4th alpha band that is 0 there, 255 elsewhere:
            ```python
            >>> import numpy as np
            >>> stack = _terrain_rgba_stack(
            ...     np.array([[100.0, -9999.0]]), -9999.0,
            ...     encoding="mapbox", base_val=-10000.0, interval=0.1,
            ... )
            >>> stack.shape[0]
            4
            >>> int(stack[3, 0, 0]), int(stack[3, 0, 1])
            (255, 0)

            ```
    """
    rgb = _encode_terrain_rgb(
        elevation, encoding=encoding, base_val=base_val, interval=interval
    )
    if nodata is None:
        return rgb
    invalid = is_no_data(np.asarray(elevation, dtype=float), nodata)
    alpha = np.where(invalid, 0, 255).astype(np.uint8)
    return np.concatenate([rgb, alpha[np.newaxis, :, :]], axis=0)


class _Terrain(_Engine["Dataset"]):
    """DEM operations on a Dataset.

    Owns the derivatives (`slope`, `aspect`, `hillshade`) and the terrain exports
    (`to_terrain_rgb`, `to_xyz`). `ds.io.to_terrain_rgb` and `ds.io.to_xyz` are kept
    and delegate here.
    """

    def slope(
        self, *, chunks: Any = None, band: int = 0, units: str = "degrees"
    ) -> np.ndarray | da.Array:
        """Surface slope of a DEM in degrees (default) or radians.

        Args:
            chunks: Lazy-path chunk spec; `None` runs eagerly.
            band: Zero-based band index.
            units: `"degrees"` (default) or `"radians"`.

        Returns:
            numpy.ndarray or dask.array.Array: Per-cell slope magnitude; no-data
            cells and their immediate neighbours carry the band's sentinel.
        """
        return slope(self._ds, chunks=chunks, band=band, units=units)

    def aspect(self, *, chunks: Any = None, band: int = 0) -> np.ndarray | da.Array:
        """Surface aspect (down-slope compass direction) of a DEM.

        Args:
            chunks: Lazy-path chunk spec; `None` runs eagerly.
            band: Zero-based band index.

        Returns:
            numpy.ndarray or dask.array.Array: Per-cell aspect; no-data cells and
            their immediate neighbours carry the band's sentinel.
        """
        return aspect(self._ds, chunks=chunks, band=band)

    def hillshade(
        self,
        *,
        azimuth: float = 315.0,
        altitude: float = 45.0,
        chunks: Any = None,
        band: int = 0,
    ) -> np.ndarray | da.Array:
        """Hillshade (shaded relief) of a DEM for a light source.

        Args:
            azimuth: Light-source compass azimuth in degrees (default `315`).
            altitude: Light-source altitude above the horizon in degrees (default `45`).
            chunks: Lazy-path chunk spec; `None` runs eagerly.
            band: Zero-based band index.

        Returns:
            numpy.ndarray or dask.array.Array: Per-cell shaded-relief intensity.
        """
        return hillshade(
            self._ds, azimuth=azimuth, altitude=altitude, chunks=chunks, band=band
        )

    def to_xyz(
        self,
        bands: int | Sequence[int] | None = None,
        path: str | Path | None = None,
    ) -> DataFrame | None:
        """Export band values as a lon/lat point table. Also reachable as `ds.io.to_xyz`.

        Args:
            bands: Zero-based band indices: `None` (default) for every band, an `int`
                for one, or a sequence. A `bool`, a `str`, an empty selection or an
                out-of-range index is refused.
            path: Destination `.xyz` file. `None` (default) returns the table instead.

        Returns:
            DataFrame or None: Columns `lon`, `lat` and one per band, one row per
            cell. `lon` and `lat` are the cell centre in the raster's own CRS, and the
            band values are the stored ones, not unpacked. Cells that are no-data in
            every selected band are left out, except where the no-data value is `nan`,
            which matches nothing. `None` when `path` is given.

        Raises:
            TypeError: `bands` is a `bool` or a `str`.
            ValueError: `bands` is empty or holds an out-of-range index.

        Examples:
            - Export a two-cell raster:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> dem = Dataset.from_array(
                ...     np.array([[10, 20]]),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ... )
                >>> print(dem.terrain.to_xyz())
                   lon  lat  Band_1
                0  0.5 -0.5      10
                1  1.5 -0.5      20

                ```
        """
        ds = self._ds
        selected = normalize_band_selection(
            bands, ds.band_count, caller="Dataset.to_xyz"
        )
        if path is not None:
            # The `.xyz` file-writing side stays on GDAL's `gdal2xyz` verbatim (its ASCII
            # writer, exponent/precision formatting and streaming are out of scope here).
            # `gdal2xyz` numbers bands from 1; the public `bands=` is 0-based, so shift.
            gdal2xyz.gdal2xyz(
                ds.raster,
                str(path),
                skip_nodata=True,
                return_np_arrays=False,
                band_nums=[b + 1 for b in selected],
            )
            return None
        # DataFrame path: the shared flattener, reproducing `gdal2xyz` exactly —
        #   * `unpack=False` keeps the raw stored counts in the native dtype;
        #   * cell-centre lon/lat via the full (rotation-aware) affine, matching
        #     `gt[0] + (col + 0.5) * gt[1] + (row + 0.5) * gt[2]`;
        #   * skip a cell only when EVERY selected band is nodata there (gdal2xyz's
        #     whole-pixel `array_equal(src_nodata, pixel)` test), and skip nothing at all
        #     when any selected band lacks a nodata value.
        # The match holds while the bands share one storage dtype, as in every raster
        # `from_array` builds and every GTiff. On a mixed one, such as a VRT of an int16
        # and a float32 file, the values come back in the bands' common dtype, where
        # `gdal2xyz` casts every band to the dtype of the raster's first one.
        values, rows, cols = ds.io._flatten_cells(selected, unpack=False)
        nodata = [ds.no_data_value[b] for b in selected]
        if None not in nodata:
            # Cast the sentinels to the values' dtype exactly as gdal2xyz does
            # (`np.asarray(src_nodata, dtype=np_dt)`); a NaN sentinel on an integer
            # raster raises here, matching gdal2xyz — a malformed raster, not a path
            # this reconstruction is meant to smooth over.
            sentinels = np.asarray(nodata, dtype=values.dtype)
            keep = ~np.all(values == sentinels, axis=1)
            values, rows, cols = values[keep], rows[keep], cols[keep]
        # Cell-centre lon/lat for the kept cells only — `apply` is element-wise, so this
        # is identical to masking after, but it never computes or holds coordinates for
        # dropped nodata cells (matters on a sparse raster).
        xs, ys = ds.transform.apply(cols, rows, center=True)
        band_names = [ds.band_names[b] for b in selected]
        df = pd.DataFrame(columns=["lon", "lat"] + band_names)
        df["lon"] = xs
        df["lat"] = ys
        df[band_names] = values
        return df

    def to_terrain_rgb(
        self,
        path: str | Path,
        *,
        encoding: TerrainEncoding = TerrainEncoding(),
        pyramid: TilePyramidSpec | None = TilePyramidSpec(),
        resampling: str = "bilinear",
        band: int = 0,
    ) -> Path:
        """Encode an elevation band into a terrain-RGB raster or XYZ tiles.

        `ds.io.to_terrain_rgb` is the same operation with flat keywords, and its
        documentation describes the encodings and how no-data is written.

        Args:
            path: Destination: the tile root directory, or with `pyramid=None` one
                file whose extension selects the format.
            encoding: How a height becomes a colour. Defaults to Mapbox Terrain-RGB.
            pyramid: Which tiles to write, or `None` for one RGB(A) raster.
            resampling: Resampling for the reprojection and the per-tile warp.
            band: Zero-based elevation band index.

        Returns:
            Path: The written file, or the tile root directory.

        Raises:
            ValueError: `band` is out of range, or `resampling` is unknown.
            DriverNotExistError: `pyramid=None` and `path` has no extension, or one
                the driver catalog does not know.
            RuntimeError: GDAL refused the write, for example because the directory
                of a single output file does not exist.
            FailedToSaveError: The same, when GDAL exceptions are switched off.

        Examples:
            - Write one terrarium-encoded raster (tagged `+SKIP`, it writes a file):
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from pyramids.dataset.terrain_options import TerrainEncoding
                >>> dem = Dataset.from_array(
                ...     np.array([[0.0, 100.0], [2000.0, 8848.0]], dtype="float32"),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.01, epsg=4326),
                ... )
                >>> out = dem.terrain.to_terrain_rgb(  # doctest: +SKIP
                ...     "dem.png", encoding=TerrainEncoding("terrarium"), pyramid=None
                ... )

                ```
        """
        validate_band_index(band, self._ds.band_count)
        # Validate the resampling name once (also reused by the per-tile warp).
        resample_alg = resolve_resampling(resampling)
        source = (
            self._ds
            if self._ds.epsg == 3857
            else self._ds._to_crs(3857, method=resampling)
        )
        staged = None
        scratch_dir: str | None = None
        try:
            if pyramid is not None:
                # Tiling reads the source once per tile per zoom level. Two costs
                # to remove: `to_crs` hands back a warped VRT that re-warps from
                # the original on every read, and without a pyramid every
                # low-zoom tile resamples full-resolution pixels.
                #
                # Staged on disk, not in /vsimem or MEM. Both of those are
                # process memory, so either would hold the whole reprojected
                # raster in the heap -- and `to_terrain_rgb` is most often
                # pointed at a continental DEM, where that is an allocation
                # failure rather than a slowdown. An on-disk GTiff streams, and
                # carries its overviews in the same file. Applied whether or not
                # a reprojection happened: a source already in EPSG:3857 needs
                # the pyramid just as much.
                scratch_dir = tempfile.mkdtemp(prefix="pyramids_terrain_rgb_")
                scratch_path = str(Path(scratch_dir) / "source.tif")
                staged = gdal.GetDriverByName("GTiff").CreateCopy(
                    scratch_path, source.raster
                )
                levels = _overview_levels_for_tiling(
                    staged.RasterXSize, staged.RasterYSize, pyramid.tile_size
                )
                if levels:
                    staged.BuildOverviews(_OVERVIEW_RESAMPLING_FOR_TILES, list(levels))
                source = self._ds.__class__(staged)
                result = self._terrain_rgb_tiles(
                    source,
                    Path(path),
                    band=band,
                    encoding=encoding,
                    pyramid=pyramid,
                    resample_alg=resample_alg,
                )
            else:
                result = self._terrain_rgb_single(
                    source,
                    Path(path),
                    band=band,
                    encoding=encoding,
                )
        finally:
            if scratch_dir is not None:
                # Close explicitly rather than relying on the refcount:
                # Windows refuses to unlink a file GDAL still holds open, and on
                # the failure path the propagating exception's traceback keeps
                # the frame -- and any handle it names -- alive past this block.
                # `ignore_errors` so a cleanup that still fails leaves a stray
                # temp directory rather than replacing the exception the caller
                # needs to see. The staging sits inside the `try` so a failure
                # between the copy and the tiling -- an allocation failure in
                # `CreateCopy`, an unsupported `BuildOverviews` -- is cleaned up
                # too.
                del source
                if staged is not None:
                    staged.Close()
                    staged = None
                shutil.rmtree(scratch_dir, ignore_errors=True)
        return result

    @staticmethod
    def _terrain_byte_dataset(
        stack: np.ndarray, geotransform: tuple, projection: str
    ) -> gdal.Dataset:
        """Build an in-memory Byte GDAL dataset from a `(bands, rows, cols)` stack."""
        n_bands, rows, cols = stack.shape
        mem = gdal.GetDriverByName("MEM").Create("", cols, rows, n_bands, gdal.GDT_Byte)
        mem.SetGeoTransform(geotransform)
        if projection:
            mem.SetProjection(projection)
        for index in range(n_bands):
            mem.GetRasterBand(index + 1).WriteArray(stack[index])
        if n_bands == 4:
            mem.GetRasterBand(4).SetColorInterpretation(gdal.GCI_AlphaBand)
        return mem

    def _terrain_rgb_single(
        self,
        source: Dataset,
        path: Path,
        *,
        band: int,
        encoding: TerrainEncoding,
    ) -> Path:
        """Write one RGB(A) terrain raster in the format its extension names.

        The heights are the band's physical values (`read_array`'s default), and the
        gap is handed to the encoder as the sentinel in those units
        (`_Analysis._physical_no_data`), so a packed DEM's gaps stay transparent.

        Args:
            source: The EPSG:3857 raster to encode.
            path: Destination file; its extension selects the driver.
            band: Zero-based elevation band index.
            encoding: How a height becomes a colour.

        Returns:
            Path: `path`, once written.

        Raises:
            DriverNotExistError: `path` has no extension, or one the driver catalog
                does not know.
            RuntimeError: The resolved driver refused the write.
            FailedToSaveError: The same, when GDAL exceptions are switched off.
        """
        elevation = np.asarray(source._read_array(band=band), dtype=float)
        # The sentinel in the units `elevation` is in. The terrain encoder looks for it
        # to make those cells transparent, and the stored `-9999` is never present in a
        # packed band's physical read.
        stack = _terrain_rgba_stack(
            elevation,
            source.analysis._physical_no_data(band),
            encoding=encoding.encoding,
            base_val=encoding.base_val,
            interval=encoding.interval,
        )
        mem = self._terrain_byte_dataset(
            stack, source.geotransform, source.raster.GetProjection()
        )
        # The driver comes from the extension for every format. `for_copy` because
        # this writes with `CreateCopy`, which PNG and JPEG support.
        driver = resolve_output_driver(path, for_copy=True)
        out = gdal.GetDriverByName(driver).CreateCopy(str(path), mem)
        if out is None:
            raise FailedToSaveError(
                f"GDAL could not write the terrain-RGB raster to {path}."
            )
        out.FlushCache()
        return path

    def _terrain_rgb_tiles(
        self,
        source: Dataset,
        path: Path,
        *,
        band: int,
        encoding: TerrainEncoding,
        pyramid: TilePyramidSpec,
        resample_alg: int,
    ) -> Path:
        """Write an XYZ `{z}/{x}/{y}.png` terrain-RGB pyramid; return the root."""
        gt = source.geotransform
        west, north = gt[0], gt[3]
        east = west + source.columns * gt[1]
        south = north + source.rows * gt[5]
        max_zoom = pyramid.max_zoom
        if max_zoom is None:
            # Never below `min_zoom`, so the range stays the valid one `pyramid` checked.
            max_zoom = self._native_terrain_zoom(
                abs(gt[1]), pyramid.tile_size, pyramid.min_zoom
            )
        nodata = source.no_data_value[band]
        path.mkdir(parents=True, exist_ok=True)
        for zoom in range(pyramid.min_zoom, max_zoom + 1):
            for x, y in self._terrain_tile_indices(zoom, west, south, east, north):
                self._write_terrain_tile(
                    source,
                    path,
                    zoom,
                    x,
                    y,
                    band=band,
                    tile_size=pyramid.tile_size,
                    encoding=encoding,
                    resample_alg=resample_alg,
                    nodata=nodata,
                )
        return path

    @staticmethod
    def _native_terrain_zoom(pixel_size: float, tile_size: int, min_zoom: int) -> int:
        """XYZ zoom whose tile resolution matches the pixel size (>= `min_zoom`)."""
        world = 2 * _WEB_MERCATOR_HALF_EXTENT
        zoom = round(math.log2(world / (tile_size * pixel_size)))
        return max(min_zoom, int(zoom))

    @staticmethod
    def _terrain_tile_indices(
        zoom: int, west: float, south: float, east: float, north: float
    ) -> Generator[tuple[int, int]]:
        """Yield the `(x, y)` XYZ tile indices covering the 3857 bounds at `zoom`."""
        n_tiles = 2**zoom
        radius = _WEB_MERCATOR_HALF_EXTENT
        span = (2 * radius) / n_tiles
        # Pull the east/south edges in by a sliver so bounds that fall exactly on
        # a tile boundary do not spill into an extra empty tile.
        eps = span * 1e-9
        x_min = max(0, int(math.floor((west + radius) / span)))
        x_max = min(n_tiles - 1, int(math.floor((east - eps + radius) / span)))
        y_min = max(0, int(math.floor((radius - north) / span)))
        y_max = min(n_tiles - 1, int(math.floor((radius - south - eps) / span)))
        for x in range(x_min, x_max + 1):
            for y in range(y_min, y_max + 1):
                yield x, y

    def _write_terrain_tile(
        self,
        source: Dataset,
        root: Path,
        zoom: int,
        x: int,
        y: int,
        *,
        band: int,
        tile_size: int,
        encoding: TerrainEncoding,
        resample_alg: int,
        nodata: float | None,
    ) -> None:
        """Warp one XYZ tile from `source`, encode it, write `root/z/x/y.png`.

        The warp moves the band's stored counts, so `nodata` -- the stored sentinel --
        is its `dstNodata`. The warped tile is then unpacked with `source`'s own recipe
        (`Dataset._effective_packing`) and handed to the encoder with the sentinel in
        physical units, so a packed DEM is encoded as heights and its gaps -- with the
        tile's area outside the raster, which the warp fills with `nodata` -- stay
        transparent.

        Args:
            source: The staged EPSG:3857 raster.
            root: Root directory of the tile pyramid.
            zoom: Zoom level.
            x: Tile column index.
            y: Tile row index.
            band: Zero-based elevation band index.
            tile_size: Tile edge in pixels.
            encoding: How a height becomes a colour.
            resample_alg: GDAL resampling constant for the warp.
            nodata: The band's declared (stored) no-data value, or `None`.

        Raises:
            RuntimeError: GDAL could not warp the tile or write its PNG.
            FailedToSaveError: The same, when GDAL exceptions are switched off.
        """
        west, south, east, north = _xyz_bounds_3857(zoom, x, y)
        warp_kwargs: dict[str, Any] = {
            "format": "MEM",
            "outputBounds": (west, south, east, north),
            "width": tile_size,
            "height": tile_size,
            "resampleAlg": resample_alg,
        }
        if nodata is not None:
            warp_kwargs["dstNodata"] = nodata
        warped = gdal.Warp("", source.raster, **warp_kwargs)
        if warped is None:
            raise FailedToSaveError(
                f"GDAL could not warp the terrain-RGB tile {zoom}/{x}/{y}."
            )
        # The warp moves stored counts (GDAL carries the band's scale through it), so the
        # tile is unpacked here and matched against the sentinel in the same units.
        scale, offset = source._effective_packing(band)
        elevation = np.asarray(
            apply_unpack(
                np.asarray(warped.GetRasterBand(band + 1).ReadAsArray(), dtype=float),
                scale,
                offset,
            ),
            dtype=float,
        )
        stack = _terrain_rgba_stack(
            elevation,
            source.analysis._physical_no_data(band),
            encoding=encoding.encoding,
            base_val=encoding.base_val,
            interval=encoding.interval,
        )
        mem = self._terrain_byte_dataset(
            stack, warped.GetGeoTransform(), warped.GetProjection()
        )
        tile_dir = root / str(zoom) / str(x)
        tile_dir.mkdir(parents=True, exist_ok=True)
        out = gdal.GetDriverByName("PNG").CreateCopy(str(tile_dir / f"{y}.png"), mem)
        if out is None:
            raise FailedToSaveError(
                f"GDAL could not write terrain-RGB tile {zoom}/{x}/{y}.png."
            )
        out.FlushCache()
