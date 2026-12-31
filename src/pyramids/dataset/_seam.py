"""Reading over the 180 degree seam: a box that crosses it is cropped as two halves and joined.

Shared by `Dataset.spatial.crop`, by the crop of a NetCDF variable, and by the WCS and OGC API readers, so
that all of them give the same raster.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pyramids.base._bbox import Bbox, split_antimeridian
from pyramids.base._packing import carry_packing
from pyramids.base.crs import crs_spec
from pyramids.base.georeference import GeoReference
from pyramids.dataset.abstract_dataset import RasterBase

if TYPE_CHECKING:
    from pyramids.dataset.dataset import Dataset


class _NoWholeCellError(ValueError):
    """`crop(touch=False)` found no whole cell in the box, or in one half of it."""


def _check_lon_halves_concatenable(
    west_part: RasterBase, east_part: RasterBase, seam_offset: float = 360.0
) -> None:
    """Assert the invariant that two longitude-adjacent crop halves are stitchable.

    Both halves are cropped from the same source lattice, so equal row/band counts,
    one cell size and a shared cell boundary at the seam are expected to hold —
    this is a defensive guard that turns any future violation into a clear error
    instead of a raw NumPy shape error or a silently shifted `np.concatenate`
    result.

    Args:
        west_part: Crop of the pre-seam half.
        east_part: Crop of the post-seam half (wrapped past the seam).
        seam_offset: The distance from the west frame edge to the east one, in the
            halves' own units. Defaults to `360.0`, which is right whenever the
            halves are in degrees — every `Dataset.spatial.crop` and NetCDF path. A network
            reader windows the source in the source's CRS, which may be projected,
            and passes the measured value from
            :func:`~pyramids.base._coverage.seam_offset` instead.

    Raises:
        ValueError: The halves have mismatched row/band counts, differ in cell
            size, or the grid has no cell boundary at the seam so the halves are
            not seam-aligned.

    Examples:
        - Two halves in degrees meeting at 180 pass under the default offset:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.dataset._seam import (
            ...     _check_lon_halves_concatenable,
            ... )
            >>> def half(x, columns, cell):
            ...     mem = gdal.GetDriverByName("MEM").Create("", columns, 4, 1)
            ...     mem.SetGeoTransform((x, cell, 0.0, 10.0, 0.0, -cell))
            ...     return Dataset(mem, access="write")
            >>> west, east = half(170.0, 20, 0.5), half(-180.0, 10, 0.5)
            >>> _check_lon_halves_concatenable(west, east) is None
            True

            ```
        - The same pair in metres needs the offset measured in metres; leaving it
          at 360 compares metres against degrees and rejects a well-formed pair:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.dataset._seam import (
            ...     _check_lon_halves_concatenable,
            ... )
            >>> def half(x, columns, cell):
            ...     mem = gdal.GetDriverByName("MEM").Create("", columns, 4, 1)
            ...     mem.SetGeoTransform((x, cell, 0.0, 10.0, 0.0, -cell))
            ...     return Dataset(mem, access="write")
            >>> world = 20037508.342789244
            >>> west = half(world - 100000.0, 100, 1000.0)
            >>> east = half(-world, 50, 1000.0)
            >>> _check_lon_halves_concatenable(west, east, 2 * world) is None
            True
            >>> _check_lon_halves_concatenable(west, east)
            Traceback (most recent call last):
            ValueError: antimeridian halves are not seam-aligned...

            ```
    """
    if west_part.rows != east_part.rows or west_part.band_count != east_part.band_count:
        raise ValueError(
            "antimeridian halves are not concatenable "
            f"(rows {west_part.rows}/{east_part.rows}, "
            f"bands {west_part.band_count}/{east_part.band_count})"
        )
    w_gt, e_gt = west_part.geotransform, east_part.geotransform
    cell_x = abs(w_gt[1])
    # Cell size before seam gap: two halves rendered at different resolutions
    # stitch into a raster whose geotransform describes only the west half's
    # pixels, so the declared east edge drifts from where the data actually ends.
    if abs(cell_x - abs(e_gt[1])) > 1e-6 * cell_x:
        raise ValueError(
            "antimeridian halves were produced at different resolutions "
            f"({w_gt[1]} vs {e_gt[1]}); they cannot be stitched into one uniform "
            "grid"
        )
    seam_gap = abs((w_gt[0] + west_part.columns * w_gt[1]) - (e_gt[0] + seam_offset))
    if seam_gap > 0.5 * cell_x:
        raise ValueError(
            "antimeridian halves are not seam-aligned; the grid has no cell "
            "boundary at the seam, so the halves cannot be stitched"
        )


def _split_lon_bbox(bbox: Bbox, lon_max: float, cell_x: float) -> list[Bbox]:
    """Split a geographic `west > east` bbox into `west < east` halves.

    Pure numeric core shared by the rectilinear and curvilinear crop paths. A
    0..360 grid (`lon_max` reaching past 180 by more than a cell) has the bbox
    shifted into its own frame, which usually removes the wrap (one half); a
    -180..180 grid is split at 180 via :func:`split_antimeridian`.

    The frame is inferred from `lon_max` alone: a 0..360 grid must actually
    reach past 180 to be detected as such. An eastern-hemisphere-only grid that
    ends at or below 180 is treated as -180..180 — harmless, since an
    antimeridian bbox barely overlaps it and the non-overlapping half is skipped.

    Args:
        bbox: `(west, south, east, north)` with `west > east`.
        lon_max: The grid's maximum longitude (its own frame's east edge).
        cell_x: The grid's longitude cell size, used as a one-cell tolerance so a
            -180..180 grid whose `lon_max` floats a hair over 180 is not
            mistaken for a 0..360 grid.

    Returns:
        One or two `west < east` sub-bboxes to crop and stitch, in west-to-east
        order.
    """
    west, south, east, north = bbox
    if lon_max > 180.0 + cell_x:
        # 0..360 grid: bring the STAC (-180..180) bbox into the grid's frame.
        west = west + 360.0 if west < 0 else west
        east = east + 360.0 if east < 0 else east
        if west <= east:
            halves = [(west, south, east, north)]
        else:
            halves = [(west, south, 360.0, north), (0.0, south, east, north)]
    else:
        halves = split_antimeridian(bbox)
    return halves


def _antimeridian_halves(ds: RasterBase, bbox: Bbox) -> list[Bbox]:
    """Split a `west > east` bbox using a rectilinear dataset's affine frame.

    Reads the grid's east edge and cell size from the affine `bbox` /
    `geotransform` and delegates to :func:`_split_lon_bbox`. Curvilinear grids
    have no single affine frame and key the split off their 2-D longitude array
    instead.

    Args:
        ds: The dataset whose longitude frame and cell size set the seam.
        bbox: `(west, south, east, north)` with `west > east`.

    Returns:
        One or two `west < east` sub-bboxes, in west-to-east order.
    """
    return _split_lon_bbox(bbox, float(ds.total_bounds[2]), abs(ds.geotransform[1]))


def _reaches_antimeridian_seam(ds: RasterBase) -> bool:
    """Whether the grid can serve a *wrapping* antimeridian crop.

    A two-half (wrapping) crop needs the grid to actually reach the seam it wraps
    across: a 0..360 grid must span (nearly) the full 0..360 (so the wrap at the
    0/360 edge has data on both sides), and a -180..180 grid must touch +180 or
    -180 (within a cell). A regional grid that reaches neither (e.g. Europe, lon
    -10..40) — or a partial 0..360 grid that stops well short of 360 (e.g. lon
    0..256) — cannot serve a wrap, so a `west > east` bbox producing one there is
    a transposed/typo bbox rather than a genuine crossing.

    Args:
        ds: The dataset whose affine `bbox` / `geotransform` set the extent.

    Returns:
        True when the extent reaches the seam; False otherwise.
    """
    lon_min, lon_max = float(ds.total_bounds[0]), float(ds.total_bounds[2])
    cell_x = abs(ds.geotransform[1])
    if lon_max > 180.0 + cell_x:
        # 0..360 frame: the wrap is at the 0/360 edge, so require a near-full span.
        return lon_max >= 360.0 - cell_x and lon_min <= cell_x
    # -180..180 frame: the extent must touch +180 or -180.
    return lon_max >= 180.0 - cell_x or lon_min <= -180.0 + cell_x


def _require_antimeridian_seam(ds: RasterBase, bbox: Bbox) -> None:
    """Raise when a *wrapping* antimeridian bbox targets a grid that can't serve it.

    Guards the `west > east` reinterpretation. A contiguous (single-half) split —
    e.g. `170..190` on a 0..360 grid — is just a normal crop and needs no check;
    only a two-half **wrapping** split requires the grid to actually reach the seam.
    Raising here turns a transposed/typo bbox into a clear error instead of a
    truncated single-half crop or a downstream empty-crop failure.

    Args:
        ds: The dataset being cropped.
        bbox: `(west, south, east, north)` with `west > east`.

    Raises:
        ValueError: A wrapping split targets a grid that does not reach the seam.
    """
    wrapping = len(_antimeridian_halves(ds, bbox)) >= 2
    if wrapping and not _reaches_antimeridian_seam(ds):
        raise ValueError(
            "bbox has west > east (antimeridian) but the dataset's longitude "
            "extent does not reach the 180 seam - the bbox may be transposed, or "
            "the dataset does not cover the antimeridian region."
        )


def _crop_seam_halves(
    ds: RasterBase,
    bbox: Bbox,
    crop_half: Any,
    merge_halves: Any,
) -> Any:
    """Crop the overlapping antimeridian halves of `bbox` and stitch them.

    Shared by the raster (`Spatial`) and NetCDFBase (`Selection`) crop engines: each
    half that overlaps the dataset's longitude extent is cropped through the normal
    path via `crop_half`; a single overlapping half is handed straight back, two
    are stitched with `merge_halves`. A half that holds no whole cell is left out, unless
    both hold none. Non-adopted parts are always closed.

    Args:
        ds: The dataset whose `bbox` sets the longitude extent to test overlap
            against.
        bbox: The original `(west, south, east, north)` with `west > east`.
        crop_half: Callable cropping one `west < east` sub-bbox to a part.
        merge_halves: Callable concatenating two parts into the final result.

    Returns:
        The single overlapping half or the stitched strip spanning the seam.

    Raises:
        ValueError: The bbox does not overlap the dataset's longitude extent, or it holds no
            whole cell and `crop_half` asks for one.
    """
    xmin, xmax = float(ds.total_bounds[0]), float(ds.total_bounds[2])
    halves = _antimeridian_halves(ds, bbox)
    parts: list = []
    refusal: _NoWholeCellError | None = None
    try:
        for half in halves:
            if half[0] < xmax and half[2] > xmin:
                try:
                    parts.append(crop_half(half))
                except _NoWholeCellError as error:
                    refusal = error
        if not parts and refusal is not None:
            raise refusal
        if not parts:
            raise ValueError(
                f"antimeridian bbox {bbox!r} does not overlap the dataset extent"
            )
        if len(parts) == 1:
            result, parts = parts[0], []  # hand ownership to the caller
        else:
            result = merge_halves(parts[0], parts[1])
    finally:
        for part in parts:
            part.close()
    return result


def _stitch_lon_halves(
    ds: RasterBase, west_part: Any, east_part: Any, seam_offset: float = 360.0
) -> Dataset:
    """Concatenate two longitude-adjacent crops into one contiguous raster Dataset.

    `west_part` (pre-seam) sits to the left of `east_part` (wrapped past the seam);
    the merged raster keeps `west_part`'s north-up geotransform, so the longitude
    mapping continues past the seam (e.g. 170..180 then 180..190). Shared by both
    crop engines; the NetCDFBase engine re-wraps the result to preserve variable
    metadata.

    Args:
        ds: The dataset supplying the band names for the merged raster.
        west_part: Crop of the pre-seam half.
        east_part: Crop of the post-seam half.
        seam_offset: The west-edge-to-east-edge distance in the halves' own units,
            forwarded to :func:`_check_lon_halves_concatenable`. Defaults to
            `360.0` for halves in degrees.

    Returns:
        Dataset: The concatenated raster.

    Examples:
        - The stitch is as wide as both halves and keeps the west half's origin, so
          longitude runs past the seam instead of jumping back to -180:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.dataset._seam import _stitch_lon_halves
            >>> def half(x, columns):
            ...     mem = gdal.GetDriverByName("MEM").Create("", columns, 4, 1)
            ...     mem.SetGeoTransform((x, 0.5, 0.0, 10.0, 0.0, -0.5))
            ...     return Dataset(mem, access="write")
            >>> west, east = half(170.0, 20), half(-180.0, 10)
            >>> merged = _stitch_lon_halves(west, west, east)
            >>> merged.columns
            30
            >>> merged.geotransform[0]
            170.0

            ```
        - So the east edge lands past 180, which is what makes the result one
          continuous raster rather than two:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.dataset._seam import _stitch_lon_halves
            >>> def half(x, columns):
            ...     mem = gdal.GetDriverByName("MEM").Create("", columns, 4, 1)
            ...     mem.SetGeoTransform((x, 0.5, 0.0, 10.0, 0.0, -0.5))
            ...     return Dataset(mem, access="write")
            >>> merged = _stitch_lon_halves(half(170.0, 20), half(170.0, 20), half(-180.0, 10))
            >>> gt = merged.geotransform
            >>> gt[0] + merged.columns * gt[1]
            185.0

            ```
    """
    # Local import breaks the dataset.dataset <-> _seam cycle; the merged result must be a
    # plain raster Dataset (from_array on a variable view would build a NetCDFBase
    # container).
    from pyramids.dataset.dataset import Dataset

    _check_lon_halves_concatenable(west_part, east_part, seam_offset)
    # `unpack=False`: the stitch joins two halves of one store along the seam, so it moves
    # stored counts and `_carry_band_metadata` hands the recipe on with them.
    # `squeeze=True` keeps the classic flattened `(bands, rows, cols)` the raster rebuild
    # below expects, not the dimension-preserving default a variable now returns (#1241).
    merged = np.concatenate(
        [
            west_part._read_array(unpack=False, squeeze=True),
            east_part._read_array(unpack=False, squeeze=True),
        ],
        axis=-1,
    )
    # epsg is None only for a no-EPSG CRS reported as such (a NetCDFBase
    # geostationary grid); from_array raises CRSError on None, so fall back to
    # the WKT. No-op for a plain Dataset (reports 4326) (#706).
    out = Dataset.from_array(
        merged,
        geo_ref=GeoReference(
            geo=west_part.geotransform,
            epsg=crs_spec(west_part.epsg, west_part.crs),
        ),
        no_data_value=west_part.no_data_value,
    )
    out.band_names = ds.band_names
    _carry_band_metadata(west_part, out)
    return out


def _carry_band_metadata(source: Any, target: Dataset) -> None:
    """Copy the per-band description, and the packing, that survive a raw stitch but not a rebuild.

    `_stitch_lon_halves` rebuilds through `Dataset.from_array`, which carries the
    array, the geotransform and the no-data value and nothing else. Its WMS
    counterpart copies the colour table, colour interpretation, units and metadata
    explicitly, so a stitched map renders exactly like an unstitched one; this
    brings the crop/coverage path to the same standard rather than leaving the two
    stitchers disagreeing about what a seam read is allowed to lose.

    The CF packing goes the same way, and matters more: the stitch reads the two halves
    with `unpack=False`, so what it concatenates is stored counts. Dropping
    `scale_factor` / `add_offset` would leave those counts with nothing to say they are
    counts -- a seam-crossing crop of a packed raster off by the packing factor.

    Args:
        source: The west half, whose band properties are authoritative.
        target: The freshly built stitched raster, modified in place.

    Returns:
        None

    Examples:
        - A palette and a unit on the west half survive onto the stitched result,
          so a seam-crossing crop renders like an ordinary one:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.dataset._seam import _carry_band_metadata
            >>> def raster(columns):
            ...     mem = gdal.GetDriverByName("MEM").Create("", columns, 4, 1)
            ...     mem.SetGeoTransform((0.0, 1.0, 0.0, 4.0, 0.0, -1.0))
            ...     return Dataset(mem, access="write")
            >>> west = raster(4)
            >>> table = gdal.ColorTable()
            >>> table.SetColorEntry(1, (10, 20, 30, 255))
            >>> band = west.raster.GetRasterBand(1)
            >>> band.SetRasterColorTable(table)
            0
            >>> band.SetUnitType("class")
            0
            >>> merged = raster(6)
            >>> _carry_band_metadata(west, merged)
            >>> merged.raster.GetRasterBand(1).GetUnitType()
            'class'
            >>> merged.raster.GetRasterBand(1).GetRasterColorTable().GetColorEntry(1)
            (10, 20, 30, 255)

            ```
        - A half carrying nothing leaves the target as it was, so the copy is safe
          for the ordinary case it runs on every crop:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.dataset._seam import _carry_band_metadata
            >>> def raster(columns):
            ...     mem = gdal.GetDriverByName("MEM").Create("", columns, 4, 1)
            ...     mem.SetGeoTransform((0.0, 1.0, 0.0, 4.0, 0.0, -1.0))
            ...     return Dataset(mem, access="write")
            >>> merged = raster(6)
            >>> _carry_band_metadata(raster(4), merged)
            >>> merged.raster.GetRasterBand(1).GetRasterColorTable() is None
            True
            >>> merged.raster.GetRasterBand(1).GetUnitType()
            ''

            ```
    """
    src_raster, dst_raster = source.raster, target.raster
    dst_raster.SetMetadata(src_raster.GetMetadata())
    carry_packing(src_raster, dst_raster)
    for index in range(1, min(src_raster.RasterCount, dst_raster.RasterCount) + 1):
        src_band = src_raster.GetRasterBand(index)
        dst_band = dst_raster.GetRasterBand(index)
        dst_band.SetColorInterpretation(src_band.GetColorInterpretation())
        color_table = src_band.GetRasterColorTable()
        if color_table is not None:
            dst_band.SetRasterColorTable(color_table)
        unit = src_band.GetUnitType()
        if unit:
            dst_band.SetUnitType(unit)
        dst_band.SetMetadata(src_band.GetMetadata())
