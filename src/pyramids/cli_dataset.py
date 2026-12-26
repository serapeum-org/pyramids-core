"""Raster (`Dataset`) and COG CLI command group.

Holds the single-shot raster commands (`info`, `bounds`, `clip`, `reproject`, `merge`,
`overview`, `sample`, `convert`, `subdataset`, `georeference`, `orthorectify`,
`edit-info`, `calc`, `shapes`, `rasterize`, `render`) and the Cloud Optimized GeoTIFF group
(`cog create|validate|info`). Extracted from `pyramids.cli` so each command group
lives in its own `cli_<domain>.py` and the top-level parser only wires them
together — every handler still maps 1:1 onto an existing `Dataset` call.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Any

import numpy as np
from osgeo import osr
from pandas import DataFrame

from pyramids._cli_groups import add_group
from pyramids._cli_shared import (
    force_agg_backend,
    info_print,
    map_lookup_errors,
    warn_renamed_command,
)
from pyramids._cli_shared import json_safe as _json_safe
from pyramids._cli_shared import refuse_existing as _refuse_existing
from pyramids.base._errors import AlignmentError
from pyramids.base._packing import (
    carry_packing,
)
from pyramids.base._resampling import (
    DEFAULT_RESAMPLING,
)
from pyramids.base.crs import crs_spec, sr_from_user_input, sr_from_wkt
from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.dataset._calc import eval_calc
from pyramids.dataset._gcp import GroundControlPoint
from pyramids.dataset.abstract_dataset import OVERVIEW_LEVELS
from pyramids.dataset.cog import PROFILES, Compression, Layout, cog_info, validate
from pyramids.dataset.merge import merge_rasters
from pyramids.feature import FeatureCollection

_HELP_SRC_RASTER = "source raster path"
_HELP_DST_RASTER = "destination raster path"
_HELP_OVERWRITE = "replace the output if it already exists"
_HELP_RESAMPLING = "resampling method"
_HELP_INSPECT_RASTER = "raster path to inspect"
_HELP_JSON = "emit JSON"


def _bbox_disjoint(a, b) -> bool:
    """Return True when two ``(minx, miny, maxx, maxy)`` extents do not overlap.

    Args:
        a: First extent ``(minx, miny, maxx, maxy)``.
        b: Second extent ``(minx, miny, maxx, maxy)``.

    Returns:
        bool: ``True`` when the rectangles share no area (edge-touching counts
        as disjoint, since a zero-area clip yields an empty grid).
    """
    aminx, aminy, amaxx, amaxy = a
    bminx, bminy, bmaxx, bmaxy = b
    return bool(aminx >= bmaxx or amaxx <= bminx or aminy >= bmaxy or amaxy <= bminy)


def _report_cog_create(args: argparse.Namespace, out: object) -> int:
    """Report a `cog create` outcome (text or `--json`) and return the exit code.

    Split out of :func:`_cmd_create` so the write path and the result-reporting
    (which has the `--no-validate` / `--json` / valid / invalid branches) are each
    below the cognitive-complexity threshold.

    Args:
        args: Parsed arguments (reads `no_validate` and the optional `json`).
        out: The written COG path returned by `to_cog`.

    Returns:
        int: `0` on success / valid, `1` when post-write validation fails.
    """
    emit_json = getattr(args, "json", False)
    if args.no_validate:
        if emit_json:
            print(json.dumps({"output": str(out), "validated": False}))
        else:
            info_print(args, f"wrote {out}")
        return 0
    report = validate(str(out))
    if emit_json:
        payload = {
            "output": str(out),
            "is_valid": report.is_valid,
            "errors": list(report.errors),
        }
        print(json.dumps(payload))
        return 0 if report.is_valid else 1
    info_print(args, f"wrote {out}")
    if report.is_valid:
        info_print(args, "valid COG")
        return 0
    print("INVALID COG:", file=sys.stderr)
    for err in report.errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


def _cmd_create(args: argparse.Namespace) -> int:
    """Handle `pyramids raster cog create`.

    Args:
        args: Parsed arguments with `input`, `output`, `profile`,
            `compress`, `blocksize`, `no_validate`, and `overwrite`.

    Returns:
        int: `0` on success, `1` when post-write validation fails.
    """
    _refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    kwargs: dict = {}
    # --profile alone is forwarded as the profile *string*, so to_cog runs the
    # jpeg/webp dtype/band pre-check (the string path). Passing --compress builds a
    # Compression object instead — the explicit-method escape hatch — which skips
    # that profile-only pre-check and goes straight to GDAL, even when --compress
    # names the same constrained method as the profile. This mirrors the library:
    # a Compression object always bypasses the profile pre-check (issue: 4-band JPEG
    # is valid for GDAL but outside the jpeg profile's 1-3 band convenience range).
    if args.compress:
        seed = Compression.coerce(args.profile) if args.profile else None
        kwargs["compression"] = (
            replace(seed, compress=args.compress)
            if seed is not None
            else Compression(compress=args.compress)
        )
    elif args.profile:
        kwargs["compression"] = args.profile
    if args.blocksize:
        kwargs["layout"] = Layout(blocksize=args.blocksize)
    out = ds.cog.to_cog(args.output, **kwargs)
    return _report_cog_create(args, out)


def _cmd_validate(args: argparse.Namespace) -> int:
    """Handle `pyramids raster cog validate`.

    Args:
        args: Parsed arguments with `file` and `strict`.

    Returns:
        int: `0` when the file is a valid COG, `1` otherwise.
    """
    report = validate(args.file, strict=args.strict)
    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "file": args.file,
                    "is_valid": report.is_valid,
                    "errors": list(report.errors),
                    "warnings": list(report.warnings),
                }
            )
        )
        return 0 if report.is_valid else 1
    if report.is_valid:
        print(f"{args.file}: valid COG")
        return 0
    print(f"{args.file}: NOT a valid COG", file=sys.stderr)
    for err in report.errors:
        print(f"  error: {err}", file=sys.stderr)
    for warn in report.warnings:
        print(f"  warning: {warn}", file=sys.stderr)
    return 1


def _cmd_info(args: argparse.Namespace) -> int:
    """Handle `pyramids raster cog info`.

    Args:
        args: Parsed arguments with `file`.

    Returns:
        int: Always `0` (raises if the file cannot be opened).
    """
    info = cog_info(args.file)
    print(f"file:        {args.file}")
    print(f"is_cog:      {info.is_cog}")
    print(f"driver:      {info.driver}")
    print(f"size:        {info.width} x {info.height} ({info.band_count} band(s))")
    print(f"dtype:       {info.dtype}")
    # `crs_epsg` is None for a CRS that declares no EPSG code (ESRI authority,
    # OGC:CRS84, or no CRS at all); "EPSG:None" would be a lie.
    crs_label = f"EPSG:{info.crs_epsg}" if info.crs_epsg is not None else "unknown"
    print(f"crs:         {crs_label}")
    print(f"resolution:  {info.resolution}")
    print(f"bounds:      {info.bounds}")
    print(f"compression: {info.compression}")
    print(f"predictor:   {info.predictor}")
    print(f"blocksize:   {info.blocksize}")
    print(f"overviews:   {info.overview_count}")
    for ovr in info.overviews:
        print(f"  - level {ovr.index}: {ovr.width} x {ovr.height} (1/{ovr.decimation})")
    return 0


def _cmd_raster_info(args: argparse.Namespace) -> int:
    """Handle `pyramids raster info` — print raster metadata.

    Args:
        args: Parsed arguments with `file` and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    payload = {
        "path": args.file,
        "driver": ds.raster.GetDriver().ShortName,
        "epsg": ds.epsg,
        "bands": ds.band_count,
        "rows": ds.rows,
        "columns": ds.columns,
        "cell_size": _json_safe(float(ds.cell_size)),
        "dtype": list(ds.dtype),
        "no_data_value": [
            None if value is None else _json_safe(float(value))
            for value in ds.no_data_value
        ],
        # Same guard as `bounds --json`: a degenerate geotransform can yield a
        # non-finite cell size or bound, and `json.dumps` writes those as bare
        # `Infinity` / `NaN`, which is not valid JSON.
        "bounds": [_json_safe(float(value)) for value in ds.total_bounds],
    }
    if args.json:
        print(json.dumps(payload))
    else:
        for key, value in payload.items():
            print(f"{key}: {value}")
    return 0


def _cmd_blocks(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced blocks` — list a raster's native block (tile) windows.

    Iterates the native blocking of the chosen band and reports each block's pixel
    window (`col_off`, `row_off`, `cols`, `rows`) and map-space `bounds`.

    Args:
        args: Parsed arguments with `file`, `band`, and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    if args.band < 0 or args.band >= ds.band_count:
        raise ValueError(
            f"band {args.band} out of range for a {ds.band_count}-band raster"
        )
    geotransform = ds.geotransform
    records: list[dict[str, Any]] = []
    for index, win in enumerate(ds.block_windows(band=args.band)):
        col_off, row_off, cols, rows = win.to_read_args()
        bounds = win.to_bounds(geotransform)
        records.append(
            {
                "index": index,
                "window": {
                    "col_off": col_off,
                    "row_off": row_off,
                    "cols": cols,
                    "rows": rows,
                },
                "bounds": [_json_safe(float(value)) for value in bounds],
            }
        )
    if args.json:
        print(json.dumps(records))
    else:
        for record in records:
            window = record["window"]
            print(
                f"block {record['index']}: col_off={window['col_off']} "
                f"row_off={window['row_off']} cols={window['cols']} "
                f"rows={window['rows']} bounds={tuple(record['bounds'])}"
            )
    return 0


def _cmd_bounds(args: argparse.Namespace) -> int:
    """Handle `pyramids raster bounds` — print the bounding box.

    With `--crs` the four corners are reprojected and the min/max taken —
    a corner-based approximation (no edge densification).

    Args:
        args: Parsed arguments with `file`, `crs`, and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    min_x, min_y, max_x, max_y = (float(value) for value in ds.total_bounds)
    if args.crs:
        if not ds.crs:
            raise ValueError(
                "bounds --crs needs a source CRS, but the raster has none; "
                "cannot reproject its bounds."
            )
        src_sr = sr_from_wkt(ds.crs)
        dst_sr = sr_from_user_input(args.crs)
        src_sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        dst_sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        transformer = osr.CoordinateTransformation(src_sr, dst_sr)
        corners = transformer.TransformPoints(
            [(min_x, min_y), (min_x, max_y), (max_x, min_y), (max_x, max_y)]
        )
        xs = [corner[0] for corner in corners]
        ys = [corner[1] for corner in corners]
        min_x, min_y, max_x, max_y = min(xs), min(ys), max(xs), max(ys)
    # Reprojecting a corner that falls outside the target CRS's domain yields
    # HUGE_VAL, and json.dumps writes that as a bare `Infinity` — not valid JSON,
    # so strict consumers such as `jq` reject the whole document. Map non-finite
    # corners to null instead (ARC-26).
    payload = {"bounds": [_json_safe(value) for value in (min_x, min_y, max_x, max_y)]}
    if args.json:
        print(json.dumps(payload))
    else:
        print(f"{min_x} {min_y} {max_x} {max_y}")
    return 0


def _cmd_clip(args: argparse.Namespace) -> int:
    """Handle `pyramids raster clip` — clamp a raster's values to `[lower, upper]`.

    The clamp excludes the no-data cells and re-marks them afterwards, so a declared gap
    is not lifted to the lower bound. `raster calc "np.clip(A, lo, hi)"` does not do that
    (#1854).

    Args:
        args: Parsed arguments with `input`, `output`, `lower`, `upper`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    _refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    result = ds.analysis.clip(
        min=args.lower, max=args.upper, bound_names=("--lower", "--upper")
    )
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_crop(args: argparse.Namespace) -> int:
    """Handle `pyramids raster crop` — crop a raster by bbox or vector mask.

    Args:
        args: Parsed arguments with `input`, `output`, `bbox`, and `vector`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.input)
    # A mask/bbox disjoint from the raster crops to an empty grid, which surfaces
    # deep inside crop as an opaque IndexError; intersect-check up front for both
    # the --vector and --bbox paths and raise a clear message instead.
    if args.vector:
        mask = FeatureCollection.read_file(args.vector)
        mask_extent = mask.total_bounds
        if mask.crs is not None and ds.crs and mask.epsg != ds.epsg:
            mask_extent = mask.to_crs(ds.epsg).total_bounds
        if _bbox_disjoint(mask_extent, ds.total_bounds):
            raise ValueError(
                f"crop --vector mask extent {tuple(mask_extent)} does not "
                f"intersect the raster extent {tuple(ds.total_bounds)}; nothing to crop."
            )
        _refuse_existing(args.output, args.overwrite)
        clipped = ds.spatial.crop(mask)
    else:
        if not ds.crs:
            raise ValueError(
                "clip --bbox needs the raster to have a CRS to interpret the "
                "bbox, but it has none; clip with a --vector mask instead."
            )
        clip_bbox = tuple(args.bbox)
        if _bbox_disjoint(clip_bbox, ds.total_bounds):
            raise ValueError(
                f"crop --bbox {clip_bbox} does not intersect the raster extent "
                f"{tuple(ds.total_bounds)}; nothing to crop."
            )
        _refuse_existing(args.output, args.overwrite)
        # Use crop's native bbox path (epsg defaults to the dataset CRS) rather
        # than hand-wrapping the bbox in a FeatureCollection.
        clipped = ds.spatial.crop(bbox=clip_bbox)
    clipped.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_reproject(args: argparse.Namespace) -> int:
    """Handle `pyramids raster reproject` — reproject a raster to a target CRS.

    Args:
        args: Parsed arguments with `input`, `output`, `crs`, `resampling`.

    Returns:
        int: `0` on success.
    """
    _refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    reprojected = ds.spatial.to_crs(args.crs, method=args.resampling)
    reprojected.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_warp(args: argparse.Namespace) -> int:
    """Handle `pyramids raster warp` — deprecated alias of `reproject`.

    Args:
        args: The same args `reproject` takes.

    Returns:
        int: Whatever `reproject` returns.
    """
    warn_renamed_command("pyramids raster", "warp", "reproject", "#1883")
    return _cmd_reproject(args)


def _add_raster_reproject_args(parser: argparse.ArgumentParser) -> None:
    """Add the shared `reproject` / `warp` arguments to a raster parser.

    Args:
        parser: The `reproject` (canonical) or `warp` (deprecated alias) sub-parser.
    """
    parser.add_argument("input", help=_HELP_SRC_RASTER)
    parser.add_argument("output", help=_HELP_DST_RASTER)
    parser.add_argument(
        "--crs", required=True, help="target CRS (EPSG code, WKT, PROJ4)"
    )
    parser.add_argument(
        "--resampling", default=DEFAULT_RESAMPLING, help=_HELP_RESAMPLING
    )
    parser.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)


def _cmd_georeference(args: argparse.Namespace) -> int:
    """Handle `pyramids raster georeference` — warp a raster from ground-control points.

    Args:
        args: Parsed args with `input`, `output`, `gcp` (list of [pixel, line,
            x, y]), `gcp_crs`, `transform`, `order`, `to_crs`, `resampling`,
            `overwrite`.

    Returns:
        int: `0` on success.
    """
    _refuse_existing(args.output, args.overwrite)
    points = [
        GroundControlPoint(col=pixel, row=line, x=x, y=y)
        for pixel, line, x, y in args.gcp
    ]
    source = Dataset.read_file(args.input)
    # Reconstruct in a writable MEM dataset so attaching GCPs does not mutate the
    # input file; the source geotransform is irrelevant — GCPs replace it.
    working = Dataset.from_array(
        # `unpack=False`: this rebuild exists only to attach GCPs, so it copies the
        # store -- and it carries the source's no-data, which is a stored value.
        # `squeeze=True` keeps the classic `(bands, rows, cols)` `from_array` expects (#1241).
        source.io.read_array(unpack=False, squeeze=True),
        # The epsg here is a scratch placeholder, not a claim about the data, and
        # deliberately unlike `calc` (which refuses a CRS-less input): set_gcps
        # replaces the georeference wholesale with the GCPs and --gcp-crs below,
        # so this value never reaches the output. `source.epsg` is None for a
        # CRS-less source.
        geo_ref=GeoReference(
            top_left_corner=source.top_left_corner,
            cell_size=source.cell_size,
            epsg=source.epsg or 4326,
        ),
        no_data_value=source.no_data_value,
    )
    carry_packing(source.raster, working.raster)
    working.georef.set_gcps(points, args.gcp_crs)
    out = working.georef.georeference(
        to_epsg=args.to_crs,
        method=args.resampling,
        transform=args.transform,
        order=args.order,
    )
    out.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_orthorectify(args: argparse.Namespace) -> int:
    """Handle `pyramids raster orthorectify` — orthorectify a raster from its RPCs.

    Args:
        args: Parsed args with `input`, `output`, `dem`, `rpc_height`, `to_crs`,
            `resampling`, `overwrite`. The input must already carry RPC metadata.

    Returns:
        int: `0` on success.
    """
    _refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    out = ds.georef.orthorectify(
        dem=args.dem,
        rpc_height=args.rpc_height,
        to_epsg=args.to_crs,
        method=args.resampling,
    )
    out.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_calc(args: argparse.Namespace) -> int:
    """Handle `pyramids raster calc` — evaluate a band expression into a new raster.

    The expression operates on the input rasters bound to ``A``, ``B``, ... in
    order; it is evaluated by a small AST whitelist, never ``eval``. Every input
    must already sit on the first one's grid — the same rule
    :meth:`Dataset.combine <pyramids.dataset.Dataset.combine>` applies, and like
    it, ``calc`` does not resample. It does *not* share `combine`'s domain
    semantics: the expression sees the raw arrays, so no-data cells take part in
    the arithmetic, and mismatched band counts broadcast rather than raise.

    Args:
        args: Parsed args with `expr`, `operands` (inputs... + output), `dtype`,
            `overwrite`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: Fewer than one input + output, a disallowed expression, or
            the first input has no CRS — the result cannot be georeferenced and
            pyramids will not stamp a default (ARC-26).
        AlignmentError: An input does not share the first input's grid. A later
            input carrying no CRS at all is compared on its pixel grid alone, so
            an untagged mask or QA layer on the template's cells still works.
    """
    if len(args.operands) < 2:
        raise ValueError("calc needs at least one input raster and an output path.")
    *inputs, output = args.operands
    if len(inputs) > 26:
        raise ValueError("calc supports at most 26 input rasters (bound A..Z).")
    _refuse_existing(output, args.overwrite)
    datasets = [Dataset.read_file(path) for path in inputs]
    template = datasets[0]
    # Refuse before reading arrays and evaluating the expression: the answer
    # cannot change, and a CRS-less input should not pay for the whole compute
    # first (ARC-26).
    if not template.crs:
        raise ValueError(
            f"{inputs[0]!r} has no CRS, so the result of --expr cannot be "
            "georeferenced. Stamping a default would claim a projection the "
            "input does not have; set a CRS on the input first (e.g. "
            "gdal_edit.py -a_srs EPSG:<code> <file>) and re-run."
        )
    # Same reason the CRS refusal above comes first: this needs only the
    # headers, so a mismatched grid should not pay for reading every band.
    # Without it the bound names broadcast against each other and the result is
    # written on the first input's grid — a georeferenced answer to a question
    # the inputs never agreed on.
    for path, ds in zip(inputs[1:], datasets[1:]):
        # A companion input with no CRS tag — the usual shape of a mask or QA
        # layer written by a naive writer — is on the template's grid whenever
        # its geotransform and size match, and `calc` accepted it before this
        # check existed. Comparing CRSes would reject it and send the user to
        # `pyramids raster reproject`, which cannot reproject a raster that has no source CRS.
        # `compare_crs=False` is the same predicate with that one clause off, so
        # the two questions cannot drift apart.
        if not template.spatial.same_grid(ds, compare_crs=bool(ds.crs)):
            raise AlignmentError(
                f"{path!r} does not share the grid/CRS of {inputs[0]!r}, so the "
                "expression cannot be evaluated cell by cell; align the inputs "
                "first (`pyramids raster reproject`) and re-run"
            )
        if not ds.crs:
            # Only now, once the grid matched, is it honest to say we are assuming
            # the untagged input's CRS matches too. Emitting this before the grid
            # check could print a reassuring note immediately contradicted by the
            # AlignmentError above (B-1).
            print(
                f"note: {path!r} declares no CRS; assuming it is on "
                f"{inputs[0]!r}'s grid and CRS",
                file=sys.stderr,
            )
    names = [chr(ord("A") + index) for index in range(len(datasets))]
    # `squeeze=True` keeps the classic `(bands, rows, cols)` raster layout the cell-wise
    # expression eval expects, not the dimension-preserving default (#1241).
    variables = {
        name: np.asarray(ds.io.read_array(squeeze=True))
        for name, ds in zip(names, datasets)
    }
    result = eval_calc(args.expr, variables)
    if args.dtype:
        result = result.astype(args.dtype)
    # `geo=` (the whole geotransform), not `top_left_corner` + `cell_size`:
    # the latter collapses to a north-up square-pixel grid, silently dropping a
    # rotation/skew or an anisotropic cell size. `from_array` is kept over
    # `dataset_like` so the output's no-data value stays what `calc` has always
    # written — `dataset_like` inherits the template's, which need not even fit
    # the dtype `--dtype` asked for.
    Dataset.from_array(
        result,
        geo_ref=GeoReference(
            geo=template.geotransform, epsg=crs_spec(template.epsg, template.crs)
        ),
    ).io.to_file(output)
    info_print(args, f"wrote {output}")
    return 0


# `shapes` emits one feature per cell, so it does not scale like a region-
# dissolving polygonizer; refuse above this cell count unless --allow-large.
_SHAPES_MAX_CELLS = 4_000_000


def _cmd_shapes(args: argparse.Namespace) -> int:
    """Handle `pyramids raster shapes` — vectorize a raster to a vector file.

    Emits **one feature per cell** (a square polygon, or a centre point with
    ``--geometry point``) carrying the band value — it is *not* a region-
    dissolving polygonizer. Above `_SHAPES_MAX_CELLS` cells it refuses unless
    `--allow-large` is given, since one feature per cell can exhaust memory.

    Args:
        args: Parsed args with `input`, `output`, `geometry`, `driver`,
            `allow_large`, `overwrite`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: The raster exceeds `_SHAPES_MAX_CELLS` and `--allow-large`
            was not passed.
    """
    _refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    cells = ds.rows * ds.columns
    if cells > _SHAPES_MAX_CELLS and not args.allow_large:
        raise ValueError(
            f"shapes emits one feature per cell ({cells:,} cells here), which can "
            f"exhaust memory; crop/downsample first, or pass --allow-large to proceed."
        )
    gdf = ds.vector.to_geodataframe(geometry=args.geometry)
    FeatureCollection(gdf).to_file(args.output, driver=args.driver)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_rasterize(args: argparse.Namespace) -> int:
    """Handle `pyramids rasterize` — burn a vector into a new raster.

    Args:
        args: Parsed args with `input` (vector), `output`, and one of
            `cell_size` / `like` (template raster), plus optional `column`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: Neither `--cell-size` nor `--like` is given.
    """
    _refuse_existing(args.output, args.overwrite)
    if args.cell_size is None and args.like is None:
        raise ValueError("rasterize needs --cell-size or --like (a template raster).")
    if args.cell_size is not None and args.like is not None:
        print(
            "note: --cell-size is ignored because --like sets the output grid",
            file=sys.stderr,
        )
    features = FeatureCollection.read_file(args.input)
    template = Dataset.read_file(args.like) if args.like else None
    out = Dataset.from_features(
        features,
        cell_size=args.cell_size,
        template=template,
        column_name=args.column,
    )
    out.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _apply_nodata(ds: Dataset, raw: str) -> None:
    """Apply an ``edit-info --nodata`` token to ``ds`` in place.

    Accepts a number, ``nan``, or ``none``/``unset`` (which clears the sentinel
    on every band via GDAL's ``DeleteNoDataValue``). The setter only accepts a
    number/``nan``, so unsetting goes through the band handle directly (B-3).

    Args:
        ds: The open (update-mode) dataset to edit.
        raw: The raw ``--nodata`` string.

    Raises:
        ValueError: ``raw`` is not a number, ``nan``, nor ``none``/``unset``.
    """
    spec = raw.strip().lower()
    if spec in {"none", "unset"}:
        for index in range(ds.band_count):
            ds.raster.GetRasterBand(index + 1).DeleteNoDataValue()
    else:
        # `sentinel` is typed Any because the no_data_value setter's declared
        # union does not include a bare ``float`` (the numeric tower is not real
        # subtyping to mypy); the original CLI assigned the Namespace's Any value.
        if spec == "nan":
            sentinel: Any = float("nan")
        else:
            try:
                sentinel = float(raw)
            except ValueError:
                raise ValueError(
                    f"--nodata {raw!r} is not a number, 'nan', or 'none'"
                ) from None
        ds.no_data_value = sentinel


def _cmd_edit_info(args: argparse.Namespace) -> int:
    """Handle `pyramids raster edit-info` — edit a raster's CRS / nodata / tags in place.

    Args:
        args: Parsed args with `input` and any of `crs`, `nodata`, `tag`.

    Returns:
        int: `0` on success (a no-edit call prints a notice and still exits 0).

    Raises:
        ValueError: The input's format cannot be opened in update mode (B-4), an
            invalid CRS is given, or `--nodata` is not a number / `nan` /
            `none` (B-3).
    """
    try:
        ds = Dataset.read_file(args.input, read_only=False)
    except (RuntimeError, OSError) as exc:
        # Distinguish "the driver cannot open for update" from "the file is
        # corrupt / unreadable": only the former is an update-mode limitation.
        # If a read-only open also fails, it is not about update support, so
        # re-raise the original error rather than mislabel it (B-4 / L1).
        try:
            Dataset.read_file(args.input, read_only=True)
        except (RuntimeError, OSError):
            raise exc
        raise ValueError(
            f"cannot edit {args.input!r} in place — its format does not support "
            f"update-mode writes. Re-save it to a writable format first "
            f"(`pyramids raster convert {args.input} out.tif`) and edit that."
        ) from exc
    edited = False
    if args.crs is not None:
        # Resolve any accepted CRS form (EPSG int, "EPSG:3857", WKT, PROJ4) to WKT
        # *before* touching the file, so an invalid CRS fails cleanly with nothing
        # half-applied, and `set_crs` (which expects WKT) gets what it wants.
        wkt = sr_from_user_input(args.crs).ExportToWkt()
        ds.spatial.set_crs(crs=wkt)
        edited = True
    if args.nodata is not None:
        _apply_nodata(ds, args.nodata)
        edited = True
    for tag in args.tag or []:
        key, _, value = tag.partition("=")
        ds.raster.SetMetadataItem(key, value)
        edited = True
    if edited:
        ds.raster.FlushCache()
        info_print(args, f"edited {args.input}")
    else:
        info_print(
            args, "edit-info: no edits requested (pass --crs / --nodata / --tag)"
        )
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    """Handle `pyramids raster merge` — mosaic rasters into one file.

    Args:
        args: Parsed arguments with `inputs` (>= 2 paths), `output`, and the
            optional `bbox` / `bbox_crs` window.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: Fewer than two input rasters are given, `--bbox-crs` is given
            without `--bbox`, or the window itself is malformed.
    """
    if len(args.inputs) < 2:
        raise ValueError("merge needs at least two input rasters.")
    # A --bbox-crs with no --bbox would be accepted and then dropped, so a typo in
    # the window (or forgetting it) would look like a successful full-extent merge.
    if args.bbox_crs is not None and not args.bbox:
        raise ValueError(
            "merge --bbox-crs names the CRS of --bbox, but no --bbox was given; "
            "pass --bbox MINX MINY MAXX MAXY as well, or drop --bbox-crs."
        )
    _refuse_existing(args.output, args.overwrite)
    merge_rasters(
        args.inputs,
        args.output,
        bbox=tuple(args.bbox) if args.bbox else None,
        bbox_crs=args.bbox_crs,
    )
    info_print(args, f"wrote {args.output}")
    return 0


# Map the warp-family resampling spellings onto GDAL's overview vocabulary so a
# single set of names works across `warp` / `merge` / `overview` (E-3). Names
# that already match the overview table (nearest, bilinear, cubic, average,
# mode, lanczos, gauss, rms) need no entry.
_OVERVIEW_RESAMPLING_ALIASES = {
    DEFAULT_RESAMPLING: "nearest",  # "nearest neighbor" -> "nearest"
    "cubic_spline": "cubicspline",
}


def _cmd_overview(args: argparse.Namespace) -> int:
    """Handle `pyramids raster overview` — build image pyramids in place.

    Args:
        args: Parsed arguments with `file`, `resampling`, and `levels`.

    Returns:
        int: `0` on success.
    """
    if args.levels is not None:
        # Validate up front, before opening the file in update mode, so a bad
        # level fails with a clear message instead of after the write handle opens.
        invalid = [lvl for lvl in args.levels if lvl not in OVERVIEW_LEVELS]
        if invalid:
            raise ValueError(
                f"overview --levels must be power-of-two reduction factors "
                f"{OVERVIEW_LEVELS}; got invalid {invalid}."
            )
    ds = Dataset.read_file(args.file, read_only=False)
    # create_overviews validates against GDAL's overview RESAMPLING_METHODS
    # ("nearest", "average", "gauss", "cubic", ...). Map the warp-family
    # spellings onto their overview equivalents so one resampling vocabulary
    # works across `warp` / `merge` / `overview` (E-3; extends the original L9
    # "nearest neighbor" alias to the other names that differ).
    resampling = _OVERVIEW_RESAMPLING_ALIASES.get(
        args.resampling.strip().lower(), args.resampling
    )
    ds.io.create_overviews(resampling_method=resampling, overview_levels=args.levels)
    counts = ds.io.overview_count
    info_print(
        args, f"built {counts[0] if counts else 0} overview level(s) for {args.file}"
    )
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    """Handle `pyramids raster sample` — read band values at points.

    Points outside the raster extent sample as the band's no-data fill
    (NaN when none is set) and are printed as `None` / JSON `null`.

    Args:
        args: Parsed arguments with `file`, `points` (``"x,y;x,y..."``),
            and `json`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: `points` is empty or a chunk is not a numeric `'x,y'` pair.
    """
    pairs = [chunk for chunk in args.points.split(";") if chunk.strip()]
    if not pairs:
        raise ValueError("--points must contain at least one 'x,y' pair.")
    xs, ys = [], []
    for chunk in pairs:
        parts = chunk.split(",")
        if len(parts) != 2:
            raise ValueError(f"bad point {chunk.strip()!r}; expected 'x,y'.")
        try:
            xs.append(float(parts[0]))
            ys.append(float(parts[1]))
        except ValueError:
            raise ValueError(
                f"bad point {chunk.strip()!r}; coordinates must be numeric."
            ) from None
    ds = Dataset.read_file(args.file)
    values = ds.analysis.sample(DataFrame({"x": xs, "y": ys}))
    # ds.sample returns (bands, points); transpose to one row per point.
    # Out-of-bounds points come back as NaN — emit them as None/null.
    per_point = [[_json_safe(value) for value in row] for row in values.T.tolist()]
    if args.json:
        print(json.dumps({"values": per_point}))
    else:
        for (x, y), point_values in zip(zip(xs, ys), per_point):
            print(f"{x},{y}: {point_values}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    """Handle `pyramids raster convert` — re-save a raster in another format.

    The driver is inferred from the output extension unless `--driver` is
    given — a pyramids catalog driver name (e.g. ``geotiff``, ``ascii``)
    or a GDAL driver name (e.g. ``GTiff``, ``COG``).

    Args:
        args: Parsed arguments with `input`, `output`, and `driver`.

    Returns:
        int: `0` on success.
    """
    _refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    ds.io.to_file(args.output, driver=args.driver)
    info_print(args, f"wrote {args.output}")
    return 0


def _parse_subdataset_key(raw: str) -> int | str:
    """Interpret a ``subdataset`` key token as an index or a subdataset name.

    An all-integer token (including a negative one) is an index into the
    container's :attr:`~pyramids.dataset.Dataset.subdatasets` list; anything else —
    a GDAL connection string such as ``NETCDF:"f.nc":temp`` — is a name, which
    never parses as an ``int``, so the two forms cannot collide.

    Args:
        raw: The raw ``key`` positional.

    Returns:
        int | str: The parsed index, or ``raw`` unchanged as a name.
    """
    try:
        result: int | str = int(raw)
    except ValueError:
        result = raw
    return result


def _cmd_subdataset(args: argparse.Namespace) -> int:
    """Handle `pyramids raster subdataset` — extract one subdataset to a raster.

    Opens one nested raster of a multi-subdataset container (a NetCDF/HDF store, a
    multi-subdataset GeoTIFF, a Sentinel product, …) by index or name via
    :meth:`Dataset.open_subdataset` and writes it to `output`.

    Args:
        args: Parsed arguments with `input`, `key`, `output`, and `overwrite`.

    Returns:
        int: `0` on success.
    """
    _refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    with map_lookup_errors():
        sub = ds.open_subdataset(_parse_subdataset_key(args.key))
    sub.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    """Handle `pyramids raster render` — save a quick-look PNG via cleopatra (headless).

    All plotting goes through cleopatra (`Dataset.plot`), never raw matplotlib;
    the Agg backend is forced before any plot import so no GUI window blocks the
    CLI (M-7).

    Args:
        args: Parsed args with `file`, `output`, `band`, `title`, `dpi`,
            `overwrite`.

    Returns:
        int: `0` on success.
    """
    _refuse_existing(args.output, args.overwrite)
    # Force a non-interactive backend before cleopatra/matplotlib is imported so
    # a headless CLI/CI run never pops a blocking GUI window (L3).
    force_agg_backend()
    ds = Dataset.read_file(args.file)
    glyph = ds.plot(band=args.band, title=args.title)
    glyph.fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    info_print(args, f"wrote {args.output}")
    return 0


def _add_cog_commands(sub: argparse._SubParsersAction) -> None:
    """Register the ``cog create|validate|info`` subgroup on ``sub``."""
    cog = sub.add_parser("cog", help="Cloud Optimized GeoTIFF commands")
    cog_sub = cog.add_subparsers(dest="command", required=True)

    create = cog_sub.add_parser("create", help="write a raster as a COG")
    create.add_argument("input", help=_HELP_SRC_RASTER)
    create.add_argument("output", help="destination COG path")
    create.add_argument(
        "--profile", choices=sorted(PROFILES), help="named compression profile"
    )
    create.add_argument(
        "--compress",
        help="compression method (e.g. DEFLATE, ZSTD); overrides --profile and "
        "skips its jpeg/webp dtype/band pre-check",
    )
    create.add_argument("--blocksize", type=int, help="internal tile size")
    create.add_argument(
        "--no-validate", action="store_true", help="skip post-write validation"
    )
    create.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    create.add_argument(
        "--json", action="store_true", help="emit a JSON result instead of text"
    )
    create.set_defaults(func=_cmd_create)

    val = cog_sub.add_parser("validate", help="validate a COG")
    val.add_argument("file", help="raster path to validate")
    val.add_argument("--strict", action="store_true", help="treat warnings as errors")
    val.add_argument(
        "--json", action="store_true", help="emit a JSON validation result"
    )
    val.set_defaults(func=_cmd_validate)

    info = cog_sub.add_parser("info", help="print structured COG metadata")
    info.add_argument("file", help=_HELP_INSPECT_RASTER)
    info.set_defaults(func=_cmd_info)


def add_dataset_commands(sub: argparse._SubParsersAction) -> None:
    """Register the raster (`Dataset`) + COG commands on ``sub``.

    Args:
        sub: The top-level ``add_subparsers`` action from the main CLI parser.
    """
    # Everything registers under the `raster` group: `pyramids raster <verb>`. The old flat
    # spellings were removed outright — there is no deprecation alias.
    raster_sub = add_group(
        sub,
        "raster",
        "single-raster (Dataset) operations: inspect, reproject/clip/merge, bands, overviews, cog, io",
    )
    sub = raster_sub
    # Power-user primitives (internal tile/overview reads, low-level band/mask/geotransform
    # mechanics rarely run one-shot) collect under a single cross-cutting `raster advanced`.
    raster_advanced = add_group(
        sub, "advanced", "power-user primitives (internal reads, low-level mechanics)"
    )
    # `overview` is a noun-verb subgroup: `create` (build pyramids) + `recreate` (rebuild
    # existing ones), matching Dataset.create_overviews / Dataset.recreate_overviews.
    overview_group = add_group(
        sub, "overview", "build or rebuild a raster's image pyramids (overviews)"
    )
    _add_cog_commands(sub)

    raster_info = sub.add_parser("info", help="print raster metadata")
    raster_info.add_argument("file", help=_HELP_INSPECT_RASTER)
    raster_info.add_argument("--json", action="store_true", help=_HELP_JSON)
    raster_info.set_defaults(func=_cmd_raster_info)

    bounds = sub.add_parser("bounds", help="print the raster bounding box")
    bounds.add_argument("file", help=_HELP_INSPECT_RASTER)
    bounds.add_argument(
        "--crs", help="reproject the corners to this CRS (corner-based approximation)"
    )
    bounds.add_argument("--json", action="store_true", help=_HELP_JSON)
    bounds.set_defaults(func=_cmd_bounds)

    crop = sub.add_parser("crop", help="crop a raster by bbox or vector mask")
    crop.add_argument("input", help=_HELP_SRC_RASTER)
    crop.add_argument("output", help=_HELP_DST_RASTER)
    crop_how = crop.add_mutually_exclusive_group(required=True)
    crop_how.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("MINX", "MINY", "MAXX", "MAXY"),
        help="crop extent in the raster CRS",
    )
    crop_how.add_argument("--vector", help="vector file whose polygons crop the raster")
    crop.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    crop.set_defaults(func=_cmd_crop)

    # `clip` clamps and `crop` subsets, the rule the Python API and the mesh CLI follow
    # (#1854). The clamp goes through `analysis.clip` so a declared gap survives.
    clip = sub.add_parser("clip", help="clamp a raster's values to [lower, upper]")
    clip.add_argument("input", help=_HELP_SRC_RASTER)
    clip.add_argument("output", help=_HELP_DST_RASTER)
    clip.add_argument("--lower", type=float, default=None, help="minimum allowed value")
    clip.add_argument("--upper", type=float, default=None, help="maximum allowed value")
    clip.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    clip.set_defaults(func=_cmd_clip)

    reproject = sub.add_parser("reproject", help="reproject a raster to a target CRS")
    _add_raster_reproject_args(reproject)
    reproject.set_defaults(func=_cmd_reproject)

    warp = sub.add_parser("warp", help="deprecated alias of `reproject`")
    _add_raster_reproject_args(warp)
    warp.set_defaults(func=_cmd_warp)

    merge = sub.add_parser("merge", help="mosaic rasters into one file")
    merge.add_argument("inputs", nargs="+", help="source raster paths (two or more)")
    merge.add_argument("output", help=_HELP_DST_RASTER)
    merge.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("MINX", "MINY", "MAXX", "MAXY"),
        help="restrict the merge to this window, so only it is read",
    )
    merge.add_argument(
        "--bbox-crs",
        dest="bbox_crs",
        help="CRS of --bbox (default: the mosaic's own CRS)",
    )
    merge.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    merge.set_defaults(func=_cmd_merge)

    overview = overview_group.add_parser(
        "create", help="build a raster's image pyramids in place"
    )
    overview.add_argument("file", help="raster path to build overviews for")
    overview.add_argument(
        "--resampling",
        default="nearest",
        help="overview resampling: nearest (alias 'nearest neighbor'), average, "
        "gauss, cubic, mode, ...",
    )
    overview.add_argument(
        "--levels",
        nargs="+",
        type=int,
        help="power-of-two decimation levels (2, 4, 8, ... 2048); e.g. 2 4 8",
    )
    overview.set_defaults(func=_cmd_overview)

    sample = sub.add_parser("sample", help="read band values at points")
    sample.add_argument("file", help="raster path to sample")
    sample.add_argument(
        "--points", required=True, help="semicolon-separated 'x,y' pairs"
    )
    sample.add_argument("--json", action="store_true", help=_HELP_JSON)
    sample.set_defaults(func=_cmd_sample)

    convert = sub.add_parser("convert", help="re-save a raster in another format")
    convert.add_argument("input", help=_HELP_SRC_RASTER)
    convert.add_argument("output", help=_HELP_DST_RASTER)
    convert.add_argument(
        "--driver",
        help="catalog (geotiff) or GDAL (GTiff) driver name (default: from extension)",
    )
    convert.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    convert.set_defaults(func=_cmd_convert)

    subdataset = sub.add_parser(
        "subdataset", help="extract one subdataset of a container to a raster"
    )
    subdataset.add_argument("input", help="container raster path (NetCDF/HDF, …)")
    subdataset.add_argument(
        "key", help="0-based subdataset index (negatives allowed) or its full name"
    )
    subdataset.add_argument("output", help=_HELP_DST_RASTER)
    subdataset.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    subdataset.set_defaults(func=_cmd_subdataset)

    georeference = sub.add_parser(
        "georeference", help="warp a raster from ground-control points"
    )
    georeference.add_argument("input", help=_HELP_SRC_RASTER)
    georeference.add_argument("output", help=_HELP_DST_RASTER)
    georeference.add_argument(
        "--gcp",
        nargs=4,
        type=float,
        action="append",
        required=True,
        metavar=("PIXEL", "LINE", "X", "Y"),
        help="a ground-control point 'PIXEL LINE X Y'; repeat for each point",
    )
    georeference.add_argument(
        "--gcp-crs", required=True, help="CRS of the GCP map coordinates"
    )
    georeference.add_argument(
        "--transform",
        default="polynomial",
        choices=["polynomial", "tps"],
        help="transform fitted through the GCPs (default: polynomial)",
    )
    georeference.add_argument(
        "--order", type=int, default=1, help="polynomial order 1-3 (default: 1)"
    )
    georeference.add_argument("--to-crs", help="reproject the result to this CRS")
    georeference.add_argument(
        "--resampling", default=DEFAULT_RESAMPLING, help=_HELP_RESAMPLING
    )
    georeference.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    georeference.set_defaults(func=_cmd_georeference)

    orthorectify = sub.add_parser(
        "orthorectify", help="orthorectify a raster from its RPC sensor model"
    )
    orthorectify.add_argument("input", help=_HELP_SRC_RASTER)
    orthorectify.add_argument("output", help=_HELP_DST_RASTER)
    orthorectify.add_argument("--dem", help="elevation model raster path")
    orthorectify.add_argument(
        "--rpc-height",
        type=float,
        help="constant elevation (map units) to use when no --dem is given",
    )
    orthorectify.add_argument("--to-crs", help="reproject the result to this CRS")
    orthorectify.add_argument("--resampling", default="bilinear", help=_HELP_RESAMPLING)
    orthorectify.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    orthorectify.set_defaults(func=_cmd_orthorectify)

    edit_info = sub.add_parser(
        "edit-info", help="edit a raster's CRS / nodata / tags in place"
    )
    edit_info.add_argument("input", help="raster path to edit in place")
    edit_info.add_argument("--crs", help="set the CRS (EPSG code, WKT, PROJ4)")
    edit_info.add_argument(
        "--nodata",
        help="set the no-data value; 'none'/'unset' removes it, 'nan' sets NaN",
    )
    edit_info.add_argument(
        "--tag",
        action="append",
        metavar="KEY=VALUE",
        help="set a metadata tag; repeat for each tag",
    )
    edit_info.set_defaults(func=_cmd_edit_info)

    blocks = raster_advanced.add_parser(
        "blocks", help="list a raster's native block (tile) windows"
    )
    blocks.add_argument("file", help=_HELP_INSPECT_RASTER)
    blocks.add_argument(
        "--band",
        type=int,
        default=0,
        help="0-based band whose native blocking to report (default 0)",
    )
    blocks.add_argument("--json", action="store_true", help=_HELP_JSON)
    blocks.set_defaults(func=_cmd_blocks)

    calc = sub.add_parser("calc", help="evaluate a band expression into a new raster")
    calc.add_argument(
        "expr",
        help="expression over inputs A, B, ... e.g. '(A - B) / (A + B)'",
    )
    calc.add_argument(
        "operands",
        nargs="+",
        help="one or more input rasters followed by the output path",
    )
    calc.add_argument("--dtype", help="output numpy dtype (e.g. float32)")
    calc.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    calc.set_defaults(func=_cmd_calc)

    shapes = sub.add_parser(
        "shapes", help="vectorize a raster to a vector file (one feature per cell)"
    )
    shapes.add_argument("input", help=_HELP_SRC_RASTER)
    shapes.add_argument("output", help="destination vector path")
    shapes.add_argument(
        "--geometry",
        choices=["polygon", "point"],
        default="polygon",
        help="per-cell geometry to emit (default: polygon)",
    )
    shapes.add_argument(
        "--driver", default="geojson", help="OGR vector driver (default: geojson)"
    )
    shapes.add_argument(
        "--allow-large",
        action="store_true",
        help="proceed even when the raster has more than ~4M cells "
        "(one feature per cell can exhaust memory)",
    )
    shapes.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    shapes.set_defaults(func=_cmd_shapes)

    rasterize = sub.add_parser("rasterize", help="burn a vector into a new raster")
    rasterize.add_argument("input", help="source vector path")
    rasterize.add_argument("output", help=_HELP_DST_RASTER)
    rasterize.add_argument(
        "--cell-size",
        type=float,
        help="output cell size (required unless --like; ignored when --like is given)",
    )
    rasterize.add_argument(
        "--like", help="template raster whose grid/CRS the output adopts"
    )
    rasterize.add_argument(
        "--column", help="attribute column to burn (default: all non-geometry columns)"
    )
    rasterize.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    rasterize.set_defaults(func=_cmd_rasterize)

    render = sub.add_parser("render", help="save a quick-look PNG of a raster")
    render.add_argument("file", help=_HELP_INSPECT_RASTER)
    render.add_argument("output", help="destination image path (e.g. out.png)")
    render.add_argument(
        "--band", type=int, default=None, help="band index to render (default: auto)"
    )
    render.add_argument("--title", help="plot title")
    render.add_argument(
        "--dpi", type=int, default=150, help="output DPI (default: 150)"
    )
    render.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)
    render.set_defaults(func=_cmd_render)

    # Imported here, not at module top, to break the import cycle: these sibling
    # sub-modules import shared helpers/constants back from pyramids.cli_dataset.
    from pyramids.cli_dataset_analysis import add_dataset_analysis_commands
    from pyramids.cli_dataset_bands import add_dataset_bands_commands
    from pyramids.cli_dataset_export import add_dataset_export_commands
    from pyramids.cli_dataset_inspect import add_dataset_inspect_commands
    from pyramids.cli_dataset_overviews import add_dataset_overviews_commands
    from pyramids.cli_dataset_plot import add_dataset_plot_commands
    from pyramids.cli_dataset_read import add_dataset_read_commands
    from pyramids.cli_dataset_spatial import add_dataset_spatial_commands

    add_dataset_read_commands(sub)
    add_dataset_inspect_commands(sub, raster_advanced)
    add_dataset_bands_commands(sub, raster_advanced)
    add_dataset_spatial_commands(sub, raster_advanced)
    add_dataset_analysis_commands(sub)
    add_dataset_overviews_commands(sub, raster_advanced, overview_group)
    add_dataset_export_commands(
        add_group(sub, "export", "write a raster to a file or format")
    )
    add_dataset_plot_commands(sub)
