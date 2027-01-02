"""Collection / datacube CLI command group — ``pyramids collection …`` (M-5, #1469).

Thin 1:1 wrappers over :class:`pyramids.dataset.collection.DatasetCollection`:
summarise a temporal stack of co-registered rasters, write time reductions, merge
the stack into one mosaic, reproject / crop / align every timestep, export the cube
to files / COGs / NetCDFBase / Zarr / kerchunk, and build a cube from a remote STAC
source (``collection import point`` / ``collection import stac``).

Every operating verb opens the stack through :func:`_open_collection`, which supports
three offline sources via ``--source``: ``files`` (default — a glob or directory handed
to :meth:`DatasetCollection.from_files`), ``zarr`` (a store opened with
:meth:`~DatasetCollection.from_zarr`), and ``archive`` (a zip/tar opened with
:meth:`~DatasetCollection.from_archive`). The ``import`` subgroup instead *constructs*
a cube from a remote STAC source and writes it to NetCDF: ``point`` wraps the
point-centred :meth:`~DatasetCollection.from_point` (needs the ``[stac]`` extra and a
live endpoint), and ``stac`` wraps :meth:`~DatasetCollection.from_stac` over a saved
ItemCollection JSON (the shell-expressible subset of its options — callables and the
alignment/fusion/read option objects stay Python-only).

No business logic lives here: each handler marshals arguments and forwards to an
existing library call, returns an ``int`` exit code, and reports expected user
errors as a one-line message through :func:`pyramids.cli.main`.
"""

from __future__ import annotations

import argparse
import glob as _glob
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np

from pyramids._cli_groups import SuggestingArgumentParser, add_group
from pyramids._cli_shared import (
    HELP_DST_NETCDF,
    HELP_DST_RASTER,
    HELP_JSON,
    HELP_MAX_GAP,
    HELP_OVERWRITE,
    HELP_PERIOD_DAYS,
    HELP_RESAMPLING,
    HELP_SIGNIFICANCE,
    ProgressReporter,
    emit,
    force_agg_backend,
    info_print,
    json_safe,
    map_lookup_errors,
    needs_lazy_backend,
    refuse_existing,
    refuse_non_empty_dir,
    validate_index_pattern,
)
from pyramids.base._reductions import COUNTING_REDUCERS, REDUCERS
from pyramids.base._resampling import (
    DEFAULT_RESAMPLING,
)
from pyramids.base._timeseries import (
    DEFAULT_HARMONIC_PERIOD,
    DEFAULT_MANN_KENDALL_ALPHA,
)
from pyramids.base.crs import crs_spec
from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.dataset.collection import DatasetCollection

_REDUCERS = ("mean", "sum", "min", "max", "std", "var")

# The full resample op vocabulary: the six associative reducers plus the richer
# holistic / trend reductions that only resample exposes.
_TIME_OPS = (
    "mean",
    "sum",
    "min",
    "max",
    "std",
    "var",
    "median",
    "quantile",
    "percentile",
    "mode",
    "trend",
    "sens_slope",
)

# Overlap-resolution rules accepted by DatasetCollection.merge / merge_rasters.
_MERGE_METHODS = ("first", "last", "min", "max", "sum", "count", "mean")
_HELP_DST_DIR = "destination directory (one file per timestep)"
_HELP_TIMES = (
    "comma-separated timestamps, one per timestep (default: the stack's own time axis)"
)
# A quantile needs a level, which the command has no flag for.
_ROLLING_STATISTICS = sorted((REDUCERS.keys() | COUNTING_REDUCERS) - {"quantile"})
_HELP_TIME_OP = "reduction to apply (mean, sum, min, max, std, median, ...)"
_HELP_SKIPNA_C = "propagate NaN instead of ignoring it within the reduction"

_HELP_SOURCE_PATH = (
    "glob (quote it) or directory of co-registered rasters; with --source zarr it "
    "is a Zarr store path, and with --source archive a zip/tar path"
)


def _open_collection(
    args: argparse.Namespace, *, same_grid: bool = False
) -> DatasetCollection:
    """Open a `DatasetCollection` from the source named by `args`.

    The `--source` option selects the opener: `files` (the default — the
    positional `glob` is a glob or directory of co-registered rasters), `zarr`
    (the positional is a Zarr store), or `archive` (the positional is a zip/tar
    whose members matching `--member-glob` are read).

    Args:
        args: Parsed args carrying `glob` and, optionally, `source` /
            `member_glob`.
        same_grid: Refuse rasters that are not all on one grid. For a verb that
            combines the same cell of every raster, such as `reduce`, a file from
            another tile or CRS is added to the rest without an error and the
            result keeps the grid of the first one (#2194). It reads the header of
            every file, not its cells. A Zarr store is not checked, because it is
            already one cube.

    Returns:
        DatasetCollection: The assembled stack.

    Raises:
        ValueError: `--source files` and the pattern matched no rasters.
        pyramids.base._errors.AlignmentError: `same_grid` is set and a raster does
            not share the first one's shape, dtype, geotransform or CRS.
    """
    source = getattr(args, "source", "files")
    pattern = args.glob
    if source == "zarr":
        with needs_lazy_backend():
            coll = DatasetCollection.from_zarr(pattern)
    elif source == "archive":
        coll = DatasetCollection.from_archive(
            pattern,
            member_glob=getattr(args, "member_glob", "*"),
            validate=same_grid,
        )
    else:
        paths = sorted(_glob.glob(pattern, recursive=True))
        if not paths:
            raise ValueError(f"no rasters matched {pattern!r}")
        coll = DatasetCollection.from_files(
            paths,
            date_format=getattr(args, "date_format", None),
            validate=same_grid,
        )
    return coll


def _shares_one_grid(args: argparse.Namespace, coll: DatasetCollection) -> bool | None:
    """Whether every raster of the stack is on the grid of the first one.

    Only the grid is compared, as by `pyramids raster advanced same-grid`. The verbs that
    combine cells also refuse another number of bands and another data type.

    Args:
        args: Parsed args carrying, optionally, `source`.
        coll: The stack that they opened.

    Returns:
        bool | None: `True` when every other raster is on the grid of the first one, `False`
            when one is not, and `None` for a Zarr store, which is already one cube.
    """
    shares: bool | None = None
    if getattr(args, "source", "files") != "zarr":
        shares = True
        for path in (coll.files or [])[1:]:
            with Dataset.read_file(path) as raster:
                shares = coll.base.spatial.same_grid(raster)
            if not shares:
                break
    return shares


def _resolve_times(args: argparse.Namespace, coll: DatasetCollection) -> Any:
    """Return the per-timestep timestamps for :meth:`resample`.

    Prefers an explicit ``--times`` (a comma-separated list, one entry per
    timestep); otherwise falls back to the stack's own parsed time axis. Length
    and parseability are validated downstream by :meth:`resample`.

    Args:
        args: Parsed args carrying ``times``.
        coll: The opened stack (its :attr:`~DatasetCollection.time` is the
            fallback).

    Returns:
        Any: A list of timestamp tokens, or the collection's time axis.

    Raises:
        ValueError: No ``--times`` was given and the stack carries no time axis.
    """
    if args.times:
        resolved: Any = [
            token.strip() for token in args.times.split(",") if token.strip()
        ]
    elif coll.time is not None:
        resolved = list(coll.time)
    else:
        raise ValueError(
            "the stack carries no time axis; pass --times t0,t1,... (one timestamp "
            "per timestep, e.g. --times 2022-01-01,2022-01-02,2022-01-03)"
        )
    return resolved


def _cmd_collection_info(args: argparse.Namespace) -> int:
    """Handle `pyramids collection info` — summarise a temporal raster stack.

    `epsg`, `cell_size`, `rows` and `columns` are those of the first raster. `same_grid`
    says whether the others are on its grid, and is `None` for a Zarr store; a mixed stack
    is reported rather than refused, because naming it is what the command is for.

    Args:
        args: Parsed args with `glob`, `source`, `member_glob`, `json`.

    Returns:
        int: `0` on success.
    """
    coll = _open_collection(args)
    base = coll.base
    time_axis: Any = coll.time
    payload = {
        "rasters": int(coll.time_length),
        "epsg": base.epsg,
        "cell_size": json_safe(float(base.cell_size)),
        "rows": base.rows,
        "columns": base.columns,
        "same_grid": _shares_one_grid(args, coll),
        "time": None if time_axis is None else [str(value) for value in time_axis],
    }
    if args.json:
        emit(args, payload)
    else:
        for key, value in payload.items():
            print(f"{key}: {value}")
    return 0


def _cmd_collection_stats(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection reduce`` — write a time reduction as a raster.

    Args:
        args: Parsed args with ``glob``, ``output``, ``reduce``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    coll = _open_collection(args, same_grid=True)
    # The reducers return an ndarray on the stack's shared grid; re-attach the
    # base raster's georeferencing so the result is writable (shape is already
    # (bands, rows, cols), the layout from_array expects).
    array = getattr(coll, args.reduce)(skipna=True)
    base = coll.base
    # crs_spec (not `base.epsg or base.crs`): the `or` idiom prefers an EPSG code
    # even when pyproj cannot resolve it (#943) and leaks an empty CRS string as
    # "Invalid projection: ''"; crs_spec falls back to WKT (M2). Carry the base
    # no-data so skipna-NaN gaps stay flagged rather than taking from_array's
    # -9999 default that no cell matches (L2).
    Dataset.from_array(
        array,
        no_data_value=base.no_data_value[0],
        geo_ref=GeoReference(geo=base.geotransform, epsg=crs_spec(base.epsg, base.crs)),
    ).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_resample(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection resample`` — calendar-frequency time reduction.

    Buckets the timesteps by the ``--freq`` pandas offset alias, reduces each
    window with ``--op`` (:meth:`DatasetCollection.resample`), and writes one
    raster per window into the output directory.

    Args:
        args: Parsed args with ``glob`` / source options, ``output``, ``freq``,
            ``op``, ``q``, ``skipna``, ``times``, ``pattern``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_non_empty_dir(args.output, args.overwrite)
    # Validate --pattern before opening/reducing anything (only {i} is bound here).
    validate_index_pattern(args.pattern)
    coll = _open_collection(args, same_grid=True)
    times = _resolve_times(args, coll)
    windows = coll.resample(
        times, freq=args.freq, op=args.op, skipna=args.skipna, q=args.q
    )
    os.makedirs(args.output, exist_ok=True)
    total = len(windows) if hasattr(windows, "__len__") else None
    with ProgressReporter(args, total, label="windows") as progress:
        for index, (label, dataset) in enumerate(windows):
            path = os.path.join(args.output, args.pattern.format(i=index))
            dataset.io.to_file(path)
            # The progress bar (stderr) replaces the per-window log only when they would
            # collide on one interactive terminal — i.e. progress is drawing AND stdout is
            # itself a tty. When stdout is redirected to a file/pipe, keep the log so the
            # machine-capturable output is not lost.
            if not (progress.enabled and sys.stdout.isatty()):
                info_print(args, f"window {index} ({label}) -> {path}")
            progress.advance()
    return 0


def _cmd_collection_merge(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection merge`` — mosaic every timestep into one raster.

    Args:
        args: Parsed args with ``glob`` / source options, ``output``, ``method``,
            ``nodata``, ``bbox``, ``bbox_crs``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    coll = _open_collection(args)
    kwargs: dict[str, Any] = {"method": args.method}
    if args.nodata is not None:
        kwargs["no_data_value"] = args.nodata
    if args.bbox is not None:
        kwargs["bbox"] = tuple(args.bbox)
        kwargs["bbox_crs"] = args.bbox_crs
    coll.merge(args.output, **kwargs)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_to_file(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection export file`` — write every timestep to a directory.

    Args:
        args: Parsed args with ``glob`` / source options, ``output``, ``driver``,
            ``band``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_non_empty_dir(args.output, args.overwrite)
    coll = _open_collection(args)
    coll.to_file(args.output, driver=args.driver, band=args.band)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_to_cog(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection export cog`` — write each timestep as its own COG.

    Args:
        args: Parsed args with ``glob`` / source options, ``output``, ``pattern``,
            ``name``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    # Refuse a non-empty output dir up front for parity with the other collection
    # writers (to_file still owns per-file overwrite semantics below).
    refuse_non_empty_dir(args.output, args.overwrite)
    # Validate --pattern up front: to_file formats it with {name}/{i}, so an unknown
    # placeholder or a missing {i} would otherwise collide/leak mid-loop.
    validate_index_pattern(args.pattern, name=args.name)
    coll = _open_collection(args)
    # COG targets must end in .tif/.tiff, which the default pattern does.
    written = coll.to_file(
        args.output,
        driver="cog",
        pattern=args.pattern,
        name=args.name,
        overwrite=args.overwrite,
    )
    info_print(args, f"wrote {len(written)} COG(s) to {args.output}")
    return 0


def _cmd_collection_to_netcdf(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection export netcdf`` — write the (T,B,R,C) cube to NetCDF.

    Args:
        args: Parsed args with ``glob`` / source options, ``output``, ``time_dim``,
            ``var_per_band``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    coll = _open_collection(args, same_grid=True)
    coll.to_netcdf(args.output, time_dim=args.time_dim, var_per_band=args.var_per_band)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_to_zarr(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection export zarr`` — write the (T,B,R,C) cube to a Zarr store.

    Args:
        args: Parsed args with ``glob`` / source options, ``output``, ``mode``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    coll = _open_collection(args, same_grid=True)
    with needs_lazy_backend():
        coll.to_zarr(args.output, mode=args.mode)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_to_kerchunk(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection export kerchunk`` — write a kerchunk reference JSON.

    Builds a single kerchunk reference over the stack's source files
    (:meth:`DatasetCollection.to_kerchunk`); the sources must be NetCDF/HDF5.

    Args:
        args: Parsed args with ``glob`` / source options, ``output``,
            ``concat_dim``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    coll = _open_collection(args)
    with needs_lazy_backend():
        coll.to_kerchunk(args.output, concat_dim=args.concat_dim)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_reproject(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection reproject`` — reproject every timestep.

    Args:
        args: Parsed args with ``glob`` / source options, ``output``, ``crs``,
            ``resampling``, ``maintain_alignment``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_non_empty_dir(args.output, args.overwrite)
    coll = _open_collection(args)
    # Eager collection (opened from files), so to_crs returns a DatasetCollection,
    # never the lazy Delayed / in-place None the union type also allows.
    reprojected = cast(
        DatasetCollection,
        coll.to_crs(
            args.crs,
            method=args.resampling,
            maintain_alignment=args.maintain_alignment,
        ),
    )
    reprojected.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_crop(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection crop`` — crop every timestep to a mask or bbox.

    Args:
        args: Parsed args with ``glob`` / source options, ``output``, ``mask``,
            ``bbox``, ``epsg``, ``touch``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_non_empty_dir(args.output, args.overwrite)
    coll = _open_collection(args)
    mask = Dataset.read_file(args.mask) if args.mask else None
    cropped = cast(
        DatasetCollection,
        coll.crop(
            mask=mask,
            touch=args.touch,
            bbox=tuple(args.bbox) if args.bbox else None,
            epsg=args.epsg,
        ),
    )
    cropped.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_clip(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection clip`` — clamp every timestep's values.

    Routed through ``DatasetCollection.clip``, so each timestep runs the per-raster
    clamp and a declared gap is preserved rather than lifted to the lower bound
    (#1851, #1854).

    Args:
        args: Parsed args with ``glob`` / source options, ``output``, ``lower``,
            ``upper``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_non_empty_dir(args.output, args.overwrite)
    coll = _open_collection(args)
    clamped = cast(
        DatasetCollection,
        coll.clip(min=args.lower, max=args.upper, bound_names=("--lower", "--upper")),
    )
    clamped.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_align(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection align`` — align every timestep to a reference.

    Args:
        args: Parsed args with ``glob`` / source options, ``output``,
            ``reference``, ``resampling``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_non_empty_dir(args.output, args.overwrite)
    coll = _open_collection(args)
    reference = Dataset.read_file(args.reference)
    aligned = cast(DatasetCollection, coll.align(reference, method=args.resampling))
    aligned.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _split_assets(raw: str) -> str | list[str]:
    """Parse a comma-separated asset/band spec into one key or a band-axis sequence.

    Args:
        raw: The raw ``--bands`` / ``--asset`` value.

    Returns:
        str | list[str]: A single key for a one-asset stack, or the list for a band axis.

    Raises:
        ValueError: ``raw`` holds no non-empty key (e.g. ``","`` or whitespace only).
    """
    parts = [piece.strip() for piece in raw.split(",") if piece.strip()]
    if not parts:
        raise ValueError(f"no asset/band key found in {raw!r}")
    return parts[0] if len(parts) == 1 else parts


def _load_stac_items(path: str) -> Any:
    """Load a saved STAC ItemCollection / item-list JSON into items for ``from_stac``.

    Accepts a STAC ``ItemCollection`` / GeoJSON ``FeatureCollection`` (the items are its
    ``features``), a bare JSON list of item objects, or a single GeoJSON ``Feature`` (wrapped into
    a one-item list). ``from_stac`` is duck-typed and reads the raw dicts directly, so pystac is
    not needed to parse them.

    Args:
        path: Path to the JSON file.

    Returns:
        Any: The list of STAC item dicts.

    Raises:
        ValueError: The JSON is none of the accepted shapes (ItemCollection, item list, Feature).
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        items: Any = data
    elif isinstance(data, dict) and isinstance(data.get("features"), list):
        items = data["features"]
    elif isinstance(data, dict) and data.get("type") == "Feature":
        items = [data]
    else:
        raise ValueError(
            f"{path!r} is not a STAC ItemCollection, a single Feature, or a list of items."
        )
    return items


def _cmd_collection_from_point(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection import point`` — build a point-centred STAC cube.

    Searches ``--collection`` over a square AOI centred on ``(--lat, --lon)`` and stacks the
    ``--bands`` onto the point's local-UTM grid (:meth:`DatasetCollection.from_point`), writing
    the cube to a NetCDF file. Needs the ``[stac]`` extra and a live STAC endpoint.

    Args:
        args: Parsed args with ``lat``, ``lon``, ``collection``, ``bands``, ``start``, ``end``,
            ``edge_size``, ``resolution``, ``units``, ``stac``, ``query``, ``align``, ``output``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    with map_lookup_errors():
        coll = DatasetCollection.from_point(
            args.lat,
            args.lon,
            collection=args.collection,
            bands=_split_assets(args.bands),
            start_date=args.start,
            end_date=args.end,
            edge_size=args.edge_size,
            resolution=args.resolution,
            units=args.units,
            stac=args.stac,
            query=json.loads(args.query) if args.query else None,
            align=args.align,
        )
    coll.to_netcdf(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_from_stac(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection import stac`` — build a cube from saved STAC items.

    Reads a STAC ItemCollection JSON (or a bare item list) from ``items``, stacks the ``--asset``
    key(s) across its items (:meth:`DatasetCollection.from_stac`), and writes the cube to a
    NetCDF file. Reading the asset hrefs still needs network access to wherever they point.

    Args:
        args: Parsed args with ``items``, ``output``, ``asset``, ``bbox``, ``max_items``,
            ``groupby``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    with map_lookup_errors():
        coll = DatasetCollection.from_stac(
            _load_stac_items(args.items),
            _split_assets(args.asset),
            bbox=tuple(args.bbox) if args.bbox else None,
            max_items=args.max_items,
            groupby=args.groupby,
        )
    coll.to_netcdf(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _write_raster(
    args: argparse.Namespace, build: Callable[[DatasetCollection], Any]
) -> int:
    """Open the stack, build a single-raster result, and write it to `args.output`.

    The stack has to be on one grid, since every result built here combines the same cell
    of each raster.

    Args:
        args: Parsed args carrying the open options, `output` and `overwrite`.
        build: A callable mapping the opened stack to a `Dataset`.

    Returns:
        int: `0` on success.

    Raises:
        pyramids.base._errors.AlignmentError: A raster is not on the grid of the first one.
    """
    refuse_existing(args.output, args.overwrite)
    result = build(_open_collection(args, same_grid=True))
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _write_stack(
    args: argparse.Namespace, build: Callable[[DatasetCollection], Any]
) -> int:
    """Open the stack, build a per-timestep collection result, and write it to a directory.

    The stack has to be on one grid, as for `_write_raster`.

    Args:
        args: Parsed args carrying the open options, `output`, `driver` and
            `overwrite`.
        build: A callable mapping the opened stack to a `DatasetCollection`.

    Returns:
        int: `0` on success.

    Raises:
        pyramids.base._errors.AlignmentError: A raster is not on the grid of the first one.
    """
    refuse_non_empty_dir(args.output, args.overwrite)
    result = build(_open_collection(args, same_grid=True))
    result.to_file(args.output, driver=args.driver)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_mann_kendall(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics mann-kendall` — per-pixel trend test."""
    return _write_raster(
        args,
        lambda c: c.mann_kendall(_resolve_times(args, c), alpha=args.alpha),
    )


def _cmd_collection_harmonic(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics harmonic` — seasonal decomposition."""
    return _write_raster(
        args,
        lambda c: c.harmonic(
            _resolve_times(args, c), n_harmonics=args.n_harmonics, period=args.period
        ),
    )


def _cmd_collection_anomaly(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics anomaly` — climatological departure."""
    return _write_stack(
        args,
        lambda c: c.anomaly(
            _resolve_times(args, c), climatology=args.climatology, z=args.z
        ),
    )


def _cmd_collection_polyfit(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics polyfit` — per-pixel polynomial trend."""
    return _write_raster(args, lambda c: c.polyfit(_resolve_times(args, c), args.deg))


def _cmd_collection_rank(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics rank` — rank each pixel over time."""
    return _write_stack(args, lambda c: c.rank(pct=args.pct))


def _cmd_collection_diff(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics diff` — n-th discrete difference."""
    return _write_stack(args, lambda c: c.diff(args.n))


def _cmd_collection_cumsum(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics cumsum` — running sum over time."""
    return _write_stack(args, lambda c: c.cumsum(skipna=args.skipna))


def _cmd_collection_cumprod(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics cumprod` — running product over time."""
    return _write_stack(args, lambda c: c.cumprod(skipna=args.skipna))


def _cmd_collection_ffill(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics ffill` — forward-fill gaps over time."""
    return _write_stack(args, lambda c: c.ffill(limit=args.limit))


def _cmd_collection_bfill(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics bfill` — back-fill gaps over time."""
    return _write_stack(args, lambda c: c.bfill(limit=args.limit))


def _cmd_collection_interpolate_na(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics interpolate-na` — fill gaps over time."""
    return _write_stack(
        args,
        lambda c: c.interpolate_na(
            _resolve_times(args, c), method=args.method, limit=args.limit
        ),
    )


def _cmd_collection_rolling(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics rolling` — moving-window reduction.

    Args:
        args: Parsed args with the open options, `output`, `window`, `how`, `center`,
            `min_periods`, `driver` and `overwrite`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: `--how` is not a statistic this command can compute.
    """
    if args.how not in _ROLLING_STATISTICS:
        raise ValueError(
            f"--how must be one of {_ROLLING_STATISTICS}, got {args.how!r}"
        )
    return _write_stack(
        args,
        lambda c: c.rolling(
            args.window, args.how, center=args.center, min_periods=args.min_periods
        ),
    )


def _cmd_collection_rolling_exp(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics rolling-exp` — EW moving reduction."""
    return _write_stack(args, lambda c: c.rolling_exp(args.alpha, args.how))


def _cmd_collection_differentiate(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics differentiate` — derivative over time."""
    return _write_stack(args, lambda c: c.differentiate(_resolve_times(args, c)))


def _cmd_collection_integrate(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics integrate` — integral over time."""
    return _write_raster(args, lambda c: c.integrate(_resolve_times(args, c)))


def _cmd_collection_cumulative_integrate(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics cumulative-integrate` — running integral."""
    return _write_stack(args, lambda c: c.cumulative_integrate(_resolve_times(args, c)))


def _coerce_time_tokens(tokens: Any) -> Any:
    """Coerce raw time tokens to the types `DatasetCollection.interp` interpolates on.

    `interp` interpolates on a numeric scale, so a list of numbers is used as floats and
    anything else (date strings, an existing datetime axis) as `datetime64`.

    Args:
        tokens: A sequence of time tokens (strings, numbers, or datetime values).

    Returns:
        Any: A list of floats, or a list of `numpy.datetime64` values.
    """
    try:
        return [float(token) for token in tokens]
    except (TypeError, ValueError):
        return list(np.asarray(list(tokens), dtype="datetime64"))


def _cmd_collection_interp(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics interp` — interpolate onto new times."""
    new_times = _coerce_time_tokens(
        [t.strip() for t in args.new_times.split(",") if t.strip()]
    )
    return _write_stack(
        args,
        lambda c: c.interp(_coerce_time_tokens(_resolve_times(args, c)), new_times),
    )


def _cmd_collection_shift(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics shift` — shift timesteps by `--periods`."""
    return _write_stack(
        args, lambda c: c.shift(args.periods, fill_value=args.fill_value)
    )


def _cmd_collection_weighted(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics weighted` — weighted reduction over time."""
    weights = [float(w) for w in args.weights.split(",") if w.strip()]
    return _write_raster(args, lambda c: c.weighted(weights, args.how))


def _cmd_collection_pad(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics pad` — pad the time axis with a constant."""
    return _write_stack(
        args,
        lambda c: c.pad(args.before, args.after, constant_values=args.constant_values),
    )


def _cmd_collection_dropna(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics dropna` — drop timesteps that hold gaps."""
    return _write_stack(args, lambda c: c.dropna(how=args.how))


def _cmd_collection_argmax(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics argmax` — index of the maximum over time."""
    return _write_raster(args, lambda c: c.argmax())


def _cmd_collection_argmin(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics argmin` — index of the minimum over time."""
    return _write_raster(args, lambda c: c.argmin())


def _cmd_collection_idxmax(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics idxmax` — time of the maximum per pixel."""
    return _write_raster(args, lambda c: c.idxmax(_resolve_times(args, c)))


def _cmd_collection_idxmin(args: argparse.Namespace) -> int:
    """Handle `pyramids collection analytics idxmin` — time of the minimum per pixel."""
    return _write_raster(args, lambda c: c.idxmin(_resolve_times(args, c)))


def _add_open_args(parser: argparse.ArgumentParser) -> None:
    """Add the shared stack-open arguments (positional source + ``--source``).

    Args:
        parser: The subcommand parser to extend.
    """
    parser.add_argument("glob", help=_HELP_SOURCE_PATH)
    parser.add_argument(
        "--source",
        choices=("files", "zarr", "archive"),
        default="files",
        help="how to open the stack: 'files' (default, glob/dir), 'zarr' store, "
        "or 'archive' (zip/tar)",
    )
    parser.add_argument(
        "--member-glob",
        dest="member_glob",
        default="*",
        help="with --source archive: glob selecting members inside the archive",
    )
    parser.add_argument(
        "--date-format",
        dest="date_format",
        default=None,
        help="with --source files: strptime format to parse each file's timestamp "
        "from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis",
    )


def _add_info(csub: argparse._SubParsersAction) -> None:
    """Register the ``info`` command."""
    c_info = csub.add_parser("info", help="summarize a raster stack")
    _add_open_args(c_info)
    c_info.add_argument("--json", action="store_true", help=HELP_JSON)
    c_info.set_defaults(func=_cmd_collection_info)


def _add_stats(csub: argparse._SubParsersAction) -> None:
    """Register the ``stats`` command (the six associative reducers)."""
    c_stats = csub.add_parser("reduce", help="write a time reduction of a stack")
    _add_open_args(c_stats)
    c_stats.add_argument("output", help=HELP_DST_RASTER)
    c_stats.add_argument(
        "--reduce", required=True, choices=_REDUCERS, help="time-reduction function"
    )
    c_stats.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c_stats.set_defaults(func=_cmd_collection_stats)


def _add_resample(csub: argparse._SubParsersAction) -> None:
    """Register the ``resample`` command (calendar-frequency time resampling)."""
    c = csub.add_parser(
        "resample", help="calendar-frequency time reduction (one raster per window)"
    )
    _add_open_args(c)
    c.add_argument("output", help="destination directory (one raster per window)")
    c.add_argument(
        "--freq", required=True, help="pandas offset alias, e.g. 1MS, 7D, 6h"
    )
    c.add_argument(
        "--op", default="mean", choices=_TIME_OPS, help="reduction operation"
    )
    c.add_argument(
        "--q",
        type=float,
        default=None,
        help="level for --op percentile (0<q<=100) / quantile (0<q<=1)",
    )
    c.add_argument(
        "--no-skipna",
        dest="skipna",
        action="store_false",
        help="propagate NaN instead of ignoring it within each window",
    )
    c.add_argument(
        "--times",
        default=None,
        help="comma-separated timestamps, one per timestep (default: the stack's "
        "own time axis)",
    )
    c.add_argument(
        "--pattern",
        default="window_{i:04d}.tif",
        help="per-window filename template with an {i} index placeholder",
    )
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_resample, skipna=True)


def _add_merge(csub: argparse._SubParsersAction) -> None:
    """Register the ``merge`` command (mosaic every timestep into one raster)."""
    c = csub.add_parser("merge", help="mosaic every timestep into one raster")
    _add_open_args(c)
    c.add_argument("output", help=HELP_DST_RASTER)
    c.add_argument(
        "--method",
        default="last",
        choices=_MERGE_METHODS,
        help="overlap-resolution rule (default: last)",
    )
    c.add_argument(
        "--nodata",
        type=float,
        default=None,
        help="no-data value for the mosaic (default: inherit from the timesteps)",
    )
    c.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("MINX", "MINY", "MAXX", "MAXY"),
        help="restrict the mosaic to this window",
    )
    c.add_argument(
        "--bbox-crs",
        dest="bbox_crs",
        default=None,
        help="CRS of --bbox (default: the mosaic's own CRS)",
    )
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_merge)


def _add_to_file(csub: argparse._SubParsersAction) -> None:
    """Register the ``to-file`` command (write every timestep to a directory)."""
    c = csub.add_parser("file", help="write every timestep to a directory")
    _add_open_args(c)
    c.add_argument("output", help=_HELP_DST_DIR)
    c.add_argument(
        "--driver",
        default="geotiff",
        help="output driver / catalog key (default: geotiff)",
    )
    c.add_argument(
        "--band",
        type=int,
        default=0,
        help="band to write for single-band drivers (ignored by GeoTIFF)",
    )
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_to_file)


def _add_to_cog(csub: argparse._SubParsersAction) -> None:
    """Register the ``to-cog`` command (each timestep -> its own COG)."""
    c = csub.add_parser("cog", help="write each timestep as its own COG")
    _add_open_args(c)
    c.add_argument("output", help="destination directory (one COG per timestep)")
    c.add_argument(
        "--pattern",
        default="{name}_{i:04d}.tif",
        help="per-slice filename template with {name} and {i} placeholders; "
        "must end in .tif/.tiff (a COG is a GeoTIFF)",
    )
    c.add_argument(
        "--name", default="slice", help="replacement for the {name} placeholder"
    )
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_to_cog)


def _add_to_netcdf(csub: argparse._SubParsersAction) -> None:
    """Register the ``to-netcdf`` command (write the (T,B,R,C) cube to NetCDF)."""
    c = csub.add_parser("netcdf", help="write the (T,B,R,C) cube to a NetCDF file")
    _add_open_args(c)
    c.add_argument("output", help=HELP_DST_NETCDF)
    c.add_argument(
        "--time-dim", dest="time_dim", default="time", help="name of the time dimension"
    )
    c.add_argument(
        "--no-var-per-band",
        dest="var_per_band",
        action="store_false",
        help="write one variable for all bands instead of one variable per band",
    )
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_to_netcdf, var_per_band=True)


def _add_to_zarr(csub: argparse._SubParsersAction) -> None:
    """Register the ``to-zarr`` command (write the (T,B,R,C) cube to a Zarr store)."""
    c = csub.add_parser("zarr", help="write the (T,B,R,C) cube to a Zarr store")
    _add_open_args(c)
    c.add_argument("output", help="destination Zarr store path")
    c.add_argument("--mode", default="w", help="Zarr write mode (default: w)")
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_to_zarr)


def _add_to_kerchunk(csub: argparse._SubParsersAction) -> None:
    """Register the ``to-kerchunk`` command (write a kerchunk reference JSON)."""
    c = csub.add_parser(
        "kerchunk", help="write a kerchunk reference JSON (NetCDF/HDF5 sources)"
    )
    _add_open_args(c)
    c.add_argument("output", help="destination kerchunk reference JSON path")
    c.add_argument(
        "--concat-dim",
        dest="concat_dim",
        default="time",
        help="name of the concatenation dimension (default: time)",
    )
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_to_kerchunk)


def _add_reproject(csub: argparse._SubParsersAction) -> None:
    """Register the ``reproject`` command (reproject every timestep)."""
    c = csub.add_parser("reproject", help="reproject every timestep to a target CRS")
    _add_open_args(c)
    c.add_argument("output", help=_HELP_DST_DIR)
    c.add_argument("--crs", required=True, help="target CRS (EPSG code, WKT, PROJ4)")
    c.add_argument("--resampling", default=DEFAULT_RESAMPLING, help=HELP_RESAMPLING)
    c.add_argument(
        "--maintain-alignment",
        dest="maintain_alignment",
        action="store_true",
        help="keep the source grid alignment through the reprojection",
    )
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_reproject)


def _add_crop(csub: argparse._SubParsersAction) -> None:
    """Register the ``crop`` command (crop every timestep)."""
    c = csub.add_parser("crop", help="crop every timestep to a mask or bbox")
    _add_open_args(c)
    c.add_argument("output", help=_HELP_DST_DIR)
    target = c.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--mask", default=None, help="raster whose footprint crops the stack"
    )
    target.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("MINX", "MINY", "MAXX", "MAXY"),
        help="crop to this bounding box instead of a mask",
    )
    c.add_argument(
        "--epsg", default=None, help="CRS of --bbox (default: the stack's own CRS)"
    )
    c.add_argument(
        "--no-touch",
        dest="touch",
        action="store_false",
        help="with --bbox, leave out the cells that stick out of the box",
    )
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_crop, touch=True)


def _add_clip(csub: argparse._SubParsersAction) -> None:
    """Register the ``clip`` command (clamp every timestep's values)."""
    # `clip` clamps and `crop` subsets, the rule the Python API and the mesh CLI follow.
    c = csub.add_parser("clip", help="clamp every timestep's values to [lower, upper]")
    _add_open_args(c)
    c.add_argument("output", help=_HELP_DST_DIR)
    c.add_argument("--lower", type=float, default=None, help="minimum allowed value")
    c.add_argument("--upper", type=float, default=None, help="maximum allowed value")
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_clip)


def _add_align(csub: argparse._SubParsersAction) -> None:
    """Register the ``align`` command (align every timestep to a reference grid)."""
    c = csub.add_parser("align", help="align every timestep to a reference raster grid")
    _add_open_args(c)
    c.add_argument("output", help=_HELP_DST_DIR)
    c.add_argument(
        "--reference", required=True, help="reference raster whose grid to adopt"
    )
    c.add_argument("--resampling", default=DEFAULT_RESAMPLING, help=HELP_RESAMPLING)
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_align)


def _add_from_point(csub: argparse._SubParsersAction) -> None:
    """Register the ``import point`` command (point-centred STAC cube)."""
    c = csub.add_parser(
        "point",
        help="build a point-centred STAC cube (needs the [stac] extra + a live endpoint)",
    )
    c.add_argument("output", help="destination NetCDF cube path")
    c.add_argument(
        "--lat", type=float, required=True, help="centre latitude (EPSG:4326)"
    )
    c.add_argument(
        "--lon", type=float, required=True, help="centre longitude (EPSG:4326)"
    )
    c.add_argument("--collection", required=True, help="STAC collection id to search")
    c.add_argument(
        "--bands",
        required=True,
        help="asset key, or comma-separated keys for a band axis",
    )
    c.add_argument(
        "--start", required=True, help="search start (YYYY-MM-DD / RFC 3339)"
    )
    c.add_argument("--end", required=True, help="search end (YYYY-MM-DD / RFC 3339)")
    c.add_argument(
        "--edge-size",
        dest="edge_size",
        type=int,
        required=True,
        help="cube side length, in pixels (--units px) or metres (--units m)",
    )
    c.add_argument(
        "--resolution", type=float, required=True, help="pixel size in metres"
    )
    c.add_argument(
        "--units",
        default="px",
        choices=("px", "m"),
        help="unit of --edge-size (default: px)",
    )
    c.add_argument(
        "--stac",
        default=None,
        help="STAC API root URL. The default (Planetary Computer) needs a request signer, which "
        "is Python-only, so point this at an unauthenticated STAC root to use it from the CLI",
    )
    c.add_argument(
        "--query", default=None, help="STAC query-extension filter, as a JSON string"
    )
    c.add_argument(
        "--no-align",
        dest="align",
        action="store_false",
        help="skip the multi-asset resolution alignment",
    )
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_from_point)


def _add_from_stac(csub: argparse._SubParsersAction) -> None:
    """Register the ``import stac`` command (cube from a saved ItemCollection)."""
    c = csub.add_parser(
        "stac",
        help="build a cube from a saved STAC ItemCollection / item-list JSON file",
    )
    c.add_argument("items", help="path to a STAC ItemCollection / item-list JSON file")
    c.add_argument("output", help="destination NetCDF cube path")
    c.add_argument(
        "--asset",
        required=True,
        help="asset key, or comma-separated keys for a band axis",
    )
    c.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("MINX", "MINY", "MAXX", "MAXY"),
        default=None,
        help="lon/lat (EPSG:4326) item filter: drop items whose footprint misses it",
    )
    c.add_argument(
        "--max-items",
        dest="max_items",
        type=int,
        default=None,
        help="cap the number of items consumed (after --bbox filtering)",
    )
    c.add_argument(
        "--groupby",
        default=None,
        help="collapse items into timesteps: solar_day, id, time, or an item property key",
    )
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_from_stac)


def _analytics_raster_parser(
    group: argparse._SubParsersAction, name: str, help_: str
) -> argparse.ArgumentParser:
    """Build an analytics parser that writes a single raster.

    Args:
        group: The `collection analytics` subparsers action.
        name: The verb name.
        help_: The verb's help string.

    Returns:
        argparse.ArgumentParser: The parser, with open/output/overwrite args added.
    """
    parser: argparse.ArgumentParser = group.add_parser(name, help=help_)
    _add_open_args(parser)
    parser.add_argument("output", help=HELP_DST_RASTER)
    parser.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    return parser


def _analytics_stack_parser(
    group: argparse._SubParsersAction, name: str, help_: str
) -> argparse.ArgumentParser:
    """Build an analytics parser that writes one raster per timestep to a directory.

    Args:
        group: The `collection analytics` subparsers action.
        name: The verb name.
        help_: The verb's help string.

    Returns:
        argparse.ArgumentParser: The parser, with open/output/driver/overwrite args added.
    """
    parser: argparse.ArgumentParser = group.add_parser(name, help=help_)
    _add_open_args(parser)
    parser.add_argument("output", help=_HELP_DST_DIR)
    parser.add_argument(
        "--driver",
        default="geotiff",
        help="output driver / catalog key (default: geotiff)",
    )
    parser.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    return parser


def _add_analytics(csub: argparse._SubParsersAction) -> None:
    """Register the `collection analytics` time-series verbs (#1899).

    Args:
        csub: The `collection` group's `add_subparsers` action.
    """
    group = add_group(csub, "analytics", "time-series analytics over the stack")

    mk = _analytics_raster_parser(
        group, "mann-kendall", "Mann-Kendall trend test with Sen's slope, per pixel"
    )
    mk.add_argument("--times", default=None, help=_HELP_TIMES)
    mk.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_MANN_KENDALL_ALPHA,
        help=HELP_SIGNIFICANCE,
    )
    mk.set_defaults(func=_cmd_collection_mann_kendall)

    hm = _analytics_raster_parser(
        group, "harmonic", "harmonic (seasonal) decomposition per pixel"
    )
    hm.add_argument("--times", default=None, help=_HELP_TIMES)
    hm.add_argument(
        "--n-harmonics",
        dest="n_harmonics",
        type=int,
        default=2,
        help="harmonics K (>=1)",
    )
    hm.add_argument(
        "--period",
        type=float,
        default=DEFAULT_HARMONIC_PERIOD,
        help=HELP_PERIOD_DAYS,
    )
    hm.set_defaults(func=_cmd_collection_harmonic)

    an = _analytics_stack_parser(
        group, "anomaly", "departure from a per-calendar-group climatology"
    )
    an.add_argument("--times", default=None, help=_HELP_TIMES)
    an.add_argument(
        "--climatology", default="month", choices=("month", "doy"), help="grouping"
    )
    an.add_argument(
        "--no-z", dest="z", action="store_false", help="plain departure, not a z-score"
    )
    an.set_defaults(func=_cmd_collection_anomaly, z=True)

    pf = _analytics_raster_parser(
        group, "polyfit", "per-pixel least-squares polynomial trend"
    )
    pf.add_argument("--times", default=None, help=_HELP_TIMES)
    pf.add_argument("--deg", type=int, required=True, help="polynomial degree (>= 0)")
    pf.set_defaults(func=_cmd_collection_polyfit)

    ig = _analytics_raster_parser(group, "integrate", "integral over the time axis")
    ig.add_argument("--times", default=None, help=_HELP_TIMES)
    ig.set_defaults(func=_cmd_collection_integrate)

    wt = _analytics_raster_parser(
        group, "weighted", "weighted reduction over the time axis"
    )
    wt.add_argument(
        "--weights", required=True, help="comma-separated weight per timestep"
    )
    wt.add_argument("--how", default="mean", help=_HELP_TIME_OP)
    wt.set_defaults(func=_cmd_collection_weighted)

    amx = _analytics_raster_parser(group, "argmax", "index of the maximum over time")
    amx.set_defaults(func=_cmd_collection_argmax)

    amn = _analytics_raster_parser(group, "argmin", "index of the minimum over time")
    amn.set_defaults(func=_cmd_collection_argmin)

    imx = _analytics_raster_parser(group, "idxmax", "time of the maximum per pixel")
    imx.add_argument("--times", default=None, help=_HELP_TIMES)
    imx.set_defaults(func=_cmd_collection_idxmax)

    imn = _analytics_raster_parser(group, "idxmin", "time of the minimum per pixel")
    imn.add_argument("--times", default=None, help=_HELP_TIMES)
    imn.set_defaults(func=_cmd_collection_idxmin)

    rk = _analytics_stack_parser(
        group, "rank", "rank each pixel's values over time (ties averaged)"
    )
    rk.add_argument("--pct", action="store_true", help="ranks as percentiles in [0, 1]")
    rk.set_defaults(func=_cmd_collection_rank)

    di = _analytics_stack_parser(group, "diff", "n-th discrete difference over time")
    di.add_argument("--n", type=int, default=1, help="difference order (>= 1)")
    di.set_defaults(func=_cmd_collection_diff)

    cs = _analytics_stack_parser(group, "cumsum", "running sum over time")
    cs.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=_HELP_SKIPNA_C
    )
    cs.set_defaults(func=_cmd_collection_cumsum, skipna=True)

    cp = _analytics_stack_parser(group, "cumprod", "running product over time")
    cp.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=_HELP_SKIPNA_C
    )
    cp.set_defaults(func=_cmd_collection_cumprod, skipna=True)

    fl = _analytics_stack_parser(group, "ffill", "forward-fill gaps over time")
    fl.add_argument("--limit", type=int, default=None, help=HELP_MAX_GAP)
    fl.set_defaults(func=_cmd_collection_ffill)

    bl = _analytics_stack_parser(group, "bfill", "back-fill gaps over time")
    bl.add_argument("--limit", type=int, default=None, help=HELP_MAX_GAP)
    bl.set_defaults(func=_cmd_collection_bfill)

    na = _analytics_stack_parser(
        group, "interpolate-na", "interpolate gaps along the time axis"
    )
    na.add_argument("--times", default=None, help=_HELP_TIMES)
    na.add_argument("--method", default="linear", help="interpolation method")
    na.add_argument("--limit", type=int, default=None, help=HELP_MAX_GAP)
    na.set_defaults(func=_cmd_collection_interpolate_na)

    rl = _analytics_stack_parser(group, "rolling", "moving-window reduction over time")
    rl.add_argument("--window", type=int, required=True, help="window length in steps")
    rl.add_argument("--how", default="mean", help=_HELP_TIME_OP)
    rl.add_argument("--center", action="store_true", help="center the window")
    rl.add_argument(
        "--min-periods",
        dest="min_periods",
        type=int,
        default=None,
        help="min valid steps",
    )
    rl.set_defaults(func=_cmd_collection_rolling)

    re = _analytics_stack_parser(
        group, "rolling-exp", "exponentially weighted moving reduction over time"
    )
    re.add_argument(
        "--alpha", type=float, required=True, help="smoothing factor in (0, 1]"
    )
    re.add_argument("--how", default="mean", help=_HELP_TIME_OP)
    re.set_defaults(func=_cmd_collection_rolling_exp)

    df = _analytics_stack_parser(
        group, "differentiate", "derivative of values along the time axis"
    )
    df.add_argument("--times", default=None, help=_HELP_TIMES)
    df.set_defaults(func=_cmd_collection_differentiate)

    ci = _analytics_stack_parser(
        group, "cumulative-integrate", "running integral along the time axis"
    )
    ci.add_argument("--times", default=None, help=_HELP_TIMES)
    ci.set_defaults(func=_cmd_collection_cumulative_integrate)

    ip = _analytics_stack_parser(
        group, "interp", "interpolate the stack onto new numeric timestamps"
    )
    ip.add_argument("--times", default=None, help=_HELP_TIMES)
    ip.add_argument(
        "--new-times",
        dest="new_times",
        required=True,
        help="comma-separated numeric target times to interpolate onto",
    )
    ip.set_defaults(func=_cmd_collection_interp)

    sh = _analytics_stack_parser(group, "shift", "shift timesteps by --periods")
    sh.add_argument("--periods", type=int, default=1, help="steps to shift")
    sh.add_argument(
        "--fill-value",
        dest="fill_value",
        type=float,
        default=float("nan"),
        help="value for the vacated steps",
    )
    sh.set_defaults(func=_cmd_collection_shift)

    pd = _analytics_stack_parser(group, "pad", "pad the time axis with a constant")
    pd.add_argument("--before", type=int, default=0, help="steps to prepend")
    pd.add_argument("--after", type=int, default=0, help="steps to append")
    pd.add_argument(
        "--constant-values",
        dest="constant_values",
        type=float,
        default=float("nan"),
        help="fill value for the padding",
    )
    pd.set_defaults(func=_cmd_collection_pad)

    dn = _analytics_stack_parser(group, "dropna", "drop timesteps that carry gaps")
    dn.add_argument(
        "--how",
        default="any",
        choices=("any", "all"),
        help="drop if any/all cells are gaps",
    )
    dn.set_defaults(func=_cmd_collection_dropna)


def _cmd_collection_plot(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection plot`` — render the stack as an animation via cleopatra.

    A collection's ``plot`` renders the stack of timestep slices as animation frames; the Agg
    backend is forced first so a headless run never pops a GUI window.

    Args:
        args: Parsed args with the open-collection options plus ``output``, ``band``, ``fps``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    force_agg_backend()
    collection = _open_collection(args)
    glyph = collection.plot(band=args.band)
    glyph.save_animation(args.output, fps=args.fps)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_collection_animate(args: argparse.Namespace) -> int:
    """Handle ``pyramids collection animate`` — animate the stack's rasters (alias of plot).

    Args:
        args: Parsed args with the open-collection options plus ``output``, ``band``, ``fps``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    force_agg_backend()
    collection = _open_collection(args)
    glyph = collection.animate(band=args.band)
    glyph.save_animation(args.output, fps=args.fps)
    info_print(args, f"wrote {args.output}")
    return 0


def _add_plot(csub: argparse._SubParsersAction) -> None:
    """Register the ``plot`` command."""
    c = csub.add_parser("plot", help="render the stack as an animation via cleopatra")
    _add_open_args(c)
    c.add_argument("output", help="destination animation path (e.g. .gif)")
    c.add_argument("--band", type=int, default=0, help="band to render (default: 0)")
    c.add_argument("--fps", type=int, default=2, help="frames per second (default: 2)")
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_plot)


def _add_animate(csub: argparse._SubParsersAction) -> None:
    """Register the ``animate`` command."""
    c = csub.add_parser("animate", help="animate the stack's rasters (alias of plot)")
    _add_open_args(c)
    c.add_argument("output", help="destination animation path (e.g. .gif)")
    c.add_argument("--band", type=int, default=0, help="band to render (default: 0)")
    c.add_argument("--fps", type=int, default=2, help="frames per second (default: 2)")
    c.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    c.set_defaults(func=_cmd_collection_animate)


def add_collection_commands(sub: argparse._SubParsersAction) -> None:
    """Register the ``collection`` command group on ``sub``.

    Args:
        sub: The top-level ``add_subparsers`` action from the main CLI parser.
    """
    collection = sub.add_parser("collection", help="temporal raster-stack commands")
    csub = collection.add_subparsers(
        dest="command", required=True, parser_class=SuggestingArgumentParser
    )

    _add_info(csub)
    _add_stats(csub)
    _add_resample(csub)
    _add_merge(csub)
    export_sub = add_group(csub, "export", "write a collection to a file or format")
    _add_to_file(export_sub)
    _add_to_cog(export_sub)
    _add_to_netcdf(export_sub)
    _add_to_zarr(export_sub)
    _add_to_kerchunk(export_sub)
    _add_reproject(csub)
    _add_crop(csub)
    _add_clip(csub)
    _add_align(csub)
    _add_plot(csub)
    _add_animate(csub)
    _add_analytics(csub)
    import_sub = add_group(
        csub, "import", "build a collection from a remote source or saved STAC items"
    )
    _add_from_point(import_sub)
    _add_from_stac(import_sub)
