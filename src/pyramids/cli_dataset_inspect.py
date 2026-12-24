"""Read-only (plus one in-place editor) raster inspection CLI commands.

A second slice of the raster (`Dataset`) CLI surface, kept apart from
:mod:`pyramids.cli_dataset` so the big single-shot raster/COG group and these
smaller inspection verbs each stay readable. Every command is a thin 1:1 wrapper
over an existing :class:`~pyramids.dataset.Dataset` call and registers itself as a
**top-level** parser on the shared sub-action.

Commands registered by :func:`add_dataset_inspect_commands`:

- ``stats`` → :meth:`pyramids.dataset.engines.analysis._Analysis.stats`
- ``histogram`` → :meth:`pyramids.dataset.engines.analysis._Analysis.get_histogram`
- ``get-metadata`` → :attr:`pyramids.dataset.Dataset.metadata`
- ``get-attribute-table`` → :meth:`pyramids.dataset.engines.bands._Bands.get_attribute_table`
- ``set-attribute-table`` → :meth:`pyramids.dataset.engines.bands._Bands.set_attribute_table` (edits the raster
  **in place** — the attribute table is written into the file, so there is no
  output path and no ``--overwrite``)
- ``mask-flags`` → :meth:`pyramids.dataset.engines.analysis._Analysis.mask_flags`
- ``footprint`` → :meth:`pyramids.dataset.engines.analysis._Analysis.footprint`
- ``cell-area`` → :meth:`pyramids.dataset.engines.cell._Cell.cell_area`
- ``domain-area`` → :meth:`pyramids.dataset.engines.analysis._Analysis.domain_area`
- ``count-domain-cells`` → :meth:`pyramids.dataset.engines.analysis._Analysis.count_domain_cells`
- ``same-grid`` → :meth:`pyramids.dataset.engines.spatial._Spatial.same_grid`
- ``checksum`` → :meth:`pyramids.dataset.engines.bands._Bands.checksum`

No methods are deferred — each of the twelve is a natural one-shot verb.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import cast

import numpy as np
import pandas as pd
from pandas import DataFrame

from pyramids._cli_shared import (
    emit,
    info_print,
    json_sanitize,
    map_lookup_errors,
    resolve_vector_driver,
)
from pyramids._cli_shared import refuse_existing as _refuse_existing
from pyramids.cli_dataset import _HELP_INSPECT_RASTER, _HELP_JSON
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection

_HELP_BAND = "0-based band index"


def _read_table(path: str) -> DataFrame:
    """Load an attribute table from a ``.csv`` or ``.json`` file into a DataFrame.

    Args:
        path: Path to the table source; the extension picks the reader
            (``.csv`` → :func:`pandas.read_csv`, ``.json`` → :func:`pandas.read_json`).

    Returns:
        DataFrame: The parsed table.

    Raises:
        ValueError: The extension is neither ``.csv`` nor ``.json``.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        table = pd.read_csv(path)
    elif ext == ".json":
        table = pd.read_json(path)
    else:
        raise ValueError(
            f"cannot read an attribute table from {path!r}; pass a .csv or .json file."
        )
    return table


def _cmd_stats(args: argparse.Namespace) -> int:
    """Handle `pyramids raster stats` — band statistics (min/max/mean/std).

    Args:
        args: Parsed arguments with `file`, `band`, `exact`, and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    frame = ds.analysis.stats(band=args.band, approx_ok=not args.exact)
    records = [
        {
            "band": str(name),
            "min": float(row["min"]),
            "max": float(row["max"]),
            "mean": float(row["mean"]),
            "std": float(row["std"]),
        }
        for name, row in frame.iterrows()
    ]
    if args.json:
        print(json.dumps(json_sanitize({"stats": records})))
    else:
        for record in records:
            print(
                f"{record['band']}: min={record['min']} max={record['max']} "
                f"mean={record['mean']} std={record['std']}"
            )
    return 0


def _cmd_histogram(args: argparse.Namespace) -> int:
    """Handle `pyramids raster histogram` — a band's value histogram.

    Args:
        args: Parsed arguments with `file`, `band`, `bins`, `min_value`,
            `max_value`, `include_out_of_range`, `approx`, and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    with map_lookup_errors():
        counts, ranges = ds.analysis.get_histogram(
            band=args.band,
            bins=args.bins,
            min_value=args.min_value,
            max_value=args.max_value,
            include_out_of_range=args.include_out_of_range,
            approx_ok=args.approx,
        )
    payload = {
        "band": args.band,
        "bins": args.bins,
        "counts": [int(count) for count in counts],
        "ranges": [[float(low), float(high)] for low, high in ranges],
    }
    if args.json:
        print(json.dumps(json_sanitize(payload)))
    else:
        for count, (low, high) in zip(counts, ranges):
            print(f"[{low}, {high}): {int(count)}")
    return 0


def _cmd_get_meta_data(args: argparse.Namespace) -> int:
    """Handle `pyramids raster get-metadata` — a GDAL metadata domain's contents.

    Args:
        args: Parsed arguments with `file`, `domain`, and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    meta = ds.get_metadata(domain=args.domain)
    if args.json:
        print(json.dumps(json_sanitize({"domain": args.domain, "metadata": meta})))
    elif isinstance(meta, dict):
        for key, value in meta.items():
            print(f"{key}: {value}")
    else:
        for item in meta:
            print(item)
    return 0


def _cmd_get_attribute_table(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced get-attribute-table` — a band's raster attribute table.

    Args:
        args: Parsed arguments with `file`, `band`, and `json`.

    Returns:
        int: `0` on success (a band without a table prints a notice / emits `null`).
    """
    ds = Dataset.read_file(args.file)
    with map_lookup_errors():
        frame = ds.bands.get_attribute_table(band=args.band)
    records = None if frame is None else frame.to_dict(orient="records")
    if args.json:
        print(
            json.dumps(json_sanitize({"band": args.band, "attribute_table": records}))
        )
    elif records is None:
        print(f"band {args.band} has no attribute table")
    else:
        for record in records:
            print(record)
    return 0


def _cmd_set_attribute_table(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced set-attribute-table` — attach an attribute table in place.

    The table is read from a CSV/JSON file and written **into** the raster (the
    raster is edited in place), so there is no output path and no `--overwrite`.

    Args:
        args: Parsed arguments with `input`, `table`, and `band`.

    Returns:
        int: `0` on success.
    """
    table = _read_table(args.table)
    # Must be opened in update mode and closed for the attribute table to persist
    # into the file (a read-only open keeps it only for this process's lifetime).
    ds = Dataset.read_file(args.input, read_only=False)
    with map_lookup_errors():
        ds.bands.set_attribute_table(table, band=args.band)
    ds.close()
    info_print(args, f"set attribute table on {args.input}")
    return 0


def _cmd_mask_flags(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced mask-flags` — decode a band's GDAL mask flags.

    Args:
        args: Parsed arguments with `file`, `band`, and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    with map_lookup_errors():
        flags = ds.analysis.mask_flags(band=args.band)
    payload = {
        "band": args.band,
        "all_valid": flags.all_valid,
        "per_dataset": flags.per_dataset,
        "alpha": flags.alpha,
        "nodata": flags.nodata,
    }
    if args.json:
        print(json.dumps(json_sanitize(payload)))
    else:
        for key, value in payload.items():
            print(f"{key}: {value}")
    return 0


def _cmd_footprint(args: argparse.Namespace) -> int:
    """Handle `pyramids raster footprint` — the covered extent of a band as polygons.

    Writes the polygons to `output` when given; otherwise emits them as GeoJSON
    with `--json`, or prints a one-line summary.

    Args:
        args: Parsed arguments with `file`, `output`, `band`, `exclude_values`,
            `max_samples`, `driver`, `overwrite`, and `json`.

    Returns:
        int: `0` on success (a fully no-data band prints a notice / empty GeoJSON).
    """
    ds = Dataset.read_file(args.file)
    with map_lookup_errors():
        gdf = ds.analysis.footprint(
            band=args.band,
            exclude_values=args.exclude_values,
            max_samples=args.max_samples,
        )
    if gdf is None:
        if args.json:
            print(json.dumps({"type": "FeatureCollection", "features": []}))
        else:
            info_print(args, "footprint: no covered cells (band is all no-data)")
    elif args.output:
        _refuse_existing(args.output, args.overwrite)
        FeatureCollection(gdf).to_file(
            args.output, driver=resolve_vector_driver(args.output, args.driver)
        )
        info_print(args, f"wrote {args.output}")
    elif args.json:
        print(gdf.to_json())
    elif gdf.crs is not None and gdf.crs.is_geographic:
        print(
            f"footprint: {len(gdf)} polygon(s) (area omitted — CRS is geographic; "
            f"reproject for a real area, or use --json/--output for the geometry)"
        )
    else:
        total_area = float(gdf.geometry.area.sum())
        print(
            f"footprint: {len(gdf)} polygon(s), total area {total_area} (native CRS units)"
        )
    return 0


def _cmd_cell_area(args: argparse.Namespace) -> int:
    """Handle `pyramids raster cell-area` — per-cell ground area summary.

    The per-cell grid can be large (and is a broadcast view), so the command
    reports its summary (min/max/mean and the full-grid total), not the array.

    Args:
        args: Parsed arguments with `file`, `unit`, and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    areas = ds.cell.cell_area(unit=args.unit)
    payload = {
        "unit": args.unit,
        "rows": ds.rows,
        "columns": ds.columns,
        "min": float(areas.min()),
        "max": float(areas.max()),
        "mean": float(areas.mean()),
        "total": float(areas.sum()),
    }
    if args.json:
        print(json.dumps(json_sanitize(payload)))
    else:
        for key, value in payload.items():
            print(f"{key}: {value}")
    return 0


def _cmd_domain_area(args: argparse.Namespace) -> int:
    """Handle `pyramids raster domain-area` — ground area of a band's valid cells.

    Args:
        args: Parsed arguments with `file`, `band`, `unit`, and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    area = ds.analysis.domain_area(band=args.band, unit=args.unit)
    # Shared sink with the mesh side so the two emit a comparable JSON shape (#1973); `band`
    # is a raster-only key (a mesh has no bands).
    payload = {"band": args.band, "unit": args.unit, "area": float(area)}
    emit(args, payload, text=f"{area} {args.unit}")
    return 0


def _cmd_count_domain_cells(args: argparse.Namespace) -> int:
    """Handle `pyramids raster count-domain-cells` — number of a band's valid cells.

    Args:
        args: Parsed arguments with `file`, `band`, and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    count = ds.analysis.count_domain_cells(band=args.band)
    # Shared sink with the mesh side (#1973); `band` is the raster-only key the mesh omits.
    emit(args, {"band": args.band, "count": int(count)}, text=str(int(count)))
    return 0


def _cmd_same_grid(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced same-grid` — whether two rasters share a grid (and CRS).

    Args:
        args: Parsed arguments with `a`, `b`, `no_compare_crs`, and `json`.

    Returns:
        int: `0` on success (the answer is reported, not encoded in the exit code).
    """
    first = Dataset.read_file(args.a)
    second = Dataset.read_file(args.b)
    same = bool(first.spatial.same_grid(second, compare_crs=not args.no_compare_crs))
    if args.json:
        print(json.dumps({"same_grid": same}))
    else:
        print("true" if same else "false")
    return 0


def _cmd_checksum(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced checksum` — per-band GDAL checksum for integrity checks.

    Reports the GDAL checksum of every band, or of a single `--band`; two rasters
    that read back the same values share the same checksum(s), so it is a cheap
    integrity / round-trip verification.

    Args:
        args: Parsed arguments with `file`, `band` (default: all bands), and `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    with map_lookup_errors():
        result = ds.bands.checksum(band=args.band)
    if args.band is None:
        checksums = [int(value) for value in cast("list[int]", result)]
        if args.json:
            print(json.dumps({"checksums": checksums}))
        else:
            for index, value in enumerate(checksums):
                print(f"band {index}: {value}")
    else:
        single = int(cast("int", result))
        if args.json:
            print(json.dumps({"band": args.band, "checksum": single}))
        else:
            print(single)
    return 0


def _parse_band_color(tokens: list[str]) -> dict[int, str]:
    """Parse `BAND=COLOR` tokens into a `{band: colour}` mapping.

    Args:
        tokens: `--set` tokens, each `BAND=COLOR` (e.g. `0=gray_index`).

    Returns:
        dict[int, str]: Zero-based band index mapped to its colour interpretation.

    Raises:
        ValueError: A token has no `=` or a non-integer band index.
    """
    mapping: dict[int, str] = {}
    for token in tokens:
        key, sep, value = token.partition("=")
        if not sep:
            raise ValueError(f"--set expects BAND=COLOR tokens; got {token!r}")
        try:
            mapping[int(key)] = value
        except ValueError as exc:
            raise ValueError(
                f"--set band index must be an integer; got {key!r}"
            ) from exc
    return mapping


def _cmd_xy(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced xy` — map (row, col) indices to (x, y) coords.

    Args:
        args: Parsed args with `file`, `row`, `col`, `corner`, `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    with map_lookup_errors():
        x, y = ds.cell.xy(args.row, args.col, center=not args.corner)
    payload = {
        "x": np.asarray(x).ravel().tolist(),
        "y": np.asarray(y).ravel().tolist(),
    }
    print(json.dumps(json_sanitize(payload)))
    return 0


def _cmd_rowcol(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced rowcol` — map (x, y) coords to (row, col) indices.

    Args:
        args: Parsed args with `file`, `x`, `y`, `clip`, `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    with map_lookup_errors():
        row, col = ds.cell.rowcol(args.x, args.y, clip=args.clip)
    payload = {
        "row": np.asarray(row).ravel().tolist(),
        "col": np.asarray(col).ravel().tolist(),
    }
    print(json.dumps(json_sanitize(payload)))
    return 0


def _cmd_cell_coords(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced cell-coords` — coordinates of each domain cell.

    Args:
        args: Parsed args with `file`, `location`, `domain_only`, `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.file)
    with map_lookup_errors():
        coords = ds.cell.get_cell_coords(
            location=args.location, domain_only=args.domain_only
        )
    print(json.dumps(json_sanitize({"coords": np.asarray(coords).tolist()})))
    return 0


def _cmd_band_color(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced band-color` — read or set per-band colour.

    With `--set BAND=COLOR` the raster is edited in place; otherwise the current
    per-band colour interpretation is printed.

    Args:
        args: Parsed args with `file`, `set`, `json`.

    Returns:
        int: `0` on success.
    """
    if args.set is not None:
        mapping = _parse_band_color(args.set)
        ds = Dataset.read_file(args.file, read_only=False)
        with map_lookup_errors():
            ds.bands.band_color = mapping
        ds.close()
        info_print(args, f"set band colour(s) on {args.file}")
    else:
        ds = Dataset.read_file(args.file)
        print(json.dumps(json_sanitize(ds.bands.band_color)))
    return 0


def _cmd_band_units(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced band-units` — read or relabel per-band units.

    With `--set U0 U1 ...` the raster is edited in place (one unit per band);
    otherwise the current per-band unit labels are printed.

    Args:
        args: Parsed args with `file`, `set`, `json`.

    Returns:
        int: `0` on success.
    """
    if args.set is not None:
        ds = Dataset.read_file(args.file, read_only=False)
        with map_lookup_errors():
            ds.bands.band_units = args.set
        ds.close()
        info_print(args, f"set band unit(s) on {args.file}")
    else:
        ds = Dataset.read_file(args.file)
        print(json.dumps(json_sanitize({"band_units": list(ds.bands.band_units)})))
    return 0


def _cmd_color_table(args: argparse.Namespace) -> int:
    """Handle `pyramids raster advanced color-table` — read or set the colour table.

    With `--from-csv PATH` the table is read from CSV and written into the raster in
    place; otherwise the current colour table is printed (or `null` when there is none).

    Args:
        args: Parsed args with `file`, `from_csv`, `json`.

    Returns:
        int: `0` on success.
    """
    if args.from_csv is not None:
        table = _read_table(args.from_csv)
        ds = Dataset.read_file(args.file, read_only=False)
        with map_lookup_errors():
            ds.bands.color_table = table
        ds.close()
        info_print(args, f"set colour table on {args.file}")
    else:
        ds = Dataset.read_file(args.file)
        with map_lookup_errors():
            table = ds.bands.color_table
        records = None if table is None else table.to_dict(orient="records")
        print(json.dumps(json_sanitize({"color_table": records})))
    return 0


def _cmd_set_metadata(args: argparse.Namespace) -> int:
    """Handle `pyramids raster set-metadata` — set a metadata domain's items in place.

    Args:
        args: Parsed args with `file`, `item` (KEY=VALUE tokens), `domain`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: An `--item` token is not of the form KEY=VALUE.
    """
    items: dict[str, str] = {}
    for token in args.item:
        key, sep, value = token.partition("=")
        if not sep:
            raise ValueError(f"--item expects KEY=VALUE, got {token!r}")
        items[key] = value
    ds = Dataset.read_file(args.file, read_only=False)
    with map_lookup_errors():
        ds.set_metadata(items, domain=args.domain)
    ds.close()
    info_print(args, f"set metadata on {args.file}")
    return 0


def add_dataset_inspect_commands(
    sub: argparse._SubParsersAction, advanced: argparse._SubParsersAction | None = None
) -> None:
    """Register the raster inspection commands on ``sub``.

    Args:
        sub: The top-level ``add_subparsers`` action from the main CLI parser.
        advanced: The cross-cutting ``advanced`` group's subparsers action, or ``None``.
            When given, rarely-one-shot primitive verbs register there instead of on the
            main subsystem; isolation parsers omit it so those verbs stay flat locally.
    """
    stats = sub.add_parser("stats", help="band statistics (min/max/mean/std)")
    stats.add_argument("file", help=_HELP_INSPECT_RASTER)
    stats.add_argument(
        "--band", type=int, default=None, help=f"{_HELP_BAND} (default: all bands)"
    )
    stats.add_argument(
        "--exact",
        action="store_true",
        help="scan every pixel instead of letting GDAL approximate from overviews",
    )
    stats.add_argument("--json", action="store_true", help=_HELP_JSON)
    stats.set_defaults(func=_cmd_stats)

    histogram = sub.add_parser("histogram", help="a band's value histogram")
    histogram.add_argument("file", help=_HELP_INSPECT_RASTER)
    histogram.add_argument(
        "--band", type=int, default=0, help=f"{_HELP_BAND} (default 0)"
    )
    histogram.add_argument(
        "--bins", type=int, default=6, help="number of buckets (default 6)"
    )
    histogram.add_argument(
        "--min", dest="min_value", type=float, help="low edge, physical units"
    )
    histogram.add_argument(
        "--max", dest="max_value", type=float, help="high edge, physical units"
    )
    histogram.add_argument(
        "--include-out-of-range",
        action="store_true",
        help="fold out-of-range values into the first and last buckets",
    )
    histogram.add_argument(
        "--approx", action="store_true", help="approximate from a subsample / overviews"
    )
    histogram.add_argument("--json", action="store_true", help=_HELP_JSON)
    histogram.set_defaults(func=_cmd_histogram)

    meta = sub.add_parser("get-metadata", help="a GDAL metadata domain's contents")
    meta.add_argument("file", help=_HELP_INSPECT_RASTER)
    meta.add_argument(
        "--domain",
        default="",
        help="GDAL metadata domain (default: the default domain)",
    )
    meta.add_argument("--json", action="store_true", help=_HELP_JSON)
    meta.set_defaults(func=_cmd_get_meta_data)

    set_meta = sub.add_parser(
        "set-metadata", help="set a GDAL metadata domain's items in place"
    )
    set_meta.add_argument("file", help=_HELP_INSPECT_RASTER)
    set_meta.add_argument(
        "--item",
        action="append",
        required=True,
        metavar="KEY=VALUE",
        help="a metadata item to set (repeatable)",
    )
    set_meta.add_argument(
        "--domain",
        required=True,
        help="GDAL metadata domain to write (a named domain; the default domain is set by "
        "`raster edit-info`)",
    )
    set_meta.set_defaults(func=_cmd_set_metadata)

    get_rat = (advanced or sub).add_parser(
        "get-attribute-table", help="a band's raster attribute table"
    )
    get_rat.add_argument("file", help=_HELP_INSPECT_RASTER)
    get_rat.add_argument(
        "--band", type=int, default=0, help=f"{_HELP_BAND} (default 0)"
    )
    get_rat.add_argument("--json", action="store_true", help=_HELP_JSON)
    get_rat.set_defaults(func=_cmd_get_attribute_table)

    set_rat = (advanced or sub).add_parser(
        "set-attribute-table",
        help="attach an attribute table to a raster band (edits the raster in place)",
    )
    set_rat.add_argument("input", help="raster path to edit in place")
    set_rat.add_argument("table", help="attribute-table source (.csv or .json)")
    set_rat.add_argument(
        "--band", type=int, default=None, help=f"{_HELP_BAND} (default: band 0)"
    )
    set_rat.set_defaults(func=_cmd_set_attribute_table)

    mask = (advanced or sub).add_parser(
        "mask-flags", help="decode a band's GDAL mask flags"
    )
    mask.add_argument("file", help=_HELP_INSPECT_RASTER)
    mask.add_argument("--band", type=int, default=0, help=f"{_HELP_BAND} (default 0)")
    mask.add_argument("--json", action="store_true", help=_HELP_JSON)
    mask.set_defaults(func=_cmd_mask_flags)

    footprint = sub.add_parser(
        "footprint", help="the covered extent of a band as polygons"
    )
    footprint.add_argument("file", help=_HELP_INSPECT_RASTER)
    footprint.add_argument(
        "output", nargs="?", help="destination vector path (omit to print GeoJSON)"
    )
    footprint.add_argument(
        "--band", type=int, default=0, help=f"{_HELP_BAND} (default 0)"
    )
    footprint.add_argument(
        "--exclude-values",
        nargs="+",
        type=float,
        help="values treated as uncovered in addition to the band's no-data sentinel",
    )
    footprint.add_argument(
        "--max-samples",
        type=int,
        help="cap pixels read to build the mask (yields an approximate footprint)",
    )
    footprint.add_argument(
        "--driver", help="OGR vector driver for --output (default: from extension)"
    )
    footprint.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the output if it already exists",
    )
    footprint.add_argument("--json", action="store_true", help="emit GeoJSON")
    footprint.set_defaults(func=_cmd_footprint)

    cell_area = sub.add_parser("cell-area", help="per-cell ground area summary")
    cell_area.add_argument("file", help=_HELP_INSPECT_RASTER)
    cell_area.add_argument(
        "--unit",
        default="m2",
        choices=["m2", "km2", "ha"],
        help="area unit (default m2)",
    )
    cell_area.add_argument("--json", action="store_true", help=_HELP_JSON)
    cell_area.set_defaults(func=_cmd_cell_area)

    domain_area = sub.add_parser(
        "domain-area", help="ground area of a band's valid cells"
    )
    domain_area.add_argument("file", help=_HELP_INSPECT_RASTER)
    domain_area.add_argument(
        "--band", type=int, default=0, help=f"{_HELP_BAND} (default 0)"
    )
    domain_area.add_argument(
        "--unit",
        default="m2",
        choices=["m2", "km2", "ha"],
        help="area unit (default m2)",
    )
    domain_area.add_argument("--json", action="store_true", help=_HELP_JSON)
    domain_area.set_defaults(func=_cmd_domain_area)

    count = sub.add_parser(
        "count-domain-cells", help="number of a band's valid (non-no-data) cells"
    )
    count.add_argument("file", help=_HELP_INSPECT_RASTER)
    count.add_argument("--band", type=int, default=0, help=f"{_HELP_BAND} (default 0)")
    count.add_argument("--json", action="store_true", help=_HELP_JSON)
    count.set_defaults(func=_cmd_count_domain_cells)

    same = (advanced or sub).add_parser(
        "same-grid", help="whether two rasters share a grid (and CRS)"
    )
    same.add_argument("a", help="first raster path")
    same.add_argument("b", help="second raster path")
    same.add_argument(
        "--no-compare-crs",
        dest="no_compare_crs",
        action="store_true",
        help="compare only the grid (rows/cols/geotransform), not the CRS",
    )
    same.add_argument("--json", action="store_true", help=_HELP_JSON)
    same.set_defaults(func=_cmd_same_grid)

    checksum = (advanced or sub).add_parser(
        "checksum", help="per-band GDAL checksum for integrity verification"
    )
    checksum.add_argument("file", help=_HELP_INSPECT_RASTER)
    checksum.add_argument(
        "--band", type=int, default=None, help=f"{_HELP_BAND} (default: all bands)"
    )
    checksum.add_argument("--json", action="store_true", help=_HELP_JSON)
    checksum.set_defaults(func=_cmd_checksum)

    xy = (advanced or sub).add_parser(
        "xy", help="map (row, col) indices to map coordinates (x, y)"
    )
    xy.add_argument("file", help=_HELP_INSPECT_RASTER)
    xy.add_argument(
        "--row", type=int, nargs="+", required=True, help="row index/indices"
    )
    xy.add_argument(
        "--col", type=int, nargs="+", required=True, help="column index/indices"
    )
    xy.add_argument(
        "--corner",
        action="store_true",
        help="return the cell's top-left corner instead of its center",
    )
    xy.add_argument("--json", action="store_true", help=_HELP_JSON)
    xy.set_defaults(func=_cmd_xy)

    rowcol = (advanced or sub).add_parser(
        "rowcol", help="map map coordinates (x, y) to (row, col) indices"
    )
    rowcol.add_argument("file", help=_HELP_INSPECT_RASTER)
    rowcol.add_argument(
        "--x", type=float, nargs="+", required=True, help="x coordinate(s)"
    )
    rowcol.add_argument(
        "--y", type=float, nargs="+", required=True, help="y coordinate(s)"
    )
    rowcol.add_argument(
        "--clip", action="store_true", help="clip indices to the raster's extent"
    )
    rowcol.add_argument("--json", action="store_true", help=_HELP_JSON)
    rowcol.set_defaults(func=_cmd_rowcol)

    cell_coords = (advanced or sub).add_parser(
        "cell-coords", help="coordinates of each in-domain cell"
    )
    cell_coords.add_argument("file", help=_HELP_INSPECT_RASTER)
    cell_coords.add_argument(
        "--location",
        default="center",
        help="cell anchor to report (default: center)",
    )
    cell_coords.add_argument(
        "--domain-only",
        dest="domain_only",
        action="store_true",
        help="only cells that are not no-data",
    )
    cell_coords.add_argument("--json", action="store_true", help=_HELP_JSON)
    cell_coords.set_defaults(func=_cmd_cell_coords)

    band_color = (advanced or sub).add_parser(
        "band-color", help="read or set per-band colour interpretation"
    )
    band_color.add_argument("file", help=_HELP_INSPECT_RASTER)
    band_color.add_argument(
        "--set",
        nargs="+",
        default=None,
        metavar="BAND=COLOR",
        help="set colour(s) in place, e.g. --set 0=gray_index 1=red",
    )
    band_color.add_argument("--json", action="store_true", help=_HELP_JSON)
    band_color.set_defaults(func=_cmd_band_color)

    band_units = (advanced or sub).add_parser(
        "band-units", help="read or relabel per-band unit labels"
    )
    band_units.add_argument("file", help=_HELP_INSPECT_RASTER)
    band_units.add_argument(
        "--set",
        nargs="+",
        default=None,
        metavar="UNIT",
        help="relabel units in place, one per band, e.g. --set m m/s",
    )
    band_units.add_argument("--json", action="store_true", help=_HELP_JSON)
    band_units.set_defaults(func=_cmd_band_units)

    color_table = (advanced or sub).add_parser(
        "color-table", help="read or set the colour table"
    )
    color_table.add_argument("file", help=_HELP_INSPECT_RASTER)
    color_table.add_argument(
        "--from-csv",
        dest="from_csv",
        default=None,
        help="read the colour table from this CSV and write it in place",
    )
    color_table.add_argument("--json", action="store_true", help=_HELP_JSON)
    color_table.set_defaults(func=_cmd_color_table)
