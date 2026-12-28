"""Vector (FeatureCollection) CLI command group — ``pyramids vector …`` (M-1).

Thin, scriptable wrappers over :class:`pyramids.feature.FeatureCollection`, in
the same shape as the raster single-shot commands: an overwrite guard, a
one-line-error contract (handlers raise; :func:`pyramids.cli.main` reports), and
``--json`` on the inspection commands. No geometry logic lives here — each
command maps 1:1 onto an existing ``FeatureCollection`` call.
"""

from __future__ import annotations

import argparse

from pyramids._cli_groups import SuggestingArgumentParser, add_group
from pyramids._cli_shared import (
    HELP_DPI,
    HELP_DRIVER,
    HELP_DST_VECTOR,
    HELP_JSON,
    HELP_LAYER,
    HELP_OVERWRITE,
    HELP_SRC_VECTOR,
    emit,
    force_agg_backend,
    info_print,
    json_safe,
    mark_format_support,
    refuse_existing,
    warn_renamed_command,
)
from pyramids._cli_shared import (
    resolve_vector_driver as _resolve_vector_driver,
)
from pyramids.cli_vector_geom import add_vector_geom_commands
from pyramids.cli_vector_inspect import add_vector_inspect_commands
from pyramids.cli_vector_io import add_vector_io_commands
from pyramids.cli_vector_overlay import add_vector_overlay_commands
from pyramids.cli_vector_tess import add_vector_tess_commands
from pyramids.feature import FeatureCollection

_HELP_LAYER = "layer name/index"


def _cmd_vector_info(args: argparse.Namespace) -> int:
    """Handle ``pyramids vector info`` — print feature count, geometry, CRS, bounds.

    Args:
        args: Parsed args with ``src``, ``layer``, ``json``.

    Returns:
        int: ``0`` on success.
    """
    fc = FeatureCollection.read_file(args.src, layer=args.layer)
    geom_col = fc.geometry.name
    geom_types = sorted({str(t) for t in fc.geometry.geom_type.dropna().unique()})
    minx, miny, maxx, maxy = (float(value) for value in fc.total_bounds)
    payload = {
        "path": args.src,
        "layer": args.layer,
        "features": int(len(fc)),
        "geometry_types": geom_types,
        "epsg": fc.epsg,
        "columns": [column for column in fc.columns if column != geom_col],
        "bounds": [json_safe(value) for value in (minx, miny, maxx, maxy)],
    }
    text = "\n".join(f"{key}: {value}" for key, value in payload.items())
    emit(args, payload, text=text)
    return 0


def _cmd_vector_bounds(args: argparse.Namespace) -> int:
    """Handle ``pyramids vector bounds`` — print total bounds, optionally reprojected.

    Args:
        args: Parsed args with ``src``, ``layer``, ``crs``, ``json``.

    Returns:
        int: ``0`` on success.
    """
    fc = FeatureCollection.read_file(args.src, layer=args.layer)
    if args.crs:
        fc = fc.to_crs(args.crs)
    minx, miny, maxx, maxy = (float(value) for value in fc.total_bounds)
    payload = {"bounds": [json_safe(value) for value in (minx, miny, maxx, maxy)]}
    emit(args, payload, text=f"{minx} {miny} {maxx} {maxy}")
    return 0


def _cmd_vector_convert(args: argparse.Namespace) -> int:
    """Handle ``pyramids vector convert`` — re-save a vector in another format.

    Args:
        args: Parsed args with ``src``, ``dst``, ``driver``, ``layer``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.dst, args.overwrite)
    driver = _resolve_vector_driver(args.dst, args.driver)
    fc = FeatureCollection.read_file(args.src, layer=args.layer)
    fc.to_file(args.dst, driver=driver)
    info_print(args, f"wrote {args.dst}")
    return 0


def _cmd_vector_reproject(args: argparse.Namespace) -> int:
    """Handle ``pyramids vector reproject`` — reproject a vector to ``--crs``.

    Args:
        args: Parsed args with ``src``, ``dst``, ``crs``, ``driver``, ``layer``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: The source carries no CRS, so it cannot be reprojected.
    """
    refuse_existing(args.dst, args.overwrite)
    driver = _resolve_vector_driver(args.dst, args.driver)
    fc = FeatureCollection.read_file(args.src, layer=args.layer)
    if fc.crs is None:
        raise ValueError(
            f"{args.src!r} has no CRS, so it cannot be reprojected; set one first."
        )
    fc.to_crs(args.crs).to_file(args.dst, driver=driver)
    info_print(args, f"wrote {args.dst}")
    return 0


def _cmd_vector_warp(args: argparse.Namespace) -> int:
    """Handle ``pyramids vector warp`` — deprecated alias of ``reproject``.

    Args:
        args: The same args ``reproject`` takes.

    Returns:
        int: Whatever ``reproject`` returns.
    """
    warn_renamed_command("pyramids vector", "warp", "reproject", "#1883")
    return _cmd_vector_reproject(args)


def _add_vector_reproject_args(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``reproject`` / ``warp`` arguments to a vector parser.

    Args:
        parser: The ``reproject`` (canonical) or ``warp`` (deprecated alias) sub-parser.
    """
    parser.add_argument("src", help=HELP_SRC_VECTOR)
    parser.add_argument("dst", help=HELP_DST_VECTOR)
    parser.add_argument("--crs", required=True, help="target CRS (EPSG, WKT, PROJ4)")
    parser.add_argument("--driver", help=HELP_DRIVER)
    parser.add_argument("--layer", help=_HELP_LAYER)
    parser.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)


def _cmd_vector_clip(args: argparse.Namespace) -> int:
    """Handle ``pyramids vector clip`` — spatially subset by ``--bbox`` or ``--mask``.

    The ``--bbox`` path reads only the window (an OGR spatial filter); ``--mask``
    geometrically clips to the mask layer's polygons, reprojecting the mask to the
    source CRS first when they differ.

    Args:
        args: Parsed args with ``src``, ``dst``, ``bbox`` / ``mask``, ``driver``,
            ``layer``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.dst, args.overwrite)
    driver = _resolve_vector_driver(args.dst, args.driver)
    if args.mask:
        fc = FeatureCollection.read_file(args.src, layer=args.layer)
        mask = FeatureCollection.read_file(args.mask)
        # Reproject the mask only when both layers carry a CRS and they differ.
        # If the source is CRS-less we cannot know its projection, so we clip in
        # the source's raw coordinate space rather than guess a reprojection (N1).
        if mask.crs is not None and fc.crs is not None and mask.epsg != fc.epsg:
            mask = mask.to_crs(fc.epsg)
        clipped = FeatureCollection(fc.clip(mask))
    else:
        clipped = FeatureCollection.read_file(
            args.src, layer=args.layer, bbox=tuple(args.bbox)
        )
    clipped.to_file(args.dst, driver=driver)
    info_print(args, f"wrote {args.dst}")
    return 0


def _cmd_vector_plot(args: argparse.Namespace) -> int:
    """Handle `pyramids vector plot` — render features to an image (headless).

    The Agg backend is forced before any plot import so a headless CLI/CI run never pops a
    blocking GUI window.

    Args:
        args: Parsed args with `src`, `output`, `column`, `basemap`, `title`,
            `dpi`, `layer`, `overwrite`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: `--column` is not a column of the layer.
    """
    refuse_existing(args.output, args.overwrite)
    force_agg_backend()
    fc = FeatureCollection.read_file(args.src, layer=args.layer)
    if args.column is not None and args.column not in fc.columns:
        raise ValueError(
            f"column {args.column!r} not found; available columns are {list(fc.columns)}"
        )
    result = fc.plot(column=args.column, basemap=args.basemap, title=args.title)
    figure = getattr(result, "fig", None)
    if figure is None:
        figure = result.get_figure() if hasattr(result, "get_figure") else result.figure
    figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    info_print(args, f"wrote {args.output}")
    return 0


def add_vector_commands(sub: argparse._SubParsersAction) -> None:
    """Register the ``vector`` command group on ``sub``.

    Args:
        sub: The top-level ``add_subparsers`` action from the main CLI parser.
    """
    vector = sub.add_parser("vector", help="vector (FeatureCollection) commands")
    vsub = vector.add_subparsers(
        dest="command", required=True, parser_class=SuggestingArgumentParser
    )

    v_plot = vsub.add_parser("plot", help="render features to an image (headless)")
    v_plot.add_argument("src", help=HELP_SRC_VECTOR)
    v_plot.add_argument("output", help="destination image path (e.g. .png)")
    v_plot.add_argument("--column", default=None, help="attribute column to colour by")
    v_plot.add_argument(
        "--basemap",
        nargs="?",
        const=True,
        default=None,
        help="draw a basemap (bare flag, or a named provider)",
    )
    v_plot.add_argument("--title", default=None, help="plot title")
    v_plot.add_argument("--dpi", type=int, default=150, help=HELP_DPI)
    v_plot.add_argument("--layer", help=_HELP_LAYER)
    v_plot.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    v_plot.set_defaults(func=_cmd_vector_plot)

    v_info = vsub.add_parser("info", help="print vector metadata")
    v_info.add_argument("src", help=HELP_SRC_VECTOR)
    v_info.add_argument("--layer", help=HELP_LAYER)
    v_info.add_argument("--json", action="store_true", help=HELP_JSON)
    v_info.set_defaults(func=_cmd_vector_info)
    mark_format_support(v_info)

    v_bounds = vsub.add_parser("bounds", help="print the vector bounding box")
    v_bounds.add_argument("src", help=HELP_SRC_VECTOR)
    v_bounds.add_argument("--layer", help=_HELP_LAYER)
    v_bounds.add_argument("--crs", help="reproject bounds to this CRS first")
    v_bounds.add_argument("--json", action="store_true", help=HELP_JSON)
    v_bounds.set_defaults(func=_cmd_vector_bounds)
    mark_format_support(v_bounds)

    v_conv = vsub.add_parser("convert", help="re-save a vector in another format")
    v_conv.add_argument("src", help=HELP_SRC_VECTOR)
    v_conv.add_argument("dst", help=HELP_DST_VECTOR)
    v_conv.add_argument("--driver", help=HELP_DRIVER)
    v_conv.add_argument("--layer", help=_HELP_LAYER)
    v_conv.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    v_conv.set_defaults(func=_cmd_vector_convert)

    v_reproject = vsub.add_parser(
        "reproject", help="reproject a vector to a target CRS"
    )
    _add_vector_reproject_args(v_reproject)
    v_reproject.set_defaults(func=_cmd_vector_reproject)

    v_warp = vsub.add_parser("warp", help="deprecated alias of `reproject`")
    _add_vector_reproject_args(v_warp)
    v_warp.set_defaults(func=_cmd_vector_warp)

    v_clip = vsub.add_parser("clip", help="spatially subset a vector")
    v_clip.add_argument("src", help=HELP_SRC_VECTOR)
    v_clip.add_argument("dst", help=HELP_DST_VECTOR)
    v_clip_how = v_clip.add_mutually_exclusive_group(required=True)
    v_clip_how.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("MINX", "MINY", "MAXX", "MAXY"),
        help="keep features intersecting this window (source CRS)",
    )
    v_clip_how.add_argument("--mask", help="vector file whose polygons clip the source")
    v_clip.add_argument("--driver", help=HELP_DRIVER)
    v_clip.add_argument("--layer", help=_HELP_LAYER)
    v_clip.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    v_clip.set_defaults(func=_cmd_vector_clip)

    # Power-user primitives (geometry micro-ops rarely run one-shot) collect under a single
    # cross-cutting `vector advanced` subgroup, fed by the geom/overlay/tess registrars.
    vec_advanced = add_group(
        vsub, "advanced", "power-user primitives (geometry micro-ops)"
    )
    add_vector_inspect_commands(
        add_group(vsub, "inspect", "inspect a vector's schema/validity")
    )
    add_vector_geom_commands(
        add_group(vsub, "geom", "unary geometry operations"), vec_advanced
    )
    add_vector_overlay_commands(
        add_group(vsub, "overlay", "overlay / set ops, joins, filter"), vec_advanced
    )
    add_vector_tess_commands(
        add_group(vsub, "tess", "tessellation, binning, sampling, measures"),
        vec_advanced,
    )
    add_vector_io_commands(
        add_group(vsub, "export", "write a vector to a file or format"),
        add_group(
            vsub, "import", "read / construct a vector from a source or remote service"
        ),
    )
