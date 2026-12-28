"""Remote / OGC fetch CLI command group: `pyramids fetch …`.

Pulls a bounding-box window from an OGC web service to a local file: `fetch wms`,
`fetch wcs`, `fetch wmts` and `fetch ogc-coverages` write a raster, and `fetch wfs`
writes features. Each maps onto one `Dataset.from_*` or `FeatureCollection.from_*`
classmethod.

What the readers share is declared once and handed over as the option objects of
:mod:`pyramids.ogc`: the service, the window and the output. A flag that was not given
is left out, so every default is the library's own.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from typing import Any

from pyramids._cli_shared import (
    HELP_DRIVER,
    HELP_DST_RASTER,
    HELP_DST_VECTOR,
    HELP_OVERWRITE,
    info_print,
    refuse_existing,
    resolve_vector_driver,
)
from pyramids.base._bbox import Bbox
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection
from pyramids.ogc import OgcOutput, OgcService, OgcWindow

_HELP_COVERAGE_CRS = "coverage CRS when the service omits one or names an unknown one"


def _given(**options: Any) -> dict[str, Any]:
    """Return the options that were given on the command line.

    Args:
        **options: Option values, `None` for a flag that was not given.

    Returns:
        dict[str, Any]: The options without the `None` ones.

    Examples:
        - A flag that was not given is left out:
            ```python
            >>> from pyramids.cli_ogc import _given
            >>> _given(timeout=30.0, auth=None)
            {'timeout': 30.0}

            ```
    """
    return {name: value for name, value in options.items() if value is not None}


def _service(args: argparse.Namespace) -> OgcService:
    """Return the service that the endpoint, `--auth` and `--timeout` describe.

    Args:
        args: The parsed arguments.
    """
    auth = tuple(args.auth) if args.auth else None
    return OgcService(args.endpoint, **_given(auth=auth, timeout=args.timeout))


def _bbox(corners: Sequence[float]) -> Bbox:
    """Return the four numbers of `--bbox` as the readers take them.

    Args:
        corners: The parsed `--bbox`.
    """
    minx, miny, maxx, maxy = corners
    return minx, miny, maxx, maxy


def _fetch_raster(
    args: argparse.Namespace, reader: Callable[..., Dataset], **own: Any
) -> int:
    """Read a raster from a service and write it to the output path.

    Args:
        args: The parsed arguments, with the flags every raster command has.
        reader: The `Dataset` classmethod that reads from the service.
        **own: Values of the command's own flags, `None` for one that was not given.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    window = _given(crs=getattr(args, "crs", None), resolution=args.resolution)
    output = _given(crs=args.output_crs, resample=args.resample)
    reader(
        _service(args),
        bbox=OgcWindow(_bbox(args.bbox), **window),
        output=OgcOutput(args.output, **output),
        **_given(**own),
    )
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_fetch_wms(args: argparse.Namespace) -> int:
    """Handle `pyramids fetch wms`: render a WMS window to a local raster.

    Args:
        args: The parsed arguments.

    Returns:
        int: `0` on success.
    """
    size = tuple(args.size) if args.size else None
    return _fetch_raster(
        args, Dataset.from_wms, layers=args.layers, size=size, version=args.version
    )


def _cmd_fetch_wcs(args: argparse.Namespace) -> int:
    """Handle `pyramids fetch wcs`: pull a WCS coverage window to a raster.

    Args:
        args: The parsed arguments.

    Returns:
        int: `0` on success.
    """
    return _fetch_raster(
        args,
        Dataset.from_wcs,
        coverage=args.coverage,
        coverage_crs=args.coverage_crs,
        version=args.version,
        wcs_format=args.wcs_format,
    )


def _cmd_fetch_wmts(args: argparse.Namespace) -> int:
    """Handle `pyramids fetch wmts`: crop a WMTS tile-pyramid window to a raster.

    Args:
        args: The parsed arguments.

    Returns:
        int: `0` on success.
    """
    return _fetch_raster(
        args,
        Dataset.from_wmts,
        layer=args.layer,
        tile_matrix_set=args.tile_matrix_set,
        layer_crs=args.layer_crs,
    )


def _cmd_fetch_ogc_coverages(args: argparse.Namespace) -> int:
    """Handle `pyramids fetch ogc-coverages`: read an OGC API Coverages subset.

    Args:
        args: The parsed arguments.

    Returns:
        int: `0` on success.
    """
    return _fetch_raster(
        args,
        Dataset.from_ogc_coverages,
        coverage=args.coverage,
        coverage_crs=args.coverage_crs,
    )


def _cmd_fetch_wfs(args: argparse.Namespace) -> int:
    """Handle `pyramids fetch wfs`: pull WFS features to a local vector file.

    Args:
        args: The parsed arguments.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    # The driver follows the extension, as in the vector group. `to_file` alone would
    # write GeoJSON whatever the extension.
    driver = resolve_vector_driver(args.output, args.driver)
    bbox = _bbox(args.bbox) if args.bbox else None
    features = FeatureCollection.from_wfs(
        _service(args),
        typename=args.typename,
        **_given(bbox=bbox, output_crs=args.output_crs, version=args.version),
    )
    features.to_file(args.output, driver=driver)
    info_print(args, f"wrote {args.output}")
    return 0


def _add_service(
    parser: argparse.ArgumentParser, *, endpoint_help: str, output_help: str
) -> None:
    """Declare the two positionals, and how to reach the service.

    Args:
        parser: The parser to extend.
        endpoint_help: Describes the URL this kind of service is reached at.
        output_help: Describes the output file.
    """
    parser.add_argument("endpoint", help=endpoint_help)
    parser.add_argument("output", help=output_help)
    parser.add_argument(
        "--auth",
        nargs=2,
        metavar=("USER", "PASSWORD"),
        help="credentials for HTTP Basic auth; set `auth` in the config file to keep "
        "them out of the shell history",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        help=f"HTTP timeout in seconds (default: {OgcService.timeout:g})",
    )
    parser.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)


def _add_window(
    parser: argparse.ArgumentParser, *, required: bool = True, crs: str | None = None
) -> None:
    """Declare `--bbox`, and `--crs` for a reader that takes the box in any CRS.

    Args:
        parser: The parser to extend.
        required: Whether the box must be given.
        crs: Names the CRS of the box for a reader that takes no other. Left out, the
            command gets `--crs`.
    """
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=required,
        metavar=("MINX", "MINY", "MAXX", "MAXY"),
        help=f"request window, in {crs or 'the CRS of --crs'}",
    )
    if crs is None:
        parser.add_argument("--crs", help=f"CRS of --bbox (default: {OgcWindow.crs})")


def _add_resolution(parser: argparse._ActionsContainer, *, units: str) -> None:
    """Declare `--resolution`.

    Args:
        parser: The parser to extend, or a group of it.
        units: What the number is measured in. The readers do not agree on it.
    """
    parser.add_argument(
        "--resolution", type=float, help=f"output pixel size in {units}"
    )


def _add_output_crs(parser: argparse.ArgumentParser) -> None:
    """Declare `--output-crs`.

    Args:
        parser: The parser to extend.
    """
    parser.add_argument("--output-crs", help="reproject the result to this CRS")


def _add_resample(parser: argparse.ArgumentParser) -> None:
    """Declare `--resample`.

    Args:
        parser: The parser to extend.
    """
    parser.add_argument(
        "--resample", help=f"resampling method (default: {OgcOutput.resample})"
    )


def _add_version(parser: argparse.ArgumentParser) -> None:
    """Declare `--version`, the version of the service protocol to ask for.

    Args:
        parser: The parser to extend.
    """
    parser.add_argument("--version", help="protocol version to request, e.g. 1.0.0")


def add_ogc_commands(sub: argparse._SubParsersAction) -> None:
    """Register the `fetch` group on `sub`.

    Args:
        sub: The top-level `add_subparsers` action from the main CLI parser.
    """
    fetch = sub.add_parser("fetch", help="fetch a window from an OGC web service")
    fsub = fetch.add_subparsers(dest="command", required=True)

    wms = fsub.add_parser("wms", help="render a WMS map window to a raster")
    _add_service(wms, endpoint_help="WMS endpoint URL", output_help=HELP_DST_RASTER)
    wms.add_argument("--layers", required=True, help="WMS layer name")
    _add_window(wms)
    # from_wms needs exactly one of size and resolution.
    grid = wms.add_mutually_exclusive_group(required=True)
    grid.add_argument(
        "--size", nargs=2, type=int, metavar=("W", "H"), help="output pixel size"
    )
    _add_resolution(grid, units="units of --crs")
    _add_output_crs(wms)
    _add_resample(wms)
    _add_version(wms)
    wms.set_defaults(func=_cmd_fetch_wms)

    wcs = fsub.add_parser("wcs", help="pull a WCS coverage window to a raster")
    _add_service(wcs, endpoint_help="WCS endpoint URL", output_help=HELP_DST_RASTER)
    wcs.add_argument("--coverage", required=True, help="coverage identifier")
    _add_window(wcs)
    _add_resolution(
        wcs, units="units of --output-crs, or of the coverage's own CRS without it"
    )
    wcs.add_argument("--coverage-crs", help=_HELP_COVERAGE_CRS)
    _add_output_crs(wcs)
    _add_resample(wcs)
    wcs.add_argument(
        "--wcs-format",
        help="GDAL PreferredFormat of the response (default: chosen by GDAL)",
    )
    _add_version(wcs)
    wcs.set_defaults(func=_cmd_fetch_wcs)

    wmts = fsub.add_parser("wmts", help="crop a WMTS tile-pyramid window to a raster")
    _add_service(
        wmts, endpoint_help="WMTS GetCapabilities URL", output_help=HELP_DST_RASTER
    )
    wmts.add_argument("--layer", required=True, help="WMTS layer identifier")
    _add_window(wmts)
    wmts.add_argument("--tile-matrix-set", help="tile-matrix-set id to pin")
    _add_resolution(wmts, units="the layer's native CRS units")
    wmts.add_argument("--layer-crs", help="layer CRS when the service omits one")
    _add_output_crs(wmts)
    _add_resample(wmts)
    wmts.set_defaults(func=_cmd_fetch_wmts)

    cov = fsub.add_parser(
        "ogc-coverages", help="read an OGC API Coverages subset to a raster"
    )
    _add_service(
        cov,
        endpoint_help="OGC API landing-page / base URL",
        output_help=HELP_DST_RASTER,
    )
    cov.add_argument("--coverage", required=True, help="coverage identifier")
    _add_window(cov, crs="lon/lat")
    _add_resolution(cov, units="the coverage's native CRS units, approximately")
    cov.add_argument("--coverage-crs", help=_HELP_COVERAGE_CRS)
    _add_output_crs(cov)
    _add_resample(cov)
    cov.set_defaults(func=_cmd_fetch_ogc_coverages)

    wfs = fsub.add_parser("wfs", help="pull WFS features to a vector file")
    _add_service(wfs, endpoint_help="WFS endpoint URL", output_help=HELP_DST_VECTOR)
    wfs.add_argument("--typename", required=True, help="feature type name")
    _add_window(
        wfs, required=False, crs="the layer's own CRS (often, but not always, lon/lat)"
    )
    _add_output_crs(wfs)
    wfs.add_argument("--driver", help=HELP_DRIVER)
    _add_version(wfs)
    wfs.set_defaults(func=_cmd_fetch_wfs)
