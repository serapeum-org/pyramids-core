"""Raster (`Dataset`) analysis CLI command group.

Holds the single-shot raster *analysis* commands that sit alongside the core
raster verbs in :mod:`pyramids.cli_dataset`: `zonal-stats`, `match-histogram`,
`percentile-stretch`, `pan-sharpen`, `fillna`, `where`, `convert-units` and more.
Each handler is a thin 1:1 wrapper over an existing
:class:`~pyramids.dataset.Dataset` method; the top-level parser only wires them
together. The nine verbs that meshes have as well, such as `slope` and `contour`,
come from :mod:`pyramids._cli_analysis`.

Deferred:
    - `cluster2` — a deprecated alias for :meth:`pyramids.dataset.engines.vectorize._Vector.to_polygons`; a new
      CLI surface should not expose a method already slated for removal (and the
      polygonize verb belongs to the vector group, not this one).
    - `fill_gaps` — a low-level helper used internally by `crop`: it takes a
      raw NumPy `src_array` plus a mask and returns an ndarray, not a
      file-in / file-out one-shot verb. User-facing gap filling is reachable via
      `fillna` (constant fill) or the `apply fill` command (neighbour fill).
"""

from __future__ import annotations

import argparse
import json
from typing import Any, cast

import numpy as np

from pyramids._cli_analysis import Argument, DataModel, add_analysis_verbs
from pyramids._cli_shared import (
    HELP_DST_RASTER,
    HELP_DST_VECTOR,
    HELP_JSON,
    HELP_OVERWRITE,
    HELP_SRC_RASTER,
    info_print,
    json_sanitize,
    map_lookup_errors,
    refuse_existing,
)
from pyramids.base.crs import crs_spec
from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.dataset._calc import eval_calc
from pyramids.feature import FeatureCollection

_HELP_BAND = "0-based band index (default: 0)"


def _georef_like(ds: Dataset) -> GeoReference:
    """Build a :class:`GeoReference` carrying ``ds``'s full geotransform and CRS.

    Uses the whole geotransform (not ``top_left_corner`` + ``cell_size``) so a
    rotation/skew or anisotropic cell size survives, and ``crs_spec`` so a
    CRS-less source yields an ungeoreferenced result rather than an opaque empty
    projection string.

    Args:
        ds: The source dataset to copy georeferencing from.

    Returns:
        GeoReference: A georeference matching ``ds``.
    """
    return GeoReference(geo=ds.geotransform, epsg=crs_spec(ds.epsg, ds.crs))


def _resolve_zonal_table(ds: Dataset, args: argparse.Namespace):
    """Compute the zonal-stats GeoDataFrame from the vector `zones` or the `--classes` raster.

    Exactly one zone source must be given. A vector `zones` layer is reprojected onto the
    raster's CRS when both declare one and they differ.
    """
    if args.classes is not None and args.zones is not None:
        raise ValueError(
            "provide either a vector 'zones' argument or --classes <class_raster>, not both"
        )
    stats = tuple(args.stats)
    if args.classes is not None:
        classes = Dataset.read_file(args.classes)
        return ds.analysis.zonal_stats(classes, stats=stats, band=args.band)
    if args.zones is not None:
        fc = FeatureCollection.read_file(args.zones)
        if fc.crs is not None and ds.crs and fc.epsg != ds.epsg:
            fc = fc.to_crs(ds.epsg)
        return ds.analysis.zonal_stats(fc, stats=stats, band=args.band)
    raise ValueError("provide a vector 'zones' argument or --classes <class_raster>")


def _put_back(source: Dataset, values: Any, _name: str, band: int | None) -> Dataset:
    """Return `values` as a raster on the grid of `source`.

    Args:
        source: The raster the values were computed from.
        values: One value per cell.
        _name: The analysis that computed them. A raster band does not record it.
        band: The band they were computed from, whose no-data value the result takes, or
            `None` when they are not values of a band.

    Returns:
        Dataset: The raster.
    """
    options = {} if band is None else {"no_data_value": source.no_data_value[band]}
    return Dataset.from_array(
        np.asarray(values), geo_ref=_georef_like(source), **options
    )


_RASTER = DataModel(
    side="raster",
    source=Argument("input", options={"help": HELP_SRC_RASTER}),
    output_help=HELP_DST_RASTER,
    selector=Argument(
        "--band", options={"type": int, "default": 0, "help": _HELP_BAND}
    ),
    read_file=Dataset.read_file,
    put_back=_put_back,
)


def _cmd_zonal_stats(args: argparse.Namespace) -> int:
    """Handle `pyramids raster zonal-stats` — statistics per polygon zone or raster category.

    Zones come from the vector `zones` file, or from a categorical raster via `--classes`
    (each distinct pixel value is a zone). Writes a CSV when `--output` is given, emits JSON
    records with `--json`, or prints the table otherwise. The zones vector is reprojected onto
    the raster's CRS when both declare one and they differ.

    Args:
        args: Parsed args with `raster`, `zones`, `classes`, `stats`, `band`, `output`,
            `json`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    if args.output is not None:
        refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.raster)
    with map_lookup_errors():
        table = _resolve_zonal_table(ds, args)
    # Emit a plain stats table; drop the GeoDataFrame geometry column from the CLI output.
    table = table[list(args.stats)]
    if args.output is not None:
        table.to_csv(args.output)
        info_print(args, f"wrote {args.output}")
    else:
        records = json_sanitize(table.reset_index().to_dict(orient="records"))
        if args.json:
            print(json.dumps(records))
        else:
            for record in records:
                print(record)
    return 0


def _cmd_match_histogram(args: argparse.Namespace) -> int:
    """Handle `pyramids raster match-histogram` — match a band onto a reference's distribution.

    Args:
        args: Parsed args with `input`, `reference`, `output`, `band`,
            `reference_band`, `bins`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    reference = Dataset.read_file(args.reference)
    out = ds.analysis.match_histogram(
        reference,
        band=args.band,
        reference_band=args.reference_band,
        bins=args.bins,
    )
    out.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_percentile_stretch(args: argparse.Namespace) -> int:
    """Handle `pyramids raster percentile-stretch` — stretch a band between two percentiles.

    Args:
        args: Parsed args with `input`, `output`, `lower`, `upper`, `band`,
            `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    out = ds.analysis.percentile_stretch(args.lower, args.upper, band=args.band)
    out.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_pan_sharpen(args: argparse.Namespace) -> int:
    """Handle `pyramids raster pan-sharpen` — fuse a multispectral raster with a pan band.

    Args:
        args: Parsed args with `multispectral`, `pan`, `output`, `algorithm`,
            `weights`, `resampling`, `bands`, `nodata`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ms = Dataset.read_file(args.multispectral)
    pan = Dataset.read_file(args.pan)
    out = ms.analysis.pan_sharpen(
        pan,
        algorithm=args.algorithm,
        weights=args.weights,
        resampling=args.resampling,
        bands=args.bands,
        nodata=args.nodata,
    )
    out.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_fillna(args: argparse.Namespace) -> int:
    """Handle `pyramids raster fillna` — give every gap a constant value.

    Args:
        args: Parsed args with `input`, `output`, `value`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    ds.analysis.fillna(args.value).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _parse_other(raw: str | None) -> tuple[bool, float | None]:
    """Parse a `where --other` token into (given, value).

    Accepts a number, ``nan``, or ``none`` (an explicit NaN whatever the raster
    declares, per :meth:`pyramids.dataset.engines.analysis._Analysis.where`). ``None`` means the flag was not passed,
    so the method's own default (the raster's no-data value) is used.

    Args:
        raw: The raw ``--other`` string, or ``None`` when not passed.

    Returns:
        tuple[bool, float | None]: ``(given, value)`` — ``given`` is ``False``
        when the flag was absent; otherwise ``value`` is the parsed fill.

    Raises:
        ValueError: ``raw`` is not a number, ``nan``, nor ``none``.
    """
    if raw is None:
        return False, None
    spec = raw.strip().lower()
    if spec == "none":
        return True, None
    if spec == "nan":
        return True, float("nan")
    try:
        return True, float(raw)
    except ValueError:
        raise ValueError(f"--other {raw!r} is not a number, 'nan', or 'none'") from None


def _cmd_where(args: argparse.Namespace) -> int:
    """Handle `pyramids raster where` — keep the cells a condition selects, mask the rest.

    The condition is an expression over the input raster bound to ``A`` (e.g.
    ``'A > 5'``), evaluated by the same AST whitelist `calc` uses — never
    ``eval``. Unselected cells take ``--other`` (the raster's no-data value by
    default).

    Args:
        args: Parsed args with `input`, `output`, `cond`, `other`, `drop`,
            `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    values = np.asarray(ds.io.read_array(squeeze=True))
    mask = eval_calc(args.cond, {"A": values})
    given, other = _parse_other(args.other)
    if given:
        out = ds.analysis.where(mask, other, drop=args.drop)
    else:
        out = ds.analysis.where(mask, drop=args.drop)
    out.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_convert_units(args: argparse.Namespace) -> int:
    """Handle `pyramids raster convert-units` — transform band values to another unit.

    Args:
        args: Parsed args with `input`, `output`, `target`, `band`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    ds.bands.convert_units(args.target, band=args.band).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_normalize(args: argparse.Namespace) -> int:
    """Handle `pyramids raster normalize` — rescale every band into 0..1.

    `Dataset.analysis.normalize` returns a bare array, so it is re-wrapped onto the source's
    georeferencing, with NaN marking the gaps.

    Args:
        args: Parsed args with `input`, `output`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    with map_lookup_errors():
        array = ds.analysis.normalize()
    Dataset.from_array(
        np.asarray(array), no_data_value=np.nan, geo_ref=_georef_like(ds)
    ).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_data_extent(args: argparse.Namespace) -> int:
    """Handle `pyramids raster data-extent` — the map-space bbox of the data cells.

    Args:
        args: Parsed args with `input`, `band`, `json`.

    Returns:
        int: `0` on success.
    """
    ds = Dataset.read_file(args.input)
    extent = ds.analysis.data_extent(band=args.band)
    payload = {"data_extent": None if extent is None else np.asarray(extent).tolist()}
    if args.json:
        print(json.dumps(json_sanitize(payload)))
    else:
        print(f"data_extent: {payload['data_extent']}")
    return 0


def _cmd_fill_domain(args: argparse.Namespace) -> int:
    """Handle `pyramids raster fill-domain` — fill every valid (domain) cell with a value.

    Args:
        args: Parsed args with `input`, `output`, `value`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    result = cast(Dataset, ds.analysis.fill_domain(args.value))
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_extract_series(args: argparse.Namespace) -> int:
    """Handle `pyramids raster extract-series` — a per-band series at features, as CSV.

    Args:
        args: Parsed args with `input`, `output`, `features`, `reducer`, `name`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    features = FeatureCollection.read_file(args.features)
    with map_lookup_errors():
        sampling = ds.analysis.extract_series(
            features, reducer=args.reducer, name=args.name
        )
    sampling.to_dataframe().to_csv(args.output, index=False)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_streamlines(args: argparse.Namespace) -> int:
    """Handle `pyramids raster streamlines` — trace a u/v field into line features.

    Args:
        args: Parsed args with `input`, `output`, `u_band`, `v_band`, `seeds`, `duration`,
            `step`, `rng`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    with map_lookup_errors():
        streamlines = ds.vector.trace_streamlines(
            u_band=args.u_band,
            v_band=args.v_band,
            seeds=args.seeds,
            duration=args.duration,
            step=args.step,
            rng=args.rng,
        )
    streamlines.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_particles(args: argparse.Namespace) -> int:
    """Handle `pyramids raster particles` — trace a time-varying u/v field into lines.

    The unsteady counterpart of `streamlines`: one u/v band pair per time step
    (`--u-bands`/`--v-bands`), with `--times` giving the second each step holds; the field is
    interpolated linearly between steps as well as between cells.

    Args:
        args: Parsed args with `input`, `output`, `u_bands`, `v_bands`, `times`, `seeds`,
            `duration`, `step`, `rng`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = Dataset.read_file(args.input)
    with map_lookup_errors():
        tracks = ds.vector.trace_particles(
            u_bands=args.u_bands,
            v_bands=args.v_bands,
            times=args.times,
            seeds=args.seeds,
            duration=args.duration,
            step=args.step,
            rng=args.rng,
        )
    tracks.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def add_dataset_analysis_commands(sub: argparse._SubParsersAction) -> None:
    """Register the raster-analysis commands on `sub`.

    Args:
        sub: The top-level `add_subparsers` action from the main CLI parser.
    """
    add_analysis_verbs(sub, _RASTER)

    zonal = sub.add_parser(
        "zonal-stats", help="statistics per polygon zone or raster category"
    )
    zonal.add_argument("raster", help=HELP_SRC_RASTER)
    zonal.add_argument(
        "zones", nargs="?", help="polygon vector file defining the zones"
    )
    zonal.add_argument(
        "--classes",
        help="categorical raster whose distinct values define the zones "
        "(an alternative to the vector 'zones')",
    )
    zonal.add_argument(
        "--stats",
        nargs="+",
        default=["mean"],
        help="stats to compute: mean sum min max std var count (default: mean)",
    )
    zonal.add_argument("--band", type=int, default=0, help=_HELP_BAND)
    zonal.add_argument("--output", help="write the table to this CSV path")
    zonal.add_argument("--json", action="store_true", help=HELP_JSON)
    zonal.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    zonal.set_defaults(func=_cmd_zonal_stats)

    match = sub.add_parser(
        "match-histogram", help="match a band onto a reference's distribution"
    )
    match.add_argument("input", help=HELP_SRC_RASTER)
    match.add_argument("reference", help="reference raster whose distribution to match")
    match.add_argument("output", help=HELP_DST_RASTER)
    match.add_argument("--band", type=int, default=0, help=_HELP_BAND)
    match.add_argument(
        "--reference-band",
        dest="reference_band",
        type=int,
        help="0-based band of the reference (default: same as --band)",
    )
    match.add_argument(
        "--bins", type=int, default=256, help="quantile levels sampled (default: 256)"
    )
    match.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    match.set_defaults(func=_cmd_match_histogram)

    stretch = sub.add_parser(
        "percentile-stretch", help="stretch a band between two percentiles into [0, 1]"
    )
    stretch.add_argument("input", help=HELP_SRC_RASTER)
    stretch.add_argument("output", help=HELP_DST_RASTER)
    stretch.add_argument(
        "--lower",
        type=float,
        default=2.0,
        help="lower percentile mapped to 0 (default: 2)",
    )
    stretch.add_argument(
        "--upper",
        type=float,
        default=98.0,
        help="upper percentile mapped to 1 (default: 98)",
    )
    stretch.add_argument("--band", type=int, default=0, help=_HELP_BAND)
    stretch.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    stretch.set_defaults(func=_cmd_percentile_stretch)

    pan = sub.add_parser(
        "pan-sharpen", help="fuse a multispectral raster with a finer pan band"
    )
    pan.add_argument("multispectral", help="coarse multispectral raster path")
    pan.add_argument("pan", help="fine single-band panchromatic raster path")
    pan.add_argument("output", help=HELP_DST_RASTER)
    pan.add_argument(
        "--algorithm",
        default="brovey",
        help="pan-sharpening algorithm (default: brovey)",
    )
    pan.add_argument(
        "--weights",
        nargs="+",
        type=float,
        help="per-band Brovey weights (one per selected band)",
    )
    pan.add_argument(
        "--resampling",
        default="cubic",
        help="spectral upsampling: nearest, bilinear, cubic, cubicspline, lanczos, average",
    )
    pan.add_argument(
        "--bands",
        nargs="+",
        type=int,
        help="0-based multispectral bands to sharpen (default: all)",
    )
    pan.add_argument(
        "--nodata", type=float, help="no-data value set on the fused output"
    )
    pan.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    pan.set_defaults(func=_cmd_pan_sharpen)

    fillna = sub.add_parser("fillna", help="give every gap a constant value")
    fillna.add_argument("input", help=HELP_SRC_RASTER)
    fillna.add_argument("output", help=HELP_DST_RASTER)
    fillna.add_argument(
        "--value", type=float, required=True, help="value written into every gap"
    )
    fillna.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    fillna.set_defaults(func=_cmd_fillna)

    where = sub.add_parser(
        "where", help="keep the cells a condition selects and mask the rest"
    )
    where.add_argument("input", help=HELP_SRC_RASTER)
    where.add_argument("output", help=HELP_DST_RASTER)
    where.add_argument(
        "--cond",
        required=True,
        help="condition over the input bound to A, e.g. 'A > 5'",
    )
    where.add_argument(
        "--other",
        help="value for unselected cells: a number, 'nan', or 'none' "
        "(default: the raster's no-data value)",
    )
    where.add_argument(
        "--drop",
        action="store_true",
        help="trim the result to the rows/columns/bands the condition selected",
    )
    where.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    where.set_defaults(func=_cmd_where)

    convert_units = sub.add_parser(
        "convert-units", help="transform band values to another unit"
    )
    convert_units.add_argument("input", help=HELP_SRC_RASTER)
    convert_units.add_argument("output", help=HELP_DST_RASTER)
    convert_units.add_argument(
        "--target", required=True, help="target unit label (e.g. celsius, hPa, knots)"
    )
    convert_units.add_argument(
        "--band",
        type=int,
        default=None,
        help="band to convert (default: every band)",
    )
    convert_units.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    convert_units.set_defaults(func=_cmd_convert_units)

    normalize = sub.add_parser("normalize", help="rescale every band into 0..1")
    normalize.add_argument("input", help=HELP_SRC_RASTER)
    normalize.add_argument("output", help=HELP_DST_RASTER)
    normalize.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    normalize.set_defaults(func=_cmd_normalize)

    data_extent = sub.add_parser(
        "data-extent", help="the map-space bbox of the data cells"
    )
    data_extent.add_argument("input", help=HELP_SRC_RASTER)
    data_extent.add_argument("--band", type=int, default=0, help=_HELP_BAND)
    data_extent.add_argument("--json", action="store_true", help=HELP_JSON)
    data_extent.set_defaults(func=_cmd_data_extent)

    fill_domain = sub.add_parser(
        "fill-domain", help="fill every valid (domain) cell with a value"
    )
    fill_domain.add_argument("input", help=HELP_SRC_RASTER)
    fill_domain.add_argument("output", help=HELP_DST_RASTER)
    fill_domain.add_argument(
        "--value", type=float, required=True, help="the value to fill domain cells with"
    )
    fill_domain.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    fill_domain.set_defaults(func=_cmd_fill_domain)

    extract_series = sub.add_parser(
        "extract-series", help="a per-band series at features, as CSV"
    )
    extract_series.add_argument("input", help=HELP_SRC_RASTER)
    extract_series.add_argument("output", help="destination CSV path")
    extract_series.add_argument(
        "--features", required=True, help="point/polygon vector file to read at"
    )
    extract_series.add_argument(
        "--reducer", default="mean", help="per-polygon reducer (default: mean)"
    )
    extract_series.add_argument(
        "--name", default="value", help="name for the sampled series (default: value)"
    )
    extract_series.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    extract_series.set_defaults(func=_cmd_extract_series)

    streamlines = sub.add_parser(
        "streamlines", help="trace a u/v vector field into line features"
    )
    streamlines.add_argument("input", help=HELP_SRC_RASTER)
    streamlines.add_argument("output", help=HELP_DST_VECTOR)
    streamlines.add_argument(
        "--u-band",
        dest="u_band",
        type=int,
        default=0,
        help="u-component band (default: 0)",
    )
    streamlines.add_argument(
        "--v-band",
        dest="v_band",
        type=int,
        default=1,
        help="v-component band (default: 1)",
    )
    streamlines.add_argument(
        "--seeds",
        type=int,
        default=200,
        help="number of random seed points (default: 200)",
    )
    streamlines.add_argument(
        "--duration",
        type=float,
        required=True,
        help="how long each parcel is traced through the field",
    )
    streamlines.add_argument(
        "--step", type=float, default=None, help="integration step (default: derived)"
    )
    streamlines.add_argument(
        "--rng",
        type=int,
        default=None,
        help="random seed for reproducible seed placement",
    )
    streamlines.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    streamlines.set_defaults(func=_cmd_streamlines)

    particles = sub.add_parser(
        "particles", help="trace a time-varying u/v vector field into line features"
    )
    particles.add_argument("input", help=HELP_SRC_RASTER)
    particles.add_argument("output", help=HELP_DST_VECTOR)
    particles.add_argument(
        "--u-bands",
        dest="u_bands",
        nargs="+",
        type=int,
        required=True,
        help="u-component band index per time step",
    )
    particles.add_argument(
        "--v-bands",
        dest="v_bands",
        nargs="+",
        type=int,
        required=True,
        help="v-component band index per time step (same length as --u-bands)",
    )
    particles.add_argument(
        "--times",
        nargs="+",
        type=float,
        required=True,
        help="the second each step holds, ascending (same length as --u-bands)",
    )
    particles.add_argument(
        "--duration",
        type=float,
        required=True,
        help="how long each particle is traced through the field",
    )
    particles.add_argument(
        "--seeds",
        type=int,
        default=200,
        help="number of random seed points (default: 200)",
    )
    particles.add_argument(
        "--step", type=float, default=None, help="integration step (default: derived)"
    )
    particles.add_argument(
        "--rng",
        type=int,
        default=None,
        help="random seed for reproducible seed placement",
    )
    particles.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    particles.set_defaults(func=_cmd_particles)
