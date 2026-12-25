"""UGRID mesh analysis / terrain CLI commands — ``pyramids mesh <verb>``.

Thin 1:1 wrappers over the analysis surface of
:class:`pyramids.netcdf.ugrid.MeshDataset`: terrain derivatives (``slope``,
``aspect``, ``hillshade``), focal statistics (``focal-mean``, ``focal-std``,
``focal-reduce``), morphology (``binary-dilation``, ``binary-erosion``),
connected-value grouping (``cluster``, ``sieve``), topological distance
(``proximity``), domain summaries (``zonal-stats``, ``histogram``, ``domain-area``,
``count-domain-cells``, ``footprint``), point / line / random sampling
(``sample-point``, ``sample``, ``sample-line``, ``sample-random``), along-time
fitting (``polyfit``, ``curvefit``), and iso-value tracing (``contour``). No mesh
logic lives here — each handler maps onto one existing method; the top-level
parser only wires them together.

The method :meth:`pyramids.netcdf.ugrid.engines.analysis._MeshAnalysis.extract` samples variable values at arbitrary
``(x, y)`` coordinates, but the ``mesh`` group already ships an ``extract`` verb
that *rasterizes* a mesh variable onto a grid (``cli_ugrid.py``). To avoid the
clash, the coordinate sampler is exposed here as ``sample-point``.

``focal_apply`` and ``curvefit`` both take a Python callable (the per-neighbourhood
reducer / the ``f(x, *params)`` model) that has no command-line form, so they are
surfaced through named registries instead (issue #1542): ``focal-reduce --reducer``
selects a :data:`~pyramids.netcdf.ugrid.focal.FOCAL_REDUCERS` entry (``mean`` / ``std``
keep their own faster verbs), and ``curvefit --model`` selects a
:data:`~pyramids.netcdf.ugrid.curve_models.CURVE_MODELS` entry.
"""

from __future__ import annotations

import argparse
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from pyramids._cli_shared import (
    emit,
    info_print,
    json_sanitize,
    map_lookup_errors,
    refuse_existing,
    resolve_vector_driver,
)
from pyramids.feature import FeatureCollection
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.curve_models import CURVE_MODELS
from pyramids.netcdf.ugrid.focal import FOCAL_REDUCERS

_HELP_MESH_FILE = "UGRID NetCDF path"
_HELP_MESH_OUT = "destination mesh (NetCDFBase) path"
_HELP_VECTOR_OUT = "destination vector path"
_HELP_VAR = "mesh variable to act on; defaults to the only data variable"
_HELP_CSV_OUT = "write x/y/value to this CSV path"
_HELP_OVERWRITE = "replace the output if it already exists"
_HELP_JSON = "emit JSON"
_HELP_DRIVER = "OGR vector driver (default: inferred from the output extension)"
_HELP_RINGS = "neighbourhood radius in rings (default: 1)"

_COMBINE_OPS = {
    "add": np.add,
    "subtract": np.subtract,
    "multiply": np.multiply,
    "divide": np.divide,
    "minimum": np.minimum,
    "maximum": np.maximum,
}


def _emit_records(args: argparse.Namespace, frame: pd.DataFrame) -> None:
    """Write a table to CSV (``--output``), dump JSON records, or print them.

    Args:
        args: Parsed args carrying ``output`` and ``json``.
        frame: The table to emit.
    """
    if getattr(args, "output", None) is not None:
        frame.to_csv(args.output, index=False)
        info_print(args, f"wrote {args.output}")
    else:
        records = json_sanitize(frame.to_dict(orient="records"))
        if args.json:
            print(json.dumps(records))
        else:
            for record in records:
                print(record)


def _cmd_slope(args: argparse.Namespace) -> int:
    """Handle ``mesh slope`` — per-face slope magnitude, written as a mesh file.

    Args:
        args: Parsed args with ``file``, ``output``, ``units``, ``var``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        values = mesh.terrain.slope(units=args.units, variable_name=args.var)
    mesh.variables.with_variable(
        "slope", np.asarray(values), location="face"
    ).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_aspect(args: argparse.Namespace) -> int:
    """Handle ``mesh aspect`` — per-face aspect, written as a mesh file.

    Args:
        args: Parsed args with ``file``, ``output``, ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        values = mesh.terrain.aspect(variable_name=args.var)
    mesh.variables.with_variable(
        "aspect", np.asarray(values), location="face"
    ).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_hillshade(args: argparse.Namespace) -> int:
    """Handle ``mesh hillshade`` — per-face shaded relief, written as a mesh file.

    Args:
        args: Parsed args with ``file``, ``output``, ``azimuth``, ``altitude``,
            ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        values = mesh.terrain.hillshade(
            azimuth=args.azimuth, altitude=args.altitude, variable_name=args.var
        )
    mesh.variables.with_variable(
        "hillshade", np.asarray(values), location="face"
    ).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_focal_mean(args: argparse.Namespace) -> int:
    """Handle ``mesh focal-mean`` — k-ring neighbourhood mean, written as a mesh file.

    Args:
        args: Parsed args with ``file``, ``output``, ``rings``, ``var``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        values = mesh.analysis.focal_mean(rings=args.rings, variable_name=args.var)
    mesh.variables.with_variable(
        "focal_mean", np.asarray(values), location="face"
    ).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_focal_std(args: argparse.Namespace) -> int:
    """Handle ``mesh focal-std`` — k-ring neighbourhood std, written as a mesh file.

    Args:
        args: Parsed args with ``file``, ``output``, ``rings``, ``var``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        values = mesh.analysis.focal_std(rings=args.rings, variable_name=args.var)
    mesh.variables.with_variable(
        "focal_std", np.asarray(values), location="face"
    ).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_focal_reduce(args: argparse.Namespace) -> int:
    """Handle ``mesh focal-reduce`` — aggregate each face's neighbourhood with a named reducer.

    The arbitrary-callable escape hatch of :meth:`pyramids.netcdf.ugrid.engines.analysis._MeshAnalysis.focal_apply`, surfaced for the
    shell: ``--reducer`` selects one of the named reducers (median, min, max, sum, range, var),
    since a callable has no command-line form. ``mean`` / ``std`` keep their own faster verbs.

    Args:
        args: Parsed args with ``file``, ``output``, ``reducer``, ``rings``, ``var``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    reducer = FOCAL_REDUCERS[args.reducer]
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        values = mesh.analysis.focal_apply(
            reducer, rings=args.rings, variable_name=args.var
        )
    mesh.variables.with_variable(
        f"focal_{args.reducer}", np.asarray(values), location="face"
    ).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_proximity(args: argparse.Namespace) -> int:
    """Handle ``mesh proximity`` — topological hop distance to target faces.

    Writes a mesh carrying the per-face hop count to the nearest target face
    (``0`` at a target, ``-1`` where unreachable).

    Args:
        args: Parsed args with ``file``, ``output``, ``target_faces``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    distances = mesh.analysis.proximity(np.asarray(args.target_faces))
    mesh.variables.with_variable(
        "proximity", np.asarray(distances), location="face"
    ).io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_sieve(args: argparse.Namespace) -> int:
    """Handle ``mesh sieve`` — drop value-connected face groups below a size.

    Args:
        args: Parsed args with ``file``, ``output``, ``threshold``, ``var``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        result = mesh.analysis.sieve(args.threshold, variable_name=args.var)
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_cluster(args: argparse.Namespace) -> int:
    """Handle ``mesh cluster`` — label connected faces whose values fall in a range.

    Args:
        args: Parsed args with ``file``, ``output``, ``lower``, ``upper``,
            ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        result = mesh.vector.cluster(args.lower, args.upper, variable_name=args.var)
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_binary_dilation(args: argparse.Namespace) -> int:
    """Handle ``mesh binary-dilation`` — grow a boolean face mask over neighbours.

    Args:
        args: Parsed args with ``file``, ``output``, ``iterations``,
            ``border_value``, ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        result = mesh.topology.binary_dilation(
            args.var, iterations=args.iterations, border_value=args.border_value
        )
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_binary_erosion(args: argparse.Namespace) -> int:
    """Handle ``mesh binary-erosion`` — shrink a boolean face mask at its border.

    Args:
        args: Parsed args with ``file``, ``output``, ``iterations``,
            ``border_value``, ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        result = mesh.topology.binary_erosion(
            args.var, iterations=args.iterations, border_value=args.border_value
        )
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_zonal_stats(args: argparse.Namespace) -> int:
    """Handle ``mesh zonal-stats`` — per-zone statistics of a mesh variable.

    The zones vector is reprojected onto the mesh CRS when both declare one and
    they differ. Writes a CSV with ``--output``, emits JSON records with
    ``--json``, or prints the records otherwise.

    Args:
        args: Parsed args with ``file``, ``zones``, ``var``, ``stats``,
            ``unweighted``, ``time_index``, ``output``, ``json``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    if args.output is not None:
        refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    zones = FeatureCollection.read_file(args.zones)
    if zones.crs is not None and mesh.crs is not None and zones.epsg != mesh.epsg:
        zones = zones.to_crs(mesh.epsg)
    with map_lookup_errors():
        table = mesh.analysis.zonal_stats(
            zones,
            variable_name=args.var,
            stats=tuple(args.stats),
            weighted=not args.unweighted,
            time_index=args.time_index,
        )
    _emit_records(args, table.reset_index(drop=True))
    return 0


def _cmd_histogram(args: argparse.Namespace) -> int:
    """Handle ``mesh histogram`` — the variable's value distribution as data.

    Writes a CSV of ``bin_left, bin_right, count`` with ``--output``, emits JSON
    records with ``--json``, or prints the records otherwise.

    Args:
        args: Parsed args with ``file``, ``bins``, ``range``, ``var``,
            ``output``, ``json``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    if args.output is not None:
        refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    low, high = (None, None) if args.range is None else args.range
    with map_lookup_errors():
        counts, edges = mesh.analysis.get_histogram(
            bins=args.bins, variable_name=args.var, min_value=low, max_value=high
        )
    frame = pd.DataFrame(
        {
            "bin_left": np.asarray(edges[:-1]),
            "bin_right": np.asarray(edges[1:]),
            "count": np.asarray(counts),
        }
    )
    _emit_records(args, frame)
    return 0


def _cmd_domain_area(args: argparse.Namespace) -> int:
    """Handle `mesh domain-area` — area of the mesh, or of the faces a variable holds data on.

    Args:
        args: Parsed args with `file`, `var`, `unit` and `json`.

    Returns:
        int: ``0`` on success.
    """
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        area = mesh.analysis.domain_area(variable_name=args.var, unit=args.unit)
    # `unit` mirrors the raster side's key so a script reading `result["unit"]` works on
    # either model; `band` is left out because a mesh has no bands (#1973). The unit defaults
    # to None here (planar/native units), so the text drops the label rather than print "None".
    text = f"{area} {args.unit}" if args.unit else f"{area}"
    emit(args, {"unit": args.unit, "area": float(area)}, text=text)
    return 0


def _cmd_count_domain_cells(args: argparse.Namespace) -> int:
    """Handle `mesh count-domain-cells` — number of faces, or of those holding data.

    Args:
        args: Parsed args with ``file``, ``var``, ``json``.

    Returns:
        int: ``0`` on success.
    """
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        count = mesh.analysis.count_domain_cells(variable_name=args.var)
    # Bare int in text mode, matching the raster side; `band` is raster-only (#1973).
    emit(args, {"count": int(count)}, text=str(int(count)))
    return 0


def _cmd_mesh_stats(args: argparse.Namespace) -> int:
    """Handle ``mesh analysis stats`` — min/max/mean/std of each data variable.

    Args:
        args: Parsed args with ``file``, ``output``, ``json``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    if getattr(args, "output", None) is not None:
        refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    table = mesh.analysis.stats().rename_axis("variable").reset_index()
    _emit_records(args, table)
    return 0


def _cmd_mesh_weighted(args: argparse.Namespace) -> int:
    """Handle ``mesh analysis weighted`` — the area-weighted statistic of a face variable.

    Args:
        args: Parsed args with ``file``, ``var``, ``how``, ``time_index``, ``q``, ``json``.

    Returns:
        int: ``0`` on success.
    """
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        value = mesh.selection.weighted(
            args.var, how=args.how, time_index=args.time_index, q=args.q
        )
    emit(args, {"weighted": float(value)}, text=f"weighted: {value}")
    return 0


def _cmd_mesh_combine(args: argparse.Namespace) -> int:
    """Handle ``mesh analysis combine`` — combine one variable of two meshes element by element.

    Args:
        args: Parsed args with ``file``, ``other``, ``op``, ``var``, ``output``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    other = MeshDataset.read_file(args.other)
    with map_lookup_errors():
        combined = mesh.analysis.combine(
            other, _COMBINE_OPS[args.op], variable_name=args.var
        )
    combined.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_mesh_extract_series(args: argparse.Namespace) -> int:
    """Handle ``mesh analysis extract-series`` — a variable's series at each feature, as CSV.

    Args:
        args: Parsed args with ``file``, ``features``, ``var``, ``layout``, ``output``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    features = FeatureCollection.read_file(args.features)
    if features.crs is not None and mesh.crs is not None and features.epsg != mesh.epsg:
        features = features.to_crs(mesh.epsg)
    with map_lookup_errors():
        sampling = mesh.analysis.extract_series(features, variable_name=args.var)
    sampling.to_dataframe(layout=args.layout).to_csv(args.output, index=False)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_footprint(args: argparse.Namespace) -> int:
    """Handle ``mesh footprint`` — the dissolved outline of the valid-value faces.

    Writes the outline polygon as a one-row vector file with ``--output``, else
    prints its WKT, bounds, and area. The area is omitted on a geographic CRS,
    where a planar polygon area would be meaningless square degrees.

    Args:
        args: Parsed args with ``file``, ``var``, ``output``, ``driver``,
            ``json``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        outline = mesh.analysis.footprint(variable_name=args.var)
    polygon = shapely.Polygon() if outline is None else outline.union_all()
    if args.output is not None:
        refuse_existing(args.output, args.overwrite)
        driver = resolve_vector_driver(args.output, args.driver)
        frame = gpd.GeoDataFrame(geometry=[polygon], crs=mesh.crs)
        FeatureCollection(frame).to_file(args.output, driver=driver)
        info_print(args, f"wrote {args.output}")
    else:
        # A polygon area in degrees is meaningless, so omit it on a geographic CRS exactly as
        # the raster footprint does, rather than printing a lon/lat area unconditionally (#1973).
        crs = mesh.crs
        is_geographic = crs is not None and crs.is_geographic
        payload = {
            "wkt": polygon.wkt,
            "bounds": [float(v) for v in polygon.bounds],
            "area": None if is_geographic else float(polygon.area),
        }
        if is_geographic:
            text = (
                f"wkt: {payload['wkt']}\n"
                f"bounds: {payload['bounds']}\n"
                "area: omitted — CRS is geographic (reproject for a real area, "
                "or use --json/--output for the geometry)"
            )
        else:
            text = "\n".join(f"{key}: {value}" for key, value in payload.items())
        emit(args, payload, text=text)
    return 0


def _points_frame(x: list[float], y: list[float], values: np.ndarray) -> pd.DataFrame:
    """Build a ``x, y, value`` table from parallel coordinate and value arrays.

    Args:
        x: Query x-coordinates.
        y: Query y-coordinates.
        values: Sampled values, one per point.

    Returns:
        pd.DataFrame: A table with ``x``, ``y`` and ``value`` columns.
    """
    return pd.DataFrame(
        {"x": np.asarray(x), "y": np.asarray(y), "value": np.asarray(values)}
    )


def _cmd_sample_point(args: argparse.Namespace) -> int:
    """Handle ``mesh sample-point`` — values at arbitrary ``(x, y)`` coordinates.

    Wraps :meth:`pyramids.netcdf.ugrid.engines.analysis._MeshAnalysis.sample`, picking the
    lookup the variable's location allows: the face containing the point, or the nearest node.

    Args:
        args: Parsed args with ``file``, ``x``, ``y``, ``var``, ``output``,
            ``json``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    if args.output is not None:
        refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        var = mesh._facade_variable("sample-point", args.var)
        values = mesh.analysis.sample(
            var.name,
            np.asarray(args.x),
            np.asarray(args.y),
            method="contains" if var.location == "face" else "nearest",
        )
    _emit_records(args, _points_frame(args.x, args.y, values))
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    """Handle ``mesh sample`` — element-resolved values at point locations.

    Args:
        args: Parsed args with ``file``, ``var``, ``x``, ``y``, ``method``,
            ``time_index``, ``output``, ``json``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    if args.output is not None:
        refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        values = mesh.analysis.sample(
            args.var,
            np.asarray(args.x),
            np.asarray(args.y),
            method=args.method,
            time_index=args.time_index,
        )
    _emit_records(args, _points_frame(args.x, args.y, values))
    return 0


def _cmd_sample_line(args: argparse.Namespace) -> int:
    """Handle ``mesh sample-line`` — one sample per face crossing along a line.

    The line is given as flat ``--coords x0 y0 x1 y1 …`` pairs.

    Args:
        args: Parsed args with ``file``, ``coords``, ``var``, ``output``,
            ``json``, ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--coords`` is not an even-length list of at least two
            ``(x, y)`` pairs.
    """
    if len(args.coords) < 4 or len(args.coords) % 2 != 0:
        raise ValueError(
            "--coords needs an even number of values (>= 2 x/y pairs), e.g. 0 0 5 5"
        )
    if args.output is not None:
        refuse_existing(args.output, args.overwrite)
    line = list(zip(args.coords[0::2], args.coords[1::2]))
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        distances, values, face_indices = mesh.analysis.sample_line(
            line, variable_name=args.var
        )
    frame = pd.DataFrame(
        {
            "distance": np.asarray(distances),
            "value": np.asarray(values),
            "face_index": np.asarray(face_indices),
        }
    )
    _emit_records(args, frame)
    return 0


def _cmd_sample_random(args: argparse.Namespace) -> int:
    """Handle ``mesh sample-random`` — draw ``n`` spatially random samples.

    Args:
        args: Parsed args with ``file``, ``n``, ``var``, ``seed``, ``output``,
            ``json``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    if args.output is not None:
        refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        x, y, values = mesh.analysis.sample_random(
            args.n, variable_name=args.var, seed=args.seed
        )
    _emit_records(args, _points_frame(list(x), list(y), values))
    return 0


def _cmd_contour(args: argparse.Namespace) -> int:
    """Handle ``mesh contour`` — trace iso-value contour lines into a vector file.

    ``--levels`` is a single integer (a level count) or several explicit levels.

    Args:
        args: Parsed args with ``file``, ``output``, ``levels``, ``var``,
            ``driver``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    driver = resolve_vector_driver(args.output, args.driver)
    levels = None
    if args.levels is not None:
        levels = int(args.levels[0]) if len(args.levels) == 1 else list(args.levels)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        gdf = mesh.vector.contour(levels, variable_name=args.var)
    FeatureCollection(gdf).to_file(args.output, driver=driver)
    info_print(args, f"wrote {args.output}")
    return 0


def _add_var(parser: argparse.ArgumentParser, required: bool = False) -> None:
    """Add the shared ``--var`` option to ``parser``.

    Args:
        parser: The sub-command parser to extend.
        required: Whether the variable must be given.
    """
    parser.add_argument("--var", required=required, help=_HELP_VAR)


def _add_overwrite(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--overwrite`` flag to ``parser``.

    Args:
        parser: The sub-command parser to extend.
    """
    parser.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)


def _register_terrain(msub: argparse._SubParsersAction) -> None:
    """Register the terrain / focal / proximity mesh-writing verbs.

    Args:
        msub: The ``mesh`` sub-command action to register on.
    """
    slope = msub.add_parser("slope", help="per-face slope magnitude")
    slope.add_argument("file", help=_HELP_MESH_FILE)
    slope.add_argument("output", help=_HELP_MESH_OUT)
    slope.add_argument(
        "--units",
        choices=["degrees", "radians"],
        default="degrees",
        help="slope units (default: degrees)",
    )
    _add_var(slope)
    _add_overwrite(slope)
    slope.set_defaults(func=_cmd_slope)

    aspect = msub.add_parser("aspect", help="per-face aspect (clockwise from north)")
    aspect.add_argument("file", help=_HELP_MESH_FILE)
    aspect.add_argument("output", help=_HELP_MESH_OUT)
    _add_var(aspect)
    _add_overwrite(aspect)
    aspect.set_defaults(func=_cmd_aspect)

    hill = msub.add_parser("hillshade", help="per-face shaded relief")
    hill.add_argument("file", help=_HELP_MESH_FILE)
    hill.add_argument("output", help=_HELP_MESH_OUT)
    hill.add_argument(
        "--azimuth", type=float, default=315.0, help="light azimuth (default: 315)"
    )
    hill.add_argument(
        "--altitude", type=float, default=45.0, help="light altitude (default: 45)"
    )
    _add_var(hill)
    _add_overwrite(hill)
    hill.set_defaults(func=_cmd_hillshade)

    fmean = msub.add_parser("focal-mean", help="k-ring neighbourhood mean")
    fmean.add_argument("file", help=_HELP_MESH_FILE)
    fmean.add_argument("output", help=_HELP_MESH_OUT)
    fmean.add_argument(
        "--rings",
        type=int,
        default=1,
        help=_HELP_RINGS,
    )
    _add_var(fmean)
    _add_overwrite(fmean)
    fmean.set_defaults(func=_cmd_focal_mean)

    fstd = msub.add_parser("focal-std", help="k-ring neighbourhood standard deviation")
    fstd.add_argument("file", help=_HELP_MESH_FILE)
    fstd.add_argument("output", help=_HELP_MESH_OUT)
    fstd.add_argument(
        "--rings",
        type=int,
        default=1,
        help=_HELP_RINGS,
    )
    _add_var(fstd)
    _add_overwrite(fstd)
    fstd.set_defaults(func=_cmd_focal_std)

    freduce = msub.add_parser(
        "focal-reduce", help="k-ring neighbourhood aggregated with a named reducer"
    )
    freduce.add_argument("file", help=_HELP_MESH_FILE)
    freduce.add_argument("output", help=_HELP_MESH_OUT)
    freduce.add_argument(
        "--reducer",
        required=True,
        choices=sorted(FOCAL_REDUCERS),
        help="neighbourhood reducer (mean/std have their own faster verbs)",
    )
    freduce.add_argument(
        "--rings",
        type=int,
        default=1,
        help=_HELP_RINGS,
    )
    _add_var(freduce)
    _add_overwrite(freduce)
    freduce.set_defaults(func=_cmd_focal_reduce)

    prox = msub.add_parser("proximity", help="topological hop distance to target faces")
    prox.add_argument("file", help=_HELP_MESH_FILE)
    prox.add_argument("output", help=_HELP_MESH_OUT)
    prox.add_argument(
        "--target-faces",
        dest="target_faces",
        nargs="+",
        type=int,
        required=True,
        help="zero-based face indices to measure distance from",
    )
    _add_overwrite(prox)
    prox.set_defaults(func=_cmd_proximity)


def _register_morphology(msub: argparse._SubParsersAction) -> None:
    """Register the value-grouping and boolean-morphology mesh-writing verbs.

    Args:
        msub: The ``mesh`` sub-command action to register on.
    """
    sieve = msub.add_parser("sieve", help="drop value-connected groups below a size")
    sieve.add_argument("file", help=_HELP_MESH_FILE)
    sieve.add_argument("output", help=_HELP_MESH_OUT)
    sieve.add_argument(
        "--threshold", type=int, required=True, help="minimum group size to keep"
    )
    _add_var(sieve)
    _add_overwrite(sieve)
    sieve.set_defaults(func=_cmd_sieve)

    cluster = msub.add_parser(
        "cluster", help="label connected faces whose values fall in a range"
    )
    cluster.add_argument("file", help=_HELP_MESH_FILE)
    cluster.add_argument("output", help=_HELP_MESH_OUT)
    cluster.add_argument(
        "--lower", type=float, required=True, help="lower bound of the value range"
    )
    cluster.add_argument(
        "--upper", type=float, required=True, help="upper bound of the value range"
    )
    _add_var(cluster)
    _add_overwrite(cluster)
    cluster.set_defaults(func=_cmd_cluster)

    dilate = msub.add_parser(
        "binary-dilation", help="grow a boolean face mask over its neighbours"
    )
    dilate.add_argument("file", help=_HELP_MESH_FILE)
    dilate.add_argument("output", help=_HELP_MESH_OUT)
    dilate.add_argument(
        "--iterations", type=int, default=1, help="how many times to grow (default: 1)"
    )
    dilate.add_argument(
        "--border-value",
        dest="border_value",
        action="store_true",
        help="treat the region outside the mesh as True",
    )
    _add_var(dilate)
    _add_overwrite(dilate)
    dilate.set_defaults(func=_cmd_binary_dilation)

    erode = msub.add_parser(
        "binary-erosion", help="shrink a boolean face mask at its border"
    )
    erode.add_argument("file", help=_HELP_MESH_FILE)
    erode.add_argument("output", help=_HELP_MESH_OUT)
    erode.add_argument(
        "--iterations",
        type=int,
        default=1,
        help="how many times to shrink (default: 1)",
    )
    erode.add_argument(
        "--border-value",
        dest="border_value",
        action="store_true",
        help="treat the region outside the mesh as True",
    )
    _add_var(erode)
    _add_overwrite(erode)
    erode.set_defaults(func=_cmd_binary_erosion)


def _register_summaries(msub: argparse._SubParsersAction) -> None:
    """Register the printing / vector-summary verbs.

    Args:
        msub: The ``mesh`` sub-command action to register on.
    """
    zonal = msub.add_parser(
        "zonal-stats", help="per-zone statistics of a mesh variable"
    )
    zonal.add_argument("file", help=_HELP_MESH_FILE)
    zonal.add_argument("zones", help="polygon vector file defining the zones")
    _add_var(zonal, required=True)
    zonal.add_argument(
        "--stats",
        nargs="+",
        default=["mean"],
        help="stats to compute: mean sum min max std … (default: mean)",
    )
    zonal.add_argument(
        "--unweighted",
        action="store_true",
        help="weight each face equally instead of by its area",
    )
    zonal.add_argument(
        "--time-index",
        dest="time_index",
        type=int,
        default=0,
        help="time step to summarise (default: 0)",
    )
    zonal.add_argument("--output", help="write the table to this CSV path")
    zonal.add_argument("--json", action="store_true", help=_HELP_JSON)
    _add_overwrite(zonal)
    zonal.set_defaults(func=_cmd_zonal_stats)

    hist = msub.add_parser(
        "histogram", help="the variable's value distribution as data"
    )
    hist.add_argument("file", help=_HELP_MESH_FILE)
    hist.add_argument(
        "--bins",
        type=int,
        default=256,
        help="number of equal-width bins (default: 256)",
    )
    hist.add_argument(
        "--range",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="value range to bin within (default: the data range)",
    )
    _add_var(hist)
    hist.add_argument(
        "--output", help="write bin_left/bin_right/count to this CSV path"
    )
    hist.add_argument("--json", action="store_true", help=_HELP_JSON)
    _add_overwrite(hist)
    hist.set_defaults(func=_cmd_histogram)

    area = msub.add_parser(
        "domain-area", help="area of the mesh, or of the faces a variable holds data on"
    )
    area.add_argument("file", help=_HELP_MESH_FILE)
    _add_var(area)
    area.add_argument(
        "--unit",
        choices=("m2", "km2", "ha"),
        help="measure on the ground in this unit (default: the mesh's coordinate units)",
    )
    area.add_argument("--json", action="store_true", help=_HELP_JSON)
    area.set_defaults(func=_cmd_domain_area)

    count = msub.add_parser(
        "count-domain-cells",
        help="number of faces, or of those a variable holds data on",
    )
    count.add_argument("file", help=_HELP_MESH_FILE)
    _add_var(count)
    count.add_argument("--json", action="store_true", help=_HELP_JSON)
    count.set_defaults(func=_cmd_count_domain_cells)

    footprint = msub.add_parser(
        "footprint", help="dissolved outline of the valid-value faces"
    )
    footprint.add_argument("file", help=_HELP_MESH_FILE)
    _add_var(footprint)
    footprint.add_argument(
        "--output", help="write the outline polygon to this vector path"
    )
    footprint.add_argument("--driver", help=_HELP_DRIVER)
    footprint.add_argument("--json", action="store_true", help=_HELP_JSON)
    _add_overwrite(footprint)
    footprint.set_defaults(func=_cmd_footprint)

    stats = msub.add_parser("stats", help="min/max/mean/std of each data variable")
    stats.add_argument("file", help=_HELP_MESH_FILE)
    stats.add_argument("--output", help="write the table to this CSV path")
    stats.add_argument("--json", action="store_true", help=_HELP_JSON)
    _add_overwrite(stats)
    stats.set_defaults(func=_cmd_mesh_stats)

    weighted = msub.add_parser(
        "weighted", help="area-weighted statistic of a face variable"
    )
    weighted.add_argument("file", help=_HELP_MESH_FILE)
    _add_var(weighted, required=True)
    weighted.add_argument(
        "--how",
        default="mean",
        help="statistic: mean, sum, sum_of_weights, std, var, quantile (default: mean)",
    )
    weighted.add_argument(
        "--time-index",
        dest="time_index",
        type=int,
        default=0,
        help="time step for a temporal variable (default: 0)",
    )
    weighted.add_argument(
        "--q", type=float, default=None, help="quantile in [0, 1] when --how quantile"
    )
    weighted.add_argument("--json", action="store_true", help=_HELP_JSON)
    weighted.set_defaults(func=_cmd_mesh_weighted)

    combine = msub.add_parser(
        "combine", help="combine one variable of two meshes element by element"
    )
    combine.add_argument("file", help=_HELP_MESH_FILE)
    combine.add_argument("other", help="second mesh, on the same topology")
    combine.add_argument("output", help=_HELP_MESH_OUT)
    combine.add_argument(
        "--op",
        required=True,
        choices=sorted(_COMBINE_OPS),
        help="element-wise binary operation",
    )
    _add_var(combine)
    _add_overwrite(combine)
    combine.set_defaults(func=_cmd_mesh_combine)

    series = msub.add_parser(
        "extract-series", help="a variable's series at each feature, as CSV"
    )
    series.add_argument("file", help=_HELP_MESH_FILE)
    series.add_argument("output", help="destination CSV path")
    series.add_argument(
        "--features", required=True, help="point vector file of the stations to read at"
    )
    _add_var(series, required=True)
    series.add_argument(
        "--layout",
        default="long",
        choices=("long", "wide"),
        help="CSV layout (default: long)",
    )
    _add_overwrite(series)
    series.set_defaults(func=_cmd_mesh_extract_series)


def _register_sampling(msub: argparse._SubParsersAction) -> None:
    """Register the point / line / random sampling and contour verbs.

    Args:
        msub: The ``mesh`` sub-command action to register on.
    """
    sample_point = msub.add_parser(
        "sample-point",
        help="variable values at arbitrary x/y coordinates, at the first step",
    )
    sample_point.add_argument("file", help=_HELP_MESH_FILE)
    sample_point.add_argument(
        "--x", nargs="+", type=float, required=True, help="query x-coordinate(s)"
    )
    sample_point.add_argument(
        "--y", nargs="+", type=float, required=True, help="query y-coordinate(s)"
    )
    _add_var(sample_point)
    sample_point.add_argument("--output", help=_HELP_CSV_OUT)
    sample_point.add_argument("--json", action="store_true", help=_HELP_JSON)
    _add_overwrite(sample_point)
    sample_point.set_defaults(func=_cmd_sample_point)

    sample = msub.add_parser(
        "sample", help="element-resolved values at point locations"
    )
    sample.add_argument("file", help=_HELP_MESH_FILE)
    _add_var(sample, required=True)
    sample.add_argument(
        "--x", nargs="+", type=float, required=True, help="query x-coordinate(s)"
    )
    sample.add_argument(
        "--y", nargs="+", type=float, required=True, help="query y-coordinate(s)"
    )
    sample.add_argument(
        "--method",
        choices=["contains", "nearest"],
        default="contains",
        help="how a point resolves to an element (default: contains)",
    )
    sample.add_argument(
        "--time-index",
        dest="time_index",
        type=int,
        default=0,
        help="time step to sample (default: 0)",
    )
    sample.add_argument("--output", help=_HELP_CSV_OUT)
    sample.add_argument("--json", action="store_true", help=_HELP_JSON)
    _add_overwrite(sample)
    sample.set_defaults(func=_cmd_sample)

    sample_line = msub.add_parser(
        "sample-line", help="one sample per face crossing along a line"
    )
    sample_line.add_argument("file", help=_HELP_MESH_FILE)
    sample_line.add_argument(
        "--coords",
        nargs="+",
        type=float,
        required=True,
        help="flat x/y pairs defining the line, e.g. 0 0 5 5",
    )
    _add_var(sample_line)
    sample_line.add_argument(
        "--output", help="write distance/value/face_index to this CSV path"
    )
    sample_line.add_argument("--json", action="store_true", help=_HELP_JSON)
    _add_overwrite(sample_line)
    sample_line.set_defaults(func=_cmd_sample_line)

    sample_random = msub.add_parser(
        "sample-random", help="draw spatially random samples from the domain"
    )
    sample_random.add_argument("file", help=_HELP_MESH_FILE)
    sample_random.add_argument(
        "-n", "--n", type=int, required=True, help="number of samples"
    )
    _add_var(sample_random)
    sample_random.add_argument("--seed", type=int, help="RNG seed for reproducibility")
    sample_random.add_argument("--output", help=_HELP_CSV_OUT)
    sample_random.add_argument("--json", action="store_true", help=_HELP_JSON)
    _add_overwrite(sample_random)
    sample_random.set_defaults(func=_cmd_sample_random)

    contour = msub.add_parser(
        "contour", help="trace iso-value contour lines to a vector"
    )
    contour.add_argument("file", help=_HELP_MESH_FILE)
    contour.add_argument("output", help=_HELP_VECTOR_OUT)
    contour.add_argument(
        "--levels",
        nargs="+",
        type=float,
        help="a single level count, or several explicit levels (default: 10)",
    )
    _add_var(contour)
    contour.add_argument("--driver", help=_HELP_DRIVER)
    _add_overwrite(contour)
    contour.set_defaults(func=_cmd_contour)


def _cmd_polyfit(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh polyfit`` — per-element polynomial trend along time.

    Fits a degree-``d`` polynomial to each element's time series and writes the coefficients
    (highest power first) as a mesh file, the time axis replaced by a ``coefficient`` axis.

    Args:
        args: Parsed args with ``file``, ``output``, ``degree``, ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        result = mesh.selection.polyfit(args.degree, variable_name=args.var)
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _parse_p0(raw: str | None) -> list[float] | None:
    """Parse a ``--p0`` string of comma-separated floats into initial guesses.

    Args:
        raw: The raw ``--p0`` value, or ``None`` when the flag was omitted.

    Returns:
        list[float] | None: The parsed guesses, or ``None`` for "let curve_fit default them".
    """
    if raw is None:
        return None
    return [float(piece) for piece in raw.split(",")]


def _cmd_curvefit(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh curvefit`` — fit a named model per element along time.

    The arbitrary-callable escape hatch of :meth:`pyramids.netcdf.ugrid.engines.selection._MeshSelection.curvefit`, surfaced for the shell:
    ``--model`` selects one of the named models (:data:`CURVE_MODELS`), since the model callable
    has no command-line form. The time axis is replaced by a ``parameter`` axis carrying the
    fitted parameters; an element whose fit does not converge yields ``NaN`` parameters.

    Args:
        args: Parsed args with ``file``, ``output``, ``model``, ``p0``, ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    model = CURVE_MODELS[args.model]
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        result = mesh.selection.curvefit(
            model, p0=_parse_p0(args.p0), variable_name=args.var
        )
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_mann_kendall(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh analysis mann-kendall` — per-element trend test.

    Replaces the time axis with a 4-band `statistic` axis (`tau`, `p_value`,
    `direction`, `sens_slope`), matching the `nc` / `collection` siblings.

    Args:
        args: Parsed args with `file`, `output`, `var`, `alpha`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        result = mesh.selection.mann_kendall(variable_name=args.var, alpha=args.alpha)
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_harmonic(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh analysis harmonic` — per-element seasonal decomposition.

    Replaces the time axis with a `harmonic` axis of length `2 * n_harmonics + 1`.

    Args:
        args: Parsed args with `file`, `output`, `var`, `n_harmonics`,
            `period`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        result = mesh.selection.harmonic(
            variable_name=args.var, n_harmonics=args.n_harmonics, period=args.period
        )
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_anomaly(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh analysis anomaly` — per-element climatological departure.

    Keeps the time axis; each step becomes its anomaly (or z-score) against the normal
    for its calendar group.

    Args:
        args: Parsed args with `file`, `output`, `var`, `climatology`, `z`,
            `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    mesh = MeshDataset.read_file(args.file)
    with map_lookup_errors():
        result = mesh.selection.anomaly(
            variable_name=args.var, climatology=args.climatology, z=args.z
        )
    result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _register_trend(msub: argparse._SubParsersAction) -> None:
    """Register the statistical trend verbs on the `mesh analysis` sub-command action.

    Args:
        msub: The `mesh analysis` group's `add_subparsers` action.
    """
    mk = msub.add_parser(
        "mann-kendall", help="Mann-Kendall trend test with Sen's slope, per element"
    )
    mk.add_argument("file", help=_HELP_MESH_FILE)
    mk.add_argument("output", help=_HELP_MESH_OUT)
    mk.add_argument(
        "--alpha", type=float, default=0.05, help="two-sided significance level"
    )
    _add_var(mk)
    _add_overwrite(mk)
    mk.set_defaults(func=_cmd_mann_kendall)

    hm = msub.add_parser(
        "harmonic", help="harmonic (seasonal) decomposition per element"
    )
    hm.add_argument("file", help=_HELP_MESH_FILE)
    hm.add_argument("output", help=_HELP_MESH_OUT)
    hm.add_argument(
        "--n-harmonics",
        dest="n_harmonics",
        type=int,
        default=2,
        help="number of harmonics K (>= 1)",
    )
    hm.add_argument(
        "--period", type=float, default=365.25, help="fundamental period in days"
    )
    _add_var(hm)
    _add_overwrite(hm)
    hm.set_defaults(func=_cmd_harmonic)

    an = msub.add_parser(
        "anomaly", help="departure from a per-calendar-group climatology"
    )
    an.add_argument("file", help=_HELP_MESH_FILE)
    an.add_argument("output", help=_HELP_MESH_OUT)
    an.add_argument(
        "--climatology",
        default="month",
        choices=("month", "doy"),
        help="group by calendar month or day-of-year",
    )
    an.add_argument(
        "--no-z",
        dest="z",
        action="store_false",
        help="return the plain departure x - mu instead of a z-score",
    )
    _add_var(an)
    _add_overwrite(an)
    an.set_defaults(func=_cmd_anomaly, z=True)


def _register_fitting(msub: argparse._SubParsersAction) -> None:
    """Register the along-time fitting verbs on the ``mesh`` sub-command action.

    Args:
        msub: The ``mesh`` group's ``add_subparsers`` action.
    """
    pf = msub.add_parser(
        "polyfit", help="per-element polynomial trend along time (writes coefficients)"
    )
    pf.add_argument("file", help=_HELP_MESH_FILE)
    pf.add_argument("output", help=_HELP_MESH_OUT)
    pf.add_argument(
        "--degree", "-d", type=int, required=True, help="polynomial degree (>= 0)"
    )
    _add_var(pf)
    _add_overwrite(pf)
    pf.set_defaults(func=_cmd_polyfit)

    cf = msub.add_parser(
        "curvefit",
        help="per-element fit of a named model along time (writes parameters)",
    )
    cf.add_argument("file", help=_HELP_MESH_FILE)
    cf.add_argument("output", help=_HELP_MESH_OUT)
    cf.add_argument(
        "--model",
        required=True,
        choices=sorted(CURVE_MODELS),
        help="model to fit (polynomial trends use 'polyfit')",
    )
    cf.add_argument(
        "--p0",
        default=None,
        help="initial guesses, comma-separated (e.g. 1,0.5); the non-linear models usually need "
        "a scaled guess on a seconds-based time axis or the fit returns all-NaN",
    )
    _add_var(cf)
    _add_overwrite(cf)
    cf.set_defaults(func=_cmd_curvefit)


def add_ugrid_analysis_commands(msub: argparse._SubParsersAction) -> None:
    """Register the mesh analysis / terrain verbs on the ``mesh`` sub-command action.

    Args:
        msub: The ``add_subparsers`` action of the ``mesh`` group parser, onto
            which each analysis verb is registered.
    """
    _register_terrain(msub)
    _register_morphology(msub)
    _register_summaries(msub)
    _register_sampling(msub)
    _register_fitting(msub)
    _register_trend(msub)
