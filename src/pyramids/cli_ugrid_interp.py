"""UGRID mesh interpolation / fill / time / calculus commands — ``pyramids mesh …``.

Thin wrappers over :class:`pyramids.netcdf.ugrid.MeshDataset` for the theme that reads a
mesh, applies one along-time / along-value transform, and writes a new mesh file:

- interpolation onto another mesh or new time coordinates (``interp-like``, ``interp-time``);
- calendar handling (``convert-calendar``, ``interp-calendar``);
- the fill family (``interpolate-na``, ``fillna``, ``ffill``, ``bfill``, ``fill-na-spatial``,
  ``laplace-interpolate``) — names confirmed against the live class after the #1463 rename;
- windowed reductions (``resample``, ``rolling``, ``coarsen``);
- the along-time calculus (``integrate``, ``cumulative-integrate``, ``differentiate``);
- and the per-variable value transforms (``convert-units``, ``shift``, ``dropna``).

Each command maps 1:1 onto an existing ``MeshDataset`` method; no mesh logic lives here. The
output is written with :meth:`pyramids.netcdf.ugrid.engines.io._MeshIO.to_file`. Two theme methods have no CLI surface:
``curvefit`` takes a Python callable (``func``) a shell cannot supply, and ``polyfit`` returns
a variable on a ``coefficient`` dimension that ``MeshDataset.to_file`` cannot yet serialize
(it raises ``RuntimeError: Illegal numpy array rank 2``), so there is no mesh file to write.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

from pyramids._cli_shared import info_print, map_lookup_errors, refuse_existing
from pyramids.netcdf.ugrid import MeshDataset

_HELP_MESH_FILE = "UGRID NetCDF path"
_HELP_OUTPUT = "destination mesh path (.nc keeps it a UGRID NetCDF)"
_HELP_OVERWRITE = "replace the output if it already exists"
_HELP_VAR = "data variable to act on; required only when the mesh has >1 data variable"
_HELP_DIM = "the dimension to operate along (default: the time dimension)"
_HELP_LIMIT = "maximum number of consecutive gaps to fill (default: no limit)"
_HELP_SKIPNA = "exclude missing values from the reduction (default: on)"


def _apply(
    args: argparse.Namespace, transform: Callable[[MeshDataset], MeshDataset]
) -> int:
    """Read the input mesh, apply ``transform``, and write the result to ``args.output``.

    Centralises the overwrite guard, the ``KeyError``/``IndexError`` remap (so a typo'd
    ``--var`` / ``--dim`` is a clean user error rather than an "unexpected failure"), and the
    quiet-aware success line that every command in this group shares.

    Args:
        args: Parsed args carrying ``file``, ``output``, ``overwrite`` (and the quiet flag).
        transform: A callable mapping the opened mesh to the mesh to write.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``args.output`` exists without ``--overwrite``, or a variable/dimension
            token is not part of the mesh (remapped from ``KeyError``/``IndexError``).
    """
    refuse_existing(args.output, args.overwrite)
    with map_lookup_errors():
        mesh = MeshDataset.read_file(args.file)
        result = transform(mesh)
        result.io.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_mesh_interp_like(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh interp-like`` — interpolate onto another mesh's grid.

    Args:
        args: Parsed args with ``file``, ``output``, ``other``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args, lambda mesh: mesh.selection.interp_like(MeshDataset.read_file(args.other))
    )


def _cmd_mesh_interp_time(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh interp-time`` — resample variables onto new time coordinates.

    Args:
        args: Parsed args with ``file``, ``output``, ``time``, ``method``, ``bounds``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.selection.interp_time(
            args.time, method=args.method, bounds=args.bounds
        ),
    )


def _cmd_mesh_interp_calendar(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh interp-calendar`` — interpolate onto a target's time axis.

    Args:
        args: Parsed args with ``file``, ``output``, ``target``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.selection.interp_calendar(MeshDataset.read_file(args.target)),
    )


def _cmd_mesh_convert_calendar(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh convert-calendar`` — recast the time axis to a calendar.

    Args:
        args: Parsed args with ``file``, ``output``, ``calendar``, ``align_on``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.selection.convert_calendar(
            args.calendar, align_on=args.align_on
        ),
    )


def _cmd_mesh_interpolate_na(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh interpolate-na`` — fill gaps by interpolating along a dimension.

    Args:
        args: Parsed args with ``file``, ``output``, ``method``, ``limit``,
            ``use_coordinate``, ``dim``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.selection.interpolate_na(
            method=args.method,
            limit=args.limit,
            use_coordinate=args.use_coordinate,
            dim=args.dim,
        ),
    )


def _cmd_mesh_fillna(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh fillna`` — replace missing values with a constant.

    Args:
        args: Parsed args with ``file``, ``output``, ``value``, ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args, lambda mesh: mesh.analysis.fillna(args.value, variable_name=args.var)
    )


def _cmd_mesh_ffill(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh ffill`` — forward-fill gaps along a dimension.

    Args:
        args: Parsed args with ``file``, ``output``, ``limit``, ``dim``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args, lambda mesh: mesh.selection.ffill(limit=args.limit, dim=args.dim)
    )


def _cmd_mesh_bfill(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh bfill`` — back-fill gaps along a dimension.

    Args:
        args: Parsed args with ``file``, ``output``, ``limit``, ``dim``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args, lambda mesh: mesh.selection.bfill(limit=args.limit, dim=args.dim)
    )


def _cmd_mesh_fill_na_spatial(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh fill-na-spatial`` — fill gaps from nearby cells in space.

    Args:
        args: Parsed args with ``file``, ``output``, ``var``, ``max_distance``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.analysis.fill_na_spatial(
            variable_name=args.var, max_distance=args.max_distance
        ),
    )


def _cmd_mesh_laplace_interpolate(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh laplace-interpolate`` — fill gaps by solving Laplace's equation.

    Args:
        args: Parsed args with ``file``, ``output``, ``var``, ``use_weights``,
            ``direct_solve``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.analysis.laplace_interpolate(
            variable_name=args.var,
            use_weights=args.use_weights,
            direct_solve=args.direct_solve,
        ),
    )


def _cmd_mesh_resample(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh resample`` — bin the time axis to a frequency and reduce.

    Args:
        args: Parsed args with ``file``, ``output``, ``freq``, ``how``, ``skipna``, ``q``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.spatial.resample(
            args.freq, args.how, skipna=args.skipna, q=args.q
        ),
    )


def _cmd_mesh_rolling(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh rolling`` — a moving-window reduction along a dimension.

    Args:
        args: Parsed args with ``file``, ``output``, ``window``, ``how``, ``center``,
            ``min_periods``, ``q``, ``dim``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.selection.rolling(
            args.window,
            args.how,
            center=args.center,
            min_periods=args.min_periods,
            q=args.q,
            dim=args.dim,
        ),
    )


def _cmd_mesh_coarsen(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh coarsen`` — block-reduce the time axis by a window.

    ``--boundary`` decides how a trailing partial block is treated, ``--skipna`` whether a gap
    inside a block poisons it, and ``--q`` supplies the quantile for ``--how quantile`` --
    the three options #1816 added to `MeshDataset.coarsen`, mirroring
    ``pyramids nc coarsen``, which has carried them all along.

    Args:
        args: Parsed args with ``file``, ``output``, ``window``, ``how``, ``var``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.selection.coarsen(
            args.window,
            args.how,
            variable_name=args.var,
            boundary=args.boundary,
            skipna=args.skipna,
            q=args.q,
        ),
    )


def _cmd_mesh_integrate(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh integrate`` — integrate a variable over the time axis.

    Args:
        args: Parsed args with ``file``, ``output``, ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.integrate(variable_name=args.var))


def _cmd_mesh_cumulative_integrate(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh cumulative-integrate`` — running integral along the time axis.

    Args:
        args: Parsed args with ``file``, ``output``, ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args, lambda mesh: mesh.selection.cumulative_integrate(variable_name=args.var)
    )


def _cmd_mesh_differentiate(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh differentiate`` — derivative of a variable along the time axis.

    Args:
        args: Parsed args with ``file``, ``output``, ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args, lambda mesh: mesh.selection.differentiate(variable_name=args.var)
    )


def _cmd_mesh_diff(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh diff` — the n-th discrete difference along time.

    Args:
        args: Parsed args with `file`, `output`, `n`, `label`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.diff(args.n, label=args.label))


def _cmd_mesh_rank(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh rank` — rank each element's values along time.

    Args:
        args: Parsed args with `file`, `output`, `var`, `pct`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    return _apply(
        args, lambda mesh: mesh.selection.rank(variable_name=args.var, pct=args.pct)
    )


def _cmd_mesh_sortby(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh sortby` — sort the time axis by its coordinate.

    Args:
        args: Parsed args with `file`, `output`, `ascending`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.sortby(ascending=args.ascending))


def _cmd_mesh_cumsum(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh cumsum` — running sum along time.

    Args:
        args: Parsed args with `file`, `output`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.cumsum(skipna=args.skipna))


def _cmd_mesh_cumprod(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh cumprod` — running product along time.

    Args:
        args: Parsed args with `file`, `output`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.cumprod(skipna=args.skipna))


def _cmd_mesh_argmin(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh argmin` — index of the minimum along time.

    Args:
        args: Parsed args with `file`, `output`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.argmin(skipna=args.skipna))


def _cmd_mesh_argmax(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh argmax` — index of the maximum along time.

    Args:
        args: Parsed args with `file`, `output`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.argmax(skipna=args.skipna))


def _cmd_mesh_idxmin(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh idxmin` — coordinate of the minimum along time.

    Args:
        args: Parsed args with `file`, `output`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.idxmin(skipna=args.skipna))


def _cmd_mesh_idxmax(args: argparse.Namespace) -> int:
    """Handle `pyramids mesh idxmax` — coordinate of the maximum along time.

    Args:
        args: Parsed args with `file`, `output`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.idxmax(skipna=args.skipna))


def _cmd_mesh_convert_units(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh convert-units`` — convert a variable to target units.

    Args:
        args: Parsed args with ``file``, ``output``, ``target``, ``var``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args, lambda mesh: mesh.convert_units(args.target, variable_name=args.var)
    )


def _cmd_mesh_shift(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh shift`` — shift values along the time axis by ``--periods``.

    Args:
        args: Parsed args with ``file``, ``output``, ``periods``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.shift(args.periods))


def _cmd_mesh_dropna(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh dropna`` — drop time steps that carry missing values.

    Args:
        args: Parsed args with ``file``, ``output``, ``how``, ``thresh``, ``dim``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.selection.dropna(args.how, thresh=args.thresh, dim=args.dim),
    )


def _cmd_mesh_reduce(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced reduce`` — collapse the time axis with an aggregation.

    Args:
        args: Parsed args with ``file``, ``output``, ``how``, ``skipna``, ``q``, ``groupby``,
            ``min_count``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args,
        lambda mesh: mesh.selection.reduce(
            args.how,
            skipna=args.skipna,
            q=args.q,
            groupby=args.groupby,
            min_count=args.min_count,
        ),
    )


def _cmd_mesh_cumulative(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced cumulative`` — running total or product along time.

    Args:
        args: Parsed args with ``file``, ``output``, ``how`` (``sum``/``prod``), ``overwrite``.

    Returns:
        int: ``0`` on success.
    """

    def _transform(mesh: MeshDataset) -> MeshDataset:
        accessor = mesh.selection.cumulative()
        return accessor.prod() if args.how == "prod" else accessor.sum()

    return _apply(args, _transform)


def _cmd_mesh_interp(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced interp`` — interpolate time onto new values.

    The xarray ``interp(time=...)`` spelling; forwards to the same place ``interp-time`` does.

    Args:
        args: Parsed args with ``file``, ``output``, ``time``, ``method``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args, lambda mesh: mesh.selection.interp(method=args.method, time=args.time)
    )


def _cmd_mesh_pad(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced pad`` — extend the time axis with a constant fill.

    Args:
        args: Parsed args with ``file``, ``output``, ``width``, ``mode``, ``value``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    if len(args.width) not in (1, 2):
        raise ValueError(
            f"--width takes one value (both sides) or two (before after), got "
            f"{len(args.width)}: {args.width}"
        )
    width: int | tuple[int, int] = (
        (int(args.width[0]), int(args.width[1]))
        if len(args.width) == 2
        else int(args.width[0])
    )
    return _apply(
        args,
        lambda mesh: mesh.selection.pad(
            mode=args.mode, constant_values=args.value, time=width
        ),
    )


def _cmd_mesh_rolling_exp(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced rolling-exp`` — exponentially-weighted smoothing.

    Args:
        args: Parsed args with ``file``, ``output``, ``alpha``, ``how``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args, lambda mesh: mesh.selection.rolling_exp(args.alpha, how=args.how)
    )


def _cmd_mesh_groupby_bins(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced groupby-bins`` — bin the time axis and reduce each bin.

    ``--bins`` is a single integer (that many equal-width bins) or two-plus explicit edges.

    Args:
        args: Parsed args with ``file``, ``output``, ``bins``, ``how``, ``right``,
            ``include_lowest``, ``skipna``, ``q``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    bins: int | list[float] = (
        int(args.bins[0])
        if len(args.bins) == 1
        else [float(edge) for edge in args.bins]
    )
    return _apply(
        args,
        lambda mesh: mesh.selection.groupby_bins(
            bins,
            how=args.how,
            right=args.right,
            include_lowest=args.include_lowest,
            skipna=args.skipna,
            q=args.q,
        ),
    )


def _cmd_mesh_assign_coords(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced assign-coords`` — replace the time stamps in place.

    Args:
        args: Parsed args with ``file``, ``output``, ``time``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.assign_coords(time=args.time))


def _parse_dim_renames(tokens: list[str]) -> dict[str, str]:
    """Parse ``OLD=NEW`` dimension-rename tokens into a mapping.

    Args:
        tokens: One or more ``OLD=NEW`` strings.

    Returns:
        dict[str, str]: The ``{old: new}`` mapping.

    Raises:
        ValueError: A token is not of the form ``OLD=NEW``.
    """
    mapping: dict[str, str] = {}
    for token in tokens:
        if token.count("=") != 1 or token.startswith("=") or token.endswith("="):
            raise ValueError(
                f"--map expects OLD=NEW tokens, got {token!r}; e.g. --map face=element"
            )
        old, new = token.split("=")
        mapping[old] = new
    return mapping


def _cmd_mesh_rename_dims(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced rename-dims`` — relabel declared dimensions.

    Args:
        args: Parsed args with ``file``, ``output``, ``map`` (``OLD=NEW`` tokens),
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    names = _parse_dim_renames(args.map)
    return _apply(args, lambda mesh: mesh.selection.rename_dims(names))


def _cmd_mesh_drop_dims(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced drop-dims`` — drop variables spanning a dimension.

    Args:
        args: Parsed args with ``file``, ``output``, ``dims``, ``errors``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(
        args, lambda mesh: mesh.selection.drop_dims(args.dims, errors=args.errors)
    )


def _cmd_mesh_set_coords(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced set-coords`` — promote variables to aux coordinates.

    Args:
        args: Parsed args with ``file``, ``output``, ``names``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.set_coords(args.names))


def _cmd_mesh_reset_coords(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced reset-coords`` — demote aux coordinates to variables.

    Args:
        args: Parsed args with ``file``, ``output``, ``names`` (``None`` means all),
            ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    return _apply(args, lambda mesh: mesh.selection.reset_coords(args.names))


def _cmd_mesh_update(args: argparse.Namespace) -> int:
    """Handle ``pyramids mesh advanced update`` — write another mesh's variables in.

    ``MeshDataset.selection.update`` mutates in place and returns ``None``; the mutated mesh is
    what gets written.

    Args:
        args: Parsed args with ``file``, ``output``, ``other``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """

    def _transform(mesh: MeshDataset) -> MeshDataset:
        mesh.selection.update(MeshDataset.read_file(args.other))
        return mesh

    return _apply(args, _transform)


def _add_writer_io(parser: argparse.ArgumentParser) -> None:
    """Add the ``file`` / ``output`` / ``--overwrite`` triad shared by every command.

    Args:
        parser: The subcommand parser to extend.
    """
    parser.add_argument("file", help=_HELP_MESH_FILE)
    parser.add_argument("output", help=_HELP_OUTPUT)
    parser.add_argument("--overwrite", action="store_true", help=_HELP_OVERWRITE)


def add_ugrid_interp_commands(
    msub: argparse._SubParsersAction, advanced: argparse._SubParsersAction | None = None
) -> None:
    """Register the interp/fill/time/calculus ``mesh`` commands on ``msub``.

    Args:
        msub: The ``mesh`` group's ``add_subparsers`` action (shared with the Phase 1
        advanced: The cross-cutting ``advanced`` group's subparsers action, or ``None``.
            When given, rarely-one-shot primitive verbs register there instead of on the
            main subsystem; isolation parsers omit it so those verbs stay flat locally.
            ``mesh`` commands).
    """
    adv = advanced or msub
    m_il = msub.add_parser("interp-like", help="interpolate onto another mesh's grid")
    _add_writer_io(m_il)
    m_il.add_argument(
        "--other", required=True, help="mesh whose grid/time axis the output adopts"
    )
    m_il.set_defaults(func=_cmd_mesh_interp_like)

    m_it = msub.add_parser(
        "interp-time", help="resample variables onto new time coordinates"
    )
    _add_writer_io(m_it)
    m_it.add_argument(
        "--time",
        nargs="+",
        type=float,
        required=True,
        help="target time coordinate(s) on the existing axis's scale",
    )
    m_it.add_argument(
        "--method",
        default="linear",
        choices=("linear", "nearest"),
        help="interpolation method (default: linear)",
    )
    m_it.add_argument(
        "--bounds",
        default="nan",
        choices=("nan", "clamp"),
        help="value for targets outside the axis (default: nan)",
    )
    m_it.set_defaults(func=_cmd_mesh_interp_time)

    m_ic = msub.add_parser(
        "interp-calendar", help="interpolate onto a target's time axis"
    )
    _add_writer_io(m_ic)
    m_ic.add_argument(
        "--target", required=True, help="mesh whose time axis to interpolate onto"
    )
    m_ic.set_defaults(func=_cmd_mesh_interp_calendar)

    m_cc = msub.add_parser(
        "convert-calendar", help="recast the time axis to a calendar"
    )
    _add_writer_io(m_cc)
    m_cc.add_argument(
        "--calendar", required=True, help="target calendar, e.g. noleap, 360_day"
    )
    m_cc.add_argument(
        "--align-on", default="date", dest="align_on", help="date alignment rule"
    )
    m_cc.set_defaults(func=_cmd_mesh_convert_calendar)

    m_in = msub.add_parser(
        "interpolate-na", help="fill gaps by interpolating along a dimension"
    )
    _add_writer_io(m_in)
    m_in.add_argument(
        "--method", default="linear", help="interpolation method (default: linear)"
    )
    m_in.add_argument("--limit", type=int, default=None, help=_HELP_LIMIT)
    m_in.add_argument("--dim", default=None, help=_HELP_DIM)
    m_in.add_argument(
        "--no-use-coordinate",
        dest="use_coordinate",
        action="store_false",
        help="interpolate against index positions, not the coordinate values",
    )
    m_in.set_defaults(func=_cmd_mesh_interpolate_na)

    m_fn = msub.add_parser("fillna", help="replace missing values with a constant")
    _add_writer_io(m_fn)
    m_fn.add_argument(
        "--value", type=float, required=True, help="the constant to fill with"
    )
    m_fn.add_argument("--var", default=None, help=_HELP_VAR)
    m_fn.set_defaults(func=_cmd_mesh_fillna)

    m_ff = adv.add_parser("ffill", help="forward-fill gaps along a dimension")
    _add_writer_io(m_ff)
    m_ff.add_argument("--limit", type=int, default=None, help=_HELP_LIMIT)
    m_ff.add_argument("--dim", default=None, help=_HELP_DIM)
    m_ff.set_defaults(func=_cmd_mesh_ffill)

    m_bf = adv.add_parser("bfill", help="back-fill gaps along a dimension")
    _add_writer_io(m_bf)
    m_bf.add_argument("--limit", type=int, default=None, help=_HELP_LIMIT)
    m_bf.add_argument("--dim", default=None, help=_HELP_DIM)
    m_bf.set_defaults(func=_cmd_mesh_bfill)

    m_di = adv.add_parser("diff", help="n-th discrete difference along time")
    _add_writer_io(m_di)
    m_di.add_argument("--n", type=int, default=1, help="difference order (>= 1)")
    m_di.add_argument(
        "--label",
        default="upper",
        choices=("upper", "lower"),
        help="which end labels the differenced axis",
    )
    m_di.set_defaults(func=_cmd_mesh_diff)

    m_rk = adv.add_parser(
        "rank", help="rank each element's values along time (ties averaged)"
    )
    _add_writer_io(m_rk)
    m_rk.add_argument("--var", default=None, help=_HELP_VAR)
    m_rk.add_argument(
        "--pct", action="store_true", help="return ranks as percentiles in [0, 1]"
    )
    m_rk.set_defaults(func=_cmd_mesh_rank)

    m_sb = adv.add_parser("sortby", help="sort the time axis by its coordinate")
    _add_writer_io(m_sb)
    m_sb.add_argument(
        "--descending",
        dest="ascending",
        action="store_false",
        help="sort high to low instead of low to high",
    )
    m_sb.set_defaults(func=_cmd_mesh_sortby, ascending=True)

    m_cs = adv.add_parser("cumsum", help="running sum along time")
    _add_writer_io(m_cs)
    m_cs.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=_HELP_SKIPNA
    )
    m_cs.set_defaults(func=_cmd_mesh_cumsum, skipna=True)

    m_cp = adv.add_parser("cumprod", help="running product along time")
    _add_writer_io(m_cp)
    m_cp.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=_HELP_SKIPNA
    )
    m_cp.set_defaults(func=_cmd_mesh_cumprod, skipna=True)

    m_am = adv.add_parser("argmin", help="index of the minimum along time")
    _add_writer_io(m_am)
    m_am.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=_HELP_SKIPNA
    )
    m_am.set_defaults(func=_cmd_mesh_argmin, skipna=True)

    m_ax = adv.add_parser("argmax", help="index of the maximum along time")
    _add_writer_io(m_ax)
    m_ax.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=_HELP_SKIPNA
    )
    m_ax.set_defaults(func=_cmd_mesh_argmax, skipna=True)

    m_im = adv.add_parser("idxmin", help="coordinate of the minimum along time")
    _add_writer_io(m_im)
    m_im.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=_HELP_SKIPNA
    )
    m_im.set_defaults(func=_cmd_mesh_idxmin, skipna=True)

    m_ix = adv.add_parser("idxmax", help="coordinate of the maximum along time")
    _add_writer_io(m_ix)
    m_ix.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=_HELP_SKIPNA
    )
    m_ix.set_defaults(func=_cmd_mesh_idxmax, skipna=True)

    m_fs = msub.add_parser(
        "fill-na-spatial", help="fill gaps from nearby cells in space"
    )
    _add_writer_io(m_fs)
    m_fs.add_argument("--var", default=None, help=_HELP_VAR)
    m_fs.add_argument(
        "--max-distance",
        dest="max_distance",
        type=float,
        default=None,
        help="only fill from donors within this distance (default: no limit)",
    )
    m_fs.set_defaults(func=_cmd_mesh_fill_na_spatial)

    m_lp = msub.add_parser(
        "laplace-interpolate", help="fill gaps by solving Laplace's equation"
    )
    _add_writer_io(m_lp)
    m_lp.add_argument("--var", default=None, help=_HELP_VAR)
    m_lp.add_argument(
        "--no-weights",
        dest="use_weights",
        action="store_false",
        help="use an unweighted (uniform) graph Laplacian",
    )
    m_lp.add_argument(
        "--direct-solve",
        dest="direct_solve",
        action="store_true",
        help="use a direct sparse solve instead of the iterative one",
    )
    m_lp.set_defaults(func=_cmd_mesh_laplace_interpolate)

    m_rs = msub.add_parser(
        "resample", help="bin the time axis to a frequency and reduce"
    )
    _add_writer_io(m_rs)
    m_rs.add_argument(
        "--freq", required=True, help="pandas offset alias, e.g. 1D, 2W, MS"
    )
    m_rs.add_argument(
        "--how", default="mean", help="aggregation per bin (mean, sum, min, max, ...)"
    )
    m_rs.add_argument(
        "--q", type=float, default=None, help="quantile in [0, 1] when --how quantile"
    )
    m_rs.add_argument(
        "--no-skipna",
        dest="skipna",
        action="store_false",
        help="let missing values propagate instead of skipping them",
    )
    m_rs.set_defaults(func=_cmd_mesh_resample)

    m_rl = adv.add_parser("rolling", help="moving-window reduction along a dimension")
    _add_writer_io(m_rl)
    m_rl.add_argument(
        "--window", type=int, required=True, help="window length in steps"
    )
    m_rl.add_argument(
        "--how",
        default="mean",
        help="aggregation per window (mean, sum, min, max, ...)",
    )
    m_rl.add_argument(
        "--center", action="store_true", help="center the window on each step"
    )
    m_rl.add_argument(
        "--min-periods",
        dest="min_periods",
        type=int,
        default=None,
        help="minimum valid steps in a window to produce a value",
    )
    m_rl.add_argument(
        "--q", type=float, default=None, help="quantile in [0, 1] when --how quantile"
    )
    m_rl.add_argument("--dim", default=None, help=_HELP_DIM)
    m_rl.set_defaults(func=_cmd_mesh_rolling)

    m_co = adv.add_parser("coarsen", help="block-reduce the time axis by a window")
    _add_writer_io(m_co)
    m_co.add_argument(
        "--window", type=int, required=True, help="number of steps per block"
    )
    m_co.add_argument(
        "--how", default="mean", help="aggregation per block (mean, sum, min, max, ...)"
    )
    m_co.add_argument("--var", default=None, help=_HELP_VAR)
    m_co.add_argument(
        "--boundary",
        default="exact",
        choices=("exact", "trim", "pad"),
        help=(
            "what to do with a trailing partial block: refuse (exact), drop it (trim) or "
            "reduce it as a shorter block (pad)"
        ),
    )
    m_co.add_argument(
        "--skipna",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip gaps inside a block instead of letting them poison it",
    )
    m_co.add_argument(
        "--q",
        type=float,
        default=None,
        help="quantile in [0, 1], required with --how quantile",
    )
    m_co.set_defaults(func=_cmd_mesh_coarsen)

    m_ig = adv.add_parser("integrate", help="integrate a variable over the time axis")
    _add_writer_io(m_ig)
    m_ig.add_argument("--var", default=None, help=_HELP_VAR)
    m_ig.set_defaults(func=_cmd_mesh_integrate)

    m_ci = adv.add_parser(
        "cumulative-integrate", help="running integral along the time axis"
    )
    _add_writer_io(m_ci)
    m_ci.add_argument("--var", default=None, help=_HELP_VAR)
    m_ci.set_defaults(func=_cmd_mesh_cumulative_integrate)

    m_df = adv.add_parser(
        "differentiate", help="derivative of a variable along the time axis"
    )
    _add_writer_io(m_df)
    m_df.add_argument("--var", default=None, help=_HELP_VAR)
    m_df.set_defaults(func=_cmd_mesh_differentiate)

    m_cu = msub.add_parser("convert-units", help="convert a variable to target units")
    _add_writer_io(m_cu)
    m_cu.add_argument(
        "--to", dest="target", required=True, help="target units, e.g. km, m/s, degC"
    )
    m_cu.add_argument("--var", default=None, help=_HELP_VAR)
    m_cu.set_defaults(func=_cmd_mesh_convert_units)

    m_sh = adv.add_parser("shift", help="shift values along the time axis")
    _add_writer_io(m_sh)
    m_sh.add_argument(
        "--periods", type=int, default=1, help="number of steps to shift (default: 1)"
    )
    m_sh.set_defaults(func=_cmd_mesh_shift)

    m_dn = adv.add_parser("dropna", help="drop time steps that carry missing values")
    _add_writer_io(m_dn)
    m_dn.add_argument(
        "--how",
        default="any",
        choices=("any", "all"),
        help="drop a step with 'any' missing value (default) or only when 'all' are",
    )
    m_dn.add_argument(
        "--thresh",
        type=int,
        default=None,
        help="keep a step with at least this many valid values",
    )
    m_dn.add_argument("--dim", default=None, help=_HELP_DIM)
    m_dn.set_defaults(func=_cmd_mesh_dropna)

    m_rd = adv.add_parser("reduce", help="collapse the time axis with an aggregation")
    _add_writer_io(m_rd)
    m_rd.add_argument(
        "--how", default="mean", help="aggregation (mean, sum, min, max, std, var, ...)"
    )
    m_rd.add_argument(
        "--groupby",
        default=None,
        help="reduce within groups: a per-step label sequence or a pandas offset alias",
    )
    m_rd.add_argument(
        "--q", type=float, default=None, help="quantile in [0, 1] when --how quantile"
    )
    m_rd.add_argument(
        "--min-count",
        dest="min_count",
        type=int,
        default=0,
        help="minimum valid cells a reduced slice needs to carry a value (default: 0)",
    )
    m_rd.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=_HELP_SKIPNA
    )
    m_rd.set_defaults(func=_cmd_mesh_reduce, skipna=True)

    m_cm = adv.add_parser("cumulative", help="running total/product along time")
    _add_writer_io(m_cm)
    m_cm.add_argument(
        "--how",
        default="sum",
        choices=("sum", "prod"),
        help="'sum' for a running total (default) or 'prod' for a running product",
    )
    m_cm.set_defaults(func=_cmd_mesh_cumulative)

    m_ip = adv.add_parser(
        "interp", help="interpolate time onto new values (xarray spelling)"
    )
    _add_writer_io(m_ip)
    m_ip.add_argument(
        "--time",
        nargs="+",
        type=float,
        required=True,
        help="target time coordinate(s) on the existing axis's scale",
    )
    m_ip.add_argument(
        "--method",
        default="linear",
        help="interpolation method (default: linear)",
    )
    m_ip.set_defaults(func=_cmd_mesh_interp)

    m_pd = adv.add_parser("pad", help="extend the time axis with a constant fill")
    _add_writer_io(m_pd)
    m_pd.add_argument(
        "--width",
        nargs="+",
        type=int,
        required=True,
        metavar="N",
        help="steps to add: one value for both sides, or BEFORE AFTER",
    )
    m_pd.add_argument(
        "--mode", default="constant", help="fill mode (only 'constant' is supported)"
    )
    m_pd.add_argument(
        "--value",
        type=float,
        default=None,
        help="constant fill (default: the variable's no-data value, else NaN)",
    )
    m_pd.set_defaults(func=_cmd_mesh_pad)

    m_re = adv.add_parser(
        "rolling-exp", help="exponentially-weighted smoothing along time"
    )
    _add_writer_io(m_re)
    m_re.add_argument(
        "--alpha", type=float, required=True, help="smoothing factor in (0, 1]"
    )
    m_re.add_argument(
        "--how",
        default="mean",
        choices=("mean", "sum", "std", "var"),
        help="statistic per window (default: mean)",
    )
    m_re.set_defaults(func=_cmd_mesh_rolling_exp)

    m_gb = adv.add_parser("groupby-bins", help="bin the time axis and reduce each bin")
    _add_writer_io(m_gb)
    m_gb.add_argument(
        "--bins",
        nargs="+",
        required=True,
        type=float,
        metavar="EDGE",
        help="a single bin count, or two-plus explicit edges",
    )
    m_gb.add_argument(
        "--how", default="mean", help="aggregation per bin (mean, sum, min, max, ...)"
    )
    m_gb.add_argument(
        "--right",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include each bin's right edge (default: on)",
    )
    m_gb.add_argument(
        "--include-lowest",
        dest="include_lowest",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include the first bin's left edge (default: on)",
    )
    m_gb.add_argument(
        "--skipna",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="exclude gaps from each bin's reduction (default: on)",
    )
    m_gb.add_argument(
        "--q", type=float, default=None, help="quantile in [0, 1] when --how quantile"
    )
    m_gb.set_defaults(func=_cmd_mesh_groupby_bins)

    m_ac = adv.add_parser(
        "assign-coords", help="replace the time stamps, keeping values"
    )
    _add_writer_io(m_ac)
    m_ac.add_argument(
        "--time",
        nargs="+",
        type=float,
        required=True,
        help="new stamps, as long as the existing time axis",
    )
    m_ac.set_defaults(func=_cmd_mesh_assign_coords)

    m_rn = adv.add_parser("rename-dims", help="relabel declared dimensions")
    _add_writer_io(m_rn)
    m_rn.add_argument(
        "--map",
        nargs="+",
        required=True,
        metavar="OLD=NEW",
        help="one or more OLD=NEW dimension renames",
    )
    m_rn.set_defaults(func=_cmd_mesh_rename_dims)

    m_dd = adv.add_parser("drop-dims", help="drop variables spanning a dimension")
    _add_writer_io(m_dd)
    m_dd.add_argument("--dims", nargs="+", required=True, help="dimensions to drop")
    m_dd.add_argument(
        "--errors",
        choices=("raise", "ignore"),
        default="raise",
        help="how to treat an unknown dimension (default: raise)",
    )
    m_dd.set_defaults(func=_cmd_mesh_drop_dims)

    m_sc = adv.add_parser("set-coords", help="promote variables to aux coordinates")
    _add_writer_io(m_sc)
    m_sc.add_argument("--names", nargs="+", required=True, help="variables to promote")
    m_sc.set_defaults(func=_cmd_mesh_set_coords)

    m_rc = adv.add_parser("reset-coords", help="demote aux coordinates to variables")
    _add_writer_io(m_rc)
    m_rc.add_argument(
        "--names", nargs="*", default=None, help="coordinates to demote (default: all)"
    )
    m_rc.set_defaults(func=_cmd_mesh_reset_coords)

    m_up = adv.add_parser("update", help="write another mesh's variables in")
    _add_writer_io(m_up)
    m_up.add_argument(
        "--other", required=True, help="mesh whose variables are written into this one"
    )
    m_up.set_defaults(func=_cmd_mesh_update)
