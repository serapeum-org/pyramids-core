"""CF-time, calendar, and calculus commands for the ``pyramids nc`` group.

Thin wrappers over :class:`pyramids.netcdf.NetCDFBase`: calendar conversion
(`convert-calendar`, `interp-calendar`), binned / rolling / windowed reductions
(`groupby-bins`, `rolling`, `rolling-exp`, `shift`, `reduce`, `coarsen`, `weighted`),
the along-dimension calculus (`integrate`, `cumulative-integrate`, `differentiate`,
`polyfit`, `cumulative`), and coordinate interpolation (`interp`, `interpolate-na`,
`interp-like`). Each command reads a NetCDF, applies one
:class:`~pyramids.netcdf.NetCDFBase` method along a dimension, and writes the resulting
NetCDFBase to a new file. Reads go through the ``NetCDFBase`` class; no xarray is imported here
(the methods may use it internally).
"""

from __future__ import annotations

import argparse
from typing import cast

from pyramids._cli_shared import (
    HELP_DST_KEEPS_NETCDF,
    HELP_INTERPOLATION,
    HELP_OVERWRITE,
    HELP_SKIPNA,
    HELP_SRC_NETCDF,
    info_print,
    refuse_existing,
)
from pyramids.dataset import Dataset
from pyramids.netcdf import NetCDFBase
from pyramids.netcdf.ugrid.curve_models import CURVE_MODELS

_HELP_DIM = "the dimension to operate along"
_HELP_HOW = "aggregation to apply (mean, sum, min, max, std, median, ...)"
_HELP_LIMIT = "max consecutive gaps to fill"
_WEIGHTS_AREA = "area"


def _parse_coords(items: list[str]) -> dict[str, float]:
    """Parse ``DIM=VALUE`` tokens into a ``{dim: float(value)}`` mapping.

    Args:
        items: ``--coord`` tokens, each ``DIM=VALUE`` (e.g. ``time=5.0``).

    Returns:
        dict[str, float]: Dimension name mapped to its target coordinate value.

    Raises:
        ValueError: A token has no ``=``, an empty dimension name, or a value that
            is not a float.
    """
    coords: dict[str, float] = {}
    for item in items:
        name, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"--coord expects DIM=VALUE tokens; got {item!r} (no '=')")
        if not name:
            raise ValueError(f"--coord token {item!r} has an empty dimension name")
        try:
            coords[name] = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"--coord {item!r} has a non-numeric value {raw!r}"
            ) from exc
    return coords


def _cmd_nc_convert_calendar(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc convert-calendar`` — recast the time axis to a calendar.

    Args:
        args: Parsed args with ``file``, ``output``, ``calendar``, ``dim``,
            ``align_on``, ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--calendar`` is unknown to cftime, or ``--dim`` is not a
            dimension of the file.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).convert_calendar(
        args.calendar, dim=args.dim, align_on=args.align_on
    )
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_interp_calendar(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc interp-calendar`` — interpolate onto a target's time axis.

    Args:
        args: Parsed args with ``file``, ``output``, ``target``, ``dim``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file, or the target's time
            axis is incompatible.
    """
    refuse_existing(args.output, args.overwrite)
    target = NetCDFBase.read_file(args.target)
    result = NetCDFBase.read_file(args.file).interp_calendar(target, dim=args.dim)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_groupby_bins(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc groupby-bins`` — bin a dimension and reduce each bin.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``bins``, ``how``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file, or ``--how`` is not a
            known aggregation.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).groupby_bins(args.dim, args.bins, args.how)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_rolling(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc rolling`` — a moving-window reduction along a dimension.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``window``, ``how``,
            ``center``, ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file, or ``--how`` is not a
            known aggregation.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).rolling(
        args.dim, args.window, how=args.how, center=args.center
    )
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_rolling_exp(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc rolling-exp`` — an exponentially weighted moving reduction.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``alpha``, ``how``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file, or ``--how`` is not a
            known aggregation.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).rolling_exp(
        args.dim, args.alpha, how=args.how
    )
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_shift(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc shift`` — shift values along a dimension by ``--periods``.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``periods``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).shift(args.dim, args.periods)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_integrate(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc integrate`` — integrate over a dimension (consumes it).

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).integrate(args.dim)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_cumulative_integrate(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc cumulative-integrate`` — running integral along a dimension.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).cumulative_integrate(args.dim)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_differentiate(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc differentiate`` — derivative of values along a dimension.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).differentiate(args.dim)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_polyfit(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc polyfit`` — least-squares polynomial fit along a dimension.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``deg``, ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file, or ``--deg`` is
            negative.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).polyfit(args.dim, args.deg)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_mann_kendall(args: argparse.Namespace) -> int:
    """Handle `pyramids nc mann-kendall` — the Mann-Kendall trend test per cell.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `alpha`, `overwrite`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: `--dim` is a spatial axis, is not a band dimension, carries no
            coordinate values, or is shorter than 4 steps.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).mann_kendall(args.dim, alpha=args.alpha)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_harmonic(args: argparse.Namespace) -> int:
    """Handle `pyramids nc harmonic` — the harmonic (seasonal) decomposition per cell.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `n_harmonics`,
            `period`, `overwrite`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: `--dim` is a spatial axis, is not a band dimension, carries no
            coordinate values, or is shorter than `2 * n_harmonics + 2` steps.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).harmonic(
        args.dim, n_harmonics=args.n_harmonics, period=args.period
    )
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_anomaly(args: argparse.Namespace) -> int:
    """Handle `pyramids nc anomaly` — the departure from a per-group climatology.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `climatology`, `z`,
            `overwrite`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: `--dim` is a spatial axis, is not a band dimension, or carries no
            decodable CF calendar coordinates.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).anomaly(
        args.dim, climatology=args.climatology, z=args.z
    )
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_diff(args: argparse.Namespace) -> int:
    """Handle `pyramids nc diff` — the n-th discrete difference along a dimension.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `n`, `label`,
            `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).diff(args.dim, args.n, label=args.label)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_rank(args: argparse.Namespace) -> int:
    """Handle `pyramids nc rank` — rank values along a dimension (ties averaged).

    Args:
        args: Parsed args with `file`, `output`, `dim`, `pct`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).rank(args.dim, pct=args.pct)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_sortby(args: argparse.Namespace) -> int:
    """Handle `pyramids nc sortby` — sort one variable along a dimension by its coordinate.

    `sortby` is a single-variable operation (reordering a container's variables together
    is ambiguous), so a variable is selected: `--var` when given, else the sole variable
    of a single-variable file.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `var`, `ascending`,
            `overwrite`.

    Returns:
        int: `0` on success.

    Raises:
        ValueError: The file has more than one variable and `--var` was not given.
    """
    refuse_existing(args.output, args.overwrite)
    nc = NetCDFBase.read_file(args.file)
    name = args.var
    if name is None:
        names = list(nc.variable_names)
        if len(names) != 1:
            raise ValueError(
                f"sortby acts on one variable; pass --var to choose among {names}"
            )
        name = names[0]
    variable = cast(NetCDFBase, nc.get_variable(name))
    result = variable.sortby(args.dim, ascending=args.ascending)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_transpose(args: argparse.Namespace) -> int:
    """Handle `pyramids nc transpose` — reorder dimensions (reverse when none given).

    Args:
        args: Parsed args with `file`, `output`, `dims`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    ds = NetCDFBase.read_file(args.file)
    result = ds.transpose(*args.dims) if args.dims else ds.transpose()
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_cumsum(args: argparse.Namespace) -> int:
    """Handle `pyramids nc cumsum` — running sum along a dimension.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).cumsum(args.dim, skipna=args.skipna)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_cumprod(args: argparse.Namespace) -> int:
    """Handle `pyramids nc cumprod` — running product along a dimension.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).cumprod(args.dim, skipna=args.skipna)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_ffill(args: argparse.Namespace) -> int:
    """Handle `pyramids nc ffill` — forward-fill gaps along a dimension.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `limit`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).ffill(args.dim, limit=args.limit)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_bfill(args: argparse.Namespace) -> int:
    """Handle `pyramids nc bfill` — back-fill gaps along a dimension.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `limit`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).bfill(args.dim, limit=args.limit)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_argmin(args: argparse.Namespace) -> int:
    """Handle `pyramids nc argmin` — index of the minimum along a dimension.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).argmin(args.dim, skipna=args.skipna)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_argmax(args: argparse.Namespace) -> int:
    """Handle `pyramids nc argmax` — index of the maximum along a dimension.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).argmax(args.dim, skipna=args.skipna)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_idxmin(args: argparse.Namespace) -> int:
    """Handle `pyramids nc idxmin` — coordinate of the minimum along a dimension.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).idxmin(args.dim, skipna=args.skipna)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_idxmax(args: argparse.Namespace) -> int:
    """Handle `pyramids nc idxmax` — coordinate of the maximum along a dimension.

    Args:
        args: Parsed args with `file`, `output`, `dim`, `skipna`, `overwrite`.

    Returns:
        int: `0` on success.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).idxmax(args.dim, skipna=args.skipna)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_interp(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc interp`` — interpolate onto new coordinate values.

    Only non-spatial (band) dimensions can be interpolated; for a new spatial grid
    use the raster reproject/resample commands instead.

    Args:
        args: Parsed args with ``file``, ``output``, ``coord``, ``method``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: A ``--coord`` token is malformed, names a dimension the file
            lacks, or names a spatial axis.
    """
    refuse_existing(args.output, args.overwrite)
    coords = _parse_coords(args.coord)
    result = NetCDFBase.read_file(args.file).interp(args.method, **coords)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_interpolate_na(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc interpolate-na`` — fill gaps along a dimension.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``method``, ``limit``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a non-spatial dimension of the file.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).interpolate_na(
        args.dim, args.method, limit=args.limit
    )
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_reduce(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc reduce`` — collapse a dimension with an aggregation.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``how``, ``groupby``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file, or ``--how`` is not a
            known aggregation.
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).reduce(
        args.dim, args.how, groupby=args.groupby
    )
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_interp_like(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc interp-like`` — interpolate onto a target cube's band axes.

    ``interp_like`` interpolates this file's variables onto the band coordinates of the
    ``--target`` cube (the band dimensions the two share), and writes the result to
    ``output``.

    Args:
        args: Parsed args with ``file``, ``output``, ``target``, ``method``,
            ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: The two cubes share no band dimension, or a shared dimension is
            incompatible (raised by ``interp_like``).
    """
    refuse_existing(args.output, args.overwrite)
    target = NetCDFBase.read_file(args.target)
    result = NetCDFBase.read_file(args.file).interp_like(target, method=args.method)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_coarsen(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc coarsen`` — block-reduce a dimension by a window.

    ``coarsen`` groups ``--dim`` into non-overlapping blocks of ``--window`` steps and
    reduces each block with ``--how``; ``--boundary`` decides how a trailing partial
    block is handled, and ``--q`` supplies the quantile when ``--how quantile``. The
    result is written to ``output``.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``window``, ``how``,
            ``boundary``, ``q``, ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not a dimension of the file, ``--how`` is unknown, or a
            trailing partial block is left with ``--boundary exact`` (raised by
            ``coarsen``).
    """
    refuse_existing(args.output, args.overwrite)
    result = NetCDFBase.read_file(args.file).coarsen(
        args.dim, args.window, how=args.how, boundary=args.boundary, q=args.q
    )
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_cumulative(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc cumulative`` — a running total or product along a dimension.

    Builds the ``cumulative(dim)`` accessor and applies ``--how`` (``sum`` for the running
    total, ``prod`` for the running product), writing the accumulated cube to ``output``.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``how``, ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--dim`` is not an accumulable band dimension (raised by
            ``cumulative``).
    """
    refuse_existing(args.output, args.overwrite)
    # Keep a strong reference to the container: the accessor holds only a weak one, so a
    # temporary `NetCDFBase.read_file(...).cumulative(dim)` would be collected before .sum().
    nc = NetCDFBase.read_file(args.file)
    accessor = nc.cumulative(args.dim)
    result = accessor.sum() if args.how == "sum" else accessor.prod()
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_weighted(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc weighted`` — a weighted reduction over one or more dimensions.

    ``--weights`` is either the literal keyword ``area`` (``cos(latitude)`` cell weights
    for a regional/global mean over the spatial axes) or a path to a raster of weights on
    the same grid. ``--dims`` names the dimension(s) to reduce (default: both spatial
    axes), ``--how`` the statistic, and ``--q`` the quantile when ``--how quantile``. The
    reduced cube is written to ``output``.

    Args:
        args: Parsed args with ``file``, ``output``, ``weights``, ``dims``, ``how``,
            ``q``, ``overwrite``.

    Returns:
        int: ``0`` on success.

    Raises:
        ValueError: ``--how`` is unknown, ``area`` weights are asked of a non-geographic
            grid, or the weights raster is not on the file's grid (raised by
            ``weighted``).
    """
    refuse_existing(args.output, args.overwrite)
    weights = (
        args.weights
        if args.weights == _WEIGHTS_AREA
        else Dataset.read_file(args.weights)
    )
    result = NetCDFBase.read_file(args.file).weighted(
        weights, args.dims, how=args.how, q=args.q
    )
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_curvefit(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc calc curvefit`` — fit a named model per cell along a dimension.

    ``curvefit`` takes a Python callable with no command-line form, so ``--model`` selects a
    named entry from the shared :data:`CURVE_MODELS` registry.

    Args:
        args: Parsed args with ``file``, ``output``, ``dim``, ``model``, ``p0``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    nc = NetCDFBase.read_file(args.file)
    result = nc.curvefit(args.dim, CURVE_MODELS[args.model], args.p0)
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_update(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc advanced update`` — write another cube's variables in, in place.

    Args:
        args: Parsed args with ``file``, ``output``, ``other``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    nc = NetCDFBase.read_file(args.file)
    nc.update(NetCDFBase.read_file(args.other))
    nc.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def _cmd_nc_broadcast_like(args: argparse.Namespace) -> int:
    """Handle ``pyramids nc advanced broadcast-like`` — adopt another cube's band layout.

    Args:
        args: Parsed args with ``file``, ``output``, ``other``, ``overwrite``.

    Returns:
        int: ``0`` on success.
    """
    refuse_existing(args.output, args.overwrite)
    nc = NetCDFBase.read_file(args.file)
    result = nc.broadcast_like(NetCDFBase.read_file(args.other))
    result.to_file(args.output)
    info_print(args, f"wrote {args.output}")
    return 0


def add_nc_cftime_commands(
    ncsub: argparse._SubParsersAction,
    advanced: argparse._SubParsersAction | None = None,
) -> None:
    """Register the ``nc`` CF-time / calendar / calculus commands on ``ncsub``.

    Args:
        ncsub: The ``nc`` group's ``add_subparsers`` action.
        advanced: The cross-cutting ``advanced`` group's subparsers action, or ``None``.
            When given, rarely-one-shot primitive verbs register there instead of on the
            main subsystem; isolation parsers omit it so those verbs stay flat locally.
    """
    adv = advanced or ncsub
    nc_cc = ncsub.add_parser(
        "convert-calendar", help="recast the time axis to a calendar"
    )
    nc_cc.add_argument("file", help=HELP_SRC_NETCDF)
    nc_cc.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_cc.add_argument(
        "--calendar", required=True, help="target calendar, e.g. noleap, 360_day"
    )
    nc_cc.add_argument("--dim", default="time", help=_HELP_DIM)
    nc_cc.add_argument(
        "--align-on", default="date", dest="align_on", help="date alignment rule"
    )
    nc_cc.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_cc.set_defaults(func=_cmd_nc_convert_calendar)

    nc_ic = ncsub.add_parser(
        "interp-calendar", help="interpolate onto a target's time axis"
    )
    nc_ic.add_argument("file", help=HELP_SRC_NETCDF)
    nc_ic.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_ic.add_argument(
        "--target", required=True, help="NetCDF whose time axis to interpolate onto"
    )
    nc_ic.add_argument("--dim", default="time", help=_HELP_DIM)
    nc_ic.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_ic.set_defaults(func=_cmd_nc_interp_calendar)

    nc_gb = adv.add_parser("groupby-bins", help="bin a dimension and reduce each bin")
    nc_gb.add_argument("file", help=HELP_SRC_NETCDF)
    nc_gb.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_gb.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_gb.add_argument(
        "--bins", type=int, required=True, help="number of equal-width bins"
    )
    nc_gb.add_argument("--how", default="mean", help=_HELP_HOW)
    nc_gb.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_gb.set_defaults(func=_cmd_nc_groupby_bins)

    nc_rl = adv.add_parser("rolling", help="moving-window reduction along a dimension")
    nc_rl.add_argument("file", help=HELP_SRC_NETCDF)
    nc_rl.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_rl.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_rl.add_argument(
        "--window", type=int, required=True, help="window length in steps"
    )
    nc_rl.add_argument("--how", default="mean", help=_HELP_HOW)
    nc_rl.add_argument(
        "--center", action="store_true", help="center the window on each step"
    )
    nc_rl.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_rl.set_defaults(func=_cmd_nc_rolling)

    nc_re = adv.add_parser(
        "rolling-exp", help="exponentially weighted moving reduction"
    )
    nc_re.add_argument("file", help=HELP_SRC_NETCDF)
    nc_re.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_re.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_re.add_argument(
        "--alpha", type=float, required=True, help="smoothing factor in (0, 1]"
    )
    nc_re.add_argument("--how", default="mean", help=_HELP_HOW)
    nc_re.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_re.set_defaults(func=_cmd_nc_rolling_exp)

    nc_sh = adv.add_parser("shift", help="shift values along a dimension")
    nc_sh.add_argument("file", help=HELP_SRC_NETCDF)
    nc_sh.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_sh.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_sh.add_argument(
        "--periods", type=int, default=1, help="number of steps to shift"
    )
    nc_sh.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_sh.set_defaults(func=_cmd_nc_shift)

    nc_in = adv.add_parser("integrate", help="integrate over a dimension")
    nc_in.add_argument("file", help=HELP_SRC_NETCDF)
    nc_in.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_in.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_in.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_in.set_defaults(func=_cmd_nc_integrate)

    nc_ci = adv.add_parser(
        "cumulative-integrate", help="running integral along a dimension"
    )
    nc_ci.add_argument("file", help=HELP_SRC_NETCDF)
    nc_ci.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_ci.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_ci.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_ci.set_defaults(func=_cmd_nc_cumulative_integrate)

    nc_df = adv.add_parser(
        "differentiate", help="derivative of values along a dimension"
    )
    nc_df.add_argument("file", help=HELP_SRC_NETCDF)
    nc_df.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_df.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_df.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_df.set_defaults(func=_cmd_nc_differentiate)

    nc_di = adv.add_parser("diff", help="n-th discrete difference along a dimension")
    nc_di.add_argument("file", help=HELP_SRC_NETCDF)
    nc_di.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_di.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_di.add_argument("--n", type=int, default=1, help="difference order (>= 1)")
    nc_di.add_argument(
        "--label",
        default="upper",
        choices=("upper", "lower"),
        help="which end labels the differenced axis",
    )
    nc_di.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_di.set_defaults(func=_cmd_nc_diff)

    nc_rk = adv.add_parser("rank", help="rank values along a dimension (ties averaged)")
    nc_rk.add_argument("file", help=HELP_SRC_NETCDF)
    nc_rk.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_rk.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_rk.add_argument(
        "--pct", action="store_true", help="return ranks as percentiles in [0, 1]"
    )
    nc_rk.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_rk.set_defaults(func=_cmd_nc_rank)

    nc_sb = adv.add_parser("sortby", help="sort along a dimension by its coordinate")
    nc_sb.add_argument("file", help=HELP_SRC_NETCDF)
    nc_sb.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_sb.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_sb.add_argument(
        "--var",
        default=None,
        help="variable to sort; required only when the file has more than one",
    )
    nc_sb.add_argument(
        "--descending",
        dest="ascending",
        action="store_false",
        help="sort high to low instead of low to high",
    )
    nc_sb.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_sb.set_defaults(func=_cmd_nc_sortby, ascending=True)

    nc_tp = adv.add_parser(
        "transpose", help="reorder dimensions (reverse when none given)"
    )
    nc_tp.add_argument("file", help=HELP_SRC_NETCDF)
    nc_tp.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_tp.add_argument("--dims", nargs="*", default=None, help="target dimension order")
    nc_tp.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_tp.set_defaults(func=_cmd_nc_transpose)

    nc_cs = adv.add_parser("cumsum", help="running sum along a dimension")
    nc_cs.add_argument("file", help=HELP_SRC_NETCDF)
    nc_cs.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_cs.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_cs.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=HELP_SKIPNA
    )
    nc_cs.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_cs.set_defaults(func=_cmd_nc_cumsum, skipna=True)

    nc_cp = adv.add_parser("cumprod", help="running product along a dimension")
    nc_cp.add_argument("file", help=HELP_SRC_NETCDF)
    nc_cp.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_cp.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_cp.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=HELP_SKIPNA
    )
    nc_cp.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_cp.set_defaults(func=_cmd_nc_cumprod, skipna=True)

    nc_fl = adv.add_parser("ffill", help="forward-fill gaps along a dimension")
    nc_fl.add_argument("file", help=HELP_SRC_NETCDF)
    nc_fl.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_fl.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_fl.add_argument("--limit", type=int, default=None, help=_HELP_LIMIT)
    nc_fl.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_fl.set_defaults(func=_cmd_nc_ffill)

    nc_bl = adv.add_parser("bfill", help="back-fill gaps along a dimension")
    nc_bl.add_argument("file", help=HELP_SRC_NETCDF)
    nc_bl.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_bl.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_bl.add_argument("--limit", type=int, default=None, help=_HELP_LIMIT)
    nc_bl.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_bl.set_defaults(func=_cmd_nc_bfill)

    nc_am = adv.add_parser("argmin", help="index of the minimum along a dimension")
    nc_am.add_argument("file", help=HELP_SRC_NETCDF)
    nc_am.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_am.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_am.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=HELP_SKIPNA
    )
    nc_am.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_am.set_defaults(func=_cmd_nc_argmin, skipna=True)

    nc_ax = adv.add_parser("argmax", help="index of the maximum along a dimension")
    nc_ax.add_argument("file", help=HELP_SRC_NETCDF)
    nc_ax.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_ax.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_ax.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=HELP_SKIPNA
    )
    nc_ax.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_ax.set_defaults(func=_cmd_nc_argmax, skipna=True)

    nc_im = adv.add_parser("idxmin", help="coordinate of the minimum along a dimension")
    nc_im.add_argument("file", help=HELP_SRC_NETCDF)
    nc_im.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_im.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_im.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=HELP_SKIPNA
    )
    nc_im.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_im.set_defaults(func=_cmd_nc_idxmin, skipna=True)

    nc_ix = adv.add_parser("idxmax", help="coordinate of the maximum along a dimension")
    nc_ix.add_argument("file", help=HELP_SRC_NETCDF)
    nc_ix.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_ix.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_ix.add_argument(
        "--no-skipna", dest="skipna", action="store_false", help=HELP_SKIPNA
    )
    nc_ix.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_ix.set_defaults(func=_cmd_nc_idxmax, skipna=True)

    nc_pf = ncsub.add_parser(
        "polyfit", help="least-squares polynomial fit along a dimension"
    )
    nc_pf.add_argument("file", help=HELP_SRC_NETCDF)
    nc_pf.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_pf.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_pf.add_argument(
        "--deg", type=int, required=True, help="polynomial degree (0 or more)"
    )
    nc_pf.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_pf.set_defaults(func=_cmd_nc_polyfit)

    nc_mk = ncsub.add_parser(
        "mann-kendall", help="Mann-Kendall trend test with Sen's slope, per cell"
    )
    nc_mk.add_argument("file", help=HELP_SRC_NETCDF)
    nc_mk.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_mk.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_mk.add_argument(
        "--alpha", type=float, default=0.05, help="two-sided significance level"
    )
    nc_mk.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_mk.set_defaults(func=_cmd_nc_mann_kendall)

    nc_hm = ncsub.add_parser(
        "harmonic", help="harmonic (seasonal) decomposition per cell"
    )
    nc_hm.add_argument("file", help=HELP_SRC_NETCDF)
    nc_hm.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_hm.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_hm.add_argument(
        "--n-harmonics",
        dest="n_harmonics",
        type=int,
        default=2,
        help="number of harmonics K (>= 1)",
    )
    nc_hm.add_argument(
        "--period",
        type=float,
        default=365.25,
        help="fundamental period in the dimension's own units",
    )
    nc_hm.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_hm.set_defaults(func=_cmd_nc_harmonic)

    nc_an = ncsub.add_parser(
        "anomaly", help="departure from a per-calendar-group climatology"
    )
    nc_an.add_argument("file", help=HELP_SRC_NETCDF)
    nc_an.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_an.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_an.add_argument(
        "--climatology",
        default="month",
        choices=("month", "doy"),
        help="group by calendar month or day-of-year",
    )
    nc_an.add_argument(
        "--no-z",
        dest="z",
        action="store_false",
        help="return the plain departure x - mu instead of a z-score",
    )
    nc_an.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_an.set_defaults(func=_cmd_nc_anomaly, z=True)

    nc_ip = ncsub.add_parser("interp", help="interpolate onto new coordinate values")
    nc_ip.add_argument("file", help=HELP_SRC_NETCDF)
    nc_ip.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_ip.add_argument(
        "--coord",
        nargs="+",
        required=True,
        metavar="DIM=VALUE",
        help="target coordinate(s), e.g. time=5 (non-spatial dimensions only)",
    )
    nc_ip.add_argument("--method", default="linear", help=HELP_INTERPOLATION)
    nc_ip.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_ip.set_defaults(func=_cmd_nc_interp)

    nc_na = ncsub.add_parser("interpolate-na", help="fill gaps along a dimension")
    nc_na.add_argument("file", help=HELP_SRC_NETCDF)
    nc_na.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_na.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_na.add_argument("--method", default="linear", help=HELP_INTERPOLATION)
    nc_na.add_argument("--limit", type=int, default=None, help=_HELP_LIMIT)
    nc_na.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_na.set_defaults(func=_cmd_nc_interpolate_na)

    nc_rd = ncsub.add_parser("reduce", help="collapse a dimension with an aggregation")
    nc_rd.add_argument("file", help=HELP_SRC_NETCDF)
    nc_rd.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_rd.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_rd.add_argument("--how", default="mean", help=_HELP_HOW)
    nc_rd.add_argument(
        "--groupby", default=None, help="optional coordinate to group by first"
    )
    nc_rd.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_rd.set_defaults(func=_cmd_nc_reduce)

    nc_il = adv.add_parser(
        "interp-like", help="interpolate onto a target cube's band axes"
    )
    nc_il.add_argument("file", help=HELP_SRC_NETCDF)
    nc_il.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_il.add_argument(
        "--target",
        required=True,
        help="NetCDF whose band coordinates to interpolate onto",
    )
    nc_il.add_argument("--method", default="linear", help=HELP_INTERPOLATION)
    nc_il.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_il.set_defaults(func=_cmd_nc_interp_like)

    nc_co = adv.add_parser("coarsen", help="block-reduce a dimension by a window")
    nc_co.add_argument("file", help=HELP_SRC_NETCDF)
    nc_co.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_co.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_co.add_argument(
        "--window", type=int, required=True, help="number of steps per block"
    )
    nc_co.add_argument("--how", default="mean", help=_HELP_HOW)
    nc_co.add_argument(
        "--boundary",
        default="exact",
        choices=("exact", "trim", "pad"),
        help="how to treat a trailing partial block (default: exact)",
    )
    nc_co.add_argument(
        "--q", type=float, default=None, help="quantile in [0, 1] when --how quantile"
    )
    nc_co.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_co.set_defaults(func=_cmd_nc_coarsen)

    nc_cu = adv.add_parser("cumulative", help="running total/product along a dimension")
    nc_cu.add_argument("file", help=HELP_SRC_NETCDF)
    nc_cu.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_cu.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_cu.add_argument(
        "--how",
        default="sum",
        choices=("sum", "prod"),
        help="'sum' for a running total (default) or 'prod' for a running product",
    )
    nc_cu.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_cu.set_defaults(func=_cmd_nc_cumulative)

    nc_we = adv.add_parser("weighted", help="weighted reduction over dimension(s)")
    nc_we.add_argument("file", help=HELP_SRC_NETCDF)
    nc_we.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_we.add_argument(
        "--weights",
        required=True,
        help="the keyword 'area' (cos-latitude cell weights) or a weights-raster path",
    )
    nc_we.add_argument(
        "--dims",
        nargs="+",
        default=None,
        help="dimension(s) to reduce over (default: both spatial axes)",
    )
    nc_we.add_argument("--how", default="mean", help=_HELP_HOW)
    nc_we.add_argument(
        "--q", type=float, default=None, help="quantile in [0, 1] when --how quantile"
    )
    nc_we.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_we.set_defaults(func=_cmd_nc_weighted)

    nc_cf = ncsub.add_parser(
        "curvefit", help="fit a named model per cell along a dimension"
    )
    nc_cf.add_argument("file", help=HELP_SRC_NETCDF)
    nc_cf.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_cf.add_argument("--dim", required=True, help=_HELP_DIM)
    nc_cf.add_argument(
        "--model",
        required=True,
        choices=sorted(CURVE_MODELS),
        help="named model to fit",
    )
    nc_cf.add_argument(
        "--p0",
        nargs="+",
        type=float,
        required=True,
        help="initial parameter guesses (one per model parameter)",
    )
    nc_cf.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_cf.set_defaults(func=_cmd_nc_curvefit)

    nc_up = adv.add_parser("update", help="write another cube's variables in, in place")
    nc_up.add_argument("file", help=HELP_SRC_NETCDF)
    nc_up.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_up.add_argument(
        "--other", required=True, help="cube whose variables are written into this one"
    )
    nc_up.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_up.set_defaults(func=_cmd_nc_update)

    nc_bl = adv.add_parser("broadcast-like", help="adopt another cube's band layout")
    nc_bl.add_argument("file", help=HELP_SRC_NETCDF)
    nc_bl.add_argument("output", help=HELP_DST_KEEPS_NETCDF)
    nc_bl.add_argument("--other", required=True, help="cube whose band layout to adopt")
    nc_bl.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
    nc_bl.set_defaults(func=_cmd_nc_broadcast_like)
