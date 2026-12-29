"""Per-element along-axis fitting, calculus and ranking kernels (issue #1377).

Pure numpy / scipy kernels operating along one axis of an array, with no geometry and no GDAL
— the same design contract as :mod:`pyramids.base._reductions` and
:mod:`pyramids.base._array_ops`, so the raster and mesh sides can both import them safely.

Every kernel takes the values, the axis to work along, and (where the operation depends on
spacing) the coordinate along that axis. Passing the coordinate explicitly is what makes these
correct on an **unevenly spaced** axis, which a simulation's output interval often is.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.stats import norm, rankdata

from pyramids.base._array_ops import nodata_mask
from pyramids.base._gpu_backend import require_gpu_method
from pyramids.base._reductions import gaps_as_nan

__all__ = [
    "DEFAULT_HARMONIC_PERIOD",
    "DEFAULT_MANN_KENDALL_ALPHA",
    "anomaly_axis",
    "argextremum_axis",
    "cumulative_integrate_axis",
    "curvefit_axis",
    "differentiate_axis",
    "fit_bounds",
    "harmonic_axis",
    "integrate_axis",
    "interp_axis",
    "mann_kendall_axis",
    "numeric_coordinate",
    "polyfit_axis",
    "rank_axis",
    "theil_sen_axis",
]

DEFAULT_MANN_KENDALL_ALPHA = 0.05
"""Two-sided significance level at which `mann_kendall` calls a trend significant, in every layer that offers it."""

DEFAULT_HARMONIC_PERIOD = 365.25
"""Fundamental period of `harmonic`, in every layer that offers it: a year, for an axis that counts days.

`NetCDFBase.harmonic` reads the period in the units of the dimension, so an axis in hours needs another one.
"""


def numeric_coordinate(values: Any, *, unit: str = "seconds") -> np.typing.NDArray:
    """A float coordinate from anything an axis coordinate may be.

    Fitting and calculus need numbers, but a decoded time axis carries datetimes (issue
    #1381). A datetime-like coordinate is converted to **elapsed time from its first stamp**,
    in the requested ``unit``; a numeric coordinate is returned as float unchanged (it is
    already in whatever unit its own values are — ``unit`` does not rescale a number).

    ``unit`` exists because two families of member measure time in different natural units.
    Calculus (``differentiate`` / ``integrate``) wants **seconds**, so a derivative comes out
    per second and an integral in value-seconds — the physically meaningful units for a
    simulation, and the default. The per-pixel **fitting** members (:func:`harmonic_axis`,
    :func:`theil_sen_axis`) want **days**, because their human-facing parameters are day-scaled
    (``harmonic``'s ``period=365.25`` is the annual cycle; a Sen slope is reported per day) and
    a day coordinate is what the ``DatasetCollection`` siblings already pass, so asking for days
    here makes the decoded-datetime axis of a mesh agree with them rather than coming out
    ``86400`` times off.

    A ``cftime`` stamp is converted through cftime's own subtraction rather than through
    ``datetime64``, because a model calendar has dates the proleptic Gregorian one does not —
    29 and 30 February on ``360_day``, 29 February on ``all_leap`` — and numpy raises
    ``SystemError`` on those. That matters here because ``convert_calendar("360_day")``,
    added in the same work, produces exactly such an axis.

    Args:
        values: The coordinate values — datetimes, numbers, or anything numpy can read as one.
        unit: ``"seconds"`` (default) or ``"days"`` — the unit a datetime-like coordinate's
            elapsed time is measured in. Ignored for a numeric coordinate.

    Returns:
        np.ndarray: A 1-D float64 coordinate.

    Raises:
        ValueError: ``unit`` is neither ``"seconds"`` nor ``"days"``, the coordinate cannot be
            read as numbers or datetimes, or it mixes calendars that have no common scale.
    """
    if unit not in ("seconds", "days"):
        raise ValueError(f"coordinate: unit must be 'seconds' or 'days', got {unit!r}.")
    divisor = 86400.0 if unit == "days" else 1.0
    # Ravelled once here so the `A 1-D float64 coordinate` this function promises is actually
    # true, and so both branches below measure from the same single origin. Previously the
    # datetime64 branch subtracted `array[0]` - a whole row of a 2-D coordinate - while the
    # cftime branch took one scalar.
    array = np.asarray(values).ravel()
    if np.issubdtype(array.dtype, np.datetime64):
        deltas = array - array[0]
        seconds = deltas.astype("timedelta64[ns]").astype("float64") / 1e9
        return np.asarray(seconds / divisor, dtype="float64")
    if array.dtype == object:
        if array.size and hasattr(array[0], "calendar"):
            # A cftime stamp is NOT routed through datetime64: a model calendar has dates the
            # proleptic Gregorian one does not (29/30 February on `360_day`, 29 February on
            # `all_leap`), and numpy raises `SystemError` on those - not something catchable
            # by type. cftime's own subtraction is calendar-correct for every calendar and
            # needs no units string.
            origin = array[0]
            try:
                elapsed = [(stamp - origin).total_seconds() for stamp in array]
            except TypeError as error:
                # cftime refuses to subtract two dates on different calendars, and says so in
                # its own terms. A mixed-calendar axis is reachable from this branch -
                # `convert_calendar` produces one calendar and `concat` can bring another - so
                # the message names what to do about it.
                calendars = sorted({getattr(stamp, "calendar", "?") for stamp in array})
                raise ValueError(
                    f"coordinate: the time axis mixes calendars {calendars}, which have no "
                    f"common scale to measure elapsed time on. Put both on one calendar with "
                    f"convert_calendar() first."
                ) from error
            return np.asarray(
                np.asarray(elapsed, dtype="float64") / divisor, dtype="float64"
            )
        # A list of datetimes arrives as object dtype; let numpy try the datetime reading
        # first, then fall back to plain numbers.
        try:
            return numeric_coordinate(
                np.asarray(array, dtype="datetime64[ns]"), unit=unit
            )
        except (TypeError, ValueError, SystemError):
            try:
                return np.asarray(array, dtype="float64")
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "coordinate: cannot read the axis coordinate as numbers or datetimes; "
                    "fitting and calculus need one or the other."
                ) from error
    return np.asarray(array, dtype="float64")


#: Smallest finite-pixel count at which offloading a datacube reduction to a GPU beats NumPy
#: end-to-end (the host<->device copy included), measured on an RTX 3060 Ti across T=60..365
#: (``pyramids-cuda/benchmarks/results-cube-*``). Below it the transfer tax dominates and the CPU
#: wins, so core keeps the NumPy path. Gates the all-finite subset only; gappy columns always run
#: on the CPU.
_GPU_CUBE_CROSSOVER = 128 * 128


def _cube_reduce_gpu(
    op: str, block: np.ndarray, **kwargs: Any
) -> np.typing.NDArray | None:
    """Offload an all-finite cube-reduction block to a GPU backend, or return ``None`` for NumPy.

    The opportunistic GPU arm of :func:`mann_kendall_axis`, :func:`theil_sen_axis` and
    :func:`harmonic_axis`. It returns ``None`` — so the caller runs its existing NumPy path — when
    the block is not float32/float64, the finite-pixel count is below :data:`_GPU_CUBE_CROSSOVER`,
    no installed backend serves ``cube_reduce_gpu``, or the backend raises (a device error degrades
    to the CPU, which is the floor, never an escaping exception). The result is a host array, since
    the caller places it into a NumPy output.

    Args:
        op: The reduction identity — ``"mann_kendall"``, ``"sens_slope"`` or ``"harmonic"``.
        block: The all-finite ``(k, m)`` block — ``k`` time steps by ``m`` finite pixels.
        **kwargs: The op's kernel parameters forwarded verbatim (``alpha`` for mann_kendall;
            ``coord`` for sens_slope; ``coord``/``n_harmonics``/``period`` for harmonic).

    Returns:
        The backend's result as a host ``numpy.ndarray``, or ``None`` to fall back to NumPy.
    """
    if block.dtype not in (np.float32, np.float64):
        return None
    if block.shape[1] < _GPU_CUBE_CROSSOVER:
        return None
    offload = require_gpu_method("cube_reduce_gpu", f"cube {op}")
    if offload is None:
        return None
    try:
        return np.asarray(offload(block, op, **kwargs))
    except Exception as error:  # noqa: BLE001 - any device/runtime failure degrades to the CPU
        warnings.warn(
            f"GPU cube {op} failed and fell back to the CPU ({error!r}).",
            RuntimeWarning,
            stacklevel=3,
        )
        return None


def polyfit_axis(
    values: np.ndarray, coord: Any, deg: int, axis: int = 0, nodata: Any = None
) -> np.typing.NDArray:
    """Least-squares polynomial coefficients per element, along ``axis``.

    Missing values are excluded per element rather than failing the call. That matters because
    NaN is this package's masking convention: ``np.polyfit`` over the whole block fails inside
    LAPACK (``LinAlgError: SVD did not converge``) the moment **any** one element holds a
    non-finite value, so "mask the dry cells, then fit a trend map" used to be a guaranteed
    hard failure on any real output. Elements that are entirely finite are still fitted in one
    vectorised call; only the ones carrying gaps are fitted individually.

    Args:
        values: The data array.
        coord: The coordinate along ``axis``, length ``values.shape[axis]``.
        deg: Polynomial degree.
        axis: The axis to fit along.
        nodata: Sentinel to exclude alongside NaN, or ``None``. Without it a declared ``-9999``
            is fitted as though it were a measurement.

    Returns:
        np.ndarray: Coefficients with ``axis`` replaced by one of length ``deg + 1``, highest
        power first — the order :func:`numpy.polyfit` returns. An element with fewer than
        ``deg + 1`` usable steps yields ``NaN`` coefficients, since no fit is defined.

    Raises:
        ValueError: ``deg`` is negative, or the axis is too short for the degree.
    """
    if deg < 0:
        raise ValueError(f"polyfit: deg must be non-negative, got {deg}.")
    array = np.moveaxis(np.asarray(values), axis, 0)
    x = numeric_coordinate(coord)
    if array.shape[0] < deg + 1:
        raise ValueError(
            f"polyfit: a degree-{deg} fit needs at least {deg + 1} steps, got "
            f"{array.shape[0]}."
        )
    # Mask in the source dtype before the float64 cast (via `gaps_as_nan`): casting first would
    # land a real value next to the sentinel on the same float (two int64s above 2**53 collide),
    # dropping it as if it were missing and leaving the column one point short of a fit.
    flat = gaps_as_nan(array.reshape(array.shape[0], -1), nodata)
    usable = np.isfinite(flat)
    out = np.full((deg + 1, flat.shape[1]), np.nan, dtype="float64")
    whole = usable.all(axis=0)
    # numpy's `RankWarning` ("Polyfit may be poorly conditioned") is **not** suppressed: it
    # depends on the design matrix — the coordinate alone, not the values — so it flags a
    # genuinely fragile fit (a high degree on a 1970-epoch time axis is the ordinary case), and
    # swallowing it would leave a caller a ~1e-34 leading coefficient with no hint it is fragile.
    # xarray's `polyfit` does not suppress it either. See the `rank_deficient` tests.
    if whole.any():
        out[:, whole] = np.polyfit(x, flat[:, whole], deg)
    for column in np.flatnonzero(~whole):
        rows = usable[:, column]
        if rows.sum() < deg + 1:
            # Fewer points than the polynomial has coefficients: no fit is defined, so
            # this element stays NaN rather than returning an arbitrary one.
            continue
        out[:, column] = np.polyfit(x[rows], flat[rows, column], deg)
    return np.moveaxis(out.reshape((deg + 1, *array.shape[1:])), 0, axis)


def _mann_kendall_stats(
    x: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mann-Kendall ``(tau, p, S, direction)`` for every column of a finite ``(k, m)`` block.

    ``S = Σ_{i<j} sign(x_j − x_i)``; the variance is tie-corrected
    (``[k(k−1)(2k+5) − Σ u(u−1)(2u+5)] / 18`` over tie groups of size ``u``); ``Z`` carries the
    continuity correction (``(S∓1)/√var``, ``0`` when ``S == 0``); ``p`` is the two-sided normal
    tail; ``tau = S / (k(k−1)/2)``; ``direction`` is ``sign(S)`` where ``p < alpha`` else ``0``.
    ``k`` is identical for every column, so the whole block is vectorised.
    """
    k, m = x.shape
    s = np.zeros(m)
    for i in range(k - 1):
        s += np.sum(np.sign(x[i + 1 :] - x[i]), axis=0)
    # Tie correction: per sorted element, the size of its equal-value run, so that summing
    # (u−1)(2u+5) over elements yields Σ_groups u(u−1)(2u+5) (each group of size u contributes
    # u copies of (u−1)(2u+5)). k is small (the time length), so the two sweeps are cheap.
    xs = np.sort(x, axis=0)
    run = np.ones((k, m))
    for r in range(1, k):
        run[r] = np.where(xs[r] == xs[r - 1], run[r - 1] + 1.0, 1.0)
    for r in range(k - 2, -1, -1):
        run[r] = np.where(xs[r] == xs[r + 1], run[r + 1], run[r])
    tie_term = np.sum((run - 1.0) * (2.0 * run + 5.0), axis=0)
    var = (k * (k - 1) * (2 * k + 5) - tie_term) / 18.0
    with np.errstate(invalid="ignore", divide="ignore"):
        z_num = np.where(s > 0, s - 1.0, np.where(s < 0, s + 1.0, 0.0))
        z = np.where(var > 0, z_num / np.sqrt(np.where(var > 0, var, 1.0)), 0.0)
        p = 2.0 * norm.sf(np.abs(z))
        tau = s / (0.5 * k * (k - 1))
    direction = np.where((p < alpha) & (s != 0), np.sign(s), 0.0)
    return tau, p, s, direction


def mann_kendall_axis(
    values: np.ndarray,
    *,
    axis: int = 0,
    nodata: Any = None,
    alpha: float = DEFAULT_MANN_KENDALL_ALPHA,
) -> np.typing.NDArray:
    """Per-element Mann-Kendall trend test along `axis`.

    The standard non-parametric test paired with Sen's slope in climate / hydrology / remote
    sensing. Returns a stack of `(tau, p_value, S, direction)` on a new leading axis (the one
    `axis` named), where `direction` is `-1` / `0` / `+1` for a decreasing / not-
    significant-at-`alpha` / increasing trend. The statistic depends only on the **order** of
    the values, not on the spacing of the axis, so it takes no coordinate (Sen's slope, which
    does use the spacing, is the separate :func:`theil_sen_axis`). Fully-finite elements are
    tested in one vectorised pass; elements carrying gaps are tested on their remaining finite
    steps.

    Args:
        values: The data array.
        axis: The axis to test along.
        nodata: Sentinel to exclude alongside `NaN`, or `None`. Without it a declared
            `-9999` is tested as though it were a measurement, which also shifts every rank.
        alpha: Two-sided significance level deciding `direction` (default `0.05`).

    Returns:
        np.ndarray: `axis` replaced by a length-4 axis holding `(tau, p_value, S,
        direction)`. An element with fewer than 4 finite steps yields `NaN` on every band,
        since the normal approximation is not meaningful there.
    """
    array = np.moveaxis(np.asarray(values, dtype="float64"), axis, 0)
    flat = array.reshape(array.shape[0], -1).copy()
    flat[nodata_mask(flat, nodata)] = np.nan
    n, m = flat.shape
    bands = np.full((4, m), np.nan, dtype="float64")
    usable = np.isfinite(flat)
    whole = usable.all(axis=0)
    if n >= 4 and whole.any():
        block = flat[:, whole]
        gpu = _cube_reduce_gpu("mann_kendall", block, alpha=alpha)
        if gpu is not None:
            bands[:, whole] = gpu
        else:
            stats = _mann_kendall_stats(block, alpha)
            for row, value in enumerate(stats):
                bands[row, whole] = value
    for column in np.flatnonzero(~whole):
        series = flat[usable[:, column], column]
        if series.size < 4:
            # The normal approximation needs enough points; too few stays NaN rather than
            # returning a spuriously confident verdict.
            continue
        stats = _mann_kendall_stats(series.reshape(-1, 1), alpha)
        for row, value in enumerate(stats):
            bands[row, column] = value[0]
    return np.moveaxis(bands.reshape((4, *array.shape[1:])), 0, axis)


def _climatology_labels(coord: Any, climatology: str) -> np.ndarray:
    """An integer calendar group per step: month (1..12) or day-of-year.

    Works off the datetime coordinate directly rather than :func:`numeric_coordinate` (which
    discards the calendar), so it is correct on a ``cftime`` model calendar — a ``360_day`` axis
    groups day-of-year 1..360 — as well as on a ``datetime64`` / ``Timestamp`` axis.

    Args:
        coord: The datetime-like coordinate along the axis.
        climatology: ``"month"`` or ``"doy"``.

    Returns:
        np.ndarray: One integer group label per step.

    Raises:
        ValueError: ``climatology`` is neither ``"month"`` nor ``"doy"``.
    """
    if climatology not in ("month", "doy"):
        raise ValueError(
            f"anomaly: climatology must be 'month' or 'doy', got {climatology!r}."
        )
    array = np.asarray(coord)
    if array.dtype == object and array.size and hasattr(array[0], "month"):
        # cftime / datetime objects, including non-Gregorian calendars numpy cannot hold.
        if climatology == "month":
            return np.array([stamp.month for stamp in array], dtype="int64")
        # cftime exposes dayofyr; a Timestamp / datetime uses the calendar-correct tm_yday
        # (Timestamp.dayofyear is deprecated and absent on plain datetime).
        return np.array(
            [
                getattr(stamp, "dayofyr", None)
                if getattr(stamp, "dayofyr", None) is not None
                else stamp.timetuple().tm_yday
                for stamp in array
            ],
            dtype="int64",
        )
    if np.issubdtype(array.dtype, np.number):
        # A numeric / positional coordinate (e.g. a mesh whose time axis carries no decoded
        # stamps, so it falls back to step indices 0, 1, 2, …) has no calendar to group by:
        # `astype("datetime64[D]")` would silently read those integers as days since the epoch
        # and bucket every step into January 1970. Refuse it rather than return a degenerate
        # climatology — matching how `NetCDFBase.anomaly` refuses an axis with no CF time units. A
        # string coordinate is left to the date parse below, which does handle it.
        raise ValueError(
            "anomaly: the time coordinate is numeric / positional, so there is no calendar to "
            "group by month or day-of-year. Provide real datetime stamps — a decoded time axis, "
            "a datetime64 array, or cftime objects."
        )
    days = array.astype("datetime64[D]")
    if climatology == "month":
        return np.asarray(
            days.astype("datetime64[M]").astype("int64") % 12 + 1, dtype="int64"
        )
    years = days.astype("datetime64[Y]")
    return np.asarray(
        (days - years).astype("timedelta64[D]").astype("int64") + 1, dtype="int64"
    )


def anomaly_axis(
    values: np.ndarray,
    coord: Any,
    *,
    axis: int = 0,
    climatology: str = "month",
    z: bool = True,
    nodata: Any = None,
) -> np.typing.NDArray:
    """Per-element anomaly / z-score against a per-calendar-group climatology, keeping the axis.

    The standard drought / heatwave / departure map: how unusual each step is versus the normal
    for its calendar period. Unlike the other temporal kernels this one **keeps the axis** — the
    output has the same length as the input. For each calendar group ``g`` (month or day-of-year)
    the whole-record mean ``mu_g`` and population std ``sigma_g`` are taken over that group's
    steps; step ``t`` becomes ``x − mu_{g(t)}`` (``z=False``) or ``(x − mu_{g(t)}) / sigma_{g(t)}``
    (``z=True``). A gap stays a gap; under ``z=True`` a group with fewer than two valid samples,
    or zero spread, yields ``NaN`` for its steps.

    Args:
        values: The data array.
        coord: The datetime-like coordinate along ``axis`` (used for the calendar grouping, so a
            ``cftime`` model calendar is honoured — see :func:`_climatology_labels`).
        axis: The axis to work along.
        climatology: ``"month"`` (1..12) or ``"doy"`` (day-of-year).
        z: Standardise by the group std (a z-score) when ``True``; otherwise the plain anomaly.
        nodata: Sentinel to exclude alongside ``NaN``, or ``None``.

    Returns:
        np.ndarray: The anomalies, the same shape as ``values``.

    Raises:
        ValueError: ``climatology`` is neither ``"month"`` nor ``"doy"``.
    """
    array = np.moveaxis(np.asarray(values, dtype="float64"), axis, 0)
    labels = _climatology_labels(coord, climatology)
    flat = array.reshape(array.shape[0], -1).copy()
    flat[nodata_mask(flat, nodata)] = np.nan
    out = np.full_like(flat, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for group in np.unique(labels):
            rows = labels == group
            block = flat[rows]
            mu = np.nanmean(block, axis=0)
            if z:
                count = np.sum(np.isfinite(block), axis=0)
                sigma = np.nanstd(block, axis=0, ddof=0)
                good = (count >= 2) & (sigma > 0)
                out[rows] = np.where(
                    good, (block - mu) / np.where(good, sigma, 1.0), np.nan
                )
            else:
                out[rows] = block - mu
    return np.moveaxis(out.reshape(array.shape), 0, axis)


def _harmonic_design(x: np.ndarray, n_harmonics: int, period: float) -> np.ndarray:
    """The ``(n, 2K+2)`` design matrix: mean, linear, then ``cos``/``sin`` per harmonic."""
    columns = [np.ones_like(x), x]
    for k in range(1, n_harmonics + 1):
        angle = 2.0 * np.pi * k * x / period
        columns.extend((np.cos(angle), np.sin(angle)))
    return np.stack(columns, axis=1)


def _harmonic_bands(
    coef: np.ndarray, resid_sigma: np.ndarray, n_harmonics: int
) -> np.ndarray:
    """Map least-squares coefficients to ``(amp_1, phase_1, …, amp_K, phase_K, resid_sigma)``.

    The coefficient layout is ``[mean, linear, a_1, b_1, …, a_K, b_K]`` for the model term
    ``a_k·cos + b_k·sin``; ``amp_k = hypot(a_k, b_k)`` and ``phase_k = atan2(b_k, a_k)`` so that
    ``a_k·cos + b_k·sin == amp_k·cos(angle − phase_k)``.
    """
    rows = []
    for k in range(1, n_harmonics + 1):
        a, b = coef[2 * k], coef[2 * k + 1]
        rows.append(np.hypot(a, b))
        rows.append(np.arctan2(b, a))
    rows.append(resid_sigma)
    return np.stack(rows, axis=0)


def harmonic_axis(
    values: np.ndarray,
    coord: Any,
    *,
    axis: int = 0,
    n_harmonics: int = 2,
    period: float = DEFAULT_HARMONIC_PERIOD,
    nodata: Any = None,
) -> np.typing.NDArray:
    """Fit mean + linear trend + ``K`` harmonics per element along ``axis``.

    The seasonal-cycle decomposition underlying phenology, de-seasonalising and seasonal
    gap-filling. Each element is fitted by least squares to
    ``mean + slope·t + Σ_k [a_k·cos(2πk t/period) + b_k·sin(2πk t/period)]`` and reported as a
    stack of ``(amp_1, phase_1, …, amp_K, phase_K, resid_sigma)`` on a new leading axis, where
    ``amp_k = hypot(a_k, b_k)`` and ``phase_k = atan2(b_k, a_k)`` in radians (so
    ``amp_k·cos(2πk t/period − phase_k)`` is the fitted harmonic). ``resid_sigma`` is the RMS of
    the fit residual over the element's fitted steps. Fully-finite elements are solved in one
    batched least squares; gappy ones are solved individually.

    ``coord`` is read through :func:`numeric_coordinate` with ``unit="days"``, so a datetime
    axis is measured in **days** and the default ``period=365.25`` is the annual cycle; ``period``
    must share units with ``coord``. A numeric coordinate is taken as-is, so the
    :class:`DatasetCollection` method (day offsets) and the ``NetCDFBase`` method (raw axis offsets)
    pass their own numbers unchanged, while a mesh's decoded datetime axis measures in days and
    so agrees with them.

    Args:
        values: The data array.
        coord: The coordinate along ``axis``, in days (datetime axis) or sharing ``period``'s
            units (numeric axis).
        axis: The axis to fit along.
        n_harmonics: Number of harmonics ``K`` (``>= 1``).
        period: The fundamental period, in ``coord``'s units (days by default).
        nodata: Sentinel to exclude alongside ``NaN``, or ``None``.

    Returns:
        np.ndarray: ``axis`` replaced by a length ``2*K + 1`` axis holding
        ``(amp_1, phase_1, …, amp_K, phase_K, resid_sigma)``. An element with fewer than
        ``2*K + 2`` finite steps yields ``NaN`` on every band.

    Raises:
        ValueError: ``n_harmonics`` is below 1.
    """
    if n_harmonics < 1:
        raise ValueError(f"harmonic: n_harmonics must be >= 1, got {n_harmonics}.")
    array = np.moveaxis(np.asarray(values, dtype="float64"), axis, 0)
    # Days, not seconds: `period` is day-scaled (365.25 is the annual cycle), and a day
    # coordinate is what the DatasetCollection sibling passes, so a decoded-datetime axis (a
    # mesh's) agrees with it rather than coming out 86400x off. A numeric coordinate is taken
    # as-is, so the collection (day offsets) and NetCDFBase (raw offsets) paths are unaffected.
    x = numeric_coordinate(coord, unit="days")
    n = array.shape[0]
    n_params = 2 * n_harmonics + 2
    n_bands = 2 * n_harmonics + 1
    design = _harmonic_design(x, n_harmonics, period)
    flat = array.reshape(n, -1).copy()
    flat[nodata_mask(flat, nodata)] = np.nan
    usable = np.isfinite(flat)
    out = np.full((n_bands, flat.shape[1]), np.nan, dtype="float64")
    whole = usable.all(axis=0)
    if n >= n_params and whole.any():
        block = flat[:, whole]
        gpu = _cube_reduce_gpu(
            "harmonic", block, coord=x, n_harmonics=n_harmonics, period=period
        )
        if gpu is not None:
            out[:, whole] = gpu
        else:
            coef, *_ = np.linalg.lstsq(design, block, rcond=None)
            resid = block - design @ coef
            sigma = np.sqrt(np.mean(resid**2, axis=0))
            out[:, whole] = _harmonic_bands(coef, sigma, n_harmonics)
    for column in np.flatnonzero(~whole):
        rows = usable[:, column]
        if rows.sum() < n_params:
            # Fewer finite steps than free parameters: the fit is underdetermined, so this
            # element stays NaN rather than returning an arbitrary one.
            continue
        coef, *_ = np.linalg.lstsq(design[rows], flat[rows, column], rcond=None)
        resid = flat[rows, column] - design[rows] @ coef
        sigma = np.sqrt(np.mean(resid**2))
        out[:, column] = _harmonic_bands(coef, np.asarray(sigma), n_harmonics)
    return np.moveaxis(out.reshape((n_bands, *array.shape[1:])), 0, axis)


def _sens_slope_pairs(block: np.ndarray, x: np.ndarray) -> np.typing.NDArray:
    """Median of the ``(y_j − y_i)/(x_j − x_i)`` pairwise slopes per column (Theil-Sen, CPU).

    Pairs over every ``i < j``; a pair with equal coordinates is dropped, and a column with fewer
    than two finite steps yields ``NaN`` (an all-NaN median). NaN-safe, so it serves both the
    finite and the gappy column subsets.

    Args:
        block: A ``(k, m)`` block — ``k`` time steps by ``m`` columns.
        x: The length-``k`` numeric coordinate along the time axis.

    Returns:
        np.ndarray: The length-``m`` slope per column, in value-units per unit of ``x``.
    """
    lower, upper = np.triu_indices(block.shape[0], k=1)
    dx = (x[upper] - x[lower])[:, None]
    dy = block[upper] - block[lower]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pair_slopes = np.where(dx != 0, dy / dx, np.nan)
        return np.asarray(np.nanmedian(pair_slopes, axis=0), dtype="float64")


def theil_sen_axis(
    values: np.ndarray, coord: Any, *, axis: int = 0, nodata: Any = None
) -> np.typing.NDArray:
    """Per-element Theil-Sen slope along ``axis`` — the median of pairwise slopes.

    The robust slope estimator paired with the Mann-Kendall test: for each element the median
    of ``(y_j − y_i) / (x_j − x_i)`` over every pair ``i < j`` of finite steps. A pair touching
    a gap, or with equal coordinates, is dropped; an element with fewer than two finite steps
    yields ``NaN``. The slope is in value-units per unit of ``coord`` (per day when ``coord`` is
    day offsets), matching ``reduce_time(op="sens_slope")``.

    Args:
        values: The data array.
        coord: The coordinate along ``axis``, length ``values.shape[axis]``.
        axis: The axis to fit along.
        nodata: Sentinel to exclude alongside ``NaN``, or ``None``.

    Returns:
        np.ndarray: ``values`` with ``axis`` removed, holding the slope (``NaN`` where fewer
        than two finite steps remain).
    """
    array = np.moveaxis(np.asarray(values, dtype="float64"), axis, 0)
    # Days (see `harmonic_axis`): the slope is documented per day, so a decoded-datetime axis
    # (a mesh's) must measure in days to match the day-offset coordinate the collection passes.
    x = numeric_coordinate(coord, unit="days")
    flat = array.reshape(array.shape[0], -1).copy()
    flat[nodata_mask(flat, nodata)] = np.nan
    # Split finite from gappy columns so the all-finite subset can offload to a GPU; gappy columns
    # stay on the CPU (``_sens_slope_pairs`` drops their NaN pairs), exactly as the pre-seam
    # single-pass ``nanmedian`` did for every column.
    whole = np.isfinite(flat).all(axis=0)
    slope = np.full(flat.shape[1], np.nan, dtype="float64")
    if whole.any():
        block = flat[:, whole]
        gpu = _cube_reduce_gpu("sens_slope", block, coord=x)
        slope[whole] = gpu if gpu is not None else _sens_slope_pairs(block, x)
    gappy = ~whole
    if gappy.any():
        slope[gappy] = _sens_slope_pairs(flat[:, gappy], x)
    return np.asarray(slope.reshape(array.shape[1:]), dtype="float64")


def _fit_parameter_count(func: Any, p0: Any) -> int:
    """How many parameters ``func`` fits, from ``p0`` or from its signature.

    Pulled out of :func:`curvefit_axis` so that function stays readable: resolving this is a
    cluster of special cases, and none of them is about fitting.

    Args:
        func: The model ``f(x, *params)``.
        p0: Initial parameter guess, or ``None`` to read the count from ``func``.

    Returns:
        int: The number of parameters to fit.

    Raises:
        ValueError: ``p0`` is absent and the count cannot be read from ``func`` — it is a
            numpy ufunc, exposes no signature, is variadic, or declares nothing after ``x``.
    """
    if p0 is not None:
        return len(np.atleast_1d(p0))
    if isinstance(func, np.ufunc):
        # A ufunc DOES expose a signature, but it is the ufunc machinery's - `out`, `where`,
        # `casting`, ... - so counting it gave `np.add` two "fitted" parameters and an all-NaN
        # result with no diagnostic. A ufunc has no free parameters to fit at all.
        raise ValueError(
            f"curvefit: {getattr(func, '__name__', func)!r} is a numpy ufunc, whose signature "
            f"describes numpy's own keywords rather than parameters to fit. Pass a model "
            f"function of the form f(x, *params), with p0 if its parameter count cannot be "
            f"read from its signature."
        )
    try:
        parameters = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError) as error:
        # Many C callables expose no signature at all, so the count cannot be inferred.
        raise ValueError(
            f"curvefit: cannot read the signature of {getattr(func, '__name__', func)!r} to "
            f"tell how many parameters it fits. Pass p0 with one starting value per parameter."
        ) from error
    kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    # Only the positional parameters after `x` are fitted. Counting `*args`, keyword-only
    # parameters or `**kwargs` gave a count that did not match what curve_fit returns,
    # surfacing as a raw numpy broadcast error from the result assignment.
    fitted = [p for p in parameters[1:] if p.kind in kinds]
    variadic = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters)
    if variadic or not fitted:
        raise ValueError(
            f"curvefit: cannot tell how many parameters "
            f"{getattr(func, '__name__', func)!r} fits from its signature "
            f"({'it is variadic' if variadic else 'it declares none after x'}). "
            f"Pass p0 with one starting value per parameter."
        )
    return len(fitted)


def fit_bounds(
    p0: Any, bounds: Any, count: int
) -> tuple[np.typing.NDArray, np.typing.NDArray] | None:
    """The bounds of a fit, one lower and one upper value per parameter.

    `curve_fit` refuses bounds it cannot use for every element in turn, which the per-element
    handlers read as an element that cannot be fitted. A typo in `p0` or `bounds` then gave a
    result of nothing but `NaN` and blamed the data, so the mistake is named here instead.

    Args:
        p0: The initial guess, or `None` to let `curve_fit` start inside the bounds.
        bounds: `(lower, upper)`, each a number or one entry per parameter, or `None`.
        count: How many parameters are fitted.

    Returns:
        tuple | None: The lower and the upper bounds, each of length `count`, or `None` for an
        unbounded fit.

    Raises:
        TypeError: `bounds` is not a pair.
        ValueError: Either side has a length that is neither 1 nor `count`; a lower bound is not
            below its upper one, or either is `None` or `NaN`; or an entry of `p0` lies outside
            its bounds.

    Examples:
        >>> lower, upper = fit_bounds([1.0, 1.0], (0.0, [5.0, 9.0]), 2)
        >>> lower.tolist(), upper.tolist()
        ([0.0, 0.0], [5.0, 9.0])
    """
    pair = None
    if bounds is not None:
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise TypeError(
                f"curvefit() needs bounds as a (lower, upper) pair, but got {bounds!r}."
            )
        lower = _bound_side("lower", bounds[0], count)
        upper = _bound_side("upper", bounds[1], count)
        _refuse_unusable_bounds(p0, lower, upper)
        pair = lower, upper
    return pair


def _bound_side(label: str, side: Any, count: int) -> np.typing.NDArray:
    """One side of the bounds with an entry per parameter, a single entry standing for all."""
    values = np.asarray(side, dtype="float64").ravel()
    if values.size not in (1, count):
        raise ValueError(
            f"curvefit() needs the {label} bound to hold 1 or {count} entries, one per "
            f"parameter, but it holds {values.size}."
        )
    return np.broadcast_to(values, (count,)).copy()


def _refuse_unusable_bounds(
    p0: Any, lower: np.typing.NDArray, upper: np.typing.NDArray
) -> None:
    """Refuse the bounds `curve_fit` would refuse for every element in turn."""
    # Asked as "is it below", so that a NaN, which `None` becomes, is refused as well. Equal
    # bounds are refused by `curve_fit` too: a parameter that cannot move is not one to fit.
    crossed = np.flatnonzero(~(lower < upper))
    if crossed.size:
        raise ValueError(
            "curvefit() needs every lower bound below its upper, and "
            + "; ".join(
                f"lower[{index}]={lower[index]}, upper[{index}]={upper[index]}"
                for index in crossed
            )
            + ". Use -np.inf or np.inf for a side without a limit."
        )
    if p0 is not None:
        start = np.atleast_1d(np.asarray(p0, dtype="float64"))
        outside = np.flatnonzero((start < lower) | (start > upper))
        if outside.size:
            raise ValueError(
                "curvefit() needs every p0 entry inside its bounds, and "
                + "; ".join(
                    f"p0[{index}]={start[index]} not in [{lower[index]}, {upper[index]}]"
                    for index in outside
                )
                + "."
            )


def curvefit_axis(
    values: np.ndarray,
    coord: Any,
    func: Any,
    p0: Any = None,
    axis: int = 0,
    nodata: Any = None,
    *,
    bounds: Any = None,
    full: bool = False,
) -> np.typing.NDArray:
    """Fit an arbitrary model per element along ``axis``.

    Unlike :func:`polyfit_axis` there is no closed form, so each element is fitted in turn.
    An element whose fit does not converge yields ``NaN`` coefficients rather than failing the
    whole call — one bad cell should not lose the other thousands.

    Args:
        values: The data array.
        coord: The coordinate along ``axis``.
        func: The model ``f(x, *params)``.
        p0: Initial parameter guess, or ``None``.
        axis: The axis to fit along.
        nodata: Sentinel to exclude alongside NaN, or ``None``.
        bounds: `(lower, upper)` limits for the parameters, as :func:`fit_bounds` takes them.
        full: Put the sum of the squared residuals before the parameters. `curve_fit` can give up
            and hand `p0` back without raising, and only the residual shows it.

    Returns:
        np.ndarray: Fitted parameters with ``axis`` replaced by one of length ``n_params``, or
        `n_params + 1` with `full`.

    Raises:
        TypeError: `bounds` is not a pair.
        ValueError: `bounds` cannot be used (see :func:`fit_bounds`), or the number of
            parameters cannot be determined from ``func`` without ``p0`` — it is variadic
            (``*args``) or declares none after ``x``. Keyword-only parameters and ``**kwargs``
            are not counted as fitted.
    """
    array = np.moveaxis(np.asarray(values, dtype="float64"), axis, 0)
    x = numeric_coordinate(coord)
    flat = array.reshape(array.shape[0], -1).copy()
    flat[nodata_mask(flat, nodata)] = np.nan
    n_params = _fit_parameter_count(func, p0)
    pair = fit_bounds(p0, bounds, n_params)
    limits = {} if pair is None else {"bounds": pair}
    first = 1 if full else 0
    width = first + n_params
    out = np.full((width, flat.shape[1]), np.nan, dtype="float64")
    for column in range(flat.shape[1]):
        series = flat[:, column]
        finite = np.isfinite(series)
        if finite.sum() < n_params:
            continue
        try:
            popt, _ = curve_fit(func, x[finite], series[finite], p0=p0, **limits)
            if full:
                misses = series[finite] - np.asarray(func(x[finite], *popt))
                out[0, column] = float(np.sum(misses**2))
        except (RuntimeError, ValueError, TypeError):
            # Non-convergence (or a model the data cannot support) is per element: leave this
            # one NaN and carry on.
            continue
        out[first:, column] = popt
    return np.moveaxis(out.reshape((width, *array.shape[1:])), 0, axis)


def differentiate_axis(
    values: np.ndarray, coord: Any, axis: int = 0, nodata: Any = None
) -> np.typing.NDArray:
    """The derivative along ``axis``, honouring the coordinate's own spacing.

    Uses :func:`numpy.gradient` with the coordinate, so an unevenly spaced axis gives the right
    rate rather than one that assumes a uniform step.

    Args:
        values: The data array.
        coord: The coordinate along ``axis``.
        axis: The axis to differentiate along.
        nodata: The declared no-data sentinel, masked to ``NaN`` before the gradient so a
            missing step is not differentiated as a measurement (D3). ``None`` masks only NaN.

    Returns:
        np.ndarray: The derivative, the same shape as ``values``, ``NaN`` where a step read a gap.

    Raises:
        ValueError: The axis has fewer than two steps, so no difference is defined.
    """
    array = np.array(
        values, dtype="float64"
    )  # copy: the mask must not touch the caller's buffer
    x = numeric_coordinate(coord)
    if array.shape[axis] < 2:
        raise ValueError(
            f"differentiate: needs at least two steps along the axis, got "
            f"{array.shape[axis]}."
        )
    array[nodata_mask(array, nodata)] = np.nan
    return np.asarray(np.gradient(array, x, axis=axis), dtype="float64")


def integrate_axis(
    values: np.ndarray, coord: Any, axis: int = 0, nodata: Any = None
) -> np.typing.NDArray:
    """The definite integral along ``axis``, which the integral consumes.

    Trapezoidal over the coordinate's own spacing.

    Args:
        values: The data array.
        coord: The coordinate along ``axis``.
        axis: The axis to integrate along.
        nodata: The declared no-data sentinel, masked to ``NaN`` before the integral so a
            missing step is not integrated as a measurement (D3). ``None`` masks only NaN.

    Returns:
        np.ndarray: The integral, with ``axis`` removed; ``NaN`` where any step read a gap.

    Raises:
        ValueError: The axis has fewer than two steps.
    """
    array = np.array(
        values, dtype="float64"
    )  # copy: the mask must not touch the caller's buffer
    x = numeric_coordinate(coord)
    if array.shape[axis] < 2:
        raise ValueError(
            f"integrate: needs at least two steps along the axis, got {array.shape[axis]}."
        )
    array[nodata_mask(array, nodata)] = np.nan
    return np.asarray(np.trapezoid(array, x=x, axis=axis), dtype="float64")


def cumulative_integrate_axis(
    values: np.ndarray, coord: Any, axis: int = 0, nodata: Any = None
) -> np.typing.NDArray:
    """The running integral along ``axis``, which keeps the axis.

    The first step is ``0`` — nothing has been accumulated yet — matching
    ``scipy.integrate.cumulative_trapezoid(initial=0)``.

    Args:
        values: The data array.
        coord: The coordinate along ``axis``.
        axis: The axis to integrate along.
        nodata: The declared no-data sentinel, masked to ``NaN`` before the integral so a
            missing step is not accumulated as a measurement (D3). ``None`` masks only NaN.

    Returns:
        np.ndarray: The running integral, the same shape as ``values``; ``NaN`` from the first
        step that read a gap onward.

    Raises:
        ValueError: The axis has fewer than two steps.
    """
    array = np.array(
        values, dtype="float64"
    )  # copy: the mask must not touch the caller's buffer
    x = numeric_coordinate(coord)
    if array.shape[axis] < 2:
        raise ValueError(
            f"cumulative_integrate: needs at least two steps along the axis, got "
            f"{array.shape[axis]}."
        )
    array[nodata_mask(array, nodata)] = np.nan
    return np.asarray(
        cumulative_trapezoid(array, x=x, axis=axis, initial=0.0), dtype="float64"
    )


def rank_axis(
    values: np.ndarray, axis: int = 0, nodata: Any = None, pct: bool = False
) -> np.typing.NDArray:
    """The rank of each element's values along ``axis``, ties averaged.

    Matches the cube's ``rank``: ranks run from 1, tied values share their mean rank, and the
    declared sentinel and ``NaN`` are **excluded** rather than ranked — ``rankdata``'s
    ``omit`` policy removes them from the ranking, so the remaining values take ranks
    ``1..k`` and the missing positions come back ``NaN``. Excluding them matters
    beyond their own entries — ranking a ``-9999`` as the smallest value shifts every real rank
    by one, so the whole answer would be wrong, not just the sentinel's.

    Args:
        values: The data array.
        axis: The axis to rank along.
        nodata: Sentinel to exclude alongside ``NaN``, or ``None``.
        pct: Report each rank as a fraction of the usable values rather than a count, so the
            largest usable value is ``1.0``. Divides by the **usable** count per element, not
            the axis length, so a series with gaps still reaches ``1.0``.

    Returns:
        np.ndarray: Ranks, the same shape as ``values``, with ``NaN`` where the value was
        missing.
    """
    # Mask in the source dtype before the float64 cast (via `gaps_as_nan`): casting first would
    # land a real value next to the sentinel on the same float (two int64s above 2**53 collide),
    # dropping it as if it were missing. Only the true sentinel and NaN become gaps.
    array = np.asarray(gaps_as_nan(values, nodata), dtype="float64")
    ranks = np.asarray(rankdata(array, axis=axis, nan_policy="omit"), dtype="float64")
    if pct:
        usable = np.sum(np.isfinite(array), axis=axis, keepdims=True).astype("float64")
        with np.errstate(invalid="ignore", divide="ignore"):
            ranks = np.where(
                usable > 0, ranks / np.where(usable > 0, usable, 1.0), np.nan
            )
    return ranks


def argextremum_axis(
    values: np.ndarray,
    *,
    axis: int = 0,
    extreme: str = "max",
    nodata: Any = None,
    skipna: bool = True,
) -> tuple[np.typing.NDArray, np.typing.NDArray]:
    """The index of the min/max along ``axis``, with a mask of the all-gap slices.

    The shared home for ``argmin`` / ``argmax`` / ``idxmin`` / ``idxmax`` — the position of the
    extremum, from which a caller reads either the position itself (``arg*``) or the coordinate
    value at it (``idx*``). ``axis`` is removed, as a collapsing reduction removes it.

    Under ``skipna`` (the default) the declared sentinel and ``NaN`` are excluded by searching a
    copy with the gaps pushed to ``+inf`` (for ``"min"``) or ``-inf`` (for ``"max"``), so a gap
    never wins; a slice that is entirely gap has no extremum and is flagged in the returned
    ``missing`` mask (its position is a meaningless ``0`` the caller overwrites with its own
    no-data). Without ``skipna`` the stored values are searched as numpy searches them, where a
    ``NaN`` wins and ``missing`` is all ``False``.

    Args:
        values: The data array.
        axis: The axis to search along.
        extreme: ``"min"`` or ``"max"``.
        nodata: Sentinel to exclude alongside ``NaN`` (only under ``skipna``), or ``None``.
        skipna: Whether gaps are skipped.

    Returns:
        tuple: ``(positions, missing)`` — ``positions`` the ``int64`` index of the extremum with
        ``axis`` removed, and ``missing`` a bool mask (same shape) marking the all-gap slices.

    Raises:
        ValueError: ``extreme`` is neither ``"min"`` nor ``"max"``.
    """
    if extreme not in ("min", "max"):
        raise ValueError(
            f"argextremum: extreme must be 'min' or 'max', got {extreme!r}."
        )
    search = np.argmin if extreme == "min" else np.argmax
    if skipna:
        # Mask the sentinel in the SOURCE dtype, then cast — not the other way round. An int64
        # value next to the sentinel (`2**53 + 1` beside a `2**53` no-data) rounds onto it under
        # float64, so masking after the cast would drop the real extremum (the near-sentinel-int
        # guard in the NetCDFBase edge tests).
        source = np.asarray(values)
        gap = nodata_mask(source, nodata)
        data = source.astype("float64")
        data[gap] = np.nan
        beyond = np.inf if extreme == "min" else -np.inf
        positions = np.asarray(
            search(np.where(np.isnan(data), beyond, data), axis=axis)
        )
        missing = np.asarray(np.all(np.isnan(data), axis=axis))
    else:
        positions = np.asarray(search(np.asarray(values), axis=axis))
        missing = np.zeros(positions.shape, dtype=bool)
    return np.asarray(positions, dtype="int64"), missing


def interp_axis(
    values: np.ndarray,
    source: Any,
    target: Any,
    axis: int = 0,
    kind: str = "linear",
) -> np.typing.NDArray:
    """Interpolate ``values`` from the ``source`` coordinate onto ``target``.

    Linear, and deliberately **not** extrapolating: a target position outside the source span
    comes back NaN — a gap — which is the contract the raster ``interp`` already has.

    Args:
        values: The data array.
        source: The coordinate ``values`` is on, along ``axis``.
        target: The coordinate to interpolate onto.
        axis: The axis to interpolate along.

    Returns:
        np.ndarray: The interpolated values, with ``axis`` resized to ``len(target)``.

    Raises:
        ValueError: The source axis has fewer than two steps, so there is nothing to
            interpolate between.
    """
    array = np.moveaxis(np.asarray(values, dtype="float64"), axis, 0)
    x = numeric_coordinate(source)
    # The target is put on the *source's* scale: both are converted the same way, so two
    # datetime axes line up even when their own units differ.
    x_new = numeric_coordinate(
        np.concatenate([np.asarray(source)[:1], np.asarray(target)])
    )[1:]
    if array.shape[0] < 2:
        raise ValueError(
            f"interp: needs at least two steps to interpolate between, got {array.shape[0]}."
        )
    # `kind` is `scipy.interpolate.interp1d`'s own, so the vocabulary is whatever interp1d
    # accepts and `MeshDataset.interp_like(method=)` / `NetCDFBase.interp_like(method=)` both
    # resolve against the same list. Defaulted to "linear", which is what every existing caller
    # relied on when this took no kind at all.
    interpolator: Any = interp1d(
        x,
        array,
        axis=0,
        kind=kind,
        bounds_error=False,
        fill_value=np.nan,
        assume_sorted=False,
    )
    return np.moveaxis(np.asarray(interpolator(x_new), dtype="float64"), 0, axis)
