"""The loop every operation along a non-spatial dimension runs through, and those operations.

`reduce`, `coarsen`, `rolling`, `diff`, `cumsum`, `shift` and `argmin` / `argmax` / `idxmin` /
`idxmax` all transform each variable's values along one of its band dimensions and rebuild the
result. What differs between them is the per-variable step; what they share is everything around
it — the receiver's checks, which variables of a container take part, how the auxiliary variables
are carried or dropped, how a coordinate-less dimension and the CF time units a result carries
survive the rebuild. That shared part is `_apply_to_variable` and `_apply_to_container`, and each
member hands it an `_AlongDim` describing its own step: `_Reduction`, `_Rolling`, `_Diff`,
`_CumSum`, `_Shift` or `_Extremum`.

`weighted` is the one member that does not come through here, since it can collapse the grid
rather than a band dimension; it lives in `_weighted`, which reuses this module's rebuild helpers.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, cast

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import OptimizeWarning, curve_fit

from pyramids.base._packing import STORED_VALUE_TAGS, _is_identity_packing
from pyramids.base._reductions import (
    COUNTING_REDUCERS as _COUNTING_REDUCERS,
)
from pyramids.base._reductions import (
    FLAG_NO_DATA as _FLAG_NO_DATA,
)
from pyramids.base._reductions import (
    count_axis,
    cumprod_axis,
    cumsum_axis,
    diff_axis,
    other_axes,
    reduce_axis,
    reduce_variable_array,
    rolling_axis,
    rolling_exp_axis,
)
from pyramids.base._reductions import (
    gaps_as_nan as _gaps_as_nan,
)
from pyramids.base._reductions import (
    interpolated as _interpolated,
)
from pyramids.base._reductions import (
    pushed as _pushed,
)
from pyramids.base._reductions import (
    resize_axis as _resize_axis,
)
from pyramids.base._reductions import (
    shifted as _shifted,
)
from pyramids.base._reductions import (
    window_coordinates as _window_coordinates,
)
from pyramids.base._reductions import (
    window_members as _window_members,
)
from pyramids.base._stacklevel import _caller_stacklevel as _user_stacklevel
from pyramids.base._timeseries import (
    DEFAULT_HARMONIC_PERIOD,
    DEFAULT_MANN_KENDALL_ALPHA,
    anomaly_axis,
    argextremum_axis,
    cumulative_integrate_axis,
    differentiate_axis,
    harmonic_axis,
    integrate_axis,
    mann_kendall_axis,
    polyfit_axis,
    rank_axis,
    theil_sen_axis,
)
from pyramids.base.crs import crs_spec
from pyramids.dataset.transform import GeoTransform
from pyramids.netcdf._mdim import (
    one_name_for_two,
    require_same_steps,
    scalar_no_data,
)

if TYPE_CHECKING:
    from pyramids.netcdf.netcdf import NetCDFBase


class _Applied(NamedTuple):
    """What an operation made of one variable: the values and the band layout describing them.

    Attributes:
        values: The unflattened result, `(*band_dim_sizes, rows, cols)`, in numpy.
        band_names: The result's band dimensions, outermost first.
        values_map: Each band dimension's coordinates, or `None` for one without.
        no_data: The no-data value the result declares, or `None` for none.
    """

    values: np.ndarray
    band_names: list[str]
    values_map: dict[str, Any]
    no_data: Any


class _Rebuilt(NamedTuple):
    """What :func:`_apply_per_variable` makes a variable from. The first five are always given.

    Attributes:
        values: The cells, laid out `(*band_dim_sizes, rows, cols)`.
        band_names: The band dimensions, in the order of the axes.
        values_map: Their coordinates, `None` for one that has none.
        no_data: The no-data value of `values`.
        geotransform: The grid.
        time_attrs: The CF `(units, calendar)` of the dimensions that have dates. `None` for
            those of the source.
        holds: What the cells hold. `None` for what the operation says.
    """

    values: Any
    band_names: list[str]
    values_map: dict[str, Any]
    no_data: Any
    geotransform: tuple
    time_attrs: dict[str, tuple[str, str]] | None = None
    holds: _Holds | None = None


class _Holds(Enum):
    """What the cells of a result hold, next to those of the variable it is made from.

    It decides what can still be said of them, see :func:`_said_of_result`.
    """

    VALUES = "the values of the source, chosen, moved or labelled anew"
    UNIT = "other values in the unit of the source, such as a mean or a difference"
    OTHER = "another quantity, such as a count, a position or a rate"


_HOWS_IN_THE_UNIT = frozenset(
    {"mean", "sum", "min", "max", "median", "std", "quantile"}
)
"""The statistics whose result is in the unit of the data."""

_SAID_OF_VALUES = STORED_VALUE_TAGS | {
    "cell_methods",
    "flag_masks",
    "flag_meanings",
    "flag_values",
}
"""The attributes that describe the values themselves, so they do not hold for other values."""


def _holds_after(how: str) -> _Holds:
    """What the result of a statistic holds.

    Args:
        how: The statistic, as `reduce`, `rolling` or `weighted` takes it.

    Returns:
        _Holds: `UNIT`, or `OTHER` for one with a unit of its own, such as a variance.

    Examples:
        - A mean of temperatures is a temperature, and a count of them is not:

          ```python
          >>> _holds_after("mean").name, _holds_after("count").name
          ('UNIT', 'OTHER')

          ```
    """
    return _Holds.UNIT if how in _HOWS_IN_THE_UNIT else _Holds.OTHER


def _said_of_result(var: Any, holds: _Holds) -> dict[str, Any]:
    """The attributes of a variable that hold for the result of an operation on it as well.

    A result that is built anew has physical values, so what describes the counts of a packed
    variable is left out for any operation.

    Args:
        var: The variable the result is made from.
        holds: What the cells of the result hold.

    Returns:
        dict[str, Any]: The attributes, without the `grid_mapping`, for the result has its own.
    """
    # The least and the greatest value may be among those that are left out.
    gone: set[str] = {"grid_mapping", "actual_range"}
    if holds is not _Holds.VALUES:
        gone |= _SAID_OF_VALUES
    elif not _is_identity_packing(*var._effective_packing()):
        gone |= STORED_VALUE_TAGS
    if holds is _Holds.OTHER:
        gone |= {"units", "standard_name"}
    said = getattr(var, "_variable_attrs", None) or {}
    return {name: value for name, value in said.items() if name.lower() not in gone}


class _AlongDim(ABC):
    """One operation `_apply_to_variable` and `_apply_to_container` run along a band dimension.

    Attributes:
        caller: The member the user called, named in refusals and warnings.
        verb: How the refusal of an empty container names the operation, as in
            `"Cannot <verb> an empty container (no data variables)."`.
        keeps_length: Whether the dimension keeps its length. A container's auxiliary variable
            spanning a dimension that keeps its length is carried over unchanged; one spanning a
            dimension that changes length is dropped with a warning.
        change_noun: How that drop-warning names the length change, as in
            `"…span the <change_noun> dimension …"`. Length-shortening ops leave it `"reduced"`;
            `pad` extends the dimension, so it overrides this with `"padded"`.
        holds: What the cells of the result hold, which decides what the result says of them.
            `OTHER` unless an operation says that it keeps the values or their unit.
    """

    # One contract, declared three ways for reasons outside it. `verb`, `keeps_length` and
    # `change_noun` are class constants, so they are `ClassVar`: an unannotated assignment is
    # invisible to `dataclass`, and annotating one without `ClassVar` would turn it into a
    # constructor argument. `caller` is a plain field because two operations take it as one —
    # `_Extremum` serves four members — and mypy refuses a field that overrides a `ClassVar`.
    # `_Reduction` and `_Diff` answer `keeps_length` from their own state, so they override it
    # with a property and carry the `override` waiver that needs.
    caller: str = ""
    verb: ClassVar[str] = ""
    keeps_length: ClassVar[bool] = False
    change_noun: ClassVar[str] = "reduced"
    holds: ClassVar[_Holds] = _Holds.OTHER
    # The CF `(units, calendar)` the result's dimensions declare, for an operation that changes
    # what the stamps *mean* — a calendar conversion. `None` keeps the source's, which is right
    # for every operation that only moves cells, so almost all of them leave this alone.
    #
    # It lives on the operation rather than in `_Applied` because `_Applied` is unpacked
    # positionally in several places, so widening it is a breaking change at each one. Not a
    # `ClassVar` even though it is declared here: `_AlongDim` is not a dataclass, so no subclass
    # turns it into a field either way, and instances set it in place — the same arrangement
    # `materialize` uses a few lines up.
    declares: dict[str, tuple[str, str]] | None = None
    # Set False by the lazy cube (#1237) so `apply` returns a dask array that stays deferred until
    # the cube's `compute()`. A plain class attribute, not a dataclass field: instances flip it in
    # place. The eager path (default True) materialises each op's result as before.
    materialize: bool = True

    def start(self) -> None:
        """Work out what waits for the receiver to pass its own checks. Nothing, by default."""

    @abstractmethod
    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Run the operation on one variable that has `dim`.

        Args:
            nc: The object the member was called on, which owns the array helpers.
            var: The variable; `dim` is one of its band dimensions.
            dim: The dimension the operation runs along.

        Returns:
            _Applied: The result's values and band layout.
        """


@dataclass
class _Reduction(_AlongDim):
    """`reduce` and `coarsen`: reduce each group of steps along a dimension, or collapse it.

    Attributes:
        how: The reduction.
        groups: Resolves the groups of positions, or `None` to collapse — called by `start`,
            once the receiver has passed its checks, so a bad dimension is reported before a
            grouping is worked out.
        skipna: Whether gaps are skipped.
        q: The quantile, for `how="quantile"`.
        caller: `"reduce"` or `"coarsen"`.
        resize: The length to cut or pad the dimension to first, for `coarsen`; `None` leaves
            it alone.
        window_mean_coords: Label each group with the mean of its members' coordinates
            (`coarsen`) instead of its first member's (`reduce`).
        group_coords: Explicit coordinate labels for the output groups, one per group in
            group order (`groupby_bins`, which labels each bin with its left edge) instead of
            the first member's coordinate. Mutually exclusive with `window_mean_coords`.
        min_count: Minimum valid cells a collapsed dimension or window needs before a cell
            carries a value; below it the cell is no-data (`skipna` only, `0` gates nothing).
            Set only by `reduce`; `coarsen` / `groupby_bins` leave it `0`.
    """

    how: str
    groups: Callable[[], list | None]
    skipna: bool
    q: float | None
    caller: str = "reduce"
    resize: int | None = None
    window_mean_coords: bool = False
    group_coords: list | None = None
    # Appended after the other defaulted fields so positional construction of
    # caller/resize/window_mean_coords/group_coords keeps binding as before.
    min_count: int = 0
    _positions: list | None = field(default=None, init=False, repr=False)

    @property
    def holds(self) -> _Holds:  # type: ignore[override]
        """As the statistic says: a mean is in the unit of the data, and a count is not."""
        return _holds_after(self.how)

    @property
    def verb(self) -> str:  # type: ignore[override]
        """The member's own name: `"Cannot reduce ..."`, `"Cannot coarsen ..."`."""
        return self.caller

    def start(self) -> None:
        """Resolve the groups."""
        self._positions = self.groups()

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Reduce one variable along `dim` through `_reduced_array`.

        Args:
            nc: The object the member was called on.
            var: The variable.
            dim: The dimension to reduce.

        Returns:
            _Applied: The reduced values and band layout.
        """
        return _Applied(
            *_reduced_array(
                nc,
                var,
                dim,
                self.how,
                group_positions=self._positions,
                skipna=self.skipna,
                q=self.q,
                min_count=self.min_count,
                resize=self.resize,
                window_mean_coords=self.window_mean_coords,
                group_coords=self.group_coords,
                materialize=self.materialize,
            )
        )


@dataclass
class _Rolling(_AlongDim):
    """`rolling`: each step becomes a statistic of the window of steps it owns.

    A window ends at its step, or is centred on it, and is cut where it would run off the axis,
    so the steps at the start of the axis own fewer cells, and with `center=True` those at its
    end do too. Gaps are always skipped, and a step whose window holds fewer than `min_periods`
    valid cells is no-data. The dimension keeps its length and coordinates.

    Attributes:
        window: Steps per window.
        how: The reduction over each window: a statistic, `count`, or an `all` / `any` flag.
        center: Whether each window is centred on its step rather than ending at it.
        min_periods: The valid cells a window needs before its step holds a value.
        q: The quantile, for `how="quantile"`.
    """

    window: int
    how: str
    center: bool
    min_periods: int
    q: float | None
    caller: str = "rolling"
    verb: ClassVar[str] = "roll"
    keeps_length: ClassVar[bool] = True

    @property
    def holds(self) -> _Holds:  # type: ignore[override]
        """As the statistic says: a mean is in the unit of the data, and a variance is not."""
        return _holds_after(self.how)

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Reduce the window each step of `dim` owns, one step at a time.

        Each window is taken out of the variable and reduced along `dim` with the same helper a
        `reduce` over that window uses, so a step holds exactly what reducing its window holds.

        One window at a time, rather than one strided view of all of them: the view runs the
        same reduction somewhat faster — 6 s against 11 s on a 200-step 200x200 cube with
        `window=100` — but holds every window's temporaries at once, 8.3 GB of peak memory
        against 0.6 GB for the same call, and it would leave the streamed (dask) path reducing
        a padded overlap graph instead of the store's own chunks. The cost is linear in the
        window either way, and `Selection.rolling` states it.

        Args:
            nc: The object `rolling` was called on.
            var: The variable.
            dim: The dimension to roll along.

        Returns:
            _Applied: The rolled values, the band layout unchanged. A statistic is float64 and
            declares the variable's no-data value, or NaN when it declares none; `count` is
            `int64` and declares `-1`, the value of a window with too few valid cells; `all` /
            `any` are `uint8` and declare `255`.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        return _Applied(
            *_rolled_array(
                nc,
                arr,
                band_names,
                values_map,
                ndv,
                dim,
                window=self.window,
                center=self.center,
                min_periods=self.min_periods,
                how=self.how,
                q=self.q,
                materialize=self.materialize,
            )
        )


def _materialize_inputs(
    nc: NetCDFBase, var: NetCDFBase
) -> tuple[Any, list[str], dict[str, Any], Any]:
    """The eager `(array, band_names, values_map, no_data)` an along-dim kernel reads from `var`.

    Shared by the ops whose kernel is factored out so a lazy cube can run it on a given dask array
    (#1237): the eager `apply` reads through here, the lazy compose passes the array directly.
    """
    return (
        nc._materialize_variable_array(var, lazy=True),
        list(var._band_dim_names),
        dict(var._band_dim_values_map),
        _read_no_data(var),
    )


def _rolled_array(
    _nc: NetCDFBase,
    arr: Any,
    band_names: list[str],
    values_map: dict[str, Any],
    ndv: Any,
    dim: str,
    *,
    window: int,
    center: bool,
    min_periods: int,
    how: str,
    q: float | None,
    materialize: bool = True,
) -> tuple[Any, list[str], dict[str, Any], Any]:
    """Roll one variable along `dim`: the per-variable step of `rolling`, on a given array.

    Every operation here (`np.take`, `reduce_axis`, `count_axis`, `np.where`, `np.stack`)
    dispatches on a `dask.array`, so with `materialize=False` the result stays a deferred dask
    array for a lazy cube (#1237); the eager path collapses it with the final `np.asarray`.
    """

    band_names = list(band_names)
    values_map = dict(values_map)
    axis = band_names.index(dim)
    size = arr.shape[axis]
    if how not in _COUNTING_REDUCERS and how != "count":
        # Statistic path — the shared kernel (#1724). `rolling_axis` is the same windowed reduce
        # (window_members -> reduce_axis -> count gate) the collection uses, leaving a short
        # window NaN; the op restores the variable's sentinel there (the kernel declares NaN, a
        # container a sentinel). Count / flag stay below: their no-data (`_COUNT_NO_DATA` /
        # `_FLAG_NO_DATA`) is a NetCDFBase band-type convention that deliberately is not in `base`.
        result_ndv: Any = np.nan if ndv is None else ndv
        values = rolling_axis(
            arr,
            window,
            how,
            axis=axis,
            center=center,
            min_periods=min_periods,
            nodata=ndv,
            q=q,
        )
        if ndv is not None:
            values = np.where(np.isnan(values), ndv, values)
        if materialize:
            values = np.asarray(values)
        return values, band_names, values_map, result_ndv
    short: Any = _COUNT_NO_DATA if how == "count" else _FLAG_NO_DATA
    result_ndv = short
    steps = []
    for position in range(size):
        members = _window_members(position, size, window, center)
        block = np.take(arr, members, axis=axis)
        value = reduce_axis(block, axis, how, True, ndv, q)
        # `reduce_axis` sends `count` straight to `count_axis`, so for that statistic the
        # window's valid cells are the value itself — counting them again would be the same pass.
        valid = value if how == "count" else count_axis(block, axis, "count", True, ndv)
        steps.append(np.where(valid >= min_periods, value, short))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        values = np.stack(steps, axis=axis)
        if materialize:
            values = np.asarray(values)
    return values, band_names, values_map, result_ndv


@dataclass
class _Diff(_AlongDim):
    """`diff`: the difference between neighbouring steps, `n` times over.

    The dimension loses `n` steps and keeps the stamps of the steps each difference is labelled
    with. A difference touching a gap is a gap.

    Attributes:
        n: The order — how many times the difference is taken.
        label: `"upper"` to label each difference with the last of the `n + 1` steps it is built
            from, `"lower"` with the first. At `n=1` those are the later and the earlier of its
            pair, which is how xarray labels them; at `n>1` only `"upper"` still agrees with
            xarray (see `Selection.diff`).
    """

    n: int
    label: str
    caller: str = "diff"
    verb: ClassVar[str] = "difference"
    holds: ClassVar[_Holds] = _Holds.UNIT

    @property
    def keeps_length(self) -> bool:  # type: ignore[override]
        """Only the identity, `n=0`, leaves the dimension's length alone."""
        return self.n == 0

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Difference one variable along `dim`.

        Args:
            nc: The object `diff` was called on.
            var: The variable.
            dim: The dimension to difference along.

        Returns:
            _Applied: The differences, `dim` shortened by `n` and relabelled. A band whose gaps
            have to be skipped — a float band, or an integer one declaring a no-data value —
            answers float64 and declares that value, or NaN when it declares none; an integer
            band declaring none answers in numpy's own type for the difference, which a narrow
            one can overflow — `numpy.diff`'s own answer, kept rather than widened away from
            it. At `n = 0` nothing is differenced, so the values come back exactly as they
            are, dtype and declared no-data value included.

        Raises:
            ValueError: `n` is not below the length of `dim`, which would leave no steps.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        return _Applied(
            *_diffed_array(
                nc,
                arr,
                band_names,
                values_map,
                ndv,
                dim,
                n=self.n,
                label=self.label,
                materialize=self.materialize,
            )
        )


def _diffed_array(
    _nc: NetCDFBase,
    arr: Any,
    band_names: list[str],
    values_map: dict[str, Any],
    ndv: Any,
    dim: str,
    *,
    n: int,
    label: str,
    materialize: bool = True,
) -> tuple[Any, list[str], dict[str, Any], Any]:
    """Difference one variable along `dim` on a given array (the per-variable step of `diff`).

    `np.diff` / `np.where` / `_gaps_as_nan` all dispatch on a `dask.array`, so `materialize=False`
    keeps the result deferred for a lazy cube (#1237). `_nc` is unused (diff needs no reducer off the
    variable), but kept first for the uniform factored-kernel signature `_compose_direct` calls through.
    """
    band_names = list(band_names)
    values_map = dict(values_map)
    axis = band_names.index(dim)
    size = arr.shape[axis]
    if n >= size:
        raise ValueError(
            f"diff() of order {n} would leave nothing of {dim!r}: its length is "
            f"{size}. Pass n below {size}."
        )
    if n == 0:
        # Differencing nothing is the values themselves. The gap handling below exists to keep a
        # gap from propagating through a subtraction, and none happens here, so taking that path
        # would only cost an integer band its own type.
        values = arr
        result_ndv = ndv
    elif ndv is None and not np.issubdtype(arr.dtype, np.floating):
        values = np.diff(arr, n=n, axis=axis)
        result_ndv = None
    else:
        # Shared kernel (#1724): `diff_axis` is `np.diff(gaps_as_nan(arr, ndv), n, axis)` — the
        # gaps-as-NaN difference. The op keeps its own fill restore (NetCDFBase declares a sentinel,
        # the kernel leaves gaps as NaN) and coord relabelling below.
        fill = np.nan if ndv is None else ndv
        differences = diff_axis(arr, n, axis=axis, nodata=ndv)
        values = np.where(np.isnan(differences), fill, differences)
        result_ndv = fill
    coords = values_map.get(dim)
    if coords is not None and n:
        kept = list(coords[n:]) if label == "upper" else list(coords[: size - n])
        values_map[dim] = kept
    if materialize:
        values = np.asarray(values)
    return values, band_names, values_map, result_ndv


@dataclass
class _CumSum(_AlongDim):
    """`cumsum`: the running total along the dimension, which keeps its length and stamps.

    Attributes:
        skipna: Whether gaps are skipped. Skipping them, a gap adds nothing and holds the total
            so far, and a step before the first valid cell is a gap — where xarray answers `0.0`,
            a total of nothing this does not invent. Without skipping, the stored values add up
            as numpy adds them, sentinel and NaN included.
    """

    skipna: bool
    caller: str = "cumsum"
    verb: ClassVar[str] = "accumulate"
    holds: ClassVar[_Holds] = _Holds.UNIT
    keeps_length: ClassVar[bool] = True
    #: The shared base kernel this op accumulates with (#1724); `_CumProd` swaps in `cumprod_axis`.
    _kernel: ClassVar[Any] = staticmethod(cumsum_axis)

    def apply(
        self,
        nc: NetCDFBase,
        var: NetCDFBase,
        dim: str,
        override: tuple[Any, list[str], dict[str, Any], Any] | None = None,
    ) -> _Applied:
        """Total one variable along `dim`.

        Args:
            nc: The object `cumsum` was called on.
            var: The variable.
            dim: The dimension to total along.

        Returns:
            _Applied: The running total, the band layout unchanged. Skipping gaps it is float64
            and declares the variable's no-data value, or NaN when it declares none. Adding them
            instead (`skipna=False`) it is numpy's own type for the total and declares **no**
            no-data value: the sentinel went into the running total, so no cell holds it any
            more and declaring it would mask whatever total happened to land on it.
        """
        arr, band_names, values_map, ndv = (
            (override[0], list(override[1]), dict(override[2]), override[3])
            if override is not None
            else _materialize_inputs(nc, var)
        )
        axis = band_names.index(dim)
        if self.skipna:
            # Shared kernel (#1724): `cumsum_axis` / `cumprod_axis` do the gaps-as-NaN running
            # accumulation and leave a pre-first-valid step NaN. The op restores NetCDFBase's
            # sentinel into those NaN positions (the kernel declares NaN, a container a sentinel).
            fill = np.nan if ndv is None else ndv
            accumulated = self._kernel(arr, axis=axis, nodata=ndv, skipna=True)
            values = (
                accumulated
                if ndv is None
                else np.where(np.isnan(accumulated), fill, accumulated)
            )
            result_ndv: Any = fill
        else:
            values = self._kernel(arr, axis=axis, skipna=False)
            result_ndv = None
        # `materialize=False` (a lazy cube, #1237) keeps the running total a deferred dask array.
        if self.materialize:
            values = np.asarray(values)
        return _Applied(values, band_names, values_map, result_ndv)


@dataclass
class _CumProd(_CumSum):
    """`cumprod`: the running product along the dimension — `cumsum`'s multiplicative twin.

    Everything but the two accumulators is `cumsum`'s: the length and stamps are kept, a gap
    holds the product so far once a valid cell has been seen, and a step before the first
    valid cell stays a gap where xarray answers `1.0`, a product of nothing this does not
    invent.
    """

    caller: str = "cumprod"
    verb: ClassVar[str] = "multiply along"
    holds: ClassVar[_Holds] = _Holds.OTHER
    #: `cumsum`'s multiplicative twin — the only difference is the accumulator kernel (#1724).
    _kernel: ClassVar[Any] = staticmethod(cumprod_axis)


@dataclass
class _Shift(_AlongDim):
    """`shift`: move the values along the dimension, filling the steps that are vacated.

    The dimension keeps its length and its stamps, so a step holds what another step held.

    Attributes:
        periods: Steps to move; a positive number moves the values towards the end of the
            dimension, a negative one towards its start.
        fill_value: What a vacated step holds; `None` asks for the variable's no-data value, or
            NaN when it declares none. Under NEP 50 a plain Python integer is weak, so an
            integer band is never widened to hold one: a fill it cannot hold is refused rather
            than promoted. A fractional fill, NaN, or a numpy scalar widens the band as
            `numpy.result_type` says.
    """

    periods: int
    fill_value: Any
    caller: str = "shift"
    verb: ClassVar[str] = "shift"
    holds: ClassVar[_Holds] = _Holds.VALUES
    keeps_length: ClassVar[bool] = True

    def apply(
        self,
        nc: NetCDFBase,
        var: NetCDFBase,
        dim: str,
        override: tuple[Any, list[str], dict[str, Any], Any] | None = None,
    ) -> _Applied:
        """Shift one variable along `dim`.

        Args:
            nc: The object `shift` was called on.
            var: The variable.
            dim: The dimension to shift along.

        Returns:
            _Applied: The shifted values, the band layout unchanged. With no `fill_value` a band
            declaring a no-data value keeps its own type and fills with that value; one declaring
            none fills with NaN, which keeps a float band's own floating type and widens an
            integer band to float64. A `fill_value` is held in `numpy.result_type` of the band and
            the fill, and leaves the declared no-data value alone.

        Raises:
            ValueError: The band cannot hold `fill_value`.
        """
        data, band_names, values_map, ndv = (
            (override[0], list(override[1]), dict(override[2]), override[3])
            if override is not None
            else _materialize_inputs(nc, var)
        )
        axis = band_names.index(dim)
        if self.fill_value is None:
            if ndv is None:
                data = (
                    data
                    if np.issubdtype(data.dtype, np.floating)
                    else data.astype("float64")
                )
                fill: Any = np.nan
            else:
                fill = ndv
            result_ndv = fill
        else:
            dtype = np.result_type(data.dtype, self.fill_value)
            try:
                np.array(self.fill_value, dtype=dtype)
            except (OverflowError, ValueError):
                raise ValueError(
                    f"shift() cannot hold fill_value={self.fill_value!r} in a "
                    f"{np.dtype(data.dtype).name} band; pass a value it can hold."
                ) from None
            data = data.astype(dtype) if dtype != data.dtype else data
            fill = self.fill_value
            result_ndv = ndv
        values = _shifted(data, axis, self.periods, fill)
        # `materialize=False` (a lazy cube, #1237) keeps the shifted dask array deferred.
        if self.materialize:
            values = np.asarray(values)
        return _Applied(values, band_names, values_map, result_ndv)


@dataclass
class _Extremum(_AlongDim):
    """`argmin` / `argmax` / `idxmin` / `idxmax`: where along the dimension an extremum sits.

    The dimension is removed, as a collapsing `reduce` removes it. A slice with no valid cell
    has no extremum, so it is no-data: `-1` for a position, which is never a real one, and NaN
    for a coordinate. xarray raises `ValueError: All-NaN slice encountered` for `arg*` there.

    Attributes:
        extreme: `"min"` or `"max"`.
        coordinate: Whether the answer is the coordinate value at the extremum (`idx*`) rather
            than its position (`arg*`).
        skipna: Whether gaps are skipped. Without skipping, the stored values are searched as
            numpy searches them, where NaN wins and a sentinel competes as a value.
        caller: The member the user called, named in refusals and warnings.
    """

    extreme: str
    coordinate: bool
    skipna: bool
    caller: str
    verb: ClassVar[str] = "search"

    def apply(
        self,
        nc: NetCDFBase,
        var: NetCDFBase,
        dim: str,
        override: tuple[Any, list[str], dict[str, Any], Any] | None = None,
    ) -> _Applied:
        """Find the extremum of one variable along `dim`.

        Args:
            nc: The object the member was called on.
            var: The variable.
            dim: The dimension to search along.

        Returns:
            _Applied: The positions as `int64` declaring `-1`, or the coordinate values as
            float64 declaring NaN, with `dim` removed.

        Raises:
            ValueError: `idx*` and `dim` has no coordinate values, or they are not all numbers.
        """
        arr, band_names, values_map, ndv = (
            (override[0], list(override[1]), dict(override[2]), override[3])
            if override is not None
            else _materialize_inputs(nc, var)
        )
        axis = band_names.index(dim)
        labels = self._labels(values_map.get(dim), dim) if self.coordinate else None
        # Shared kernel (extracted for the DatasetCollection siblings, #1719): the gap-aware
        # argmin/argmax and the all-gap mask. The label / `_INDEX_NO_DATA` mapping below stays
        # here, since it is NetCDFBase's own coordinate and no-data convention.
        positions, missing = argextremum_axis(
            arr, axis=axis, extreme=self.extreme, nodata=ndv, skipna=self.skipna
        )
        if labels is None:
            values: Any = np.where(missing, _INDEX_NO_DATA, positions).astype(np.int64)
            result_ndv: Any = _INDEX_NO_DATA
        else:
            values = np.where(missing, np.nan, labels[positions])
            result_ndv = np.nan
        kept = other_axes(band_names, axis)
        return _Applied(
            values, kept, {name: values_map.get(name) for name in kept}, result_ndv
        )

    def _labels(self, coords: list | None, dim: str) -> np.ndarray:
        """The dimension's coordinates as float64, or the refusal saying why they cannot be.

        Args:
            coords: The coordinate values, or `None` when the dimension has none.
            dim: The dimension, for the messages.

        Returns:
            numpy.ndarray: The coordinates as float64.

        Raises:
            ValueError: There are no coordinates, or they are not all numbers — a text stamp
                cannot be answered as a band.
        """
        if coords is None:
            raise ValueError(
                f"{self.caller}() needs the stamps of {dim!r}, which has no coordinate values. "
                f"Use arg{self.extreme}() for the position instead."
            )
        numeric = all(
            isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            for value in coords
        )
        if not numeric:
            raise ValueError(
                f"{self.caller}() needs a numeric coordinate for {dim!r}; its stamps are "
                f"{coords[0]!r}... Use arg{self.extreme}() for the position instead."
            )
        return np.asarray([float(value) for value in coords], dtype="float64")


@dataclass
class _Push(_AlongDim):
    """`ffill` / `bfill`: carry the last valid value along the dimension into the gaps after it.

    The dimension keeps its length and its stamps: only the gaps change, and only those that
    have a valid cell to take from on the side being carried from. A gap before the first
    valid cell of a forward fill — or after the last of a backward one — has nothing to take
    and stays a gap, which is what xarray answers.

    Attributes:
        backward: Carry from the far end towards the start (`bfill`) instead of from the start
            towards the end (`ffill`).
        limit: How many consecutive gaps one valid cell may fill; `None` for no limit. A run
            longer than the limit keeps the gaps beyond it.
    """

    backward: bool
    limit: int | None
    caller: str = "ffill"
    verb: ClassVar[str] = "fill"
    holds: ClassVar[_Holds] = _Holds.VALUES
    keeps_length: ClassVar[bool] = True

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Carry one variable's valid values into the gaps along `dim`.

        Args:
            nc: The object the member was called on.
            var: The variable.
            dim: The dimension to carry along.

        Returns:
            _Applied: The filled values, the band layout unchanged. The result is float64 and
            declares the variable's no-data value, or NaN when it declares none — a gap the
            fill could not reach is still a gap, so a result always needs one.
        """
        band_names = list(var._band_dim_names)
        values_map = dict(var._band_dim_values_map)
        ndv = _read_no_data(var)
        axis = band_names.index(dim)
        arr = nc._materialize_variable_array(var, lazy=True)
        data = _gaps_as_nan(arr, ndv)
        filled = _pushed(data, axis, self.limit, self.backward)
        fill: Any = np.nan if ndv is None else ndv
        values = np.where(np.isnan(filled), fill, filled)
        return _Applied(np.asarray(values), band_names, values_map, fill)


@dataclass
class _DropNa(_AlongDim):
    """`dropna`: remove the steps of a dimension whose cells are missing.

    The only operation here that shortens the dimension by a length it cannot state in
    advance — it depends on the values — so the coordinates come back cut to the steps that
    survived, and a container's auxiliary variable spanning the dimension is dropped.

    Attributes:
        how: `"any"` drops a step with any gap at all, `"all"` only a step with no valid cell.
            Ignored when `thresh` is given, as it is in xarray.
        thresh: Keep a step with at least this many valid cells; `None` defers to `how`.
    """

    how: str
    thresh: int | None
    caller: str = "dropna"
    verb: ClassVar[str] = "drop from"
    holds: ClassVar[_Holds] = _Holds.VALUES
    keeps_length: ClassVar[bool] = False

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Keep the steps of `dim` that hold enough data.

        Counting the gaps and taking the surviving steps both read the variable, and both
        read the one materialisation: a lazily-backed variable is computed once here, as
        it is for the two fills.

        Args:
            nc: The object `dropna` was called on.
            var: The variable.
            dim: The dimension to drop steps from.

        Returns:
            _Applied: The surviving steps, with `dim`'s coordinates cut to match. Nothing is
            computed, only selected — but the steps are read through the same unpacking
            every member here reads through, so a CF-packed variable comes back as physical
            `float64` declaring the *unpacked* fill (an `int16` band scaled by `0.1` with an
            offset of `5.0` and a `_FillValue` of `-9999` declares `-994.9000000000001`,
            the float the unpacking arithmetic lands on), not as its stored band type.

        Raises:
            ValueError: No step survives, and a variable with no bands cannot be built.
        """
        band_names = list(var._band_dim_names)
        values_map = dict(var._band_dim_values_map)
        ndv = _read_no_data(var)
        axis = band_names.index(dim)
        # One materialisation, as the two fills do: counting the gaps and taking the
        # surviving steps both read the variable, and a lazily-backed one was computed
        # twice for it.
        arr = np.asarray(nc._materialize_variable_array(var, lazy=True))
        valid = np.asarray(~np.isnan(_gaps_as_nan(arr, ndv)))
        counted = np.sum(valid, axis=tuple(i for i in range(valid.ndim) if i != axis))
        per_step = int(
            np.prod([valid.shape[i] for i in range(valid.ndim) if i != axis])
        )
        # `how` says how many valid cells a step needs: every one of them for `"any"`, since a
        # single gap drops the step, and one for `"all"`. An explicit `thresh` says it outright
        # and xarray lets it win over `how`.
        by_how = per_step if self.how == "any" else 1
        needed = by_how if self.thresh is None else self.thresh
        kept = np.flatnonzero(np.asarray(counted) >= needed)
        if kept.size == 0:
            raise ValueError(
                f"dropna() kept no steps of {dim!r}: every one of its {arr.shape[axis]} "
                f"holds fewer than {needed} valid cell(s). A variable with no bands cannot "
                f"be built; relax `how` or `thresh`."
            )
        values = np.take(arr, kept, axis=axis)
        coords = values_map.get(dim)
        if coords is not None:
            values_map[dim] = [coords[int(step)] for step in kept]
        return _Applied(np.asarray(values), band_names, values_map, ndv)


@dataclass
class _Interpolate(_AlongDim):
    """`interpolate_na`: fill each interior gap from the valid cells on either side of it.

    The temporal counterpart of the spatial `fill_gaps`. A gap with a valid cell on both
    sides is interpolated between them; a leading or trailing gap has only one side and is
    left alone, which is what xarray answers.

    Attributes:
        method: `"linear"` weights the two neighbours by distance; `"nearest"` takes the
            closer one; `"slinear"` / `"quadratic"` / `"cubic"` fit a scipy spline through the
            valid cells (falling back to linear where there are too few).
        limit: How many consecutive gaps one run may fill, counted from the valid cell
            before it, as `ffill`'s is; `None` for no limit.
        use_coordinate: Measure the distance along the dimension's coordinate values, so an
            uneven axis interpolates by how far apart the steps really are. `False` measures
            by position, which is what an axis without coordinates falls back to.
    """

    method: str
    limit: int | None
    use_coordinate: bool
    caller: str = "interpolate_na"
    verb: ClassVar[str] = "interpolate"
    holds: ClassVar[_Holds] = _Holds.UNIT
    keeps_length: ClassVar[bool] = True

    def apply(
        self,
        nc: NetCDFBase,
        var: NetCDFBase,
        dim: str,
        override: tuple[Any, list[str], dict[str, Any], Any] | None = None,
    ) -> _Applied:
        """Interpolate one variable's interior gaps along `dim`.

        Args:
            nc: The object `interpolate_na` was called on.
            var: The variable.
            dim: The dimension to interpolate along.

        Returns:
            _Applied: The filled values, the band layout unchanged. The result is float64 and
            declares the variable's no-data value, or NaN when it declares none, since a gap
            the interpolation could not reach is still a gap.
        """
        arr, band_names, values_map, ndv = (
            (override[0], list(override[1]), dict(override[2]), override[3])
            if override is not None
            else _materialize_inputs(nc, var)
        )
        axis = band_names.index(dim)
        data = _gaps_as_nan(arr, ndv)
        positions = self._axis_positions(values_map.get(dim), data.shape[axis], dim)
        filled = _interpolated(data, axis, positions, self.method, self.limit)
        fill: Any = np.nan if ndv is None else ndv
        values = np.where(np.isnan(filled), fill, filled)
        return _Applied(np.asarray(values), band_names, values_map, fill)

    def _axis_positions(self, coords: Any, size: int, dim: str) -> np.ndarray:
        """What the distance between two steps is measured along.

        Args:
            coords: The dimension's coordinate values, or `None` when it has none.
            size: The dimension's length.
            dim: The dimension's name, for the refusal.

        Returns:
            numpy.ndarray: One float64 position per step.

        Raises:
            ValueError: `use_coordinate` was asked for and the coordinates are not numeric,
                so a distance between two of them is not defined.
        """
        if not self.use_coordinate or coords is None:
            return np.arange(size, dtype="float64")
        numeric = all(
            isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            for value in coords
        )
        if not numeric:
            raise ValueError(
                f"interpolate_na() cannot measure distance along {dim!r}: its stamps are "
                f"{coords[0]!r}... Pass use_coordinate=False to interpolate by position."
            )
        return np.asarray([float(value) for value in coords], dtype="float64")


@dataclass
class _InterpTo(_AlongDim):
    """`interp`: resample a band dimension onto new coordinate values by 1-D interpolation.

    Where `interpolate_na` fills gaps and keeps the axis, this puts each pixel's series onto a new
    set of stamps — xarray's `interp(dim=targets)` — so the dimension takes the target coordinates
    and (usually) a new length. Only band dimensions come here: a spatial regrid is a GDAL warp
    (`resample` / `to_crs` / `align`), refused before this runs.

    Attributes:
        target: The coordinate values to interpolate onto, one per output step.
        kind: The `scipy.interpolate.interp1d` kind — `"linear"`, `"nearest"`, `"cubic"`, ...
    """

    target: np.ndarray
    kind: str
    caller: str = "interp"
    verb: ClassVar[str] = "interpolate"
    holds: ClassVar[_Holds] = _Holds.UNIT
    keeps_length: ClassVar[bool] = False

    def apply(
        self,
        nc: NetCDFBase,
        var: NetCDFBase,
        dim: str,
        override: tuple[Any, list[str], dict[str, Any], Any] | None = None,
    ) -> _Applied:
        """Interpolate one variable's series along `dim` onto `target`.

        Args:
            nc: The object `interp` was called on.
            var: The variable; `dim` is one of its band dimensions.
            dim: The dimension to interpolate along.

        Returns:
            _Applied: The interpolated values with `dim` relabelled to `target`. The result is
            float64 and declares the variable's no-data value, or NaN when it declares none — a
            target outside the source range is a gap. Gaps stay *local* for `"linear"` / `"nearest"`
            / `"previous"` / `"next"` / `"zero"` / `"slinear"` (only a target bracketing a gap is a
            gap); the spline kinds `"cubic"` / `"quadratic"` fit the whole series at once, so a
            single gap anywhere makes the entire axis a gap — the same as `scipy.interpolate.interp1d`
            and `xarray.DataArray.interp`. Use a local kind on gappy data.
        """
        arr, band_names, values_map, ndv = (
            (override[0], list(override[1]), dict(override[2]), override[3])
            if override is not None
            else _materialize_inputs(nc, var)
        )
        axis = band_names.index(dim)
        coords = values_map[dim]
        if coords is None:
            # `_Selection._run_interp` validates the source coordinates before this runs, so a
            # coordinate-less axis is refused up front; guard here too to narrow the type and stay
            # safe if ever reached directly.
            raise ValueError(
                f"interp() has no coordinates for {dim!r} to interpolate from."
            )
        source = np.asarray([float(value) for value in coords], dtype="float64")
        data = _gaps_as_nan(arr, ndv)
        interpolated = _interp_onto(data, axis, source, self.target, self.kind)
        fill: Any = np.nan if ndv is None else ndv
        values = np.where(np.isnan(interpolated), fill, interpolated)
        values_map[dim] = [float(value) for value in self.target]
        return _Applied(np.asarray(values), band_names, values_map, fill)


def _interp_onto(
    data: Any, axis: int, source: np.ndarray, target: np.ndarray, kind: str
) -> np.ndarray:
    """`data` interpolated along `axis` from `source` stamps onto `target` stamps.

    `scipy.interpolate.interp1d` needs an ascending sample axis, so an unsorted or descending band
    axis is sorted (values reordered with it) first. Targets outside the source range come back NaN
    (`bounds_error=False`); no extrapolation.

    Args:
        data: The values as float64 with NaN gaps, numpy or dask.
        axis: The band axis to interpolate along.
        source: The source coordinate values, one per input step.
        target: The coordinate values to interpolate onto.
        kind: The `interp1d` kind (`"linear"`, `"nearest"`, `"cubic"`, ...).

    Returns:
        numpy.ndarray: The interpolated values, `axis` now `len(target)` long.
    """
    values = np.asarray(data, dtype="float64")
    order = np.argsort(source, kind="stable")
    source_sorted = source[order]
    values_sorted = np.take(values, order, axis=axis)
    interpolator = interp1d(
        source_sorted,
        values_sorted,
        axis=axis,
        kind=kind,
        bounds_error=False,
        fill_value=np.nan,
        assume_sorted=True,
    )
    return np.asarray(interpolator(np.asarray(target, dtype="float64")))


@dataclass
class _Rank(_AlongDim):
    """`rank`: rank each pixel's values along a band dimension, ties averaged.

    xarray's `rank(dim)`: the ordinal position `1..N` of each step among the others, with tied
    values sharing the average of their positions and gaps left as gaps. `pct=True` returns the
    rank divided by the count of valid steps, in `(0, 1]`.

    Attributes:
        pct: Return the rank as a fraction of the valid count rather than the `1..N` position.
    """

    pct: bool
    caller: str = "rank"
    verb: ClassVar[str] = "rank"
    keeps_length: ClassVar[bool] = True

    def apply(
        self,
        nc: NetCDFBase,
        var: NetCDFBase,
        dim: str,
        override: tuple[Any, list[str], dict[str, Any], Any] | None = None,
    ) -> _Applied:
        """Rank one variable's values along `dim`.

        Args:
            nc: The object `rank` was called on.
            var: The variable.
            dim: The band dimension to rank along.

        Returns:
            _Applied: The ranks, float64, the band layout unchanged. A gap (the declared no-data
            value or NaN) is excluded from the ranking and comes back as the no-data value, or NaN
            when the variable declares none.
        """
        arr, band_names, values_map, ndv = (
            (override[0], list(override[1]), dict(override[2]), override[3])
            if override is not None
            else _materialize_inputs(nc, var)
        )
        axis = band_names.index(dim)
        # Shared kernel (#1724): `rank_axis` masks gaps in the source dtype (via `gaps_as_nan`),
        # ranks ties averaged, and does the `pct` division, leaving a gap NaN. The op restores the
        # variable's sentinel where the kernel leaves NaN (the kernel declares NaN, a container a
        # sentinel).
        fill: Any = np.nan if ndv is None else ndv
        ranks = rank_axis(arr, axis=axis, nodata=ndv, pct=self.pct)
        values = ranks if ndv is None else np.where(np.isnan(ranks), fill, ranks)
        return _Applied(np.asarray(values), band_names, values_map, fill)


@dataclass
class _Pad(_AlongDim):
    """`pad`: extend a band dimension before/after with a constant fill.

    The band-axis half of xarray's `pad(mode="constant")`: the dimension grows by `before + after`
    steps, the new cells hold `fill_value` when one is given (else the variable's no-data value, NaN
    when none), and the new coordinate stamps are NaN (an unindexed pad, as xarray leaves them).
    Spatial padding moves the geotransform and is handled by `Selection.pad`, not here.

    Attributes:
        before: Steps to add at the start of the dimension.
        after: Steps to add at the end.
        fill_value: What the new cells hold; `None` uses the variable's no-data value (NaN when it
            declares none). The result declares the variable's own no-data value either way.
    """

    before: int
    after: int
    fill_value: Any = None
    caller: str = "pad"
    verb: ClassVar[str] = "pad"
    holds: ClassVar[_Holds] = _Holds.UNIT
    keeps_length: ClassVar[bool] = False
    change_noun: ClassVar[str] = "padded"

    def apply(
        self,
        nc: NetCDFBase,
        var: NetCDFBase,
        dim: str,
        override: tuple[Any, list[str], dict[str, Any], Any] | None = None,
    ) -> _Applied:
        """Pad one variable along `dim`.

        Args:
            nc: The object `pad` was called on.
            var: The variable.
            dim: The band dimension to pad.

        Returns:
            _Applied: The padded values, float64, `dim` longer by `before + after` with its new
            stamps NaN. The pad cells hold `fill_value` when one is given, else the variable's
            no-data value (NaN when it declares none); the result declares the variable's own
            no-data value regardless.
        """
        raw, band_names, values_map, ndv = (
            (override[0], list(override[1]), dict(override[2]), override[3])
            if override is not None
            else _materialize_inputs(nc, var)
        )
        no_data: Any = np.nan if ndv is None else ndv
        fill = no_data if self.fill_value is None else self.fill_value
        axis = band_names.index(dim)
        arr = np.asarray(raw, dtype="float64")
        pad_width = [(0, 0)] * arr.ndim
        pad_width[axis] = (self.before, self.after)
        values = np.pad(arr, pad_width, mode="constant", constant_values=fill)
        coords = values_map.get(dim)
        if coords is not None:
            values_map[dim] = (
                [float("nan")] * self.before
                + list(coords)
                + [float("nan")] * self.after
            )
        return _Applied(values, band_names, values_map, no_data)


_INDEX_NO_DATA = -1
"""The no-data value of a position band: a slice with no valid cell has no extremum, and a
position is never negative, so it cannot be mistaken for one."""


_COUNT_NO_DATA = -1
"""The no-data value of a rolling `count`: a window with too few valid cells. A count is never
negative, so it cannot be mistaken for one."""


def _reduced_array(
    nc: NetCDFBase,
    var: NetCDFBase | None,
    dim: str,
    how: str,
    *,
    group_positions: list | None,
    skipna: bool,
    q: float | None,
    min_count: int = 0,
    resize: int | None = None,
    window_mean_coords: bool = False,
    group_coords: list | None = None,
    materialize: bool = True,
    override: tuple[Any, list[str], dict[str, Any], Any] | None = None,
) -> tuple[Any, list[str], dict[str, Any], Any]:
    """Reduce one raster variable along `dim`: the per-variable step of `reduce` and `coarsen`.

    A file-backed variable that still reads as its store (`NetCDFBase._reads_as_its_store`) is read
    as a chunked dask array when dask is installed, and the `np.*` / `np.nan*` reducers dispatch
    to dask on it, so the reduction stays lazy until `np.asarray` computes the reduced result
    (ARC-47); `_reduce_variable_array` needs no dask-specific code. Anything else — an in-memory
    variable, a cut or other derived variable, or any variable without dask — is read eagerly.

    Args:
        nc: The object `reduce` or `coarsen` was called on, which owns the reduce helpers.
        var: The variable to reduce; `dim` must be one of its band dimensions.
        dim: The dimension to reduce.
        how: The reduction.
        group_positions: The resolved groups, or `None` to collapse.
        skipna: Whether gaps are skipped.
        q: The quantile, for `how="quantile"`.
        min_count: Minimum valid cells a collapsed dimension or group needs for a cell to
            carry a value; below it the cell is no-data (`skipna` only, `0` gates nothing).
        resize: The length to cut or pad `dim` to before grouping, for `coarsen`;
            `None` leaves it alone.
        window_mean_coords: Label each group with the mean of its members' coordinates
            (`coarsen`) instead of its first member's (`reduce`).
        group_coords: Explicit coordinate labels for the output groups (`groupby_bins`, the
            bins' left edges), one per group in group order, instead of the first member's
            coordinate. Mutually exclusive with `window_mean_coords`.

    Returns:
        tuple: The reduced numpy array, its band dimension names, its coordinate map, and
        the no-data value the reduced band declares — `None` for a count, `255` for a flag,
        otherwise the variable's sentinel in the units the reduction read (`_read_no_data`).

    Raises:
        ValueError: `group_positions` does not cover `dim`, after any `resize`, exactly.
    """
    if override is not None:
        # A lazy cube composing ops (#1237): reduce the cube's CURRENT (possibly already
        # transformed) dask array and its carried band layout, rather than re-reading from `var`.
        arr, band_names, values_map, ndv = override
        band_names = list(band_names)
        values_map = dict(values_map)
    else:
        # `var` is required when no `override` is given — the eager callers always pass it.
        assert var is not None, "_reduced_array needs `var` unless `override` is given"
        band_names = list(var._band_dim_names)
        values_map = dict(var._band_dim_values_map)
        ndv = _read_no_data(var)
        arr = nc._materialize_variable_array(var, lazy=True)
    axis = band_names.index(dim)
    coords = values_map.get(dim)
    size = arr.shape[axis]
    if resize is not None and resize != size:
        arr = _resize_axis(arr, axis, resize)
    arr, band_names, values_map = reduce_variable_array(
        arr,
        axis,
        dim,
        band_names,
        values_map,
        how,
        skipna,
        ndv,
        None,
        group_positions,
        q,
        min_count,
    )
    if window_mean_coords and group_positions is not None:
        values_map[dim] = _window_coordinates(coords, group_positions, size)
    elif group_coords is not None:
        values_map[dim] = list(group_coords)
    if materialize:
        # `materialize=False` (a lazy cube composing ops, #1237) keeps the reduced dask array so
        # the reduction stays deferred until the cube's `compute()`; the eager path collapses it here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            arr = np.asarray(arr)
    result_ndv = ndv
    if how == "count":
        result_ndv = None
    elif how in _COUNTING_REDUCERS:
        result_ndv = _FLAG_NO_DATA
    return arr, band_names, values_map, result_ndv


@dataclass
class _Differentiate(_AlongDim):
    """`differentiate`: the derivative along a band dimension, by its coordinate spacing.

    `numpy.gradient` over the band axis, with the dimension's own coordinates as the sample
    positions, which is what xarray's `differentiate` answers. A central difference inside the
    axis and a one-sided difference at each end, so the dimension keeps its length and its
    stamps and a container's auxiliary variables are all carried over.

    Uneven spacing is honoured: on `[1000, 925, 850, 700]` the last interval is twice the
    others and the derivative says so, where `diff` would report the same kind of step for
    both.
    """

    caller: str = "differentiate"
    verb: ClassVar[str] = "differentiate"
    keeps_length: ClassVar[bool] = True

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Differentiate one variable along `dim`.

        Args:
            nc: The object `differentiate` was called on.
            var: The variable.
            dim: The dimension to differentiate along.

        Returns:
            _Applied: The derivative, the band layout unchanged. Float64 declaring the
            variable's no-data value, or NaN when it declares none. A gap spoils the steps
            that **read** it. In the interior that is its two neighbours and not itself — a
            central difference at step `i` reads `i-1` and `i+1`, never `i`. At either **end**
            the formula is one-sided and does read the endpoint, so a gap at step 0 spoils
            step 0 and step 1, and a gap at the last step spoils the last two.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        axis = band_names.index(dim)
        positions = _required_axis_positions(values_map, dim, self.caller)
        # The gradient arithmetic is the shared `base._timeseries` kernel (D3, #1618). The cube
        # masks its own gaps first through `_gaps_as_nan` — which compares the sentinel in the
        # stored type, before the float64 cast, where the kernel's own post-cast mask cannot —
        # and hands the kernel NaN-gapped data with `nodata=None`, so the collapse keeps the
        # cube's exact masking and the kernel contributes only the derivative.
        gradient = differentiate_axis(_gaps_as_nan(arr, ndv), positions, axis=axis)
        # A derivative of zero is an ordinary answer — a flat series — so it must not be
        # maskable. See `_is_zero_sentinel`: a sentinel of `0.0` would turn every flat stretch
        # into a gap. The sentinel refill is a band-contract concern and stays at this call site.
        fill: Any = np.nan if ndv is None or _is_zero_sentinel(ndv) else ndv
        values = np.where(np.isnan(gradient), fill, gradient)
        return _Applied(np.asarray(values), band_names, values_map, fill)


@dataclass
class _Integrate(_AlongDim):
    """`integrate`: the trapezoidal integral along a band dimension, which it consumes.

    `numpy.trapezoid` over the band axis, weighted by the dimension's own coordinate spacing —
    xarray's `integrate`. The dimension is **consumed**, exactly as a full `reduce` collapses
    one, so a container's auxiliary variables spanning it are dropped with the usual warning.

    The sign follows the coordinates rather than being normalised away: a descending axis
    (`[1000, 925, 850, 700]`) integrates negative, because that is what integrating from
    1000 to 700 means. Reverse the axis first, or negate the result, if the magnitude is what
    you want.
    """

    caller: str = "integrate"
    verb: ClassVar[str] = "integrate"
    keeps_length: ClassVar[bool] = False

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Integrate one variable along `dim`.

        Args:
            nc: The object `integrate` was called on.
            var: The variable.
            dim: The dimension to integrate along.

        Returns:
            _Applied: The integral with `dim` gone from the layout. Float64 declaring the
            variable's no-data value, or NaN when it declares none — a series holding a gap
            integrates to a gap, since a trapezoid touching it has no area.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        axis = band_names.index(dim)
        positions = _required_axis_positions(values_map, dim, self.caller)
        # The trapezoidal integral is the shared `base._timeseries` kernel (D3, #1618). The cube
        # masks its own gaps through `_gaps_as_nan` (stored-type sentinel, pre-cast) and hands the
        # kernel NaN-gapped data with `nodata=None`. The kernel casts a lazily-read array to
        # float64 before the eager arithmetic, so no extra `np.asarray` is needed here (matching
        # the differentiate / cumulative_integrate call sites). A `<2`-step axis is refused
        # upstream by `selection.py`'s `minimum` guard before this kernel sees it.
        integral = integrate_axis(_gaps_as_nan(arr, ndv), positions, axis=axis)
        # An integral of zero is an ordinary answer — a series that cancels, or a flat zero —
        # so a sentinel of `0.0` must not claim it. The refill stays at this call site.
        fill: Any = np.nan if ndv is None or _is_zero_sentinel(ndv) else ndv
        values = np.where(np.isnan(integral), fill, integral)
        remaining = other_axes(band_names, axis)
        kept = {name: values_map[name] for name in remaining}
        return _Applied(np.asarray(values), remaining, kept, fill)


@dataclass
class _CumulativeIntegrate(_AlongDim):
    """`cumulative_integrate`: the running trapezoidal integral along a band dimension.

    :class:`_Integrate`'s length-preserving twin — the integral *up to* each step rather than
    over the whole axis — and xarray's `cumulative_integrate`. The dimension keeps its length
    and its stamps, so a container's auxiliary variables are all carried over.

    The **first step is zero**: no interval has been traversed yet. That is a real asymmetry
    with `cumsum`, whose first step holds the first value, and it is xarray's answer too.
    """

    caller: str = "cumulative_integrate"
    verb: ClassVar[str] = "accumulate"
    keeps_length: ClassVar[bool] = True

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Accumulate one variable's integral along `dim`.

        Args:
            nc: The object `cumulative_integrate` was called on.
            var: The variable.
            dim: The dimension to accumulate along.

        Returns:
            _Applied: The running integral, the band layout unchanged, float64 declaring the
            variable's no-data value or NaN when it declares none. A gap makes every step from
            it onwards a gap, since the running total cannot skip an interval it never measured.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        axis = band_names.index(dim)
        positions = _required_axis_positions(values_map, dim, self.caller)
        # The running trapezoid is the shared `base._timeseries` kernel (D3, #1618), which starts
        # its first step at zero exactly as the hand-rolled accumulation did. The cube masks its
        # own gaps through `_gaps_as_nan` (stored-type sentinel, pre-cast) and hands the kernel
        # NaN-gapped data with `nodata=None`. A `<2`-step axis is refused upstream by
        # `selection.py`'s `minimum` guard before this kernel sees it.
        stacked = cumulative_integrate_axis(
            _gaps_as_nan(arr, ndv), positions, axis=axis
        )
        # The first step is a *computed* zero — no interval traversed yet — so it must not be
        # maskable. Borrowing the source's sentinel would make it one whenever that sentinel is
        # `0.0`, which is ordinary for an accumulation, a count or a flux: every gap-aware
        # reader downstream would then skip a real value (`reduce(mean)` answered 4.0 where 3.0
        # is right). NaN cannot collide with a finite result, so a zero-valued sentinel is
        # replaced by it rather than carried.
        fill: Any = np.nan if ndv is None or _is_zero_sentinel(ndv) else ndv
        values = np.where(np.isnan(stacked), fill, stacked)
        return _Applied(np.asarray(values), band_names, values_map, fill)


@dataclass
class _PolyFit(_AlongDim):
    """`polyfit`: least-squares polynomial coefficients per cell along a band dimension.

    Delegates to the shared `polyfit_axis` kernel (#1724): the fully-finite cells fit in one
    vectorised `numpy.polyfit` call, and a cell holding a gap is fitted over its finite steps
    rather than poisoning the fit. The fitted dimension is **replaced** by a `degree` dimension
    of length `deg + 1`, stamped with the powers **highest first** — the order numpy returns them
    in, and the same one xarray's `polyfit` stamps its own `degree` axis with, so a result
    transfers between the two without reindexing.

    Attributes:
        deg: The polynomial degree.
        coord_name: The dimension the coefficients land on.
    """

    deg: int
    coord_name: str = "degree"
    caller: str = "polyfit"
    verb: ClassVar[str] = "fit"
    keeps_length: ClassVar[bool] = False

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Fit one variable along `dim`.

        Args:
            nc: The object `polyfit` was called on.
            var: The variable.
            dim: The dimension to fit along.

        Returns:
            _Applied: The coefficients, with `dim` replaced by `degree` of length `deg + 1`,
            float64 declaring NaN. A cell is fitted over its finite steps, so a gap no longer
            forces all-NaN coefficients; a cell with fewer than `deg + 1` finite steps, where no
            fit is defined, is all-NaN. An ill-conditioned axis raises numpy's `RankWarning`.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        axis = band_names.index(dim)
        positions = _required_axis_positions(values_map, dim, self.caller)
        # Shared kernel (#1724): `polyfit_axis` masks gaps in the source dtype and fits each
        # gappy column over its finite steps — so a column holding a gap is now fitted over the
        # steps it has, not answered all-NaN as this op once did. An ill-conditioned axis still
        # raises numpy's `RankWarning` (the kernel does not suppress it), as before and as xarray
        # does. Materialised like `_Integrate`: dask has no `np.polyfit`, so it computes eagerly.
        # `polyfit_axis` already replaces `axis` with a length `deg + 1` axis in place, so its
        # result is the coefficient cube as-is — the op only relabels and stamps that axis below.
        values = polyfit_axis(
            np.asarray(arr), positions, self.deg, axis=axis, nodata=ndv
        )
        names = list(band_names)
        names[axis] = self.coord_name
        kept = {name: values_map[name] for name in other_axes(band_names, axis)}
        # Integers, as xarray stamps its own `degree` axis (int64): a power is a count, and a
        # float stamp reads oddly in `sel(degree=2)`.
        kept[self.coord_name] = list(range(self.deg, -1, -1))
        return _Applied(np.asarray(values), names, kept, np.nan)


@dataclass
class _CurveFit(_AlongDim):
    """`curvefit`: least-squares coefficients of an arbitrary model per cell.

    `polyfit`'s general case. Where a polynomial fit is linear in its coefficients and so
    vectorises over every cell in one `numpy.polyfit` call, an arbitrary model is not: each cell
    runs its own `scipy.optimize.curve_fit`, and there is no vectorised form for that. The cost is
    therefore linear in the number of cells and dominated by the per-cell solve, which is a
    property of non-linear least squares rather than of this route — xarray's `curvefit` goes
    per-cell through `apply_ufunc` for the same reason.

    The fitted dimension is **replaced** by a `param` dimension stamped `0 .. n - 1`, positionally
    rather than with the callable's parameter names: a text axis is inert to the rest of the
    library, since `differentiate`, `integrate` and `interp` all refuse a non-numeric axis.

    With `full`, one more slot is **prepended**, stamped `-1`, holding each cell's **residual sum
    of squares**. Prepended rather than appended so the axis stays monotonic ascending
    (`[-1, 0, 1]`): an appended `-1` made `[0, 1, -1]`, which `integrate` and `differentiate` —
    two of the three members the integer stamps were chosen for — then refused outright, while
    `interp` blended a coefficient with a residual and answered without complaint.

    That is not decoration. `curve_fit` does not report a failed fit: on a degenerate
    series it returns `p0` unchanged, does not raise, and reports `ier=1`, a *success* code, so a
    failed cell is a plausible-looking constant region indistinguishable from a fit. Its
    covariance is no help and is inverted — a degenerate cell came back finite where a perfect
    fit came back `inf`. The residual is the one quantity that separates them, by a factor of
    ~1e49 on the series this was measured against, which is why every raster tool ships
    goodness-of-fit as data (ArcGIS writes RMSE as a band; `numpy.polyfit` and xarray's own
    `polyfit` both return residuals under `full=True`) rather than as a status flag.

    Attributes:
        func: The model, called as `func(x, *params)`.
        p0: The initial guess, positionally — its length fixes how many parameters are fitted.
        bounds: `(lower, upper)` for `curve_fit`, or `None` for unbounded.
        full: Whether to prepend the residual-sum-of-squares slot, stamped `-1`.
        coord_name: The dimension the coefficients land on.
    """

    func: Callable[..., Any]
    p0: tuple[float, ...]
    bounds: tuple[Any, Any] | None = None
    full: bool = False
    coord_name: str = "param"
    caller: str = "curvefit"
    verb: ClassVar[str] = "fit"
    keeps_length: ClassVar[bool] = False

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Fit one variable along `dim`, one cell at a time.

        Gaps are dropped per cell rather than poisoning it: the fit runs over whatever steps
        remain, so a cell with one missing scene still answers. Since #1724 `polyfit` does the
        same (both go through a per-cell fit over the finite steps), so this is no longer a point
        of difference between them.

        A cell that raises, or that has fewer finite steps than parameters, is left all-NaN. Those
        are counted and reported as **one** warning rather than one per cell, because a
        million-cell cube would otherwise emit a million identical warnings.

        Args:
            nc: The object `curvefit` was called on.
            var: The variable.
            dim: The dimension to fit along.

        Returns:
            _Applied: The coefficients, with `dim` replaced by `param`. Float64 declaring NaN,
            which is also what an unfittable cell holds.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        axis = band_names.index(dim)
        positions = _required_axis_positions(values_map, dim, self.caller)
        # Materialised for the same reason as `_Integrate` and `_PolyFit`: the per-cell loop
        # below has to read every value anyway, so a lazy array buys nothing and would only
        # compute eagerly one slice at a time.
        data = np.asarray(_gaps_as_nan(arr, ndv))
        moved = np.moveaxis(data, axis, 0)
        columns = moved.reshape(moved.shape[0], -1).astype("float64")
        count = len(self.p0)
        width = count + 1 if self.full else count
        # The residual occupies row 0 under `full`, so the axis reads `[-1, 0, 1]` — ascending,
        # which the coordinate-aware members require.
        offset = 1 if self.full else 0
        fitted = np.full((width, columns.shape[1]), np.nan)
        extra = {} if self.bounds is None else {"bounds": self.bounds}
        unfittable = 0
        with warnings.catch_warnings():
            # Per-cell, and summarised into one warning below instead: `curve_fit` raises this
            # whenever it cannot estimate a covariance, which on a large cube is routine and
            # says nothing a caller can act on cell by cell.
            warnings.simplefilter("ignore", OptimizeWarning)
            # A model that overflows mid-search (`exp` of a large trial parameter) raises a
            # numpy RuntimeWarning per cell, which on a million-cell cube is a million lines of
            # noise about intermediate arithmetic the caller never sees. Suppressed here only,
            # around the fit itself.
            warnings.simplefilter("ignore", RuntimeWarning)
            for index in range(columns.shape[1]):
                series = columns[:, index]
                finite = np.isfinite(series)
                if int(finite.sum()) < count:
                    unfittable += 1
                    continue
                try:
                    best, _ = curve_fit(
                        self.func,
                        positions[finite],
                        series[finite],
                        p0=self.p0,
                        **extra,
                    )
                except (RuntimeError, ValueError, TypeError):
                    # RuntimeError is non-convergence, ValueError a bad model or bounds for this
                    # cell's data, TypeError a model that cannot take this many parameters.
                    unfittable += 1
                    continue
                if self.full:
                    # Inside the same `try`: a model that raises when evaluated at its own
                    # fitted parameters is one unfittable cell, not a failed call. `curve_fit`
                    # has already evaluated it at `best`, so this is unlikely — but the
                    # asymmetry of aborting here while tolerating a raise two lines above is
                    # not defensible.
                    predicted = np.asarray(self.func(positions[finite], *best))
                    fitted[0, index] = float(np.sum((series[finite] - predicted) ** 2))
                fitted[offset : offset + count, index] = best
        if unfittable:
            warnings.warn(
                f"curvefit() could not fit {unfittable} of {columns.shape[1]} cells, which "
                f"hold NaN. A cell is unfittable when it has fewer than {count} finite steps, "
                f"or when the fit raised for it.",
                RuntimeWarning,
                stacklevel=_user_stacklevel(),
            )
        shaped = fitted.reshape(width, *moved.shape[1:])
        values = np.moveaxis(shaped, 0, axis)
        names = list(band_names)
        names[axis] = self.coord_name
        kept = {name: values_map[name] for name in other_axes(band_names, axis)}
        # Positional stamps, and `-1` for the residual so `sel(param=-1)` reaches it by a value
        # that cannot collide with a parameter's index. First, not last, to keep the axis
        # ascending.
        kept[self.coord_name] = ([-1] if self.full else []) + list(range(count))
        return _Applied(np.asarray(values), names, kept, np.nan)


@dataclass
class _MannKendall(_AlongDim):
    """`mann_kendall`: the non-parametric trend test per cell, with Sen's slope.

    The fitted dimension is **replaced** by a `statistic` dimension of length 4, stamped
    positionally `0, 1, 2, 3` for `tau`, `p_value`, `direction` and `sens_slope` — integer
    stamps, not a text axis, for the same reason `polyfit`/`curvefit` stamp integers: a text
    axis is inert to `differentiate`/`integrate`/`interp`, which refuse a non-numeric band
    dimension. The band order matches `DatasetCollection.mann_kendall`, so a result compares
    cell-for-cell between the two.

    Attributes:
        alpha: Two-sided significance level deciding the `direction` band (-1 / 0 / +1).
        coord_name: The dimension the four statistics land on.
    """

    alpha: float = DEFAULT_MANN_KENDALL_ALPHA
    coord_name: str = "statistic"
    caller: str = "mann_kendall"
    verb: ClassVar[str] = "trend-test"
    keeps_length: ClassVar[bool] = False

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Trend-test one variable along `dim`.

        Args:
            nc: The object `mann_kendall` was called on.
            var: The variable.
            dim: The dimension to test along.

        Returns:
            _Applied: The four statistics, `dim` replaced by `statistic` of length 4. Float64
            declaring NaN — a cell with fewer than four valid steps is all-NaN.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        axis = band_names.index(dim)
        positions = _required_axis_positions(values_map, dim, self.caller)
        # Materialised like `_PolyFit`: the per-cell pairwise sums have no dask form, so a lazy
        # array would only compute eagerly a slice at a time.
        data = np.asarray(_gaps_as_nan(arr, ndv))
        # `mann_kendall_axis` returns one array with the length-4 stat axis AT `axis` (bands
        # tau, p, S, direction), not a 4-tuple — so take the three bands wanted along `axis`
        # rather than iterating the leading axis, which would only be the stat axis when
        # `axis == 0`. `np.take` drops `axis`, and `np.stack(..., axis=axis)` puts the rebuilt
        # length-4 axis back where `dim` was. S (band 2) is replaced by the Theil-Sen slope.
        mk = mann_kendall_axis(data, axis=axis, nodata=None, alpha=self.alpha)
        tau = np.take(mk, 0, axis=axis)
        p_value = np.take(mk, 1, axis=axis)
        direction = np.take(mk, 3, axis=axis)
        sens = theil_sen_axis(data, positions, axis=axis, nodata=None)
        values = np.stack([tau, p_value, direction, sens], axis=axis)
        names = list(band_names)
        names[axis] = self.coord_name
        kept = {name: values_map[name] for name in other_axes(band_names, axis)}
        kept[self.coord_name] = list(range(4))
        return _Applied(np.asarray(values), names, kept, np.nan)


@dataclass
class _Harmonic(_AlongDim):
    """`harmonic`: the harmonic (seasonal) decomposition per cell.

    Fits `mean + linear trend + K` harmonics and keeps their amplitude/phase plus the residual
    spread. The fitted dimension is **replaced** by a `harmonic` dimension of length
    `2 * n_harmonics + 1`, stamped positionally `0 .. 2K` for
    `amp_1, phase_1, …, amp_K, phase_K, resid_sigma` — integer stamps, as `polyfit`/`curvefit`
    use, so the axis stays numeric. The band order matches `DatasetCollection.harmonic`.

    Attributes:
        n_harmonics: Number of harmonics K (>= 1).
        period: The fundamental period, in the dimension's own coordinate units.
        coord_name: The dimension the amplitude/phase/residual bands land on.
    """

    n_harmonics: int = 2
    period: float = DEFAULT_HARMONIC_PERIOD
    coord_name: str = "harmonic"
    caller: str = "harmonic"
    verb: ClassVar[str] = "decompose"
    keeps_length: ClassVar[bool] = False

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Decompose one variable along `dim`.

        Args:
            nc: The object `harmonic` was called on.
            var: The variable.
            dim: The dimension to decompose along.

        Returns:
            _Applied: The `2 * n_harmonics + 1` bands, `dim` replaced by `harmonic`. Float64
            declaring NaN — a cell with too few valid steps is all-NaN.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        axis = band_names.index(dim)
        positions = _required_axis_positions(values_map, dim, self.caller)
        data = np.asarray(_gaps_as_nan(arr, ndv))
        bands = harmonic_axis(
            data,
            positions,
            axis=axis,
            n_harmonics=self.n_harmonics,
            period=self.period,
            nodata=None,
        )
        names = list(band_names)
        names[axis] = self.coord_name
        kept = {name: values_map[name] for name in other_axes(band_names, axis)}
        kept[self.coord_name] = list(range(2 * self.n_harmonics + 1))
        return _Applied(np.asarray(bands), names, kept, np.nan)


@dataclass
class _Anomaly(_AlongDim):
    """`anomaly`: the per-cell departure from a per-calendar-group climatology.

    Keeps the dimension and its stamps: each step becomes its anomaly (or z-score) against the
    normal for its calendar group. The grouping reads decoded `cftime` instants passed in by the
    facade, so a model calendar (e.g. `360_day`) groups day-of-year correctly.

    Attributes:
        instants: The dimension's offsets decoded to calendar-aware `cftime` objects, one per
            step (the facade decodes them once, via `_decoded_instants`).
        climatology: `"month"` (group by calendar month) or `"doy"` (day-of-year).
        z: Standardise by each group's standard deviation (a z-score) when True.
    """

    instants: Any = None
    climatology: str = "month"
    z: bool = True
    caller: str = "anomaly"
    verb: ClassVar[str] = "de-seasonalise"
    keeps_length: ClassVar[bool] = True

    @property
    def holds(self) -> _Holds:  # type: ignore[override]
        """As the statistic says: a departure is in the unit of the data, and a z-score has none."""
        return _Holds.OTHER if self.z else _Holds.UNIT

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """De-seasonalise one variable along `dim`.

        Args:
            nc: The object `anomaly` was called on.
            var: The variable.
            dim: The dimension to de-seasonalise along.

        Returns:
            _Applied: The anomalies, the band layout unchanged. Float64 declaring NaN.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        axis = band_names.index(dim)
        data = np.asarray(_gaps_as_nan(arr, ndv))
        values = anomaly_axis(
            data,
            self.instants,
            axis=axis,
            climatology=self.climatology,
            z=self.z,
            nodata=None,
        )
        return _Applied(np.asarray(values), band_names, values_map, np.nan)


@dataclass
class _RollingExp(_AlongDim):
    """`rolling_exp`: an exponentially-weighted moving reduction along a band dimension.

    `_Rolling`'s counterpart with an infinite window. Where `rolling` averages a fixed window
    with equal weights — losing the first `window - 1` steps to no-data and forgetting everything
    older — this weights every earlier step, decaying geometrically.

    The operation is pandas' **adjusted** exponentially-weighted mean, which is a normalised
    weighted sum over the steps seen so far rather than a bare recursion:

        y[i] = sum_k (1-alpha)^k * x[i-k] / sum_k (1-alpha)^k,   k = 0 .. i

    The bare recursion `y[i] = alpha*x[i] + (1-alpha)*y[i-1]` is pandas' `adjust=False` variant
    and is **not** what runs here: on `[10, 10, 10, 20]` at `alpha=0.5` it gives `15.0` where
    this gives `15.3333`. Both were quoted as the definition at one point; only the normalised
    form matches the code.

    `mean` and `sum` answer from step 0 and never fully forget, which on a short or irregular
    satellite series is the difference between discarding the earliest scenes and keeping them.
    `std` and `var` are NaN at step 0, since one step has no spread.

    `pandas.DataFrame.ewm` does the work. A cube is `(bands, y, x)` with the band axis first, so
    its cells are already columns: reshaped to `(steps, cells)` the whole cube goes through one
    `ewm` call in C, with no per-cell Python loop. This is also why the member needs
    no new dependency — `pandas` is already core, and the `numbagg` requirement belongs to
    xarray's implementation, which raises `ImportError` without it.

    The dimension keeps its length and its coordinates.

    Attributes:
        alpha: The smoothing factor, `0 < alpha <= 1`. Larger forgets faster. At `alpha=1`
            `mean` and `sum` return the input unchanged, while `std` and `var` are undefined and
            come back all-NaN.
        how: The reduction: `mean`, `sum`, `std` or `var`.
    """

    alpha: float
    how: str
    caller: str = "rolling_exp"
    verb: ClassVar[str] = "smooth"
    keeps_length: ClassVar[bool] = True

    @property
    def holds(self) -> _Holds:  # type: ignore[override]
        """As the statistic says: a mean is in the unit of the data, and a variance is not."""
        return _holds_after(self.how)

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Smooth one variable along `dim`.

        A gap does not blank the rest of the series: it contributes nothing and the decay carries
        through it, so every later step still answers. **The gap step itself stays a gap**, which
        is where this departs from raw `ewm`. pandas fills it with the carried value — a finite,
        plausible number with nothing marking it as unobserved — and for a cloud-masked scene in
        a satellite series that is fabricated data in a GIS product. `rolling` leaves its
        unanswered steps no-data and this matches it.

        Args:
            nc: The object `rolling_exp` was called on.
            var: The variable.
            dim: The dimension to smooth along.

        Returns:
            _Applied: The smoothed values, the band layout unchanged. Float64 declaring NaN,
            which the steps that were gaps hold, and which step 0 holds for `std` and `var`.
        """
        arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
        axis = band_names.index(dim)
        # Shared kernel (extracted for the DatasetCollection sibling, #1719): the adjusted EWM
        # with the gap steps re-masked. Materialised there because `pandas.ewm` is not
        # implemented by dask and a lazy array would compute eagerly anyway.
        values = rolling_exp_axis(arr, self.alpha, self.how, axis=axis, nodata=ndv)
        return _Applied(np.asarray(values), list(band_names), dict(values_map), np.nan)


@dataclass
class _TakeSteps(_AlongDim):
    """Keep some steps of a band dimension, optionally restamping or collapsing it.

    Positional selection along one band dimension, which serves two callers:

    - **`isel` on a container.** `_subset_along_dim` expresses the same cut on a *variable*, by
      reading that variable's own band layout; a container has none of its own. Going through an
      operation along the dimension reaches every variable that spans it, carries the ones that
      do not, and gets the auxiliary-variable handling for free.
    - **`convert_calendar`.** A conversion is the same cut — keep the dates the target calendar
      has a day for — plus a restamp onto that calendar.

    The axis keeps its length when every step survives, so a container's auxiliaries are carried
    over, and loses it when some were dropped, so they go with the usual warning.

    Attributes:
        kept: The indices of the steps that survive, in order.
        stamps: The surviving steps' coordinates, one per kept index, for a caller that
            *changes* them — a calendar conversion. `None`, the default, keeps the source's own
            coordinates at those positions, which is what a positional cut means.
        squeeze: Whether to collapse the dimension out of the layout instead of keeping it at
            its new length. `isel(dim=<scalar>, drop=True)` is the caller; only valid when one
            step was kept.
        whole: Whether every step survived.
        reader: Reads **only** the kept bands of one variable, shaped to the result's layout.
            A positional cut passes one, so `container.isel(time=0)` reads one plane rather
            than the whole cube — the point of `isel`, which the full read defeated.

            `None` falls back to reading the whole variable and slicing it, and a calendar
            conversion takes that path. The reason is not that it "keeps nearly every step" —
            usually it keeps all of them — but that a conversion's cost is the per-step
            `cftime` decode rather than the read, so the band-selected path would buy nothing
            while adding a second representation to reason about.
    """

    kept: tuple[int, ...]
    stamps: tuple[float, ...] | None = None
    squeeze: bool = False
    # Fail *closed*: the default says the axis changed length, so a caller that forgets to pass
    # it gets the conservative answer (auxiliaries dropped with a warning) rather than silently
    # carrying an auxiliary across a length change. Both callers pass it explicitly.
    whole: bool = False
    reader: Callable[[NetCDFBase, str, tuple[int, ...]], Any] | None = None
    caller: str = "convert_calendar"
    # An instance field, not the usual ClassVar: this one operation serves `isel`, `sel`,
    # `squeeze` and `convert_calendar`, and the empty-container refusal reads
    # "Cannot <verb> an empty container" — so a fixed "convert" told an `isel` caller the
    # wrong thing.
    verb: str = "convert"  # type: ignore[misc]
    holds: ClassVar[_Holds] = _Holds.VALUES

    @property
    def keeps_length(self) -> bool:  # type: ignore[override]
        """Whether the axis comes out **exactly** as it went in.

        Not merely the same length: a negative-step slice keeps every index in *descending*
        order, so the gridded variables and the dimension's stamps are reversed while an
        auxiliary spanning that axis would be carried over untouched — `qc[0]` then describing
        the step that used to be `qc[2]`. Comparing the kept positions to `range(n)` catches a
        reversal and a reorder as well as a length change, so the auxiliary is dropped with the
        usual warning rather than silently misaligned.
        """
        unchanged = tuple(self.kept) == tuple(range(len(self.kept)))
        return self.whole and unchanged and not self.squeeze

    def apply(self, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
        """Keep `kept` of one variable's steps along `dim`.

        Args:
            nc: The object the member was called on.
            var: The variable.
            dim: The dimension being cut.

        Returns:
            _Applied: The surviving steps. The values and the no-data value are untouched — a
            positional cut selects, it does not compute — and the dimension carries either the
            caller's `stamps` or the source's own coordinates at the kept positions. With
            `squeeze` the dimension leaves the layout entirely.
        """
        band_names = list(var._band_dim_names)
        values_map = dict(var._band_dim_values_map)
        axis = band_names.index(dim)
        if self.reader is None:
            arr, band_names, values_map, ndv = _materialize_inputs(nc, var)
            axis = band_names.index(dim)
            values = np.take(
                np.asarray(arr), np.asarray(self.kept, dtype=int), axis=axis
            )
        else:
            # Only the kept bands are read, so a cut costs what it selects rather than what
            # the variable holds.
            ndv = _read_no_data(var)
            values = self.reader(var, dim, self.kept)
        coords = values_map.get(dim)
        if self.stamps is not None:
            selected: Any = [float(stamp) for stamp in self.stamps]
        elif coords is None:
            # An unlabelled axis stays unlabelled: numbering it here would let `sel` match
            # positions as if they were stamps.
            selected = None
        else:
            selected = [coords[index] for index in self.kept]
        if self.squeeze:
            values = np.squeeze(values, axis=axis)
            band_names = other_axes(band_names, axis)
            if dim not in band_names:
                values_map.pop(dim, None)
        else:
            values_map[dim] = selected
        return _Applied(values, band_names, values_map, ndv)


def _is_zero_sentinel(ndv: Any) -> bool:
    """Whether `ndv` is a no-data value equal to zero.

    Asked by every kernel here whose output is *computed* rather than selected —
    `differentiate` (a flat series differentiates to zero), `integrate` (a series that cancels
    integrates to zero) and `cumulative_integrate` (its first step is always zero). A sentinel
    of `0.0` would turn each of those real answers into a gap for every reader downstream.
    `_PolyFit` needs no check: it declares NaN unconditionally.

    Args:
        ndv: The declared no-data value, which may be a non-numeric placeholder.

    Returns:
        bool: `True` when it is numerically zero.
    """
    # `isinstance` first: `float("0")` is `0.0`, so converting blindly made the *string*
    # `"0"` a zero sentinel and contradicted the rule below. A sentinel has to be a number
    # before it can collide with one.
    # The type check makes the conversion safe, so there is nothing left to catch: `float()`
    # does not fail on a `Real` or an `np.number`. The earlier `try` was load-bearing only
    # while this accepted anything — and while it did, `float("0")` made the *string* `"0"` a
    # zero sentinel, which is the bug the check replaced.
    if isinstance(ndv, bool) or not isinstance(ndv, (Real, np.number)):
        return False
    # `not x` rather than `x == 0.0`: the question is exactly "is this sentinel zero", and a
    # tolerance would be wrong here — a sentinel of 1e-300 is not zero and must not be
    # replaced — but an explicit float equality is the shape of a real defect elsewhere, so
    # this says the same thing without one.
    return not float(ndv)


def _required_axis_positions(
    values_map: dict[str, Any], dim: str, caller: str
) -> np.ndarray:
    """The sample positions a numerical operation reads `dim`'s coordinates as.

    `Selection` validates the coordinates before the operation runs, so this is the narrowing
    guard rather than the check — it stays here so an operation reached directly cannot read a
    coordinate-less axis as if it were indexed.

    Distinct from :meth:`_Interpolate._axis_positions`, which answers the same question for
    `interpolate_na` and takes the **opposite** view of a coordinate-less axis: that one falls
    back to the step index (`use_coordinate=False` is a documented mode there), while a
    derivative or an integral has no meaning without real spacing and refuses instead. The
    names were one word apart, which is why this one says `required`.

    Args:
        values_map: The band dimensions' coordinates.
        dim: The dimension being operated along.
        caller: The member the user called, named in the refusal.

    Returns:
        np.ndarray: The coordinates as float64.

    Raises:
        ValueError: `dim` carries no coordinate values.
    """
    coords = values_map.get(dim)
    if coords is None:
        raise ValueError(
            f"{caller}() has no coordinates for {dim!r} to measure the spacing from."
        )
    return np.asarray([float(value) for value in coords], dtype="float64")


def _apply_along(op: _AlongDim, nc: NetCDFBase, var: NetCDFBase, dim: str) -> _Applied:
    """Run `op` along `dim` of `var`, and refuse a result that one name cannot describe.

    Args:
        op: The operation.
        nc: What the user called it on, the variable itself or its container.
        var: The variable.
        dim: The dimension the operation runs along.

    Returns:
        _Applied: What the operation made of the variable.

    Raises:
        ValueError: `dim` names two axes of the result, and the first has another length or other
            labels than the second (:func:`~pyramids.netcdf._mdim.one_name_for_two`).
    """
    applied = op.apply(nc, var, dim)
    axis = var._band_dim_names.index(dim)
    others = var._band_axes.without([axis])
    if dim in others.names:
        second = others.axes[others.names.index(dim)]
        names = applied.band_names
        if names.count(dim) == var._band_dim_names.count(dim):
            # The first axis is still there. One name needs one length and one list of labels.
            if isinstance(op, _TakeSteps):
                size = var._band_dim_sizes[axis]
                require_same_steps(names, dim, range(size), op.kept)
            labels = applied.values_map.get(dim)
            if (
                applied.values.shape[names.index(dim)] != second.size
                or (None if labels is None else tuple(labels)) != second.labels
            ):
                raise one_name_for_two(dim)
        else:
            # The first axis is gone, and the labels in `values_map` are its.
            kept = {**applied.values_map, dim: others.labels[dim]}
            applied = applied._replace(values_map=kept)
    return applied


def _apply_to_variable(nc: NetCDFBase, dim: str, op: _AlongDim) -> NetCDFBase:
    """Run `op` along `dim` of a single variable and hand back a variable.

    The result carries `nc`'s units for the band dimensions it keeps (`_band_dim_time_attrs`),
    since the container it is rebuilt from has no store to read them from.

    Args:
        nc: The variable.
        dim: The dimension the operation runs along.
        op: The operation.

    Returns:
        NetCDFBase: The result, named after `nc` or `"variable"` when `nc` has no name of its own.

    Raises:
        ValueError: `nc` has no band dimensions, or `dim` is not one of them — both checked
            before `op` starts — or `op` refuses the variable (for `reduce`, a frequency with no
            decodable time coordinate, or labels that do not cover `dim`).
    """
    _assert_band_dimension(nc, dim, caller=op.caller)
    op.start()
    return _variable_from_applied(
        nc, _apply_along(op, nc, nc, dim), declares=op.declares, holds=op.holds
    )


def _stamped(nc: NetCDFBase, geotransform: tuple) -> NetCDFBase:
    """Put `geotransform` on a rebuilt raster, and hand the raster back.

    A rebuilt container derives its geotransform back from the coordinate values it stores, and
    one value carries no spacing, so a spatial axis left one cell long came back as a unit cell
    at the axis origin — the wrong size *and* the wrong place — taking the other axis' real
    coordinates with it on the variable. The operation knows the grid it produced, so it says so
    rather than leaving it to be guessed: both the memoised value and the one `lat` / `lon` fall
    back to are set, since a variable of a rebuilt container carries no coordinate arrays of its
    own.

    The memoised `cell_size` goes with it, as it does wherever else a geotransform is replaced
    (`_correct_flipped_geotransform`, `_georeference_index_subset`): it is `abs(pixel_width)` of
    the grid, so leaving it behind would have the raster report a width its own geotransform
    contradicts.

    A raster whose axes are long enough to measure derives exactly this, so stamping it changes
    nothing there.

    Args:
        nc: The rebuilt container or variable.
        geotransform: The grid the operation produced.

    Returns:
        NetCDFBase: `nc`.
    """
    grid = tuple(geotransform)
    nc._geotransform = grid
    nc._derived_geotransform = grid
    nc._stamped_geotransform = grid
    nc._cell_size = GeoTransform(*grid).cell_size
    return nc


def _variable_from_applied(
    nc: NetCDFBase,
    applied: _Applied,
    geotransform: tuple | None = None,
    declares: dict[str, tuple[str, str]] | None = None,
    *,
    holds: _Holds = _Holds.OTHER,
) -> NetCDFBase:
    """Rebuild a variable from what an operation made of it.

    Args:
        nc: The source variable, whose name, grid and CRS the result takes.
        applied: The values and band layout the operation produced.
        geotransform: The result's geotransform; `nc`'s when `None`, which every operation
            along a band dimension keeps.
        declares: CF `(units, calendar)` the operation declares for the result's dimensions,
            overriding the source's. Needed because the rebuild declares the source's units on
            the new store and `_time_attr_candidates` ranks a declared pair above a carried
            one, so an operation that invalidated those units cannot correct them afterwards.
        holds: What the cells of the result hold.

    Returns:
        NetCDFBase: The rebuilt variable, named after `nc` or `"variable"` when `nc` has no name of
        its own, holding the coordinates and the CF time units of the dimensions it kept.
    """
    arr, band_names, values_map, ndv = applied
    name = nc._source_var_name or "variable"
    container = nc._stack_reduced_variable(
        None,
        name,
        arr,
        nc.geotransform if geotransform is None else geotransform,
        crs_spec(nc.epsg, nc.crs),
        ndv,
        band_names,
        values_map,
        source=nc,
        time_attrs=declares,
    )
    grid = nc.geotransform if geotransform is None else geotransform
    _stamped(container, grid)
    variable = _stamped(cast("NetCDFBase", container.get_variable(name)), grid)
    # `from_array` numbers a dimension it is given no coordinates for, so a dimension this
    # variable held unlabelled (an operator result's dropped stamps) would come back stamped
    # 0..n-1 and `sel` would match positions as if they were stamps. Put the gap back.
    unlabelled = [
        dim_name for dim_name in band_names if values_map.get(dim_name) is None
    ]
    variable._band_axes = variable._band_axes.labelled(dict.fromkeys(unlabelled))
    # On the variable, as after a `sel`, and not on the store that it was rebuilt in. That one has
    # none of the arrays that `coordinates` names, and GDAL warns of each.
    now = [*variable._band_dim_names, *(variable._axis_names or ())]
    said = nc._attrs_on_axes(nc, _said_of_result(nc, holds), now)
    if isinstance(said.get("coordinates"), str):
        gone = set(nc._band_dim_names) - set(now)
        there = [one for one in said["coordinates"].split() if one not in gone]
        said["coordinates"] = " ".join(there)
    variable._variable_attrs = {**variable._variable_attrs, **said}
    # The rebuilt container has no store to read time units from, so carry the operand's for
    # the dimensions that kept their stamps.
    variable._band_dim_time_attrs = nc._kept_time_attrs(
        set(variable._band_dim_names) - set(unlabelled)
    )
    return variable


def _apply_to_container(nc: NetCDFBase, dim: str, op: _AlongDim) -> NetCDFBase:
    """Run `op` along `dim` of every gridded variable of a container that has it.

    Gridded variables without `dim` are carried over, as are auxiliary variables that do not
    span it. An auxiliary variable that spans `dim` is carried over too when `op` keeps the
    dimension's length, and dropped with a warning when it does not. The result container
    carries the source variables' units for the band dimensions they keep
    (`_band_dim_time_attrs`), which `get_variable` finds through the result and copies onto the
    variable it takes from it.

    Args:
        nc: The container.
        dim: The dimension the operation runs along.
        op: The operation.

    Returns:
        NetCDFBase: The result container.

    Raises:
        ValueError: The container has no data variables (checked before `op` starts), no
            gridded variable has `dim`, or `op` refuses a variable.

    Warns:
        UserWarning: An auxiliary variable spans `dim`, whose length `op` changes, and is
            dropped, or one that is kept cannot be carried over. Both messages name
            `op.caller`.
    """
    names = nc.variable_names
    if not names:
        raise ValueError(f"Cannot {op.verb} an empty container (no data variables).")

    op.start()

    # Reduce only the gridded variables; non-spatial auxiliaries (no y/x axes)
    # can't go through the raster reduce path, so they are carried through
    # unchanged below — the same split crop / to_crs use (#513). Resolve the root
    # group once and reuse it for the spanning-aux probe further down.
    rg = nc._working_group()
    spatial_vars = nc._spatial_variable_names(rg)
    aux_vars = nc._carryable_aux_names(rg, spatial_vars)

    result = None
    found = False
    grid: tuple | None = None
    time_attrs: dict[str, tuple[str, str]] = {}
    said: dict[str, tuple[NetCDFBase, dict[str, Any]]] = {}
    for var_name in spatial_vars:
        var = nc._require_raster_variable(var_name)
        band_names = list(var._band_dim_names)
        values_map = dict(var._band_dim_values_map)
        ndv = _read_no_data(var)

        if dim in band_names:
            found = True
            arr, band_names, values_map, ndv = _apply_along(op, nc, var, dim)
        else:
            arr = nc._materialize_variable_array(var)

        # What the source said, then what the operation says instead. An operation only
        # declares units when it changed what the stamps *mean* (a calendar conversion); every
        # other one leaves this `None` and the source's units travel unchanged.
        carried = {**var._kept_time_attrs(band_names), **(op.declares or {})}
        grid = var.geotransform if grid is None else grid
        result = nc._stack_reduced_variable(
            result,
            var_name,
            arr,
            var.geotransform,
            crs_spec(var.epsg, var.crs),
            ndv,
            band_names,
            values_map,
            source=var,
            # Passed so the rebuilt *store* declares them: `_time_attr_candidates` ranks a
            # declared pair above a carried one, so correcting only the carried dict below
            # would leave the source's units winning on every read.
            time_attrs=carried or None,
        )
        # A variable without the dimension is copied as it is.
        holds = op.holds if dim in var._band_dim_names else _Holds.VALUES
        said[var_name] = (var, _said_of_result(var, holds))
        # The rebuilt container has no store to read time units from; carry the source
        # variables' so a variable taken from it still decodes its stamps. The first variable's
        # stand: it made the dimension, and one that disagrees was given its own (#2030).
        time_attrs = {**carried, **time_attrs}

    if not found:
        raise ValueError(
            f"Dimension {dim!r} is not a non-spatial dimension of any "
            f"variable in this container."
        )
    _stamped(cast("NetCDFBase", result), cast(tuple, grid))
    cast("NetCDFBase", result)._band_dim_time_attrs = time_attrs
    _carry_auxiliaries(
        nc,
        cast("NetCDFBase", result),
        rg,
        aux_vars,
        [] if op.keeps_length else [dim],
        op.caller,
        op.change_noun,
    )
    cast("NetCDFBase", result)._describe_variables(said)
    return cast("NetCDFBase", result)


def _apply_per_variable(
    nc: NetCDFBase,
    fn: Callable[[NetCDFBase], tuple],
    *,
    caller: str,
    dropped: tuple[str, ...] = (),
    noun: str = "reduced",
    as_variable: bool | None = None,
    holds: _Holds = _Holds.VALUES,
) -> NetCDFBase:
    """Rebuild a variable, or every gridded variable of a container, through `fn`.

    `fn(var)` returns `(values, band_names, values_map, no_data, geotransform)`, and may add the
    last two of :class:`_Rebuilt`. Unlike
    `_apply_to_container`, which runs only on the variables spanning one named dimension, this runs
    on every gridded variable, so it serves the whole-variable operations — `transpose` (reorders
    band axes), the spatial `pad` (grows the grid), `coarsen` and `broadcast_like`. Auxiliary
    variables are carried; any named in `dropped` are dropped with a warning. `transpose` and `pad`
    name none (transpose keeps every length and a spatial pad touches no band dimension);
    `broadcast_like` is the caller that does, since stretching an axis changes its length.

    Args:
        nc: The container or variable.
        fn: Builds each result variable's `(values, band_names, values_map, no_data, geotransform)`.
        caller: The member the user called, named in refusals/warnings.
        dropped: Band dimensions whose length changed, for the auxiliary-drop decision.
        noun: How the drop warning names that change — `"reduced"` by default, which suits a
            shortening operation; `broadcast_like` passes `"broadcast"` because it stretches.
        as_variable: Whether to treat `nc` as a single raster rather than fan out over its
            variables. `None` (the default) asks `_reduces_as_a_variable`, which is what
            every caller wanted until `broadcast_like`: a **classic-mode** raster answers
            `False` there while having real bands and an empty variable list, so it reached
            the container branch and was refused as "an empty container". Pass `True` to
            route such a raster down the single-variable path.
        holds: What the cells of the result hold. The values of the source by default, since
            `fn` moves or relabels them.

    Returns:
        NetCDFBase: The rebuilt variable or container.

    Raises:
        ValueError: The container has no data variables.
    """
    single = _reduces_as_a_variable(nc) if as_variable is None else as_variable
    if single:
        made = _Rebuilt(*fn(nc))
        out: NetCDFBase = _variable_from_applied(
            nc,
            _Applied(made.values, made.band_names, made.values_map, made.no_data),
            geotransform=made.geotransform,
            holds=holds,
        )
    else:
        out = _rebuilt_container(
            nc,
            lambda var, _: fn(var),
            caller=caller,
            dropped=dropped,
            noun=noun,
            holds=holds,
        )
    return out


def _rebuilt_container(
    nc: NetCDFBase,
    fn: Callable[[NetCDFBase, str], tuple],
    *,
    caller: str,
    dropped: tuple[str, ...] = (),
    noun: str = "reduced",
    holds: _Holds = _Holds.VALUES,
) -> NetCDFBase:
    """The container branch of :func:`_apply_per_variable`, whose `fn` also gets the name.

    Args:
        nc: The container.
        fn: Builds a result variable from the variable and its name in the container, which has
            the group in it, as `sensor/w`.
        caller: As :func:`_apply_per_variable` takes it.
        dropped: As :func:`_apply_per_variable` takes it.
        noun: As :func:`_apply_per_variable` takes it.
        holds: As :func:`_apply_per_variable` takes it.

    Returns:
        NetCDFBase: The rebuilt container.

    Raises:
        ValueError: The container has no data variables.
    """
    rg = nc._working_group()
    spatial_vars = nc._spatial_variable_names(rg)
    # The *gridded* inventory, not `variable_names`: a container can hold variables and
    # still have nothing to fan out over (every array 1-D). The loop below then leaves
    # `result` and `grid` as `None` and `_stamped` fails with
    # `TypeError: 'NoneType' object is not iterable`, which is not a refusal.
    if not spatial_vars:
        raise ValueError(f"Cannot {caller} an empty container (no data variables).")
    aux_vars = nc._carryable_aux_names(rg, spatial_vars)
    result: NetCDFBase | None = None
    grid: tuple | None = None
    time_attrs: dict[str, tuple[str, str]] = {}
    said: dict[str, tuple[NetCDFBase, dict[str, Any]]] = {}
    for var_name in spatial_vars:
        var = nc._require_raster_variable(var_name)
        made = _Rebuilt(*fn(var, var_name))
        grid = made.geotransform if grid is None else grid
        result = nc._stack_reduced_variable(
            result,
            var_name,
            made.values,
            made.geotransform,
            crs_spec(var.epsg, var.crs),
            made.no_data,
            made.band_names,
            made.values_map,
            source=var,
            time_attrs=made.time_attrs,
        )
        said[var_name] = (var, _said_of_result(var, made.holds or holds))
        dates = made.time_attrs
        if dates is None:
            dates = var._kept_time_attrs(made.band_names)
        time_attrs = {**dates, **time_attrs}
    _stamped(cast("NetCDFBase", result), cast(tuple, grid))
    cast("NetCDFBase", result)._band_dim_time_attrs = time_attrs
    _carry_auxiliaries(
        nc, cast("NetCDFBase", result), rg, aux_vars, list(dropped), caller, noun
    )
    cast("NetCDFBase", result)._describe_variables(said)
    return cast("NetCDFBase", result)


def _carry_auxiliaries(
    nc: NetCDFBase,
    result: NetCDFBase,
    rg: Any,
    aux_vars: list[str],
    removed: list[str],
    caller: str,
    noun: str = "reduced",
) -> None:
    """Carry a container's auxiliary variables onto `result`, dropping those that cannot come.

    An auxiliary variable spanning a dimension the operation changed in length cannot be carried
    verbatim — it would keep the full-length axis while the gridded variables take the new one,
    leaving an inconsistent dimension length — so it is dropped with a warning. Every other
    auxiliary variable is carried unchanged.

    Args:
        nc: The source container.
        result: The result container, edited in place.
        rg: The source's working group, already resolved.
        aux_vars: The carryable auxiliary variable names.
        removed: The dimensions whose length the operation changed; empty when it changed none.
        caller: The member the user called, named in the warnings.
        noun: How the drop-warning names the length change — `"reduced"` for a shortening op,
            `"padded"` for `pad`, which extends the dimension.

    Warns:
        UserWarning: An auxiliary variable spans a changed dimension and is dropped, or one
            that is kept cannot be copied over.
    """
    carry_aux: list[str] = []
    spanning_aux: list[str] = []
    for name in aux_vars:
        var_dims = nc._variable_dim_names(rg, name)
        spans = any(dim_name in var_dims for dim_name in removed)
        (spanning_aux if spans else carry_aux).append(name)
    if spanning_aux:
        named = repr(removed[0]) if len(removed) == 1 else str(removed)
        warnings.warn(
            f"{caller}() dropped auxiliary variable(s) {spanning_aux} that span "
            f"the {noun} dimension {named}; carrying them unchanged would "
            f"leave an inconsistent {named} length in the result.",
            # Whoever called in, however deep: the members are reachable both through the
            # one-line `NetCDFBase` facade and directly on the engine.
            stacklevel=_user_stacklevel(),
        )
    nc._carry_aux_variables(result, carry_aux, caller)


def _reduces_as_a_variable(nc: NetCDFBase) -> bool:
    """Whether an operation treats `nc` as one variable rather than a container.

    Every member that runs along a band dimension asks this, and so does `weighted`, so that
    `nc.get_variable("t").rolling("time", 3)` holds the same cells as
    `nc.rolling("time", 3).get_variable("t")`.

    A `Variable` is one. So is anything that carries band dimensions: an operator result takes
    its left operand's class, so a classic-mode NetCDFBase on the left of a labelled variable gives
    a `NetCDF`-class raster holding the right operand's layout. A root container, opened
    multidimensional or classic, has no band dimensions of its own, so this never sends one
    down the variable path.

    Args:
        nc: The object the member was called on.

    Returns:
        bool: `True` for a `Variable` or anything carrying band dimensions.
    """
    # Local import breaks the netcdf.py <-> engines._along_dim import cycle.
    from pyramids.netcdf.netcdf import Variable

    return isinstance(nc, Variable) or bool(nc._band_dim_names)


def _assert_band_dimension(nc: NetCDFBase, dim_name: str, *, caller: str) -> None:
    """Refuse a name that is not one of this variable's band dimensions.

    Shared by `sel`, `isel` and every operation along a band dimension (`reduce`, `coarsen`,
    `rolling`, `diff`, `cumsum`, `shift` and `argmin` / `argmax` / `idxmin` / `idxmax`, all of
    which reach it through `_apply_to_variable`) so they report an unknown dimension
    identically — the plan for `isel` asks for exactly the `ValueError` `sel` already
    raises, and the only way to keep that true is to raise it in one place.

    Args:
        nc: The variable subset being selected from or transformed.
        dim_name: The dimension the caller named.
        caller: The member the user called — `"sel"`, `"isel"`, `"reduce"`, `"rolling"`, ... —
            named in the message about a variable with no band dimensions.

    Raises:
        ValueError: The variable tracks no band dimensions, or `dim_name` is not one.
    """
    if not nc._band_dim_names:
        raise ValueError(
            f"{caller}() requires a variable with at least one non-spatial "
            f"dimension. This variable has no band dimensions tracked."
        )
    if dim_name not in nc._band_dim_names:
        raise ValueError(
            f"Dimension {dim_name!r} does not match any band dimension "
            f"of this variable {list(nc._band_dim_names)!r}."
        )


def _read_no_data(var: NetCDFBase) -> Any:
    """The no-data value as it appears in the values an operation reads.

    Every operation here reads a variable unpacked, so a CF-packed variable's fill cells hold
    `_FillValue * scale_factor + add_offset`, never the stored `_FillValue` itself. Masking
    against the stored value would count every fill cell as data. The sentinel is unpacked the
    same way the read unpacks the data (`_Analysis._physical_no_data`), so the two compare equal.
    An unpacked variable's sentinel is returned unchanged.

    Args:
        var: The variable being transformed or carried over.

    Returns:
        Any: The sentinel in read units, or `None` when the variable declares none.
    """
    ndv = scalar_no_data(var.no_data_value)
    return None if ndv is None else var.analysis._physical_no_data(0)
