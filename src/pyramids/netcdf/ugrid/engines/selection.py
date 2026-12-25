"""Selection / reduction engine for :class:`~pyramids.netcdf.ugrid.dataset.MeshDataset` (``mesh.selection``).

Owns the largest mesh capability family -- the label/position selectors (``sel`` / ``isel`` /
``sel_layer`` / ``isel_layer`` / ``collapse_layer``), the along-time reductions and scans
(``reduce`` / ``coarsen`` / ``rolling`` / ``cumsum`` / ``cumprod`` / ``diff`` / ``argmax`` /
``argmin`` / ``idxmax`` / ``idxmin`` / ``weighted`` / ``rank``), the calculus family
(``differentiate`` / ``integrate`` / ``cumulative_integrate``), the gap / reshape helpers
(``dropna`` / ``ffill`` / ``bfill`` / ``interpolate_na`` / ``shift`` / ``sortby`` / ``squeeze`` /
``head`` / ``tail`` / ``thin``), the fits (``polyfit`` / ``curvefit``) and the calendar /
time-axis relabelling (``convert_calendar`` / ``interp_calendar`` / ``interp_like`` /
``interp_time``). It mirrors the raster selection/reduction surface; the flat ``mesh.<name>``
methods remain as deprecating facades that delegate here.

Several methods lean on module-level helpers that live in ``ugrid.dataset`` (the reduction
grouping, the static-variable rebuild, the per-variable time coordinate, the calendar planners)
or on constants defined there; those methods cannot move their body into this module without a
cycle (``dataset`` imports this engine for its ``selection`` accessor), so they keep their body
on :class:`MeshDataset` as a ``_<name>_impl`` method and this engine delegates to it. The rest
carry their body here, pulling what they need from :mod:`pyramids.base._reductions`,
:mod:`pyramids.base._timeseries` and the mesh-local :mod:`pyramids.netcdf.ugrid._facades`
helpers, none of which imports ``ugrid.dataset``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pyproj import Transformer

from pyramids.base import _timeseries
from pyramids.base._cf_history import stamps_history
from pyramids.base._reductions import (
    INTERP_METHODS,
    WEIGHTED_HOWS,
    gaps_as_nan,
    interpolated,
    pushed,
    rolling_exp_axis,
    shifted,
    weighted_statistic,
)

# Imported, not copied: `shift`'s fill-value rule is the NetCDF side's, so a bool is refused
# identically on both classes (#1816).
from pyramids.base.crs import crs_from_user_input
from pyramids.netcdf.engines.selection import _check_fill_value
from pyramids.netcdf.ugrid._facades import _axis_distances
from pyramids.netcdf.ugrid.engines._base import _MeshEngine
from pyramids.netcdf.ugrid.messages import unknown_variable_message

if TYPE_CHECKING:
    from pyramids.netcdf.ugrid.dataset import MeshDataset
    from pyramids.netcdf.ugrid.models import LayerCoordinate, MeshVariable


def _cumulative_skipna(
    data: Any, axis: int, accumulate: Any, skipna: bool = True
) -> Any:
    """Running total/product along ``axis`` with gaps skipped, matching the datacube `_CumSum`.

    ``data`` arrives gap-blanked to NaN (``_transform_time`` applies ``gaps_as_nan`` first). A gap
    adds/multiplies nothing (``np.nancumsum`` / ``np.nancumprod``) and holds the running value, but a
    step **before the first valid cell** is a gap -- where xarray invents ``0.0`` / ``1.0``, this does
    not. Left as NaN here, a declared sentinel is then stamped back by ``_transform_time``'s
    ``restore_sentinel``. The ``seen`` mask and the leading-gap rule mirror
    :class:`pyramids.netcdf.engines._along_dim._CumSum` so the mesh result equals the datacube's
    cell for cell.

    Args:
        data: The values along ``axis``, gaps already NaN.
        axis: The axis to accumulate along.
        accumulate: ``np.nancumsum`` (sum) or ``np.nancumprod`` (product).

    Returns:
        The running total/product, with steps before the first valid cell left as NaN.
    """
    if not skipna:
        # A gap poisons the rest of the accumulation, which is the twin's `skipna=False`:
        # measured on `NetCDFBase.cumsum("time", skipna=False)` over [1.0, nan, 3.0, 2.0] ->
        # [1.0, nan, nan, nan]. The plain kernels propagate NaN, where the `nan*` ones skip it.
        plain = np.cumsum if accumulate is np.nancumsum else np.cumprod
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return plain(data, axis=axis)
    with warnings.catch_warnings():
        # Match the datacube `_CumSum.apply`: a float64 overflow in the running product is an
        # expected `inf`, not a problem to warn about.
        warnings.simplefilter("ignore", RuntimeWarning)
        total = accumulate(data, axis=axis)
    seen = np.cumsum(~np.isnan(data), axis=axis) > 0
    return np.where(seen, total, np.nan)


#: The axis labels `diff` accepts, matching `netcdf.engines.selection._DIFF_LABELS`.
_DIFF_LABELS = ("upper", "lower")


class _MeshSelection(_MeshEngine):
    """Selection / reduction ops for a mesh (``mesh.selection``)."""

    __slots__ = ()

    def sel(
        self,
        time: Any = None,
        *,
        method: str | None = None,
        tolerance: float | None = None,
    ) -> MeshDataset:
        """Select time steps by coordinate value, exactly or by nearest.

        The mesh counterpart of :meth:`pyramids.netcdf.NetCDFBase.sel` over time. A scalar selects
        one step and collapses the time dimension; a sequence keeps it. Values are matched
        against the dataset's :attr:`time_stamp` (which fall back to step positions when the
        file carries no explicit time coordinate). ``method="nearest"`` snaps each value to the
        closest coordinate instead of requiring an exact hit, and ``tolerance`` caps how far it
        may snap — the same contract the raster ``sel`` uses, including raising ``KeyError`` (not
        ``ValueError``) when a snap would exceed ``tolerance``.

        Args:
            time: A coordinate value, or a sequence of them.
            method: ``None`` (the default) matches exactly; ``"nearest"`` snaps to the closest
                coordinate, which needs numeric coordinates.
            tolerance: The furthest a ``method="nearest"`` snap may travel. Only valid with
                ``"nearest"``, and must not be negative.

        Returns:
            MeshDataset: A new dataset with the selected steps.

        Raises:
            ValueError: No time dimension; an unknown ``method``; ``tolerance`` without
                ``method="nearest"`` or negative; a value is not among the coordinates (exact
                match); or ``"nearest"`` was asked of non-numeric coordinates.
            KeyError: A ``"nearest"`` snap would exceed ``tolerance``.
        """
        return self._ds._sel_impl(time, method=method, tolerance=tolerance)

    def isel(
        self,
        time: int | slice | list[int] | np.ndarray | None = None,
        *,
        element: int | slice | list[int] | np.ndarray | None = None,
    ) -> MeshDataset:
        """Select by position along the time axis, the element axis, or both.

        The mesh counterpart of :meth:`pyramids.netcdf.NetCDFBase.isel`. Over **time** an integer
        selects a single step and collapses the time dimension (the variables become static);
        a slice or sequence keeps the time dimension, trimmed to the chosen steps. Over
        **element** the selection is a topology change: the chosen faces are kept and the mesh
        is renumbered around them (as :meth:`clip` does), so the result is a smaller mesh.
        Giving both applies the element selection first, then the time selection.

        Args:
            time: An ``int`` step, a ``slice``, or a sequence of integer step positions.
                ``None`` (the default) leaves the time axis alone.
            element: An ``int`` face index, a ``slice``, or a sequence of face indices.
                ``None`` (the default) leaves the mesh alone.

        Returns:
            MeshDataset: A new dataset with the selection applied.

        Raises:
            ValueError: Neither ``time`` nor ``element`` was given, or ``time`` was asked of a
                dataset with no time dimension.
            IndexError: A face index is out of range for this mesh.

        Examples:
            - Keep one face, renumbering the mesh around it:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"depth": np.array([2.0, 4.0])},
                ... )
                >>> one = mesh.selection.isel(element=0)
                >>> one.n_face, one.n_node
                (1, 3)
                >>> one["depth"].data.tolist()
                [2.0]

                ```
        """
        if time is None and element is None:
            raise ValueError("isel needs `time`, `element`, or both.")
        if element is not None:
            selected = self._ds._select_elements(element)
            return selected if time is None else selected.selection.isel(time)
        n = self._ds._time_length("isel")
        if isinstance(time, (int, np.integer)):
            return self._ds._collapse_to_step(int(time))
        if isinstance(time, slice):
            indices = np.arange(n)[time]
        else:
            indices = np.asarray(time, dtype=np.intp)
        return self._ds._select_steps(indices)

    @stamps_history()
    def reduce(
        self,
        how: str = "mean",
        *,
        skipna: bool = True,
        q: float | None = None,
        groupby: Any = None,
        min_count: int = 0,
    ) -> MeshDataset:
        """Reduce the time dimension of every temporal variable, whole or in groups.

        The mesh counterpart of :meth:`pyramids.netcdf.NetCDFBase.reduce` over time. Each
        temporal variable is reduced along its time axis through the shared
        :func:`pyramids.base._reductions.reduce_axis` — the very kernel the raster reductions
        use. Non-temporal variables are kept unchanged.

        Without ``groupby`` the whole axis collapses to one statistic and the variable becomes
        static. With ``groupby`` each group is reduced on its own slab and the results are
        stacked back along the time axis, so the variable stays temporal with one step per
        group — the same shape contract the raster grouped reduce has. For a ``(4, 2)``
        variable over four monthly steps, ``reduce("mean")`` answers shape ``(2,)`` with
        ``has_time`` False, while ``reduce("mean", groupby="MS")`` answers shape ``(2, 2)``
        with ``has_time`` still True.

        Args:
            how: `"mean"` (the default), `"sum"`, `"min"`, `"max"`, `"std"`, `"var"`,
                ``"median"``, ``"prod"``, ``"quantile"``, ``"count"``, ``"all"`` or ``"any"``.
            skipna: Skip the declared no-data value and NaN. Defaults to True.
            q: The quantile for ``how="quantile"``; must stay ``None`` otherwise.
            groupby: Reduce within groups of steps instead of over the whole axis. Two
                spellings, matching the raster grouped reduce: a **sequence of per-step
                labels** the same length as the time axis (grouped in first-appearance order,
                so the caller controls the order), or a **pandas offset alias** (``"MS"``,
                ``"YS"``, …) binned against the dataset's date-like time coordinates. Each
                group's label becomes the result's ``time_values`` entry, and empty bins are
                dropped. ``None`` reduces the whole axis. Defaults to ``None``.
            min_count: Minimum valid (non-gap — NaN and the declared no-data value are both
                skipped) cells a reduced slice needs for an element to carry a value; a slice
                with fewer holds the no-data value instead of a statistic from too few
                samples. ``0`` (default) gates nothing. Only meaningful with ``skipna=True``
                and the statistics (not ``count`` / ``all`` / ``any``); matches
                :meth:`pyramids.netcdf.NetCDFBase.reduce`.

        Returns:
            MeshDataset: A new dataset. Without ``groupby`` each temporal variable is
            collapsed over time into a static per-element variable; with ``groupby`` each one
            keeps its time dimension, at one step per group.

        Raises:
            ValueError: ``how`` is not a known reduction; ``q`` is given for a non-quantile
                ``how`` or missing for ``how="quantile"``; ``min_count`` is negative; no
                variable has a time dimension; a temporal variable has no loaded data; a
                ``groupby`` label sequence's length is not the time length; or a ``groupby``
                offset alias is asked of time coordinates that are step positions, or that
                pandas cannot read as dates.
            TypeError: ``min_count`` is not an integer.

        Examples:
            - Mean over two time steps of a per-face variable:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 2.0], [3.0, 4.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> mesh["d"].has_time
                True
                >>> reduced = mesh.selection.reduce("mean")
                >>> reduced["d"].data.tolist()
                [2.0, 3.0]
                >>> reduced["d"].has_time
                False

                ```
        """
        return self._ds._reduce_impl(
            how, skipna=skipna, q=q, groupby=groupby, min_count=min_count
        )

    @stamps_history()
    def subset(
        self,
        variable: str,
        *,
        time: int | slice | tuple[int, int] | None = None,
        bbox: tuple[float, float, float, float] | list[float] | None = None,
        crs: int | str | None = 4326,
        densify: int = 25,
    ) -> MeshDataset:
        """One variable, over the steps and the box asked for.

        The mesh form of :meth:`pyramids.netcdf.NetCDFBase.subset`. The steps are taken before
        the box, so a long series read from a file is not loaded whole.

        Args:
            variable: The data variable to keep.
            time: A step by position, which drops the time axis; a `(start, stop)` pair or a
                `slice` for a half-open range of steps; or `None` for every step.
            bbox: `(min_x, min_y, max_x, max_y)` in `crs`. A face is kept when its centre is
                in the box, as a cell is on `NetCDFBase`. `None` keeps the whole mesh.
            crs: The CRS of `bbox`. Defaults to longitude and latitude (4326). `None` means the
                mesh's own.
            densify: Points per box edge used when reprojecting the box, so its envelope covers
                the curved outline.

        Returns:
            MeshDataset: The mesh cut to the box, holding `variable` alone.

        Raises:
            KeyError: `variable` is not a variable of this mesh.
            ValueError: `time` is asked of a variable without a time axis, the box holds no
                face, `bbox` is not four numbers, or `crs` is given for a mesh that has none.

        Examples:
            - The second step over the left half of the mesh:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"h": np.array([[1.0, 2.0], [3.0, 4.0]]), "bed": np.zeros(2)},
                ...     data_locations={"h": "face", "bed": "face"},
                ... )
                >>> part = mesh.selection.subset("h", time=1, bbox=(0.0, 0.0, 0.9, 1.0), crs=None)
                >>> part.variable_names, part["h"].data.tolist()
                (['h'], [3.0])

                ```

        See Also:
            isel: Select steps or elements of every variable.
        """
        names = list(self._ds._data_variables)
        if variable not in names:
            raise KeyError(unknown_variable_message("subset", variable, names))
        others = [name for name in names if name != variable]
        result = self._ds.variables.drop_variables(others) if others else self._ds
        if time is not None:
            result = result.selection.isel(
                slice(*time) if isinstance(time, tuple) else time
            )
        if bbox is not None:
            result = result.spatial.crop(bbox=self._native_box(bbox, crs, densify))
            if result.n_face == 0:
                raise ValueError(
                    f"subset: no face has its centre in the box {tuple(bbox)}."
                )
        return result.copy() if result is self._ds else result

    def _native_box(
        self, bbox: Sequence[float], crs: Any, densify: int
    ) -> tuple[float, float, float, float]:
        """A box in the mesh CRS that covers one given in another.

        Args:
            bbox: `(min_x, min_y, max_x, max_y)` in `crs`.
            crs: The CRS of `bbox`, or `None` for the mesh's own.
            densify: Points per edge used when reprojecting.

        Returns:
            tuple: The box in the mesh CRS.

        Raises:
            ValueError: `bbox` is not four numbers, or the mesh has no CRS to reproject into.
        """
        if len(bbox) != 4:
            raise ValueError(
                f"subset: bbox needs (min_x, min_y, max_x, max_y), got {len(bbox)} value(s)."
            )
        west, south, east, north = (float(edge) for edge in bbox)
        if crs is not None:
            if self._ds.crs is None:
                raise ValueError(
                    "subset: the mesh has no CRS, so a bbox in another cannot be placed on "
                    "it. Pass crs=None to give the box in the mesh's own coordinates."
                )
            west, south, east, north = Transformer.from_crs(
                crs_from_user_input(crs), self._ds.crs, always_xy=True
            ).transform_bounds(west, south, east, north, densify_pts=densify)
        return west, south, east, north

    @stamps_history()
    def resample(
        self,
        freq: str,
        how: str = "mean",
        *,
        skipna: bool = True,
        q: float | None = None,
    ) -> MeshDataset:
        """Bin the time axis by a calendar frequency and reduce each bin.

        Sugar over `reduce(how, groupby=freq)`: the calendar-aware counterpart of
        :meth:`coarsen`. The time coordinates must be date-like, since the bins come from a pandas
        offset alias (`"1MS"`, `"YS"`, `"7D"`, …). The time dimension is kept, one step
        per non-empty bin, stamped with **pandas' own label for that bin** — which is the bin's
        start for a start-anchored alias and its end for an end-anchored one. Over steps in
        January, February and March 2020, `"MS"` labels the bins 01-01 / 02-01 / 03-01 while
        `"ME"` labels them 01-31 / 02-29 / 03-31, and `"W"` labels each week by its Sunday.

        Args:
            freq: A pandas offset alias naming the bin width.
            how: The statistic each bin is reduced with. Defaults to `"mean"`.
            skipna: Skip the declared no-data value and NaN. Defaults to True.
            q: The quantile, required when `how="quantile"`.

        Returns:
            MeshDataset: A new dataset with one time step per bin.

        Raises:
            ValueError: No variable has a time dimension, the coordinates are not date-like,
                or `how`/`q` is invalid.

        Examples:
            - Three dated steps in two months:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2]]),
                ...     data={"rain": np.array([[1.0], [3.0], [10.0]])},
                ...     data_locations={"rain": "face"},
                ... )
                >>> mesh["rain"].attributes = {
                ...     "time_values": ["2020-01-01", "2020-01-15", "2020-02-01"]
                ... }
                >>> mesh.selection.resample("1MS")["rain"].data.tolist()
                [[2.0], [10.0]]

                ```
        """
        return self.reduce(how, skipna=skipna, q=q, groupby=freq)

    @stamps_history()
    def coarsen(
        self,
        window: int,
        how: str = "mean",
        variable_name: str | None = None,
        *,
        boundary: str = "exact",
        skipna: bool = True,
        q: float | None = None,
    ) -> MeshDataset:
        """Block-aggregate the time axis into windows of ``window`` steps (#1377).

        **Not** a duplicate of :meth:`resample`. That one bins by a calendar frequency and so
        needs date-like coordinates; this bins by a **count of steps** and needs no coordinate
        at all, which makes it the only option for a mesh whose file carries no CF time units.
        Where both work, ``resample`` is the calendar-aware choice and this the positional one.

        A trailing remainder shorter than a full window is dropped, so every reported bin is a
        full one rather than a short bin that would read as a dip in the series.

        A variable with fewer steps than one window cannot be binned at all. In a sweep
        (``variable_name=None``) it is passed through untouched, so one short variable does not
        lose the whole call — the choice :meth:`convert_units` makes for a variable with no
        units. Naming such a variable explicitly raises, since that is a request rather than a
        sweep, and so does a sweep in which **no** variable could be binned: that call did
        nothing, and returning the dataset unchanged would look like success.

        Args:
            window: Steps per block, at least 1.
            how: ``"mean"`` (default), ``"sum"``, ``"min"``, ``"max"``, ``"median"`` or
                ``"std"``.
            variable_name: Variable to aggregate (default: every temporal variable).
            boundary: What to do when the axis length is not a multiple of ``window``.
                ``"exact"`` (default) refuses; ``"trim"`` drops the remainder; ``"pad"`` reports
                it as a shorter final window. Same name, default and meaning as
                :meth:`pyramids.netcdf.NetCDFBase.coarsen` -- both resolve it through the shared
                ``window_positions``. The default was effectively ``"trim"`` before #1816.
            skipna: Whether a gap inside a window is skipped. Defaults to `True`, as on
                :meth:`reduce`. With `False` a `NaN` makes the whole block `NaN`, and the declared
                no-data value counts as the number it is.
            q: The quantile for ``how="quantile"``, in ``[0, 1]``; rejected for any other
                ``how``. Defaults to ``None``, as on :meth:`reduce`.

        Returns:
            MeshDataset: A new dataset whose time axis holds one step per full block, stamped
            with each block's first coordinate value.

        Raises:
            ValueError: No variable has a time dimension, ``window`` is below 1, ``how`` is
                unknown, or the axis is shorter than one window.

        See Also:
            resample: Calendar-frequency binning, when the axis carries real dates.
            reduce: Collapse the whole axis instead of binning it.
        """
        return self._ds._coarsen_impl(
            window, how, variable_name, boundary=boundary, skipna=skipna, q=q
        )

    @stamps_history()
    def rolling(
        self,
        window: int,
        how: str = "mean",
        *,
        center: bool = False,
        min_periods: int | None = None,
        q: float | None = None,
        dim: str | None = None,
    ) -> MeshDataset:
        """Rolling-window reduction along time for every temporal variable.

        Each time step becomes a statistic of the window of steps it owns (ending at it, or
        centred on it), cut where the window runs off the axis. Gaps are skipped; a step whose
        window holds fewer than ``min_periods`` valid cells is no-data -- the variable's
        declared sentinel, or NaN when it declares none, matching the raster `rolling`. The
        time dimension keeps its length.

        Args:
            window: Steps per window.
            how: The reduction over each window (``"mean"``, ``"sum"``, ``"min"``, ``"max"``,
                ``"std"``, ``"var"``, ``"median"``, ``"quantile"``). Defaults to ``"mean"``.
            center: Centre each window on its step rather than ending at it. Defaults to False.
            min_periods: Valid cells a window needs before its step holds a value. ``None``
                means the full ``window``, matching the raster `rolling`, so a step whose
                window runs off the axis is no-data rather than a partial statistic. Defaults
                to ``None``.
            q: The quantile in ``[0, 1]``, required when ``how="quantile"`` and rejected
                otherwise. Defaults to ``None``.
            dim: The dimension to roll along. A mesh rolls along ``"time"`` only, so any
                other name is refused; ``None`` means time. Defaults to ``None``.

        Returns:
            MeshDataset: A new dataset with each temporal variable replaced by its rolling
            statistic along time; static variables are unchanged.

        Raises:
            ValueError: ``how`` is not a known reduction; ``q`` is given for a non-quantile
                ``how`` or missing for ``how="quantile"``; ``window`` is below 1;
                ``min_periods`` falls outside ``[1, window]``; ``dim`` names anything but
                ``"time"``; no variable has a time dimension; or a temporal variable has no
                loaded data.
        """
        return self._ds._rolling_impl(
            window, how, center=center, min_periods=min_periods, q=q, dim=dim
        )

    @stamps_history()
    def diff(self, n: int = 1, *, label: str = "upper") -> MeshDataset:
        """Discrete difference along time (``out[i] = x[i] - x[i-1]``), ``n`` times.

        The time dimension shortens by ``n``; a ``time_values`` coordinate, if present, keeps the
        stamps of the steps each difference is labelled with, which is what ``label`` selects.

        Args:
            n: The number of successive differences. Defaults to 1.
            label: ``"upper"`` (default) stamps each difference with the last of the ``n + 1``
                steps it spans, dropping the first ``n`` stamps; ``"lower"`` stamps it with the
                first, dropping the last ``n``. Same name, default and meaning as
                :meth:`pyramids.netcdf.NetCDFBase.diff`, which resolves it as
                ``coords[n:]`` versus ``coords[: size - n]``.

        Returns:
            MeshDataset: A new dataset with each temporal variable differenced along time
            (its time axis shorter by ``n``); static variables are unchanged.

        Raises:
            ValueError: No variable has a time dimension, a temporal variable has no loaded
                data, or ``label`` is neither ``"upper"`` nor ``"lower"``.
        """
        if label not in _DIFF_LABELS:
            raise ValueError(
                f"label must be one of {list(_DIFF_LABELS)}, got {label!r}."
            )
        self._ds._require_temporal("diff")
        new_vars: dict[str, MeshVariable] = {}
        for name, var in self._ds._data_variables.items():
            if not var.has_time:
                new_vars[name] = var
                continue
            axis = cast("int", var.time_axis_index)
            data = var.data
            if data is None:
                raise ValueError(f"Variable {name!r} has no loaded data to diff.")
            diffed = np.diff(gaps_as_nan(np.asarray(data), var.nodata), n=n, axis=axis)
            new_var = var.with_data(diffed)
            times = var.attributes.get("time_values")
            if times is not None:
                # `coords[n:]` for the later edge, `coords[: size - n]` for the earlier one --
                # the same expression `NetCDFBase.diff` uses, so the two agree by construction.
                kept = (
                    list(times[n:])
                    if label == "upper"
                    else list(times[: len(times) - n])
                )
                new_var.attributes = {**var.attributes, "time_values": kept}
            new_vars[name] = new_var
        return self._ds._rebuild(new_vars)

    def differentiate(self, variable_name: str | None = None) -> MeshDataset:
        """The derivative of every temporal variable along time (#1377).

        Honours the time coordinate's own spacing, so an unevenly spaced output interval gives
        the right rate rather than one assuming a uniform step. With a decoded datetime axis
        (issue #1381) the result is **per second**.

        Args:
            variable_name: Variable to differentiate (default: every temporal variable).

        Returns:
            MeshDataset: A new dataset of rates, the same shape as the input.

        Raises:
            ValueError: No variable has a time dimension, or the axis has fewer than two steps.

        See Also:
            integrate: The inverse operation, which consumes the axis.
        """
        self._ds._require_variable_name("differentiate", variable_name)
        self._ds._alongtime_coord("differentiate")
        return self._ds._map_alongtime(
            "differentiate",
            variable_name,
            lambda values, axis, nodata, coord: _timeseries.differentiate_axis(
                values, coord, axis, nodata
            ),
        )

    def integrate(self, variable_name: str | None = None) -> MeshDataset:
        """The definite integral of every temporal variable along time (#1377).

        The integral **consumes** the time axis, so the result is static — one value per
        element, as :meth:`reduce` produces. With a decoded datetime axis the units are
        value-seconds.

        Args:
            variable_name: Variable to integrate (default: every temporal variable).

        Returns:
            MeshDataset: A new dataset whose temporal variables are now static totals.

        Raises:
            ValueError: No variable has a time dimension, or the axis has fewer than two steps.

        See Also:
            cumulative_integrate: The running integral, which keeps the axis.
            differentiate: The inverse operation.
        """
        return self._ds._integrate_impl(variable_name)

    def cumulative_integrate(self, variable_name: str | None = None) -> MeshDataset:
        """The running integral of every temporal variable along time (#1377).

        Keeps the time axis, unlike :meth:`integrate`. The first step is ``0`` — nothing has
        accumulated yet.

        Args:
            variable_name: Variable to integrate (default: every temporal variable).

        Returns:
            MeshDataset: A new dataset of running integrals, the same shape as the input.

        Raises:
            ValueError: No variable has a time dimension, or the axis has fewer than two steps.

        See Also:
            integrate: The definite integral, which consumes the axis.
        """
        self._ds._require_variable_name("cumulative_integrate", variable_name)
        self._ds._alongtime_coord("cumulative_integrate")
        return self._ds._map_alongtime(
            "cumulative_integrate",
            variable_name,
            lambda values, axis, nodata, coord: _timeseries.cumulative_integrate_axis(
                values, coord, axis, nodata
            ),
        )

    @stamps_history()
    def cumsum(self, *, skipna: bool = True) -> MeshDataset:
        """Cumulative sum along time for every temporal variable.

        Args:
            skipna: Leave gaps out of the search/accumulation (default), or let a gap
                propagate -- `skipna=False` makes a gap poison the rest of a cumulative
                result and win an extremum search, which is what the same-named option
                does on this member's `NetCDFBase` twin.

        Returns:
            MeshDataset: A new dataset in which each temporal variable holds the running
            sum of its steps along the time axis; static variables are unchanged.

        Note:
            Gaps are skipped, matching the datacube `NetCDFBase.cumsum`: a gap adds nothing and holds
            the total so far, while a step before the first valid cell is itself a gap -- stored as
            the variable's declared no-data sentinel, or NaN when it declares none.

        Raises:
            ValueError: No variable has a time dimension, or a temporal variable has no
                loaded data.

        Examples:
            - Running sum over three time steps of a per-face variable:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> mesh.selection.cumsum()["d"].data.tolist()
                [[1.0, 2.0], [4.0, 6.0], [9.0, 12.0]]

                ```
            - A gap holds the running total by default, and poisons it when asked to:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 1.0], [np.nan, 2.0], [3.0, 3.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> np.asarray(mesh.selection.cumsum()["d"].data)[:, 0].tolist()
                [1.0, 1.0, 4.0]
                >>> np.asarray(
                ...     mesh.selection.cumsum(skipna=False)["d"].data
                ... )[:, 0].tolist()
                [1.0, nan, nan]

                ```
        """
        return self._ds._transform_time(
            "cumsum",
            lambda d, axis: _cumulative_skipna(d, axis, np.nancumsum, skipna),
            restore_sentinel=skipna,
            blank_gaps=skipna,
        )

    @stamps_history()
    def cumprod(self, *, skipna: bool = True) -> MeshDataset:
        """Cumulative product along time for every temporal variable.

        Args:
            skipna: Leave gaps out of the search/accumulation (default), or let a gap
                propagate -- `skipna=False` makes a gap poison the rest of a cumulative
                result and win an extremum search, which is what the same-named option
                does on this member's `NetCDFBase` twin.

        Returns:
            MeshDataset: A new dataset in which each temporal variable holds the running
            product of its steps along the time axis; static variables are unchanged.

        Note:
            Gaps are skipped like `cumsum`, matching the datacube `NetCDFBase.cumprod`: a gap multiplies
            by nothing and holds the product so far, and a step before the first valid cell is a gap
            stored as the declared no-data sentinel (or NaN when none is declared).

        Raises:
            ValueError: No variable has a time dimension, or a temporal variable has no
                loaded data.
        """
        return self._ds._transform_time(
            "cumprod",
            lambda d, axis: _cumulative_skipna(d, axis, np.nancumprod, skipna),
            restore_sentinel=skipna,
            blank_gaps=skipna,
        )

    def argmax(self, *, skipna: bool = True) -> MeshDataset:
        """The time-step position of each element's maximum.

        Args:
            skipna: Leave gaps out of the search/accumulation (default), or let a gap
                propagate -- `skipna=False` makes a gap poison the rest of a cumulative
                result and win an extremum search, which is what the same-named option
                does on this member's `NetCDFBase` twin.

        Returns:
            MeshDataset: Static ``int64`` variables holding the step index of the maximum,
            declaring ``-1`` for an element with no valid step.

        Raises:
            ValueError: No variable has a time dimension.
        """
        return self._ds._extremum_along_time(
            "argmax", largest=True, as_coordinate=False, skipna=skipna
        )

    def argmin(self, *, skipna: bool = True) -> MeshDataset:
        """The time-step position of each element's minimum.

        Args:
            skipna: Leave gaps out of the search/accumulation (default), or let a gap
                propagate -- `skipna=False` makes a gap poison the rest of a cumulative
                result and win an extremum search, which is what the same-named option
                does on this member's `NetCDFBase` twin.

        Returns:
            MeshDataset: Static ``int64`` variables holding the step index of the minimum,
            declaring ``-1`` for an element with no valid step.

        Raises:
            ValueError: No variable has a time dimension.
        """
        return self._ds._extremum_along_time(
            "argmin", largest=False, as_coordinate=False, skipna=skipna
        )

    def idxmax(self, *, skipna: bool = True) -> MeshDataset:
        """The time **coordinate** of each element's maximum.

        Args:
            skipna: Leave gaps out of the search/accumulation (default), or let a gap
                propagate -- `skipna=False` makes a gap poison the rest of a cumulative
                result and win an extremum search, which is what the same-named option
                does on this member's `NetCDFBase` twin.

        Returns:
            MeshDataset: Static ``float64`` variables holding the time coordinate of the
            maximum, NaN where an element has no valid step.

        Raises:
            ValueError: No variable has a time dimension, or the time coordinates are
                date-like rather than numeric (use `argmin` / `argmax` for the step
                position instead).
        """
        return self._ds._extremum_along_time(
            "idxmax", largest=True, as_coordinate=True, skipna=skipna
        )

    def idxmin(self, *, skipna: bool = True) -> MeshDataset:
        """The time **coordinate** of each element's minimum.

        Where :meth:`argmin` answers a step position, this answers the value of the time
        coordinate at that step, so it needs numeric time coordinates.

        Args:
            skipna: Leave gaps out of the search/accumulation (default), or let a gap
                propagate -- `skipna=False` makes a gap poison the rest of a cumulative
                result and win an extremum search, which is what the same-named option
                does on this member's `NetCDFBase` twin.

        Returns:
            MeshDataset: Static ``float64`` variables holding the time coordinate of the
            minimum, NaN where an element has no valid step.

        Raises:
            ValueError: No variable has a time dimension, or the time coordinates are
                date-like rather than numeric (use `argmin` / `argmax` for the step
                position instead).
        """
        return self._ds._extremum_along_time(
            "idxmin", largest=False, as_coordinate=True, skipna=skipna
        )

    @stamps_history()
    def dropna(
        self, how: str = "any", thresh: int | None = None, *, dim: str | None = None
    ) -> MeshDataset:
        """Drop time steps that do not hold enough valid cells.

        A step is kept only when **every** temporal variable meets the threshold at that
        step, so the variables stay time-aligned. ``how="any"`` requires every cell of a
        variable to be valid (a single gap drops the step); ``how="all"`` requires at least
        one; ``thresh`` overrides ``how`` with an explicit valid-cell count per variable.

        Args:
            how: ``"any"`` or ``"all"``. Defaults to ``"any"``.
            thresh: Explicit minimum valid-cell count per variable, overriding ``how``.
            dim: The dimension to drop along. A mesh drops along ``"time"`` only, so any other
                name is refused; ``None`` means time. Defaults to ``None``.

        Returns:
            MeshDataset: A new dataset with the surviving steps.

        Raises:
            ValueError: ``how`` is neither ``"any"`` nor ``"all"``; ``dim`` names anything but
                ``"time"``; no variable has a time dimension; a temporal variable has no
                loaded data; or the threshold would drop **every** step, which would leave a
                temporal dataset with no steps for anything downstream to read.
        """
        if how not in ("any", "all"):
            raise ValueError(f"dropna how must be 'any' or 'all', got {how!r}.")
        self._ds._check_time_dim("dropna", dim)
        temporal = self._ds._require_temporal("dropna")
        length = self._ds._time_length("dropna")
        keep = np.ones(length, dtype=bool)
        for name in temporal:
            var = self._ds._data_variables[name]
            axis = cast("int", var.time_axis_index)
            data = var.data
            if data is None:
                raise ValueError(f"Variable {name!r} has no loaded data to dropna.")
            moved = np.moveaxis(gaps_as_nan(np.asarray(data), var.nodata), axis, 0)
            flat = moved.reshape(moved.shape[0], -1)
            per_step_valid = np.sum(~np.isnan(flat), axis=1)
            needed = flat.shape[1] if how == "any" else 1
            if thresh is not None:
                needed = thresh
            keep &= per_step_valid >= needed
        if not keep.any():
            # Returning a zero-length time axis would leave a "temporal" dataset with no
            # steps, which nothing downstream can read; the raster dropna refuses too.
            raise ValueError(
                f"dropna(how={how!r}, thresh={thresh!r}) would drop every one of the "
                f"{length} time step(s); nothing would be left."
            )
        return self._ds._select_steps(np.flatnonzero(keep))

    @stamps_history()
    def ffill(self, *, limit: int | None = None, dim: str | None = None) -> MeshDataset:
        """Forward-fill gaps along time from the last valid step.

        Args:
            limit: Maximum consecutive gaps one valid step may fill, or ``None`` for no limit.
            dim: The dimension to fill along. A mesh fills along ``"time"`` only, so any other
                name is refused; ``None`` means time. Defaults to ``None``.

        Returns:
            MeshDataset: A new dataset with each temporal variable's gaps carried forward
            from the previous valid step; static variables are unchanged.

        Note:
            A gap with no earlier valid step to carry (a leading gap) holds the variable's declared
            no-data sentinel, or NaN when it declares none -- matching the datacube `NetCDFBase.ffill`.

        Raises:
            ValueError: ``dim`` names anything but ``"time"``, no variable has a time
                dimension, or a temporal variable has no loaded data.
        """
        self._ds._check_time_dim("ffill", dim)
        return self._ds._transform_time(
            "ffill",
            lambda d, axis: pushed(d, axis, limit, False),
            restore_sentinel=True,
        )

    @stamps_history()
    def bfill(self, *, limit: int | None = None, dim: str | None = None) -> MeshDataset:
        """Back-fill gaps along time from the next valid step.

        Args:
            limit: Maximum consecutive gaps one valid step may fill, or ``None`` for no limit.
            dim: The dimension to fill along. A mesh fills along ``"time"`` only, so any other
                name is refused; ``None`` means time. Defaults to ``None``.

        Returns:
            MeshDataset: A new dataset with each temporal variable's gaps carried backward
            from the next valid step; static variables are unchanged.

        Note:
            A gap with no later valid step to carry (a trailing gap) holds the variable's declared
            no-data sentinel, or NaN when it declares none -- matching the datacube `NetCDFBase.bfill`.

        Raises:
            ValueError: ``dim`` names anything but ``"time"``, no variable has a time
                dimension, or a temporal variable has no loaded data.
        """
        self._ds._check_time_dim("bfill", dim)
        return self._ds._transform_time(
            "bfill",
            lambda d, axis: pushed(d, axis, limit, True),
            restore_sentinel=True,
        )

    @stamps_history()
    def interpolate_na(
        self,
        *,
        method: str = "linear",
        limit: int | None = None,
        use_coordinate: bool = True,
        dim: str | None = None,
    ) -> MeshDataset:
        """Fill each interior time gap by interpolating between the steps on either side.

        Distance is measured along the time coordinate by default, so unevenly spaced steps
        weight their neighbours accordingly; pass ``use_coordinate=False`` to measure by step
        position instead. A leading or trailing gap has only one neighbour and is left alone.

        Args:
            method: One of ``"linear"`` (distance-weighted), ``"nearest"``, or the scipy spline
                kinds ``"slinear"`` / ``"quadratic"`` / ``"cubic"`` (each falling back to linear on
                a variable with too few valid steps). Defaults to ``"linear"``.
            limit: Maximum consecutive gaps a run may fill, or ``None`` for no limit.
            use_coordinate: Measure distance along the time coordinate rather than by step
                position. With time values ``[0, 1, 10]`` and a gap at the middle step, the
                coordinate reading fills ``1.0`` and the positional reading ``5.0``. Date-like
                coordinates count as distances too (converted to nanoseconds), so unevenly
                spaced dates weight their neighbours; a coordinate with no measurable spacing
                (plain labels) falls back to step positions. Defaults to ``True``.
            dim: The dimension to interpolate along. A mesh interpolates along ``"time"``
                only, so any other name is refused; ``None`` means time. Defaults to ``None``.

        Returns:
            MeshDataset: A new dataset with each temporal variable's interior gaps
            interpolated along time; static variables are unchanged.

        Raises:
            ValueError: ``method`` is not one of the accepted interpolations; no variable has a
                time dimension; or a temporal variable has no loaded data.
        """
        if method not in INTERP_METHODS:
            # Validate up front, before the time check, so a bogus method is reported as such
            # even on a mesh with no temporal variable — matching the raster interpolate_na.
            raise ValueError(
                f"interpolate_na() takes method="
                f"{' or '.join(repr(one) for one in INTERP_METHODS)}, got {method!r}."
            )

        self._ds._check_time_dim("interpolate_na", dim)
        stamps = self._ds.time_stamp if use_coordinate else None
        axis_values = None
        if stamps is not None:
            axis_values = _axis_distances(stamps)

        def _fill(data: np.ndarray, axis: int) -> np.ndarray:
            size = data.shape[axis]
            if axis_values is not None and axis_values.shape[0] == size:
                positions = axis_values
            else:
                positions = np.arange(size, dtype="float64")
            return np.asarray(interpolated(data, axis, positions, method, limit))

        return self._ds._transform_time("interpolate_na", _fill)

    @stamps_history()
    def shift(self, periods: int = 1, *, fill_value: Any = None) -> MeshDataset:
        """Shift each temporal variable ``periods`` steps along time, filling the vacated steps.

        Args:
            periods: Steps to shift; negative shifts towards the start. Defaults to 1.
            fill_value: What goes into the steps the shift vacates. ``None`` (the default) fills
                with NaN, which is what this always did and what
                :meth:`pyramids.netcdf.NetCDFBase.shift` means by its own ``fill_value=None``.

        Returns:
            MeshDataset: A new dataset with each temporal variable shifted along time, the
            vacated steps filled with NaN; static variables are unchanged.

        Raises:
            ValueError: No variable has a time dimension, or a temporal variable has no
                loaded data.
        """
        # Validate with the TWIN's own checker rather than a copy: `True` is a `Real` equal to
        # 1, so an unvalidated bool silently filled with 1.0 where `NetCDFBase.shift` refuses it
        # by name (round 1: M2).
        _check_fill_value(fill_value)
        fill = np.nan if fill_value is None else fill_value
        return self._ds._transform_time(
            "shift",
            lambda d, axis: shifted(d, axis, periods, fill),
            # Move a per-step mask with the snapshots (time on axis 0). A vacated step is
            # inactive only when it holds NaN -- which was unconditionally true when `shift`
            # always filled with NaN (the premise of the earlier comment here), and is false
            # once `fill_value` supplies a real number the caller chose. Marking such a step
            # inactive would hide the fill it was asked for (round 1: M3).
            active_fn=lambda m: shifted(m, 0, periods, fill_value is not None),
        )

    def sortby(self, *, ascending: bool = True) -> MeshDataset:
        """Sort the time steps by their coordinate value (stable).

        Args:
            ascending: Sort the time axis ascending (default) or descending. Matches
                :meth:`pyramids.netcdf.NetCDFBase.sortby`; the descending order is the
                stable ascending one reversed, so ties keep a deterministic order and
                date-like stamps need no negation.

        Examples:
            - Ascending by default, descending on request:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> v = mesh.variables["d"]
                >>> v.attributes = {**v.attributes, "time_values": [12.0, 0.0, 6.0]}
                >>> mesh.selection.sortby()["d"].attributes["time_values"]
                [0.0, 6.0, 12.0]
                >>> mesh.selection.sortby(ascending=False)["d"].attributes["time_values"]
                [12.0, 6.0, 0.0]

                ```

        Returns:
            MeshDataset: A new dataset with steps ordered by time coordinate --
            ascending by default, descending when ``ascending=False``.

        Raises:
            ValueError: No variable has a time dimension.
        """
        coords = self._ds._time_coords("sortby")
        order = np.argsort(np.asarray(coords), kind="stable")
        if not ascending:
            # Reverse the stable ascending order rather than sorting by a negated key: negation
            # is undefined for the date-like stamps this axis can carry, and reversing keeps the
            # tie order deterministic.
            order = order[::-1]
        return self._ds._select_steps(order)

    def squeeze(self) -> MeshDataset:
        """Drop the time dimension when it has length 1; otherwise return unchanged.

        Mirrors :meth:`pyramids.netcdf.NetCDFBase.squeeze` for the time axis: a single-step
        temporal variable becomes static, a multi-step one is left alone.

        Returns:
            MeshDataset: A new dataset with single-step temporal variables collapsed to
            static, or ``self`` when there is nothing to squeeze.

        Raises:
            ValueError: A single-step temporal variable has no loaded data.
        """
        return self._ds._squeeze_impl()

    def head(self, n: int = 5) -> MeshDataset:
        """Keep the first ``n`` time steps (fewer if the axis is shorter).

        Args:
            n: Number of leading steps to keep. Defaults to 5.

        Returns:
            MeshDataset: A new dataset trimmed to the first ``n`` steps.

        Raises:
            ValueError: No variable has a time dimension.
        """
        length = self._ds._time_length("head")
        return self._ds._select_steps(np.arange(min(n, length)))

    def tail(self, n: int = 5) -> MeshDataset:
        """Keep the last ``n`` time steps (fewer if the axis is shorter).

        Args:
            n: Number of trailing steps to keep. Defaults to 5.

        Returns:
            MeshDataset: A new dataset trimmed to the last ``n`` steps.

        Raises:
            ValueError: No variable has a time dimension.
        """
        length = self._ds._time_length("tail")
        return self._ds._select_steps(np.arange(max(length - n, 0), length))

    def thin(self, step: int) -> MeshDataset:
        """Keep every ``step``-th time step.

        Args:
            step: Stride; must be >= 1.

        Returns:
            MeshDataset: A new dataset keeping every ``step``-th step.

        Raises:
            ValueError: ``step`` is less than 1, or no variable is temporal.
        """
        if step < 1:
            raise ValueError(f"thin step must be >= 1, got {step}.")
        length = self._ds._time_length("thin")
        return self._ds._select_steps(np.arange(0, length, step))

    def weighted(
        self,
        variable_name: str,
        *,
        how: str = "mean",
        time_index: int = 0,
        skipna: bool = True,
        q: float | None = None,
    ) -> float:
        """Area-weighted statistic of a face variable over the mesh.

        An irregular mesh has faces of different sizes, so the meaningful aggregate weights
        each face by its area. Delegates to the shared
        :func:`pyramids.base._reductions.weighted_statistic` with :attr:`Mesh2d.face_areas`
        as the weights — the same kernel the raster ``weighted`` reduction uses.

        Args:
            variable_name: Name of a **face-located** data variable.
            how: One of ``"mean"``, ``"sum"``, ``"sum_of_weights"``, ``"std"``, ``"var"``,
                ``"quantile"`` (which needs ``q``). Defaults to ``"mean"``.
            time_index: Step for a temporal variable. Defaults to 0.
            skipna: Whether the declared no-data value counts as a gap (the default). With
                `False` it is weighted as the number it is. A `NaN` is left out either way, as
                on `NetCDFBase.weighted`.
            q: The quantile in ``[0, 1]`` when ``how="quantile"`` (the area-weighted quantile
                uses the Hazen convention and does not match ``reduce(how="quantile")``); must be
                ``None`` otherwise.

        Returns:
            float: The area-weighted statistic over all faces.

        Raises:
            ValueError: ``how`` is not one of ``WEIGHTED_HOWS``; the variable is not
                face-located; or its length does not match the number of faces.

        Examples:
            - Area-weighted mean: the larger face (area 4, value 10) outweighs the
              smaller (area 2, value 20), pulling the mean below the unweighted 15.0:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 4.0, 4.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 2.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"v": np.array([10.0, 20.0])},
                ... )
                >>> round(mesh.selection.weighted("v"), 3)
                13.333

                ```
            - The area-weighted quantile clamps to the data range at the extremes:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 4.0, 4.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 2.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"v": np.array([10.0, 20.0])},
                ... )
                >>> mesh.selection.weighted("v", how="quantile", q=0.0)
                10.0
                >>> mesh.selection.weighted("v", how="quantile", q=1.0)
                20.0

                ```
            - A no-data value is left out, or weighted as a number on request:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"rain": np.array([10.0, -1.0])},
                ... )
                >>> mesh["rain"].nodata = -1.0
                >>> mesh.selection.weighted("rain")
                10.0
                >>> mesh.selection.weighted("rain", skipna=False)
                4.5

                ```
        """
        # Area weights come from face areas; a 1D mesh has no faces (#1652).
        self._ds._require_mesh2d("area-weighted statistics (weighted)")
        if how not in WEIGHTED_HOWS:
            # Validate up front, mirroring the raster weighted path: the kernel's catch-all
            # else-branch would otherwise return the standard deviation for any unsupported
            # `how`, a silent wrong answer.
            raise ValueError(
                f"weighted: how must be one of {sorted(WEIGHTED_HOWS)}, got {how!r}."
            )
        if how == "quantile":
            if q is None or isinstance(q, bool) or not 0.0 <= float(q) <= 1.0:
                raise ValueError(
                    f"weighted(how='quantile') needs q in [0, 1], got {q!r}."
                )
        elif q is not None:
            raise ValueError(
                f"weighted(q=...) is only valid with how='quantile', not {how!r}."
            )
        var, arr = self._ds._element_values(
            variable_name, time_index=time_index, skipna=skipna
        )
        if var.location != "face":
            raise ValueError(
                "area-weighted statistics need a face-located variable; "
                f"{variable_name!r} is on {var.location!r}."
            )
        areas = self._ds._mesh.face_areas
        if arr.shape[-1] != areas.shape[0]:
            raise ValueError(
                f"variable {variable_name!r} has {arr.shape[-1]} face value(s) but the "
                f"mesh has {areas.shape[0]} face(s)."
            )
        # `skipna` was settled when the values were read, so `ndv=None` leaves the kernel only
        # the NaN to skip. It keeps the single face axis as length 1, squeezed off here.
        result = weighted_statistic(arr, areas, (0,), how, None, True, q)
        return float(np.asarray(result).ravel()[0])

    def polyfit(self, deg: int, variable_name: str | None = None) -> MeshDataset:
        """Fit a polynomial per element along time, returning its coefficients (#1377).

        The mesh counterpart of the raster ``polyfit``, and what produces a **trend map**: a
        degree-1 fit per face gives the slope of that face's series.

        The time axis is replaced by a ``coefficient`` axis of length ``deg + 1``, highest
        power first — the order :func:`numpy.polyfit` returns. The result is therefore no
        longer a time series, so it is marked static.

        Args:
            deg: Polynomial degree.
            variable_name: Variable to fit (default: every temporal variable).

        Returns:
            MeshDataset: A new dataset whose variables carry the fitted coefficients.

        Raises:
            ValueError: No variable has a time dimension, ``deg`` is negative, or the axis is
                too short for the degree.

        See Also:
            curvefit: Fit an arbitrary model instead of a polynomial.
            differentiate: The instantaneous rate rather than a fitted trend.
        """
        self._ds._require_variable_name("polyfit", variable_name)
        self._ds._alongtime_coord("polyfit")
        return self._ds._fit_alongtime(
            variable_name,
            lambda values, axis, nodata, coord: _timeseries.polyfit_axis(
                values, coord, deg, axis, nodata
            ),
            "coefficient",
        )

    def curvefit(
        self,
        func: Any,
        p0: Any = None,
        variable_name: str | None = None,
        *,
        bounds: Any = None,
        full: bool = False,
    ) -> MeshDataset:
        """Fit an arbitrary model per element along time (#1377).

        The general form of :meth:`polyfit`. Each element is fitted in turn, since there is no
        closed form; an element whose fit does not converge yields ``NaN`` parameters rather
        than failing the whole call, so one bad face does not lose the other thousands.

        Not every failed fit is a `NaN`. The solver can give up without saying so and hand `p0`
        back, which looks like a result. `full=True` adds the sum of the squared residuals, which
        is far larger there than for a fit that worked.

        Args:
            func: The model ``f(x, *params)``. ``x`` is the time coordinate as seconds elapsed
                from the first stamp when the axis carries datetimes.
            p0: Initial parameter guess. Without one the parameter count is read from ``func``'s
                signature.
            variable_name: Variable to fit (default: every temporal variable).
            bounds: `(lower, upper)` limits for the parameters, each a number or one entry per
                parameter, with `np.inf` for no limit. `None` (the default) leaves them free.
            full: Put the sum of the squared residuals first on the `parameter` axis, before the
                parameters.

        Returns:
            MeshDataset: A new dataset whose variables carry the fitted parameters along a
            ``parameter`` axis, one entry longer with `full`.

        Raises:
            TypeError: `bounds` is not a pair.
            ValueError: No variable has a time dimension; a lower bound is not below its upper
                one; `p0` lies outside `bounds`; or a side of `bounds` holds another number of
                entries than there are parameters.

        Examples:
            - A rate kept at 0 or above, with the residual first:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"h": np.array([[1.0, 5.0], [3.0, 1.0], [5.0, 4.0], [7.0, 2.0]])},
                ... )
                >>> fit = mesh.selection.curvefit(
                ...     lambda x, rate, start: rate * x + start,
                ...     [1.0, 1.0],
                ...     bounds=([0.0, -10.0], [10.0, 10.0]),
                ...     full=True,
                ... )
                >>> residual, rate, start = fit["h"].data.round(3)
                >>> residual.tolist(), rate.tolist()
                ([0.0, 10.0], [2.0, 0.0])

                ```

        See Also:
            polyfit: The closed-form polynomial case, much faster.
        """
        self._ds._require_variable_name("curvefit", variable_name)
        self._ds._alongtime_coord("curvefit")
        return self._ds._fit_alongtime(
            variable_name,
            lambda values, axis, nodata, coord: _timeseries.curvefit_axis(
                values, coord, func, p0, axis, nodata, bounds=bounds, full=full
            ),
            "parameter",
        )

    @stamps_history()
    def rank(
        self, variable_name: str | None = None, *, pct: bool = False
    ) -> MeshDataset:
        """Rank each element's values along time, ties averaged (#1377).

        Per face this is an **exceedance map**: where does each step sit among all the steps at
        that face. Needs no date coordinate, so it works on a positional axis too.

        The declared sentinel and ``NaN`` are excluded rather than ranked, as the cube's
        ``rank`` excludes them — ranking a ``-9999`` as the smallest value would shift every
        real rank by one.

        Args:
            variable_name: Variable to rank (default: every temporal variable).
            pct: Report each rank as a fraction of that element's usable values rather than a
                count, so its largest usable value is ``1.0``.

        Returns:
            MeshDataset: A new dataset of ranks, the same shape as the input, counting from 1
            (or in ``(0, 1]`` with ``pct=True``), with ``NaN`` where the value was missing.

        Raises:
            ValueError: No variable has a time dimension.

        See Also:
            idxmax: The step at which each element peaks.
        """
        self._ds._require_variable_name("rank", variable_name)
        self._ds._require_temporal("rank")
        return self._ds._map_alongtime(
            "rank",
            variable_name,
            lambda values, axis, nodata, _coord: _timeseries.rank_axis(
                values, axis, nodata, pct
            ),
        )

    def mann_kendall(
        self, variable_name: str | None = None, *, alpha: float = 0.05
    ) -> MeshDataset:
        """Mann-Kendall trend test with Sen's slope per element along time (#1712).

        The mesh counterpart of :meth:`NetCDFBase.mann_kendall <pyramids.netcdf.NetCDFBase.mann_kendall>`
        and :meth:`DatasetCollection.mann_kendall
        <pyramids.dataset.DatasetCollection.mann_kendall>`, over the same ``base/_timeseries``
        kernels. The time axis is replaced by a ``statistic`` axis of length 4, in the order
        ``tau, p_value, direction, sens_slope`` — the same band order the raster and collection
        results use — so the result is static and the time coordinate is dropped with it.

        Gaps (the declared sentinel and ``NaN``) are excluded per element; an element with fewer
        than four valid steps is all-``NaN``.

        Args:
            variable_name: Variable to test (default: every temporal variable).
            alpha: Two-sided significance level deciding the ``direction`` band (-1 / 0 / +1).

        Returns:
            MeshDataset: A new dataset whose variables carry the four statistics along a
            ``statistic`` axis.

        Raises:
            ValueError: No variable has a time dimension.

        See Also:
            polyfit: A least-squares trend rather than the non-parametric test.
        """
        self._ds._require_variable_name("mann_kendall", variable_name)
        self._ds._alongtime_coord("mann_kendall")

        def _kernel(values: Any, axis: int, nodata: Any, coord: Any) -> Any:
            # `mann_kendall_axis` returns one array with the length-4 stat axis AT `axis`, not a
            # 4-tuple — take the wanted bands along `axis` rather than iterating the leading one
            # (correct only when `axis == 0`). S (band 2) is replaced by the Theil-Sen slope.
            mk = _timeseries.mann_kendall_axis(
                values, axis=axis, nodata=nodata, alpha=alpha
            )
            tau = np.take(mk, 0, axis=axis)
            p_value = np.take(mk, 1, axis=axis)
            direction = np.take(mk, 3, axis=axis)
            sens = _timeseries.theil_sen_axis(values, coord, axis=axis, nodata=nodata)
            return np.stack([tau, p_value, direction, sens], axis=axis)

        return self._ds._fit_alongtime(variable_name, _kernel, "statistic")

    def harmonic(
        self,
        variable_name: str | None = None,
        *,
        n_harmonics: int = 2,
        period: float = 365.25,
    ) -> MeshDataset:
        """Harmonic (seasonal) decomposition per element along time (#1712).

        The mesh counterpart of :meth:`NetCDFBase.harmonic <pyramids.netcdf.NetCDFBase.harmonic>` and
        :meth:`DatasetCollection.harmonic <pyramids.dataset.DatasetCollection.harmonic>`, over
        the same kernel. The time axis is replaced by a ``harmonic`` axis of length
        ``2 * n_harmonics + 1``, in the order ``amp_1, phase_1, …, amp_K, phase_K,
        resid_sigma``, so the result is static.

        ``period`` is read in **days** — a decoded datetime axis is measured in days elapsed from
        the first stamp, so ``period=365.25`` is the annual cycle, agreeing with the
        ``DatasetCollection`` and ``NetCDFBase`` siblings (a positional / numeric axis is taken in its
        own units, where ``period`` is a step count).

        Args:
            variable_name: Variable to decompose (default: every temporal variable).
            n_harmonics: Number of harmonics K (>= 1).
            period: The fundamental period in days (``365.25`` = an annual cycle) for a datetime
                axis, or in the axis's own units for a positional one.

        Returns:
            MeshDataset: A new dataset whose variables carry the ``2 * n_harmonics + 1`` bands
            along a ``harmonic`` axis.

        Raises:
            ValueError: No variable has a time dimension.
        """
        self._ds._require_variable_name("harmonic", variable_name)
        self._ds._alongtime_coord("harmonic")
        return self._ds._fit_alongtime(
            variable_name,
            lambda values, axis, nodata, coord: _timeseries.harmonic_axis(
                values,
                coord,
                axis=axis,
                n_harmonics=n_harmonics,
                period=period,
                nodata=nodata,
            ),
            "harmonic",
        )

    @stamps_history()
    def anomaly(
        self,
        variable_name: str | None = None,
        *,
        climatology: str = "month",
        z: bool = True,
    ) -> MeshDataset:
        """Per-element departure from a per-calendar-group climatology (#1712).

        The mesh counterpart of :meth:`NetCDFBase.anomaly <pyramids.netcdf.NetCDFBase.anomaly>` and
        :meth:`DatasetCollection.anomaly <pyramids.dataset.DatasetCollection.anomaly>`, over the
        same kernel. Keeps the time axis: each step becomes its anomaly (or z-score) against the
        normal for its calendar group. The grouping reads each variable's decoded time stamps,
        so a model calendar groups day-of-year correctly.

        Gaps stay gaps; under ``z=True`` a calendar group with fewer than two valid samples, or
        zero spread, yields ``NaN`` for its steps.

        Args:
            variable_name: Variable to de-seasonalise (default: every temporal variable).
            climatology: ``"month"`` (group by calendar month) or ``"doy"`` (day-of-year).
            z: Standardise by each group's standard deviation (a z-score) when ``True``;
                otherwise the plain anomaly ``x - mu``.

        Returns:
            MeshDataset: A new dataset of the same shape, each step the anomaly of the input
            step.

        Raises:
            ValueError: No variable has a time dimension, or ``climatology`` is neither
                ``"month"`` nor ``"doy"``.
        """
        self._ds._require_variable_name("anomaly", variable_name)
        self._ds._alongtime_coord("anomaly")
        return self._ds._map_alongtime(
            "anomaly",
            variable_name,
            lambda values, axis, nodata, coord: _timeseries.anomaly_axis(
                values,
                coord,
                axis=axis,
                climatology=climatology,
                z=z,
                nodata=nodata,
            ),
        )

    def convert_calendar(self, calendar: str, *, align_on: str = "date") -> MeshDataset:
        """Restamp the time axis onto another CF calendar (issue #1381).

        The mesh counterpart of :meth:`NetCDFBase.convert_calendar`, and what lets a mesh run on a
        model calendar be compared or :meth:`concat`-enated with one on another.

        **Only the time coordinate changes.** No value is touched and nothing is interpolated:
        each step keeps its values and is given the stamp its date has in the target calendar.
        A date the target has no day for is **dropped, and its step with it** — 29 February
        moving to ``noleap``, 31 December moving to ``360_day`` — so the axis gets shorter.
        :meth:`interp_calendar` is the lossless counterpart.

        Args:
            calendar: The target CF calendar — ``"standard"`` / ``"gregorian"``,
                ``"proleptic_gregorian"``, ``"noleap"`` / ``"365_day"``, ``"all_leap"`` /
                ``"366_day"``, ``"360_day"`` or ``"julian"``.
            align_on: ``"date"`` (default) keeps the calendar date and drops what the target
                lacks. ``"year"`` keeps the *position in the year* instead, which is what a
                ``360_day`` axis of model bookkeeping wants; it loses less, but is not lossless
                either — when the target year is shorter two source days can land on one target
                day, and the duplicates are dropped to keep the axis strictly monotonic.

        Returns:
            MeshDataset: A new dataset whose time axis is restamped onto ``calendar``, carrying
            that calendar and the original units. An axis in nanoseconds comes back in
            microseconds, the finest ``cftime`` counts in.

        Raises:
            ValueError: The axis carries no CF time units; ``calendar`` is not one ``cftime``
                knows; ``align_on`` is neither ``"date"`` nor ``"year"``; or every step would be
                dropped, which would leave nothing to return.

        See Also:
            interp_calendar: Keeps every step by interpolating instead of dropping.
        """
        return self._ds._convert_calendar_impl(calendar, align_on=align_on)

    def interp_calendar(self, target: MeshDataset) -> MeshDataset:
        """Interpolate the values onto another dataset's stamps, across calendars (#1381).

        :meth:`convert_calendar`'s lossless counterpart. Where that one restamps the steps it
        has and drops the dates the target calendar lacks, this one **interpolates the values**
        onto the target's own stamps, so no step is lost and the two line up exactly — which is
        what :meth:`concat` or an operator between two runs needs.

        Both axes are put on a common **decimal-year** scale — the year plus the fraction of it
        elapsed — which means the same thing in every calendar: a 360-day and a 365-day year
        both run from ``Y.0`` to ``Y+1.0``.

        Args:
            target: The dataset whose stamps, units and calendar the result takes. Must sit on
                the same topology.

        Returns:
            MeshDataset: A new dataset on ``target``'s stamps, carrying its units and calendar.

        Raises:
            AlignmentError: ``target`` sits on a different mesh.
            ValueError: Either side carries no CF time units; this side has fewer than two steps
                to interpolate between; or the two spans do not overlap at all, so every step
                would come back a gap.

        Note:
            A target stamp inside this dataset's span interpolates; one outside it is a **gap**,
            not an extrapolation. A partly overlapping target therefore comes back partly
            masked, and one that does not overlap at all is refused rather than answered as a
            fully-masked dataset.

        See Also:
            convert_calendar: Restamps without interpolating, dropping absent dates.
        """
        return self._ds._interp_calendar_impl(target)

    def interp_like(self, other: MeshDataset, method: str = "linear") -> MeshDataset:
        """Interpolate onto another dataset's time stamps (#1377).

        What lines two runs up on a common axis before :meth:`concat` or an operator. Linear by
        default -- ``method`` selects the kind -- and deliberately **not** extrapolating
        whichever kind is chosen: a target stamp outside this dataset's span comes back as a gap
        (NaN), which is the contract the raster ``interp`` already has.

        Args:
            other: The dataset whose time coordinate supplies the target stamps. Must sit on
                the same topology.
            method: The interpolation kind -- one of ``"linear"`` (default), ``"nearest"``,
                ``"cubic"``, ``"zero"``, ``"slinear"``, ``"quadratic"``, ``"previous"`` or
                ``"next"``. These are `scipy.interpolate.interp1d`'s kinds, the same vocabulary
                :meth:`pyramids.netcdf.NetCDFBase.interp_like` accepts, resolved through the
                one shared ``interp_axis``. ``"cubic"`` needs at least four steps, which is
                scipy's own requirement and applies on the NetCDF side too.

        Note:
            Two dated axes are put on a common **decimal-year** scale, which means the same
            thing in every calendar, so this works across calendars as well as within one. The
            result declares ``other``'s units and calendar, since those are the stamps it now
            carries; an undated ``other`` leaves the result positional, with no CF metadata at
            all.

        Returns:
            MeshDataset: A new dataset on ``other``'s time stamps, carrying ``other``'s time
            units and calendar (or none, when ``other`` is positional).

        Raises:
            AlignmentError: ``other`` sits on a different mesh.
            ValueError: Either side has no time dimension; this one has fewer than two steps to
                interpolate between; or one side is dated and the other positional, which have
                no common scale.

        See Also:
            interp_time: Interpolate onto a given number of evenly spaced steps.
        """
        return self._ds._interp_like_impl(other, method)

    def sel_layer(self, value: Any) -> MeshDataset:
        """Select along the layer axis by coordinate value.

        Resolves ``value`` in two stages. First against the layer **labels**: a caller-supplied
        :attr:`layer_values` attribute when there is one, else the file's own vertical coordinate
        (:attr:`~pyramids.netcdf.ugrid.dataset.MeshDataset.layer_coordinate` -- the
        ``ocean_sigma_coordinate`` / ``depth`` / other CF vertical name the reader populates,
        issue #1743), else the layer positions. Then, when ``value`` is not one of those labels,
        against the layer **positions** anyway.

        That second stage is why reading a coordinate only *adds* selection by value. A 3-D file
        declaring sigma levels selects by sigma value -- ``sel_layer(-0.375)`` -- while
        ``sel_layer(1)`` still picks layer position 1 on the same file. That is what ``sel_layer``
        meant on every file-read mesh before a coordinate was read (the reader never populates
        :attr:`layer_values`), and what ``pyramids mesh select sel-layer --value`` passes. A file
        declaring no vertical coordinate selects by position outright.

        It resolves to a single position and so always collapses the layer axis, which means
        the result's :attr:`~pyramids.netcdf.ugrid.dataset.MeshDataset.layer_coordinate` is
        dropped with it (issue #1743); use :meth:`isel_layer` with a ``slice`` or a sequence to
        keep a layered result and its coordinate.

        Args:
            value: The layer coordinate value to select, or a layer position when the labels do
                not carry it.

        Returns:
            MeshDataset: A new dataset with that layer selected.

        Raises:
            ValueError: No layer dimension, or ``value`` is neither one of the layer labels nor
                a layer position. The message names both lists, so which of the two was missed
                is readable from it.

        Examples:
            - Select by sigma value on a mesh that declares a vertical coordinate; the layer
                axis collapses, so the coordinate is dropped with it:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import (
                ...     LayerCoordinate, Mesh2d, MeshDataset, MeshVariable
                ... )
                >>> mesh = Mesh2d(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ... )
                >>> salinity = MeshVariable(
                ...     name="salinity", location="face", mesh_name="mesh2d", shape=(4, 2),
                ...     dimensions=("nmesh2d_layer", "mesh2d_nFaces"),
                ... ).with_data(np.arange(8.0).reshape(4, 2))
                >>> md = MeshDataset(
                ...     mesh, {"salinity": salinity}, {},
                ...     layer_coordinate=LayerCoordinate(
                ...         values=[-0.875, -0.625, -0.375, -0.125],
                ...         standard_name="ocean_sigma_coordinate", units="1", positive="up",
                ...     ),
                ... )
                >>> picked = md.selection.sel_layer(-0.375)
                >>> picked["salinity"].data.tolist()
                [4.0, 5.0]
                >>> picked.n_layer is None and picked.layer_coordinate is None
                True

                ```
            - A layer *position* keeps working on that same coordinate-bearing mesh: ``1`` is not
                one of the sigma levels, so it falls through to the positions and selects
                exactly what :meth:`isel_layer` would:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import (
                ...     LayerCoordinate, Mesh2d, MeshDataset, MeshVariable
                ... )
                >>> mesh = Mesh2d(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ... )
                >>> salinity = MeshVariable(
                ...     name="salinity", location="face", mesh_name="mesh2d", shape=(4, 2),
                ...     dimensions=("nmesh2d_layer", "mesh2d_nFaces"),
                ... ).with_data(np.arange(8.0).reshape(4, 2))
                >>> md = MeshDataset(
                ...     mesh, {"salinity": salinity}, {},
                ...     layer_coordinate=LayerCoordinate(
                ...         values=[-0.875, -0.625, -0.375, -0.125],
                ...         standard_name="ocean_sigma_coordinate", units="1", positive="up",
                ...     ),
                ... )
                >>> md.selection.sel_layer(1)["salinity"].data.tolist()
                [2.0, 3.0]
                >>> md.selection.isel_layer(1)["salinity"].data.tolist()
                [2.0, 3.0]
                >>> md.selection.sel_layer(9.5)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                ValueError: sel_layer: layer value 9.5 not found in ...nor a layer position in [0, 1, 2, 3]. ...

                ```
            - With no vertical coordinate the labels *are* the positions, so the message names
                only those, and a sigma value is refused with a pointer to :meth:`isel_layer`:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import Mesh2d, MeshDataset, MeshVariable
                >>> mesh = Mesh2d(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ... )
                >>> salinity = MeshVariable(
                ...     name="salinity", location="face", mesh_name="mesh2d", shape=(4, 2),
                ...     dimensions=("nmesh2d_layer", "mesh2d_nFaces"),
                ... ).with_data(np.arange(8.0).reshape(4, 2))
                >>> md = MeshDataset(mesh, {"salinity": salinity}, {})
                >>> md.selection.sel_layer(1)["salinity"].data.tolist()
                [2.0, 3.0]
                >>> md.selection.sel_layer(-0.375)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                ValueError: sel_layer: layer value -0.375 not found in the layer coordinate [0, 1, 2, 3]. ...

                ```

        See Also:
            isel_layer: Select by layer position, keeping the axis for a ``slice`` or sequence.
            pyramids.netcdf.ugrid.dataset.MeshDataset.layer_coordinate: The vertical coordinate
                this resolves against.
        """
        count = self._ds.n_layer
        if count is None:
            raise ValueError(
                "sel_layer needs at least one variable with a layer dimension; this "
                "dataset has none."
            )
        # Read the property once: it walks every variable, so evaluating it twice walked
        # them twice.
        stored = self._ds.layer_values
        coordinate = self._ds.layer_coordinate
        positions = list(range(count))
        if stored is not None:
            labels = stored
        elif coordinate is not None:
            # The file's own CF vertical coordinate (issue #1743). Without this the reader
            # populated real sigma / z-level values that `sel_layer` could not see, so a
            # selection by depth fell through to positions and raised.
            labels = coordinate.values.tolist()
        else:
            labels = positions
        # Labels first, then positions. Reading a coordinate ADDS selection by value; it must
        # not take positional selection away, which is what `sel_layer` meant on any file-read
        # mesh before (the reader never populated `layer_values`) and is what the CLI's
        # `--value` is documented as. Falling back keeps both callers working.
        if value in labels:
            index = labels.index(value)
        elif labels is not positions and value in positions:
            index = positions.index(value)
        else:
            extra = (
                ""
                if labels is positions
                else f", nor a layer position in {positions!r}"
            )
            raise ValueError(
                f"sel_layer: layer value {value!r} not found in the layer coordinate "
                f"{labels!r}{extra}. Use isel_layer for positional selection."
            )
        return self.isel_layer(index)

    def isel_layer(self, index: int | slice | list[int] | np.ndarray) -> MeshDataset:
        """Select along the layer axis by position.

        A layered variable — ``(layer, element)``, or ``(time, layer, element)`` — is indexed
        on its layer axis. An integer collapses that axis (the variable loses its layer
        dimension); a slice or sequence keeps it, trimmed. Variables with no layer axis are
        carried through untouched, as the time selectors carry static variables.

        For a **ragged** 3-D mesh (:attr:`volume_topology` set) a ``location="volume"``
        variable has no rectangular layer axis to index; the selection is per column instead.
        ``index`` must be an ``int`` ``k``: each column yields its ``k``-th layer where it has
        one, and a column shallower than ``k + 1`` layers yields NaN — the absent layers are
        made explicit, never padded silently. The volume variable becomes a plain
        ``location="face"`` field; other variables carry through as on the uniform path.

        Because this is the one selector that *changes* the layer axis, the result's
        :attr:`~pyramids.netcdf.ugrid.dataset.MeshDataset.layer_coordinate` is adjusted with it,
        so the coordinate never describes layers the result has lost (issue #1743). A ``slice``
        or a sequence keeps an axis, so the same index is applied to the coordinate's own
        values; an ``int`` collapses the axis, so the coordinate is dropped (``None``) along
        with it. A dataset that carries no vertical coordinate is unaffected, and the ragged
        path drops the volume topology — and the per-volume :attr:`VolumeTopology.layer_z`
        with it.

        Args:
            index: An ``int`` layer, a ``slice``, or a sequence of layer positions. A ragged
                mesh accepts only an ``int``.

        Returns:
            MeshDataset: A new dataset with the layer selection applied, its layer coordinate
            sliced to the layers it kept or dropped when the axis was collapsed.

        Raises:
            ValueError: No variable has a layer dimension, or a non-``int`` ``index`` was given
                for a ragged mesh.

        See Also:
            sel_layer: Select a layer by coordinate value instead of position.
            pyramids.netcdf.ugrid.dataset.MeshDataset.layer_coordinate: The vertical coordinate
                this adjusts.
        """
        if self._ds._volume_topology is not None:
            return self._ds._isel_layer_ragged(index)
        new_vars: dict[str, MeshVariable] = {}
        layered = False
        for name, var in self._ds._data_variables.items():
            axis = self._ds._layer_axis(var)
            if axis is None:
                new_vars[name] = var
                continue
            layered = True
            data = np.asarray(var.data)
            if isinstance(index, (int, np.integer)):
                picked = np.take(data, int(index), axis=axis)
                moved = var.with_data(picked)
                moved.dimensions = tuple(
                    dim
                    for position, dim in enumerate(var.dimensions)
                    if position != axis
                )
            else:
                positions = (
                    np.arange(data.shape[axis])[index]
                    if isinstance(index, slice)
                    else np.asarray(index, dtype=np.intp)
                )
                moved = var.with_data(np.take(data, positions, axis=axis))
            new_vars[name] = moved
        if not layered:
            raise ValueError(
                "isel_layer needs at least one variable with a layer dimension; this "
                "dataset has none."
            )
        return self._ds._rebuild(
            new_vars, layer_coordinate=self._selected_layer_coordinate(index)
        )

    def _selected_layer_coordinate(self, index: Any) -> LayerCoordinate | None:
        """The vertical coordinate for an :meth:`isel_layer` result, or ``None`` (issue #1743).

        ``isel_layer`` changes the layer axis, so carrying the coordinate through unchanged
        would leave it describing layers the result no longer has. A scalar index collapses the
        axis entirely, so the coordinate goes with it; a slice or a list keeps an axis, so the
        same index is applied to the coordinate's own values.

        Args:
            index: The layer index as given to :meth:`isel_layer`.

        Returns:
            LayerCoordinate | None: The sliced coordinate, or ``None`` when the dataset has none
            or the axis was collapsed.
        """
        coordinate = self._ds.layer_coordinate
        if coordinate is None or isinstance(index, (int, np.integer)):
            selected = None
        else:
            values = coordinate.values
            positions = (
                np.arange(values.size)[index]
                if isinstance(index, slice)
                else np.asarray(index, dtype=np.intp)
            )
            selected = replace(coordinate, values=values[positions])
        return selected

    def collapse_layer(self, layer: int, *, location: str = "face") -> MeshDataset:
        """Collapse a ragged 3-D mesh's ``volume`` variables to a 2-D field (issue #1330).

        The explicit 2-D collapse of a ragged mesh: each column's ``layer``-th value becomes a
        plain ``(n_face,)`` (or ``(time, n_face)``) face field, absent layers NaN. It is
        :meth:`isel_layer` under a name that says "give me a 2-D slice", so a caller can ask for
        the surface/bed layer as a flat field without reaching for the per-column internals.
        (Named ``collapse_layer`` rather than ``to_location`` because the latter already moves a
        variable *between* mesh locations by graph interpolation — a different operation.)

        Args:
            layer: The 0-based layer position to take from each column.
            location: The target mesh location. Only ``"face"`` is supported — a ragged volume
                collapses onto its columns' faces. Defaults to ``"face"``.

        Returns:
            MeshDataset: A new dataset whose volume variables are 2-D face fields.

        Raises:
            ValueError: ``location`` is not ``"face"``, or the dataset has no volume topology
                to collapse.
        """
        if self._ds._volume_topology is None:
            raise ValueError(
                "collapse_layer needs a ragged volume topology; this dataset has none (it is "
                "2-D or uniformly layered). Use isel_layer for a uniform mesh."
            )
        if location != "face":
            raise ValueError(
                f"collapse_layer supports only 'face' for a ragged volume mesh, not "
                f"{location!r}."
            )
        return self._ds._isel_layer_ragged(int(layer))

    def interp_time(
        self, new_times: Any, *, method: str = "linear", bounds: str = "nan"
    ) -> Any:
        """Interpolate every temporal variable onto new time coordinates.

        Distinct from :meth:`interpolate_na`, which fills gaps on the existing axis: this
        *relabels* the axis, resampling the series onto the times you ask for.

        Args:
            new_times: The time coordinates to interpolate onto.
            method: ``"linear"`` or ``"nearest"``. Defaults to ``"linear"``. (Not every
                ``scipy.interpolate.interp1d`` kind: the kernel accepts these two.)
            bounds: What a label outside the existing axis answers -- ``"nan"`` for NaN, or
                ``"clamp"`` to hold the first/last step's value. Defaults to ``"nan"``.

        Returns:
            MeshDataset: A new dataset on the requested time coordinates.

        Raises:
            ValueError: No variable has a time dimension; ``method`` is neither ``"linear"``
                nor ``"nearest"``; ``bounds`` is neither ``"nan"`` nor ``"clamp"``; or the time
                coordinates are not numeric.
        """
        return self._ds._interp_time_impl(new_times, method=method, bounds=bounds)

    def cumulative(self) -> MeshCumulativeAccessor:
        """Accumulate along time, in xarray's accessor form.

        xarray spells the running total `cumulative(dim).sum()`. The mesh already answers both
        operations directly, as :meth:`cumsum` and :meth:`cumprod`, so this is the accessor
        spelling over them -- it forwards, and the two spellings cannot drift. `NetCDFBase`
        carries the same pairing.

        No `dim` argument: time is the mesh's only non-spatial axis, the convention its other
        along-time members follow.

        The mesh is checked for a temporal variable **here**, when the accessor is built, rather
        than when a reducer runs -- so an accessor in hand is always one that will work.

        Returns:
            MeshCumulativeAccessor: An accessor exposing `sum()` and `prod()`.

        Raises:
            ValueError: If no variable carries a time axis.

        Examples:
            - The running total of `[1, 2, 3]`, and its agreement with `cumsum`:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> np.asarray(mesh.selection.cumulative().sum()["d"].data)[:, 0].tolist()
                [1.0, 3.0, 6.0]

                ```
        """
        self._ds._require_temporal("cumulative")
        return MeshCumulativeAccessor(self._ds)

    @stamps_history()
    def interp(self, method: str = "linear", **coords: Any) -> MeshDataset:
        """Interpolate the time coordinate onto new values, in xarray's `interp` spelling.

        xarray spells this `interp(dim=targets)`; the mesh already answers it as
        :meth:`interp_time`, so this forwards there rather than interpolating a second way.
        `NetCDFBase.selection.interp` carries the same member.

        Only `time=` is accepted. A mesh's other axes are its elements (`node`, `face`, `edge`)
        and its layers, none of which is a coordinate to resample onto new values, so a second
        `dim=targets` pair has nothing to apply to.

        Args:
            method: Passed to :meth:`interp_time` -- `"linear"` (default), `"nearest"`,
                `"zero"`, `"slinear"`, `"quadratic"`, `"cubic"`, `"previous"` or `"next"`.
            **coords: Exactly one pair, `time=<target stamps>`.

        Returns:
            MeshDataset: Exactly what `interp_time(targets, method=method)` answers.

        Raises:
            ValueError: If `coords` is not exactly one `time=` pair.

        Examples:
            - A linear ramp sampled between its stamps gives the midpoints:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> out = mesh.selection.interp(time=[0.5, 1.5])
                >>> np.asarray(out["d"].data)[:, 0].tolist()
                [5.0, 15.0]

                ```
        """
        if list(coords) != ["time"]:
            raise ValueError(
                f"interp: a mesh interpolates along `time` only, so exactly one `time=` "
                f"target is expected; got {sorted(coords) or 'no dimension'}. Its element "
                f"and layer axes are not coordinates to resample onto new values."
            )
        return cast("MeshDataset", self.interp_time(coords["time"], method=method))

    @stamps_history()
    def pad(
        self,
        *,
        mode: str = "constant",
        constant_values: Any = None,
        **pad_width: Any,
    ) -> MeshDataset:
        """Extend the time axis with a constant fill.

        Adds `(before, after)` steps to the time axis of every temporal variable, continuing
        the axis's own spacing for the new stamps. `NetCDFBase.selection.pad` carries the same
        member.

        Only `time=` is accepted. A mesh's element axes (`node`, `face`, `edge`) cannot be
        padded -- new steps along them would be elements with no position and no connectivity,
        which is a remesh rather than a pad.

        Args:
            mode: Only `"constant"` is supported, as on the NetCDF side.
            constant_values: The fill; `None` uses the variable's declared no-data value,
                falling back to NaN.
            **pad_width: Exactly one pair, `time=(before, after)` or `time=n` for both sides.

        Returns:
            MeshDataset: A new dataset whose time axis is longer; the existing steps are
            unchanged.

        Raises:
            ValueError: If `mode` is not `"constant"`, if `pad_width` is not exactly one
                `time=` pair, or if a width is negative.

        Examples:
            - Two steps padded by one on each side, filled with zero:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 1.0], [2.0, 2.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> out = mesh.selection.pad(time=(1, 1), constant_values=0.0)
                >>> np.asarray(out["d"].data)[:, 0].tolist()
                [0.0, 1.0, 2.0, 0.0]

                ```
        """
        if mode != "constant":
            raise ValueError(
                f"pad: only mode='constant' is supported, got {mode!r} -- the same limit "
                f"`NetCDFBase.selection.pad` carries."
            )
        if list(pad_width) != ["time"]:
            raise ValueError(
                f"pad: a mesh pads along `time` only, so exactly one `time=` width is "
                f"expected; got {sorted(pad_width) or 'no dimension'}. Padding an element "
                f"axis would invent elements with no position or connectivity."
            )
        width = pad_width["time"]
        pair = (width, width) if isinstance(width, int) else tuple(width)
        if len(pair) != 2:
            raise ValueError(
                f"pad: time= takes an int or a (before, after) pair, got {width!r}."
            )
        before, after = (int(pair[0]), int(pair[1]))
        if before < 0 or after < 0:
            raise ValueError(
                f"pad: widths count steps to ADD, so they cannot be negative; got "
                f"({before}, {after}). Use `isel` or `thin` to drop steps."
            )
        return cast(
            "MeshDataset", self._ds._pad_time_impl(before, after, constant_values)
        )

    @stamps_history()
    def rolling_exp(self, alpha: float, *, how: str = "mean") -> MeshDataset:
        """Smooth along time with exponentially decaying weights.

        :meth:`rolling` with an infinite window. `rolling` averages a fixed window with equal
        weights, so it costs the first `window - 1` steps to no-data and forgets everything
        older than the window. This weights every earlier step instead, decaying geometrically
        -- pandas' **adjusted** exponentially-weighted statistic, a normalised weighted sum over
        the steps seen so far, so the axis keeps its full length.

        The reduction is the shared `rolling_exp_axis` kernel, the same one
        `NetCDFBase.selection.rolling_exp` runs, so the two cannot drift on the weighting. No
        `dim`: time is the mesh's only non-spatial axis.

        Args:
            alpha: Smoothing factor in `(0, 1]`. The weight of each earlier step falls by
                `1 - alpha` per step, so a larger alpha forgets faster; `1.0` returns each
                step unchanged.
            how: `"mean"` (default), `"sum"`, `"std"` or `"var"`.

        Returns:
            MeshDataset: A new dataset, same shape, every temporal variable smoothed.

        Raises:
            TypeError: If `alpha` is not a number, or is a `bool`.
            ValueError: If `alpha` is outside `(0, 1]`, or `how` is not one of the four.

        Examples:
            - At `alpha=1.0` every earlier step has zero weight, so each step is itself:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 1.0], [5.0, 1.0], [3.0, 1.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> np.asarray(mesh.selection.rolling_exp(1.0)["d"].data)[:, 0].tolist()
                [1.0, 5.0, 3.0]

                ```
        """
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError(
                f"rolling_exp: alpha must be a real number in (0, 1], got {alpha!r}."
            )
        if not 0.0 < float(alpha) <= 1.0:
            raise ValueError(
                f"rolling_exp: alpha must be in (0, 1], got {alpha}. At 0 no step would carry "
                f"any weight; above 1 the weights would alternate sign."
            )
        if how not in _ROLLING_EXP_HOWS:
            raise ValueError(
                f"rolling_exp: how must be one of {list(_ROLLING_EXP_HOWS)}, got {how!r}."
            )
        return self._ds._transform_time(
            "rolling_exp",
            lambda data, axis: rolling_exp_axis(
                data, float(alpha), how, axis=axis, nodata=None
            ),
            restore_sentinel=True,
        )

    def assign_coords(
        self, coords: Mapping[str, Any] | None = None, **coords_kwargs: Any
    ) -> MeshDataset:
        """Replace the time coordinate's stamps, keeping every value where it is.

        Re-stamps the axis without moving data -- the use for it is correcting or relabelling
        an axis, not resampling onto new stamps (that is :meth:`interp`).
        `NetCDFBase.selection.assign_coords` carries the same member.

        Only `time=` is accepted. A mesh's element axes (`node`, `face`, `edge`) are not
        coordinates: their positions live in the mesh topology, not in a coordinate array, so
        there is nothing on them to assign.

        Dates keep the axis dated. Plain numbers replace the dates, so the file's time units are
        dropped with them: nothing says the numbers are in those units.

        Args:
            **coords: Exactly one pair, `time=<stamps>`, as long as the axis it replaces.

        Returns:
            MeshDataset: A new dataset carrying the new stamps. The receiver is unchanged.

        Raises:
            ValueError: If `coords` is not exactly one `time=` pair, or the stamps do not
                match the length of the axis.

        Examples:
            - Relabel three steps without touching their values:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> out = mesh.selection.assign_coords(time=[10.0, 20.0, 30.0])
                >>> out.variables["d"].attributes["time_values"]
                [10.0, 20.0, 30.0]

                ```
        """
        # Both spellings, as the NetCDF side takes them: a positional mapping and/or keywords.
        merged = {**(dict(coords) if coords else {}), **coords_kwargs}
        if list(merged) != ["time"]:
            raise ValueError(
                f"assign_coords: a mesh carries `time` as its only assignable coordinate, so "
                f"exactly one `time=` pair is expected; got "
                f"{sorted(merged) or 'no dimension'}. Element positions live in the mesh "
                f"topology, not in a coordinate array."
            )
        return cast("MeshDataset", self._ds._assign_time_coords_impl(merged["time"]))

    def groupby_bins(
        self,
        bins: int | Sequence[float],
        how: str = "mean",
        right: bool = True,
        include_lowest: bool = False,
        skipna: bool = True,
        q: float | None = None,
    ) -> MeshDataset:
        """Bin the time axis and reduce each bin to one step.

        :meth:`coarsen` groups a fixed NUMBER of steps per block; this groups by where the
        stamps FALL, so bins may hold different numbers of steps and an empty bin is possible.
        `NetCDFBase.selection.groupby_bins` carries the same member. No `dim`: time is the
        mesh's only non-spatial axis.

        Args:
            bins: A bin count (the stamp range is split into that many equal-width bins) or an
                explicit sequence of edges.
            how: The per-bin reducer, as :meth:`reduce` takes it.
            right: Whether each bin between explicit edges includes its right edge, as pandas'
                `cut` spells it. Bins made from a count always do.
            include_lowest: Whether the first of the explicit edges belongs to the first bin.
                Bins made from a count always include it.
            skipna: Whether a gap is left out of its bin's reduction.
            q: The quantile, when `how="quantile"`.

        Returns:
            MeshDataset: A new dataset with one step per bin, stamped at each bin's centre.

        Raises:
            ValueError: If `bins` is not a count of at least one or two or more increasing
                edges, a count is given for steps that all share one stamp, a step falls outside
                every bin, or `how` is not a reducer the shared gate admits.

        !!! warning "Changed in 0.91.0"
            `include_lowest` defaults to `False`, and a step outside every bin is refused, both
            as on `NetCDFBase`. The mesh used to include the first edge and drop such a step
            without a word (#1923).

        Examples:
            - Four steps in two bins average to their bin means:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 1.0], [3.0, 3.0], [5.0, 5.0], [7.0, 7.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> np.asarray(mesh.selection.groupby_bins(2)["d"].data)[:, 0].tolist()
                [2.0, 6.0]

                ```
        """
        return cast(
            "MeshDataset",
            self._ds._groupby_bins_impl(bins, how, right, include_lowest, skipna, q),
        )

    def update(self, other: Any) -> None:
        """Write another dataset's variables into this one, in place.

        xarray's `Dataset.update`: every variable in `other` is written into this dataset,
        replacing one of the same name and adding one that is new. The mesh topology is
        untouched -- only the data variables move. `NetCDFBase.selection.update` carries the
        same member.

        Unlike :meth:`~pyramids.netcdf.ugrid.MeshDataset.merge`, which answers a new dataset,
        this mutates the receiver and returns `None`, which is the xarray contract.

        Args:
            other: The dataset whose variables are written in.

        Raises:
            TypeError: If `other` is not a `MeshDataset`.
            ValueError: If a donor variable's element axis does not match this mesh's element
                count. Every donor is checked before any is written, so a refusal leaves the
                receiver untouched.

        Examples:
            - An existing name takes the incoming values:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> def build(values):
                ...     return MeshDataset.from_arrays(
                ...         node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...         node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...         face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...         data={"d": np.array(values)},
                ...         data_locations={"d": "face"},
                ...     )
                >>> target = build([[1.0, 1.0], [2.0, 2.0]])
                >>> target.selection.update(build([[9.0, 9.0], [8.0, 8.0]]))
                >>> np.asarray(target["d"].data)[:, 0].tolist()
                [9.0, 8.0]

                ```
        """
        if not isinstance(other, type(self._ds)):
            raise TypeError(
                f"update: expected a MeshDataset to merge in, got "
                f"{type(other).__name__}."
            )
        # EVERY donor is checked before ANY is written. A variable whose element axis does not
        # match the receiver's left the dataset describing elements that do not exist -- a
        # 4-face donor wrote shape (1, 4) into a 2-face mesh -- and a partial write would leave
        # the receiver half-updated, which is worse than the refusal.
        _check_donor_fits(self._ds, other)
        for name, var in other._data_variables.items():
            self._ds._data_variables[name] = var

    def rename_dims(
        self, dims: Mapping[str, str] | None = None, **dims_kwargs: str
    ) -> MeshDataset:
        """Relabel declared dimensions on every variable that carries them.

        A mesh variable declares its dimension names (`time`, `face`, `layer`, ...) when it is
        read from a file; this rewrites those labels without touching a value.
        `NetCDFBase.selection.rename_dims` carries the same member.

        Args:
            dims: `{old: new}` as a mapping.
            **dims_kwargs: The same as `old=new` keywords. Both spellings, as the NetCDF side
                takes them.

        Returns:
            MeshDataset: A new dataset whose variables declare the new names.

        Raises:
            ValueError: If a name no variable declares is renamed, since that is a typo rather
                than a no-op worth hiding.

        Examples:
            - Relabel `face` to `element`. `time` itself cannot be renamed -- the along-time
              members locate their axis by that name:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 1.0], [2.0, 2.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> mesh.variables["d"].dimensions = ("time", "face")
                >>> mesh.selection.rename_dims(face="element").variables["d"].dimensions
                ('time', 'element')

                ```
        """
        names = {**(dict(dims) if dims else {}), **dims_kwargs}
        declared = {
            dim for var in self._ds._data_variables.values() for dim in var.dimensions
        }
        unknown = sorted(set(names) - declared)
        if unknown:
            raise ValueError(
                f"rename_dims: no variable declares {unknown}; the mesh declares "
                f"{sorted(declared) or 'no dimension names'}."
            )
        # The NEW names are checked too, not just the old ones. Renaming onto a name already
        # present produced two axes with one label -- measured, `rename_dims(time="face")` on
        # ("time", "face") gave ("face", "face").
        collisions = sorted((declared - set(names)) & set(names.values()))
        if collisions:
            raise ValueError(
                f"rename_dims: {collisions} already name a dimension, so renaming onto them "
                f"would leave two axes sharing one label. Rename that one first, or pick "
                f"another name."
            )
        # Two renames sharing a TARGET are the same duplicate from the other direction: the
        # check above compares against the dimensions NOT being renamed, so `{"a": "z",
        # "b": "z"}` slipped past it and produced ("z", "z").
        targets = [new for old, new in names.items() if old != new]
        shared = sorted({name for name in targets if targets.count(name) > 1})
        if shared:
            raise ValueError(
                f"rename_dims: {shared} would be the new name of more than one dimension, "
                f"leaving two axes sharing one label. Give each its own name."
            )
        # `time` is not renameable: every along-time member finds its axis by that name, so a
        # result renamed away from it answers "needs at least one variable with a time
        # dimension" to the whole family -- a dataset quietly made unusable by what looks like
        # a relabel.
        if "time" in names:
            raise ValueError(
                f"rename_dims: `time` cannot be renamed (to {names['time']!r}). The mesh's "
                f"along-time members -- cumsum, coarsen, shift, interp and the rest -- locate "
                f"their axis by that name, so the result would answer none of them."
            )
        # ... and nothing may BECOME `time` either. Renaming another axis to `time` is worse
        # than renaming time away: the along-time members then find an axis by that name and
        # accumulate along the WRONG one. Measured on ("step", "face"):
        # `rename_dims(face="time")` made `cumsum` answer [[1, 11], [2, 22]] -- across faces --
        # where the along-time answer for those values is [[1, 10], [3, 30]].
        onto_time = sorted(old for old, new in names.items() if new == "time")
        if onto_time:
            raise ValueError(
                f"rename_dims: {onto_time} cannot be renamed to `time`. The along-time members "
                f"locate their axis by that name, so they would accumulate along that axis "
                f"instead of the real time axis."
            )
        return cast("MeshDataset", self._ds._rename_dims_impl(names))

    def drop_dims(
        self, drop_dims: str | Sequence[str], *, errors: str = "raise"
    ) -> MeshDataset:
        """Drop every variable that spans one of the named dimensions.

        A dimension cannot be removed while a variable still spans it, so dropping one drops
        those variables -- xarray's contract, and the one
        `NetCDFBase.selection.drop_dims` keeps. The mesh topology is untouched: an element
        dimension's variables go, but the nodes and faces stay.

        Args:
            drop_dims: One dimension name, or a sequence of them. Named as the NetCDF side
                names it.
            errors: `"raise"` (default) refuses a dimension no variable declares; `"ignore"`
                passes over it.

        Returns:
            MeshDataset: A new dataset without the variables spanning those dimensions.

        Raises:
            ValueError: If `errors="raise"` and a named dimension is not declared, or if
                `errors` is neither `"raise"` nor `"ignore"`.

        Examples:
            - A variable declaring `time` goes with it:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 1.0], [2.0, 2.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> mesh.variables["d"].dimensions = ("time", "face")
                >>> "d" in mesh.selection.drop_dims("time").variables
                False

                ```
        """
        if errors not in ("raise", "ignore"):
            raise ValueError(
                f"drop_dims: errors must be 'raise' or 'ignore', got {errors!r}."
            )
        wanted = {drop_dims} if isinstance(drop_dims, str) else set(drop_dims)
        if errors == "raise":
            declared = {
                dim
                for var in self._ds._data_variables.values()
                for dim in var.dimensions
            }
            unknown = sorted(wanted - declared)
            if unknown:
                raise ValueError(
                    f"drop_dims: no variable declares {unknown}; the mesh declares "
                    f"{sorted(declared) or 'no dimension names'}. Pass errors='ignore' to "
                    f"pass over it."
                )
        return cast("MeshDataset", self._ds._drop_dims_impl(wanted))

    def broadcast_equals(self, other: Any) -> bool:
        """Whether two meshes hold the same values once length-1 axes are stretched.

        The same answer as `mesh.analysis.broadcast_equals`, which owns the implementation --
        this is the accessor spelling `NetCDFBase` uses, where the member sits on `selection`.
        The mesh keeps it on `analysis` too, beside `equals`, which is where the mesh puts its
        comparison members; having both spellings means neither class makes the other's
        `selection.broadcast_equals` an `AttributeError`.

        Args:
            other: The dataset to compare against.

        Returns:
            bool: Exactly what `analysis.broadcast_equals(other)` answers.
        """
        return self._ds.analysis.broadcast_equals(other)

    def set_coords(self, names: str | Sequence[str]) -> MeshDataset:
        """Mark existing variables as CF auxiliary coordinates.

        CF says a variable is a coordinate of another because that other **names it in its
        `coordinates` attribute** -- there is no flag on the variable itself. Promoting
        therefore writes the name into every remaining data variable's `coordinates`, which is
        the same mechanism `NetCDFBase.selection.set_coords` uses, and
        :attr:`~pyramids.netcdf.ugrid.MeshDataset.coordinate_names` reads back.

        A promoted variable does not name itself.

        Args:
            names: One variable name, or a sequence of them.

        Returns:
            MeshDataset: A new dataset in which those variables are auxiliary coordinates. The
            receiver is unchanged.

        Raises:
            KeyError: If a name is not a variable of this dataset.

        Examples:
            - Promote `depth`, and read it back:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={
                ...         "d": np.array([[1.0, 1.0]]),
                ...         "depth": np.array([[5.0, 6.0]]),
                ...     },
                ...     data_locations={"d": "face", "depth": "face"},
                ... )
                >>> mesh.selection.set_coords("depth").coordinate_names
                ('depth',)

                ```
        """
        wanted = [names] if isinstance(names, str) else list(names)
        missing = sorted(set(wanted) - set(self._ds._data_variables))
        if missing:
            raise KeyError(
                f"set_coords: {missing} are not variables of this dataset; it carries "
                f"{sorted(self._ds._data_variables)}."
            )
        return cast("MeshDataset", self._ds._set_coords_impl(wanted))

    def reset_coords(self, names: str | Sequence[str] | None = None) -> MeshDataset:
        """Demote auxiliary coordinates back to data variables.

        The inverse of :meth:`set_coords`, and the reason that one is not a one-way door. It
        removes the named variables from every data variable's CF `coordinates` attribute, so
        :attr:`~pyramids.netcdf.ugrid.MeshDataset.coordinate_names` stops reporting them.

        Args:
            names: One name, a sequence of them, or `None` to demote every auxiliary
                coordinate in the dataset.

        Returns:
            MeshDataset: A new dataset with those variables back in the data role.

        Raises:
            ValueError: If a named variable is not currently an auxiliary coordinate -- that is
                a mistake worth naming rather than a silent no-op.

        Examples:
            - Promote and then demote, which returns the original roles:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={
                ...         "d": np.array([[1.0, 1.0]]),
                ...         "depth": np.array([[5.0, 6.0]]),
                ...     },
                ...     data_locations={"d": "face", "depth": "face"},
                ... )
                >>> promoted = mesh.selection.set_coords("depth")
                >>> promoted.selection.reset_coords("depth").coordinate_names
                ()

                ```
        """
        present = self._ds.coordinate_names
        if names is None:
            wanted = list(present)
        else:
            wanted = [names] if isinstance(names, str) else list(names)
            stray = sorted(set(wanted) - set(present))
            if stray:
                raise ValueError(
                    f"reset_coords: {stray} are not an auxiliary coordinate of this dataset; "
                    f"it currently has {list(present) or 'none'}. Promote with `set_coords` "
                    f"first, or pass no name to demote every coordinate."
                )
        return cast("MeshDataset", self._ds._reset_coords_impl(wanted))


def _check_donor_fits(target: MeshDataset, donor: MeshDataset) -> None:
    """Refuse a donor whose variables do not fit the target's elements or time axis.

    Lifted out of :meth:`_MeshSelection.update` to keep that method the loop it is -- the
    round-2 element and time checks took it past the cognitive-complexity limit, the same
    reason `_coarsened_variable` and `_transformed_variable` sit at module level.

    EVERY donor is checked before the caller writes ANY, so a refusal leaves the target
    untouched rather than half-updated.

    Args:
        target: The dataset being written into.
        donor: The dataset whose variables would be written.

    Raises:
        ValueError: If a donor variable's element axis or time length does not match the
            target's.
    """
    counts = {
        "node": target.mesh.n_node,
        "face": target.mesh.n_face,
        "edge": target.mesh.n_edge,
    }
    for name, var in donor._data_variables.items():
        expected = counts.get(var.location)
        data = var.data
        if expected is None or data is None:
            continue
        array = np.asarray(data)
        _check_donor_steps(target, name, var, array)
        found = int(array.shape[-1])
        if found != expected:
            raise ValueError(
                f"update: donor variable {name!r} spans {found} {var.location}(s), but this "
                f"mesh has {expected}. Nothing was written -- regrid or subset the donor onto "
                f"this mesh first."
            )


def _check_donor_steps(
    target: MeshDataset, name: str, var: MeshVariable, array: Any
) -> None:
    """Refuse a donor variable whose time axis is a different length from the target's.

    Args:
        target: The dataset being written into.
        name: The variable's name, for the message.
        var: The donor variable.
        array: Its values, already as an array.

    Raises:
        ValueError: If the two time axes differ in length.
    """
    if not (var.has_time and array.ndim > 1):
        return
    mine = target._data_variables.get(name)
    if mine is None or mine.data is None:
        return
    steps_here = int(np.asarray(mine.data).shape[0])
    steps_there = int(array.shape[0])
    if steps_here != steps_there:
        raise ValueError(
            f"update: donor variable {name!r} has {steps_there} step(s) along time, but this "
            f"mesh's {name!r} has {steps_here}. Nothing was written -- resample the donor onto "
            f"this axis first."
        )


_ROLLING_EXP_HOWS = ("mean", "sum", "std", "var")


class MeshCumulativeAccessor:
    """What :meth:`_MeshSelection.cumulative` hands back: `sum()` and `prod()` along time.

    xarray's accessor spelling for the running total and running product. Both reducers forward to
    the members that already answer them -- `mesh.selection.cumsum` and
    `mesh.selection.cumprod` -- so the accessor adds a spelling, never a second implementation.
    That mirrors `CumulativeAccessor` on the NetCDF side, which cannot simply be reused: it passes
    `dim` positionally to its reducers, and the mesh's take no `dim` because time is its only
    non-spatial axis.

    Attributes:
        mesh: The dataset `cumulative` was called on, already checked for a time axis.
    """

    def __init__(self, mesh: MeshDataset) -> None:
        """Hold the dataset the reducers will run on.

        Args:
            mesh: The dataset, already checked for a temporal variable by `cumulative`.
        """
        self.mesh = mesh

    def sum(self, *, skipna: bool = True) -> MeshDataset:
        """The running total along time.

        Args:
            skipna: Whether gaps are skipped, forwarded to `cumsum`.

        Returns:
            MeshDataset: Exactly what `cumsum(skipna=skipna)` answers.
        """
        return self.mesh.selection.cumsum(skipna=skipna)

    def prod(self, *, skipna: bool = True) -> MeshDataset:
        """The running product along time.

        Args:
            skipna: Whether gaps are skipped, forwarded to `cumprod`.

        Returns:
            MeshDataset: Exactly what `cumprod(skipna=skipna)` answers.
        """
        return self.mesh.selection.cumprod(skipna=skipna)

    def __repr__(self) -> str:
        """Name the accessor and the axis it accumulates along.

        Returns:
            str: A string of the form `MeshCumulativeAccessor(dim='time')`.
        """
        return "MeshCumulativeAccessor(dim='time')"
