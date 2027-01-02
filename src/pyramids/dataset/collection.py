"""DatasetCollection module."""

from __future__ import annotations

import contextlib
import copy
import fnmatch
import numbers
import re
import tempfile
import textwrap
import warnings
from collections.abc import Callable, Hashable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Unpack, cast

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS

from pyramids import _io
from pyramids.base._bbox import Bbox
from pyramids.base._cf_history import CFHistoryMixin, stamps_history
from pyramids.base._compute_backend import (
    require_backend_method,
    require_compute_backend,
)
from pyramids.base._domain import (
    INHERIT_NO_DATA,
    free_no_data,
    is_nan_sentinel,
    is_stored_no_data,
)
from pyramids.base._engine_path import call_operation
from pyramids.base._errors import (
    AlignmentError,
    DriverNotExistError,
    NoDataValueError,
    OptionalPackageDoesNotExist,
)
from pyramids.base._file_manager import CachingFileManager, gdal_raster_open
from pyramids.base._locks import default_lock
from pyramids.base._packing import (
    _is_identity_packing,
    apply_unpack,
)
from pyramids.base._plot_backends import (
    forward_kwargs,
    is_colorbar_spec,
    reject_mpl_only_params,
    render_via_backend,
)
from pyramids.base._raster_meta import RasterMeta
from pyramids.base._reductions import (
    CORE_REDUCER_NAMES,
    cumprod_axis,
    cumsum_axis,
    diff_axis,
    gaps_as_nan,
    interpolated,
    pushed,
    rolling_axis,
    rolling_exp_axis,
    shifted,
    validate_min_count,
    weighted_statistic,
)
from pyramids.base._resampling import (
    DEFAULT_RESAMPLING,
    resolve_resampling,
)
from pyramids.base._timeseries import (
    DEFAULT_HARMONIC_PERIOD,
    DEFAULT_MANN_KENDALL_ALPHA,
    anomaly_axis,
    argextremum_axis,
    cumulative_integrate_axis,
    curvefit_axis,
    differentiate_axis,
    harmonic_axis,
    integrate_axis,
    interp_axis,
    mann_kendall_axis,
    polyfit_axis,
    rank_axis,
    theil_sen_axis,
)
from pyramids.base.crs import crs_spec, epsg_from_user_input
from pyramids.base.georeference import GeoReference
from pyramids.base.remote import (
    _PATH_SCOPED_KEYS,
    _ambient_options,
    _bucket_prefix,
    cloud_config_from_env,
)
from pyramids.dataset._exclude import (
    build_exclude_list,
    require_frame_interval,
    require_one_label_per_frame,
)
from pyramids.dataset._mask import counted_cells, give_mask
from pyramids.dataset._plot_helpers import (
    ModeSpec,
    RenderRequest,
    RgbSpec,
    nonnull_group_kwargs,
    render_array,
)
from pyramids.dataset._reduce_ops import (
    _TREND_OPS,
    validate_time_op,
)
from pyramids.dataset._stac import PointCubeOptions
from pyramids.dataset._stac import from_point as _from_point
from pyramids.dataset._stac import from_stac as _from_stac
from pyramids.dataset.abstract_dataset import CATALOG
from pyramids.dataset.dataset import Dataset
from pyramids.dataset.engines._validate import check_all_touched
from pyramids.dataset.engines.analysis import (
    _common_sentinel,
    _mask_band_sentinel,
)
from pyramids.dataset.merge import merge_rasters
from pyramids.dataset.ops.io import _read_chunk
from pyramids.dataset.ops.reproject import Aligner, Reprojector
from pyramids.dataset.stac_options import (
    Alignment,
    AssetRead,
    CubeProvenance,
    GroupFusion,
    ReadTolerance,
)
from pyramids.feature import FeatureCollection
from pyramids.feature.series import (
    STATION,
    ZONE,
    SamplingDataset,
    SamplingVariable,
    SeriesAxis,
    as_named_locations,
    checked_reducer,
    series_location_kind,
)

if TYPE_CHECKING:
    from cleopatra.basemap.geo import Basemap
    from cleopatra.glyphs.gridded.array_glyph import (
        AnimateKwargs,
        ArrayGlyph,
        FrameLabel,
        PointOverlay,
    )
    from cleopatra.styling.colorbar import ColorBar
    from cleopatra.styling.params import CellValues, Contour, DataStyle
    from cleopatra.styling.scaling import ColorScaling
    from dask.delayed import Delayed
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


_DEFAULT_GLOB = "*.tif"
_EMPTY_RANGE_MSG = "no files fall within the given start/end range"
# The operation label passed to ``require_backend_method`` for every ``DatasetCollection.data``
# lazy-cube op (the per-timestep read, the time-axis stack, the in-memory stack, the Zarr read), so
# a missing/too-old backend brands the error with the user-facing attribute name. One constant so
# the five call sites cannot drift (SonarCloud python:S1192).
_DATA_OP = "DatasetCollection.data"


def _lazy_backend_available() -> bool:
    """Whether the pyramids-lazy compute backend is installed, probed without raising.

    :attr:`DatasetCollection.data` needs the backend and raises
    :class:`~pyramids.base._errors.OptionalPackageDoesNotExist` when it is absent. This probes the
    same ``read_raster_array_lazy`` op the ``data`` cube is built from, so the auto
    ``_cube(lazy=None)`` path can fall back to the eager stack instead of raising — if this returns
    ``True``, building ``data`` will not raise for a missing backend.
    """
    try:
        require_backend_method("read_raster_array_lazy", _DATA_OP)
    except OptionalPackageDoesNotExist:
        return False
    return True


# GDAL raster sidecar / companion suffixes, matched case-insensitively. When a
# folder holds any of these, ``from_files`` keeps GDAL's per-open directory scan on
# so the companion is still discovered; a folder with none lets it default
# ``GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR``. Covers PAM stats (.aux.xml / legacy
# .aux), overviews (.ovr), masks (.msk), reduced-resolution (.rrd), projection
# (.prj), the generic (.wld) and per-format world files (TIFF/JPEG/PNG/GIF/JP2),
# the ENVI header (.hdr), statistics sidecars (.stx / .sta), the ESRI raster attribute
# table (.vat.dbf) and satellite RPC / IMD metadata (.rpb / .rpc / .imd / .pvl /
# _rpc.txt). An exotic format whose companion is not listed should pass ``gdal_env``
# explicitly to keep the rescan on.
_SIDECAR_SUFFIXES = (
    ".aux.xml",
    ".aux",
    ".ovr",
    ".msk",
    ".rrd",
    ".prj",
    ".wld",
    ".hdr",
    ".tfw",
    ".tifw",
    ".jgw",
    ".pgw",
    ".gfw",
    ".j2w",
    ".jp2w",
    ".jpw",
    ".jpgw",
    ".jpegw",
    ".stx",
    ".sta",
    ".vat.dbf",
    ".rpb",
    ".rpc",
    ".imd",
    ".pvl",
    "_rpc.txt",
)


#: How many digits each code of a date format stands for. `%f` has one to six.
_DATE_DIGITS = {
    "%Y": "4",
    "%y": "2",
    "%m": "2",
    "%d": "2",
    "%j": "3",
    "%H": "2",
    "%M": "2",
    "%S": "2",
    "%f": "1,6",
}


def _date_pattern(date_format: str) -> str | None:
    """Return the pattern of the text that a date format describes.

    Args:
        date_format: A :func:`~datetime.datetime.strptime` format.

    Returns:
        str | None: The pattern, or `None` when the format has a code that is not a fixed number of
        digits, such as the name of a month (`%b`).

    Examples:
        - Every code becomes its digits, and the text between them stays:
            ```python
            >>> from pyramids.dataset.collection import _date_pattern
            >>> print(_date_pattern("%Y-%m"))
            \\d{4}\\-\\d{2}
            >>> print(_date_pattern("%d%b%Y"))
            None

            ```
    """
    parts = re.findall(r"%.|[^%]+", date_format)
    if any(part[0] == "%" and part not in _DATE_DIGITS for part in parts):
        pattern = None
    else:
        pattern = "".join(
            rf"\d{{{_DATE_DIGITS[part]}}}" if part[0] == "%" else re.escape(part)
            for part in parts
        )
    return pattern


def _date_text(name: str, date_format: str) -> str:
    """Return the text in a file name that a date format describes.

    The digits of a longer number are left out, because they can look like a date: the first seven
    of the Landsat scene `LC81900312022309LGN00` are the year 8190 and the day 31.

    Args:
        name: The file name.
        date_format: A :func:`~datetime.datetime.strptime` format.

    Returns:
        str: The first text that has the form of `date_format`.

    Raises:
        ValueError: The name holds no such text.
    """
    pattern = _date_pattern(date_format)
    # This used to be the pattern for every format. Where it finds the whole date, as `2022110512`
    # for `%Y%m%d%H`, the answer stays the same, also inside a longer number.
    found = re.search(r"\d{4}.\d{2}.\d{2}", name)
    if pattern is not None and not (found and re.fullmatch(pattern, found.group())):
        found = re.search(rf"(?<!\d){pattern}(?!\d)", name)
    if found is None:
        raise ValueError(
            f"date format {date_format!r} matched no date in {name!r}; a date inside a longer "
            "number, or with the name of a month, needs the date_regex of "
            "DatasetCollection.from_files"
        )
    return found.group()


class _GroupedCollection:
    """Lightweight view over a :class:`DatasetCollection` grouped by label.

    One reduction method per dask op. Each call returns a
    `{label: ndarray}` dict.

    The reduction is single-pass: one lazy :func:`dask.array` reduction is
    built per group and all of them are evaluated in a single
    :func:`dask.compute`, so each source file is read once regardless of how
    the groups interleave across dask chunks (the groups partition the time
    axis). See :func:`_grouped_reduce`.
    """

    _OPS = ("mean", "sum", "min", "max", "std", "var")

    def __init__(self, collection, labels: list) -> None:
        self._collection = collection
        self._labels = labels

    def _reduce_per_label(self, op_name: str, *, skipna: bool) -> dict:
        """Single-pass per-label reduction over the time axis.

        Builds one lazy dask reduction per group and evaluates them together,
        so each source file is read once regardless of how the groups
        interleave across chunks.
        """
        return _grouped_reduce(
            self._collection._time_cube(nan_gaps=True),
            np.asarray(self._labels),
            sorted(set(self._labels)),
            op_name,
            skipna,
        )

    def mean(self, *, skipna: bool = True) -> dict:
        """Per-label mean over the time axis.

        Args:
            skipna (bool):
                Ignore the gaps: NaN and the declared no-data number. Default is True.

        Returns:
            dict: Mapping of `{label: ndarray}` with one reduced array per group.
        """
        return self._reduce_per_label("mean", skipna=skipna)

    def sum(self, *, skipna: bool = True) -> dict:
        """Per-label sum over the time axis.

        Args:
            skipna (bool):
                Ignore the gaps: NaN and the declared no-data number. Default is True.

        Returns:
            dict: Mapping of `{label: ndarray}` with one reduced array per group.
        """
        return self._reduce_per_label("sum", skipna=skipna)

    def min(self, *, skipna: bool = True) -> dict:
        """Per-label minimum over the time axis.

        Args:
            skipna (bool):
                Ignore the gaps: NaN and the declared no-data number. Default is True.

        Returns:
            dict: Mapping of `{label: ndarray}` with one reduced array per group.
        """
        return self._reduce_per_label("min", skipna=skipna)

    def max(self, *, skipna: bool = True) -> dict:
        """Per-label maximum over the time axis.

        Args:
            skipna (bool):
                Ignore the gaps: NaN and the declared no-data number. Default is True.

        Returns:
            dict: Mapping of `{label: ndarray}` with one reduced array per group.
        """
        return self._reduce_per_label("max", skipna=skipna)

    def std(self, *, skipna: bool = True) -> dict:
        """Per-label standard deviation over the time axis.

        Args:
            skipna (bool):
                Ignore the gaps: NaN and the declared no-data number. Default is True.

        Returns:
            dict: Mapping of `{label: ndarray}` with one reduced array per group.
        """
        return self._reduce_per_label("std", skipna=skipna)

    def var(self, *, skipna: bool = True) -> dict:
        """Per-label variance over the time axis.

        Args:
            skipna (bool):
                Ignore the gaps: NaN and the declared no-data number. Default is True.

        Returns:
            dict: Mapping of `{label: ndarray}` with one reduced array per group.
        """
        return self._reduce_per_label("var", skipna=skipna)


#: The error for a ``times`` argument carrying an unparseable / ``NaT`` entry, shared by
#: ``resample``, ``mann_kendall`` and ``harmonic`` so the three agree verbatim.
_UNPARSEABLE_TIMES_MSG = "times contains unparseable / NaT entries; every timestep must have a valid timestamp."


def _coerce_time_index(time_list: list[Any]) -> pd.DatetimeIndex:
    """Parse per-timestep timestamps into a ``DatetimeIndex``, tolerant of mixed formats.

    The :class:`pandas.DatetimeIndex` constructor parses each element on its own,
    so it already copes with datetime-like inputs and with string lists that mix
    precisions (fractional vs. whole seconds, common in satellite scene stacks,
    e.g. ``"…09:41:12.345000+00"`` next to ``"…09:43:06+00"``) — unlike a bare
    ``pd.to_datetime(time_list)``, which infers one format from the first element
    and then raises on the first that does not match. The only case the
    constructor cannot handle is strings that carry **differing** UTC offsets (or a
    naive/aware mix); those are re-parsed with ``format="mixed", utc=True`` to
    combine them into a single tz-aware index. In that fallback naive elements are
    read as UTC, and anything unparseable becomes ``NaT`` (``errors="coerce"``) so
    the caller's ``NaT`` guard reports it with one clear message rather than
    pandas' raw parse error.

    Because each string is parsed independently, a locale-ambiguous list
    (e.g. ``["01/02/2022", "25/02/2022"]``) can mix day-first and month-first
    conventions element by element without raising — pass unambiguous, preferably
    ISO 8601, strings.

    Args:
        time_list: The per-timestep timestamps, already materialised as a list.

    Returns:
        pandas.DatetimeIndex: One entry per input timestamp, order preserved;
        unparseable strings surface as ``NaT``.
    """
    try:
        index = pd.DatetimeIndex(time_list)
    except (ValueError, TypeError):
        index = pd.DatetimeIndex(
            pd.to_datetime(time_list, format="mixed", utc=True, errors="coerce")
        )
    return index


def _normalize_origin(
    origin: str | pd.Timestamp | datetime, tz: Any
) -> str | pd.Timestamp:
    """Match a ``resample`` origin anchor to the frame the index is bucketed in.

    String anchors (``"start"``, ``"end"``, ``"epoch"``, …) pass through untouched.
    An explicit timestamp is coerced into the same frame as the (possibly
    tz-stripped) grouping index: for a tz-aware index — which is bucketed as a
    UTC-naive copy — the origin is converted to UTC and made naive; for a tz-naive
    index a stray tz-aware origin is reduced to naive wall time. This keeps
    :class:`pandas.Grouper` from rejecting an origin whose timezone differs from the
    index it groups.

    A **naive** origin given for a **tz-aware** index is read as UTC (not as the
    index's zone). That is deliberate: the grouping index is UTC-naive, so a
    UTC-naive origin matches it, and localising the origin to a named index zone
    could itself raise on a DST gap. Pass a tz-aware ``Timestamp`` (e.g.
    ``times.min()``) when you mean an instant in the index's zone.

    Args:
        origin: The anchor passed to ``resample`` (a string, ``Timestamp``, or
            ``datetime``).
        tz: The original index timezone (``None`` for a naive index).

    Returns:
        str | pandas.Timestamp: A string anchor unchanged, or a timestamp in the
        grouping index's frame.
    """
    if isinstance(origin, str):
        normalized: str | pd.Timestamp = origin
    else:
        ts = pd.Timestamp(origin)
        if tz is not None:
            ts = ts.tz_convert("UTC") if ts.tz is not None else ts.tz_localize("UTC")
            normalized = ts.tz_localize(None)
        else:
            normalized = ts.tz_localize(None) if ts.tz is not None else ts
    return normalized


def _grouped_reduce(
    data,
    label_array: np.ndarray,
    ordered_labels: list,
    op_name: str,
    skipna: bool,
) -> dict:
    """Single-pass grouped reduction over the time axis (axis 0).

    Builds one lazy :func:`dask.array` reduction per group, then evaluates
    them all with a single :func:`dask.compute`. Because the groups partition
    the time axis, that one pass reads each source chunk exactly once
    regardless of how the groups interleave across chunks — the property a
    per-label loop of separate `.compute()` calls cannot guarantee.

    Trade-off: batching every group into one compute lets the scheduler run
    multiple groups' reads and partials concurrently, so peak memory scales
    with the number of groups evaluated in parallel rather than one group at a
    time — the deliberate I/O-for-memory trade behind reading each chunk once.

    Args:
        data: Lazy `dask.array` of shape `(T, B, R, C)` (the collection cube).
        label_array: Per-timestep group labels, length `T`.
        ordered_labels: Unique labels in output order.
        op_name: One of `mean / sum / min / max / std / var`.
        skipna: Use the nan-aware variant when True.

    Returns:
        dict: `{label: ndarray}` with one reduced `(B, R, C)` array per group.
    """
    func = require_backend_method(
        "resolve_dask_op", "DatasetCollection grouped reductions"
    )(op_name, skipna=skipna)
    groups = [
        data[np.nonzero(label_array == label)[0].tolist()] for label in ordered_labels
    ]
    reductions = [
        _gap_where_nothing_was_added(func(group, axis=0), group, op_name, skipna)
        for group in groups
    ]
    compute = require_backend_method("compute", "DatasetCollection grouped reductions")
    with _no_remarks_about_empty_cells():
        computed = compute(*reductions)
    return {
        label: np.asarray(reduced) for label, reduced in zip(ordered_labels, computed)
    }


def _grouped_reduce_time(
    data,
    label_array: np.ndarray,
    ordered_labels: list,
    op: str,
    *,
    skipna: bool,
    q: float | None,
    index: pd.DatetimeIndex,
    min_count: int = 0,
) -> dict:
    """Single-pass grouped reduction over the time axis for any `resample` / `reduce` op.

    The generalisation of :func:`_grouped_reduce` used by
    :meth:`DatasetCollection.resample`: it delegates each window to
    :func:`build_group_reduction` (so the six associative ops, `median` /
    `quantile` / `percentile`, `mode` and `trend` / `sens_slope` all
    share one code path) and still evaluates every window in a single
    :func:`dask.compute`, reading each source chunk once.

    Args:
        data: Lazy `(T, B, R, C)` dask cube.
        label_array: Per-timestep window labels, length `T`.
        ordered_labels: Unique window labels in output order.
        op: One of :data:`TIME_REDUCE_OPS`.
        skipna: Use the nan-aware variant when True.
        q: Level for `percentile` / `quantile`; `None` otherwise.
        index: Per-timestep timestamps, aligned with `label_array`; supplies
            each window's day offsets for the trend ops.
        min_count: Forwarded to :func:`build_group_reduction` so a window with fewer than
            `min_count` valid samples is no-data (`skipna` only); `0` gates nothing.

    Returns:
        dict: `{label: ndarray}` with one reduced `(B, R, C)` array per window.
    """
    build = require_backend_method(
        "build_group_reduction", "DatasetCollection.resample"
    )
    reductions = []
    for label in ordered_labels:
        positions = np.nonzero(label_array == label)[0]
        window_x = None
        if op in _TREND_OPS:
            stamps = index[positions]
            window_x = (stamps - stamps[0]) / np.timedelta64(1, "D")
        window = data[positions.tolist()]
        reduced = build(window, op, skipna=skipna, q=q, x=window_x, min_count=min_count)
        reductions.append(_gap_where_nothing_was_added(reduced, window, op, skipna))
    compute = require_backend_method("compute", "DatasetCollection.resample")
    with _no_remarks_about_empty_cells():
        computed = compute(*reductions)
    return {
        label: np.asarray(reduced) for label, reduced in zip(ordered_labels, computed)
    }


@contextlib.contextmanager
def _no_remarks_about_empty_cells() -> Iterator[None]:
    """Keep numpy from warning about the cells that have no value at any step.

    Their reduction is NaN, which is the right answer. Most stacks have such cells, such as the sea
    in a stack of rainfall. Other warnings, such as an overflow, still come through.
    """
    with warnings.catch_warnings():
        for remark in ("All-NaN slice", "invalid value encountered in divide"):
            warnings.filterwarnings("ignore", remark, RuntimeWarning)
        yield


def _gap_where_nothing_was_added(reduced: Any, cube: Any, op: str, skipna: bool) -> Any:
    """Return a reduction with NaN in the cells where a sum had no value to add.

    A sum that skips NaN is 0 for a cell without any value. That reads as a measured 0, such as a
    month without rain, and every other operation gives NaN there.

    Args:
        reduced: The reduction of `cube` over its first axis.
        cube: The steps that were reduced, with NaN in the gaps.
        op: The name of the operation. Only `"sum"` is changed.
        skipna: Whether the operation skipped NaN.

    Returns:
        `reduced`, still lazy. Whole numbers have no gaps and come back as they are.
    """
    if op == "sum" and skipna and np.issubdtype(cube.dtype, np.inexact):
        nothing = np.isnan(cube).all(axis=0)
        reduced = np.where(nothing, reduced.dtype.type(np.nan), reduced)
    return reduced


def _gaps_to_nan(stored: Any, numbers: Sequence[Any]) -> Any:
    """Return a cube with NaN in the cells that hold the no-data number of their band.

    Args:
        stored: The cube as the file holds it, numpy or dask. The bands are on the third axis from
            the end.
        numbers: The no-data number of each band, or `None` for a band that has none.

    Returns:
        The cube with its own floating type, or `float64` for whole numbers, which have no NaN.
        `stored` itself when no band has a number.
    """
    fills = tuple(numbers)
    floating = np.issubdtype(stored.dtype, np.inexact)
    out_dtype = stored.dtype if floating else np.dtype("float64")
    if all(is_nan_sentinel(number) for number in fills):
        result = stored
    elif isinstance(stored, np.ndarray):
        result = _gaps_to_nan_in_block(stored, numbers=fills, out_dtype=out_dtype)
    else:
        result = stored.map_blocks(
            _gaps_to_nan_in_block,
            numbers=fills,
            out_dtype=out_dtype,
            dtype=out_dtype,
            meta=np.empty((0,) * stored.ndim, dtype=out_dtype),
        )
    return result


def _gaps_to_nan_in_block(
    stored: np.typing.NDArray,
    *,
    numbers: tuple[Any, ...],
    out_dtype: np.dtype,
    block_info: dict[Any, Any] | None = None,
) -> np.typing.NDArray:
    """Do the work of :func:`_gaps_to_nan` for one block.

    It is a function of the module so that dask can send it to a worker.

    Args:
        stored: The values of the block.
        numbers: The no-data number of each band of the whole cube.
        out_dtype: The type of the result.
        block_info: Where the block is in the cube. dask fills it in, and a cube that is not split
            has none.

    Returns:
        np.ndarray: A copy of the block with NaN in its gaps.
    """
    first = 0 if block_info is None else block_info[None]["array-location"][-3][0]
    values = stored.astype(out_dtype, copy=True)
    for position in range(stored.shape[-3]):
        number = numbers[first + position]
        if not is_nan_sentinel(number):
            band = stored[..., position, :, :]
            values[..., position, :, :][is_stored_no_data(band, number)] = np.nan
    return values


def _own_or_shared(own: Sequence[Any], shared: Sequence[Any]) -> list[Any]:
    """Return the no-data number of each band of a timestep.

    Args:
        own: What the timestep declares, per band.
        shared: What the collection declares, for a band of which the timestep declares nothing.

    Returns:
        list: One number per band, or `None`.
    """
    return [
        number if number is not None else default
        for number, default in zip(own, shared, strict=True)
    ]


def _crs_equal(a: CRS | None, b: CRS | None) -> bool:
    """Return True if two CRS describe the same reference system (N2).

    ``pyproj.CRS.__eq__`` is strict: a file carrying an EPSG code and one carrying
    only an equivalent WKT string — so :meth:`RasterMeta.from_dataset` builds one via
    ``CRS.from_epsg`` and the other via ``CRS.from_wkt`` — can compare unequal even
    though the grids are co-registered. Treat them as equal when both resolve to the
    same EPSG code, falling back to pyproj's own equality otherwise. Used by
    :meth:`DatasetCollection._validate_headers` so a valid input is not rejected on a
    cosmetic CRS-encoding difference.
    """
    # Either side may be None now that a CRS-less raster reports no CRS
    # (ARC-26). Two absent CRSes match; one absent and one present do not, and
    # must not reach `.to_epsg()`.
    if a is None or b is None:
        return a is None and b is None
    if a == b:
        return True
    epsg_a, epsg_b = a.to_epsg(), b.to_epsg()
    return epsg_a is not None and epsg_a == epsg_b


def _lazy_timestep(
    path: str | Path,
    meta: RasterMeta,
    gdal_env: dict[str, str] | None,
    lock: Any,
    open_options: tuple[str, ...] | None = None,
    numbers: Sequence[Any] | None = None,
):
    """Build a spatially-tiled `(B, Y, X)` dask array for one timestep (ARC-45).

    Reuses :func:`pyramids.dataset.ops.io._read_chunk`, so each dask block reads only
    its own window (`ReadAsArray(xoff, yoff, xsize, ysize)`) through a path-keyed
    :class:`CachingFileManager`. Stacking these along time gives a `(T, B, Y, X)`
    cube tiled on `(Y, X)` — so a time-axis reduction tiles spatially instead of
    holding whole rasters, and a single raster larger than RAM is read tile-by-tile
    instead of failing outright. Module-level so the graph stays pickle-safe (only
    the path + config dict cross the wire).

    Args:
        path: The backing file for this timestep.
        meta: The collection's picklable :class:`RasterMeta` (shape / dtype / native
            block size), assumed uniform across timesteps.
        gdal_env: The collection's persisted signer GDAL config, installed inside each
            worker around the open + read (a no-op when empty).
        lock: The IO lock guarding this file's shared GDAL handle. Callers pass one
            lock per distinct path so duplicate-path timesteps (which share a
            `FILE_CACHE` slot) serialise their tile reads on the same handle (L4).
        open_options: GDAL open options the collection was opened with, applied to
            every reopen of the file, or `None`.
        numbers: See :func:`_unpack_lazy_timestep`.

    Returns:
        dask.array.Array: A lazy `(B, Y, X)` array tiled on the spatial axes, in
            physical units: the blocks read stored counts and
            :func:`_unpack_lazy_timestep` unpacks them with this file's own recipe
            (`float64` when a band is packed, the stored dtype otherwise).
    """
    band_count, rows, cols = meta.shape
    dtype = np.dtype(meta.dtype)
    block_w, block_h = meta.block_size[0] if meta.block_size else (cols, rows)
    manager = CachingFileManager(
        gdal_raster_open,
        str(path),
        "read_only",
        kwargs={"open_options": open_options} if open_options else None,
        lock=False,
        manager_id=str(path),
    )
    # The normalize_chunks + map_blocks graph over the pickle-safe _read_chunk reader is assembled
    # by the pyramids-lazy backend; this builds one timestep's spatially-tiled (B, Y, X) cube in
    # stored counts, which _unpack_lazy_timestep then puts into physical units.
    stored = require_backend_method("read_raster_array_lazy", _DATA_OP)(
        _read_chunk,
        manager=manager,
        chunks="auto",
        shape=(band_count, rows, cols),
        previous_chunks=(1, block_h, block_w),
        dtype=dtype,
        lock=lock,
        band=None,
        single_band=False,
        gdal_env=gdal_env or None,
    )
    return _unpack_lazy_timestep(
        stored, path, band_count, gdal_env, open_options, numbers
    )


def _unpack_lazy_timestep(
    stored: Any,
    path: str | Path,
    band_count: int,
    gdal_env: dict[str, str] | None,
    open_options: tuple[str, ...] | None,
    numbers: Sequence[Any] | None = None,
) -> Any:
    """Put one timestep's lazy cube into physical units, with that file's own recipe.

    `data` and every temporal reduction built on it (`mean`, `sum`, the grouped ones)
    read through this path, which reads raw `ReadAsArray` blocks. Left alone it answered
    in stored counts while `values` / `head` / `tail` -- which read through `read_array`
    -- answered physically: `col.mean()` gave 150 where `col.values.mean(0)` gave 3.0,
    two spellings of one question that agreed on main.

    The recipe comes from the file's own header, per band, because each timestep is its
    own file and nothing requires them to share a packing. Only metadata is opened here;
    the pixels stay lazy, and the transform is dask arithmetic on the blocks. A band that
    declares nothing -- or declares something unusable -- is left as stored.

    Args:
        stored: The `(bands, rows, cols)` dask array of stored counts.
        path: The timestep's file.
        band_count: How many bands it holds.
        gdal_env: The collection's GDAL configuration, installed around the header
            open (for a remote file), or `None`.
        open_options: GDAL open options the collection was opened with, or `None`.
        numbers: The collection's no-data number of each band. When given, NaN replaces the
            cells that hold the number their band declares in this file, or this one where the
            file declares none. It has to happen here, because unpacking changes the number with
            the other cells. `None` (default) leaves every cell as it is.

    Returns:
        The lazy `float64` cube in physical units -- a band with no usable recipe gets
        the identity -- or the cube in its stored units when no band is packed. That one
        keeps its dtype, except for whole numbers that got a `NaN` from `numbers`.

    Raises:
        RuntimeError: GDAL cannot open the file's header (the same failure the lazy
            blocks would hit when computed).
    """
    # The same credential scoping the chunk reads use (`_read_chunk` installs
    # `cloud_config_from_env(gdal_env, path=...)`), so a signed remote file's header is
    # opened exactly as its pixels will be -- a plain `gdal.config_options` could send
    # different credentials, or none, for the one request that reads the recipe.
    with cloud_config_from_env(gdal_env, path=str(path)):
        header = gdal_raster_open(str(path), "read_only", open_options=open_options)
        pairs = [
            (header.GetRasterBand(i).GetScale(), header.GetRasterBand(i).GetOffset())
            for i in range(1, band_count + 1)
        ]
        declared = [
            header.GetRasterBand(i).GetNoDataValue() for i in range(1, band_count + 1)
        ]
        header = None
    if numbers is not None:
        stored = _gaps_to_nan(stored, _own_or_shared(declared, numbers))
    return _unpack_bands(stored, pairs)


def _unpack_bands(stored: Any, pairs: Sequence[tuple[Any, Any]]) -> Any:
    """Put a `(bands, rows, cols)` cube of stored counts into physical units.

    Args:
        stored: The cube, numpy or dask.
        pairs: The `(scale, offset)` of each band, as GDAL answers them.

    Returns:
        The `float64` cube, or `stored` unchanged when no band is packed.
    """
    usable = [(None, None) if _is_identity_packing(*pair) else pair for pair in pairs]
    if all(scale is None and offset is None for scale, offset in usable):
        return stored
    scale = np.asarray(
        [1.0 if s is None else s for s, _ in usable], dtype=np.float64
    ).reshape(-1, 1, 1)
    offset = np.asarray(
        [0.0 if o is None else o for _, o in usable], dtype=np.float64
    ).reshape(-1, 1, 1)
    return apply_unpack(stored, scale, offset)


def _named_op(method_name: str, *args: Any, **kwargs: Any):
    """A per-timestep callable that dispatches `Dataset.<method_name>`.

    `_apply_operator` drives every per-timestep operation through a
    `per_step(dataset, compute)` callable. Operations that simply forward to a
    named `Dataset` method built that callable by hand, each with its own inline
    `dask` import for the deferred arm.

    `method_name` is a dotted path to the engine method, such as `"spatial.crop"` or
    `"analysis.apply"`. `Dataset` has no method of the bare name.

    What goes into the graph is :func:`~pyramids.base._engine_path.call_operation` with the
    dataset and the path, because a bound engine method does not survive the trip to a worker.

    Args:
        method_name: Dotted engine path to call on each timestep (`"spatial.crop"`,
            `"spatial.align"`, `"spatial.to_crs"`, `"analysis.apply"`).
        *args: Positional arguments forwarded to the per-timestep call.
        **kwargs: Keyword arguments forwarded to the per-timestep call.

    Returns:
        A `per_step(dataset, compute)` callable for :meth:`_apply_operator`.
    """

    def per_step(dataset: Dataset, do_compute: bool) -> Any:
        if do_compute:
            return call_operation(dataset, method_name, *args, **kwargs)
        return require_backend_method(
            "delayed", "DatasetCollection operations (compute=False)"
        )(call_operation, dataset, method_name, *args, **kwargs)

    return per_step


def _target_epsg(to_epsg: int | str | Any) -> int | None:
    """Return the integer EPSG for ``to_epsg``, or ``None`` for a non-EPSG CRS.

    Lets :meth:`DatasetCollection.to_crs` decide whether the plan-once
    :class:`~pyramids.dataset.ops.reproject.Reprojector` (int-EPSG only) applies, or
    the direct per-timestep path must handle a target CRS with no EPSG code (ARC-54).
    """
    if isinstance(to_epsg, int):
        return to_epsg
    try:
        # `epsg_from_user_input` also heals codes only GDAL's PROJ database
        # carries, which pyproj alone cannot look up (issue #943).
        return epsg_from_user_input(to_epsg)
    except (TypeError, ValueError):
        # `ValueError` already covers `CRSError`, which subclasses it, so naming both
        # would be redundant. That is the documented no-EPSG path: a target CRS with
        # no EPSG code (orthographic, Robinson, a bespoke proj4) is exactly what this
        # function reports `None` for, and it now arrives as a raise rather than a
        # `None` return, so the branch carries no `no cover` pragma. `TypeError` keeps
        # the original defensive breadth for an input that is not CRS-like at all,
        # which this helper has always answered `None` for rather than propagating.
        return None


def _agree_on_one_sentinel(datasets: list[Dataset]) -> None:
    """Give every timestep of a stack the same no-data value, in place.

    A collection declares one sentinel -- `base.no_data_value` -- and everything
    that reads the stack through it (reductions, `count_domain_cells`,
    `to_netcdf`, `to_zarr`, plotting) applies that one value to every step. So
    a stack whose steps disagree is read wrongly rather than incompletely: with
    `t0` declaring `-9999` and `t1` declaring `-32768`, a genuine `-9999`
    observation in `t1` reads as a gap and `t1`'s actual gaps read as data.

    `crop`, `to_crs` and `align` produce such a stack from steps that declare
    nothing. They derive a fill against each raster's own values, so two
    timesteps of the same variable get different answers whenever one of them
    happens to contain the other's fill. The steps are reconciled here instead
    of at each call site: a value free across every step is chosen, each step's
    own fill cells are rewritten to it, and all of them then declare it. A step
    that is a read-only view, as `to_crs` gives, is replaced by a copy first.

    A step that uses every value of its type has a mask instead of a fill. The
    fill of another step is then a real value of this one, so the other steps
    get a mask as well, and none of them declares a value.

    A stack whose steps already agree returns immediately, so this is only paid
    for where it is needed. So does one where a step declares nothing and has no
    mask either, since there is no fill to reconcile and imposing one would
    invent a sentinel the sources never had.

    Args:
        datasets: One `Dataset` per timestep, modified in place.

    Raises:
        NoDataValueError: No value is free across every timestep, so the stack
            cannot be given a sentinel that does not collide with real data.
    """
    if len(datasets) < 2:
        return
    _mask_all_or_none(datasets)
    declared = [ds.no_data_value for ds in datasets]
    if any(value is None for row in declared for value in row):
        return
    for band in range(datasets[0].band_count):
        fills = [row[band] for row in declared]
        if all(is_stored_no_data(np.asarray(fills[0]), other) for other in fills[1:]):
            continue
        # `unpack=False`: this whole function is defined in stored units -- the
        # sentinels it compares, the `numpy_dtype` it asks `free_no_data` to fit a
        # replacement into, and the band it writes the array back to. A physical
        # read matched no sentinel (so the reconciliation silently did nothing) and
        # then rounded the physical values into the stored band, destroying the
        # counts of every packed timestep it touched.
        arrays = [
            np.asarray(ds.io.read_array(band=band, unpack=False)) for ds in datasets
        ]
        # Judged against real observations only: each step's own fill cells are
        # the thing being replaced, so counting them would rule out every
        # candidate already in use and force a needless third value.
        real = np.concatenate(
            [
                array[~is_stored_no_data(array, fill)].ravel()
                for array, fill in zip(arrays, fills, strict=True)
            ]
        )
        dtype = np.dtype(datasets[0].numpy_dtype[band])
        agreed = free_no_data(dtype, fills, real)
        if agreed is None:
            raise NoDataValueError(
                f"the timesteps of this {dtype.name} stack declare different "
                "no-data values and no value is free across all of them, so "
                "the stack cannot be read through one sentinel; declare a "
                "no-data value the data does not use before cropping"
            )
        for index, (array, fill) in enumerate(zip(arrays, fills, strict=True)):
            if datasets[index].access == "read_only":
                datasets[index] = datasets[index].copy()
            dataset = datasets[index]
            array[is_stored_no_data(array, fill)] = agreed
            dataset.io.write_array(array, band=band)
            dataset.bands._change_no_data_value_attr(band, dtype.type(agreed))


def _mask_all_or_none(datasets: list[Dataset]) -> None:
    """Give every timestep a mask when one of them has one, in place.

    Args:
        datasets: One `Dataset` per timestep. See :func:`_agree_on_one_sentinel`.
    """
    masked = [counted_cells(ds.raster) is not None for ds in datasets]
    if any(masked):
        for index, dataset in enumerate(datasets):
            if not masked[index]:
                datasets[index] = _marked_by_a_mask(dataset)


def _marked_by_a_mask(dataset: Dataset) -> Dataset:
    """A timestep whose gaps a mask marks, and not a no-data value.

    Args:
        dataset: The timestep. Its bands have to have their gaps in the same cells,
            as a warp leaves them, because they share one mask.

    Returns:
        Dataset: A copy that declares no no-data value, with `0` and a mask in the
        gaps. `dataset` itself when a band declares nothing, or the gaps of its
        bands differ.
    """
    result = dataset
    declared = dataset.no_data_value
    if None not in declared:
        cells = np.asarray(dataset.io.read_array(unpack=False, squeeze=False))
        gaps = np.stack(
            [is_stored_no_data(band, fill) for band, fill in zip(cells, declared)]
        )
        if (gaps == gaps[0]).all():
            result = dataset.copy()
            for index, band in enumerate(cells):
                target = result.raster.GetRasterBand(index + 1)
                target.DeleteNoDataValue()
                target.WriteArray(np.where(gaps[0], 0, band).astype(band.dtype))
                result._no_data_value[index] = None
            give_mask(result.raster, ~gaps[0])
    return result


def _as_source(path: Any) -> str:
    """A path as GDAL spells it, so the credential gate recognises it.

    A `Path` on Windows renders with backslash separators, which match no
    VSI prefix -- the gate would read a remote file as local and skip the
    credentials it needs.

    Args:
        path: A timestep path, as a string or `Path`.

    Returns:
        str: The path with forward slashes.
    """
    return str(path).replace("\\", "/")


class _CollectionEngine:
    """Base for the DatasetCollection accessor engines.

    Holds a plain reference to the collection. The accessors (`dc.spatial`, `dc.io`, ...) are
    properties that build a new engine each time, and the collection stores none, so there is no
    reference cycle.

    Subclasses group the collection's stack-aware methods by concern. The analytics on `dc.series`
    are implemented there, and the collection calls them. The other members still forward to the
    collection. Which ones, and why that is not the finished state, is in
    `docs/adr/0008-engine-ownership.md`.

    Unlike `_Engine` and `_MeshEngine` this has no `__reduce__`, which turns a pickled engine into
    a placeholder without methods. A collection opened from files pickles as its paths, so its
    engines do too, and `dc.series.head` still works on the other side. With a placeholder it
    would not.
    """

    __slots__ = ("_dc",)

    def __init__(self, collection: DatasetCollection) -> None:
        self._dc = collection


class _ColSpatial(_CollectionEngine):
    """Stack-wide spatial operations, applied to every timestep. Accessed as ``dc.spatial``."""

    def align(self, *args: Any, **kwargs: Any) -> Any:
        """Align every timestep to a template. See :meth:`DatasetCollection.align`."""
        return self._dc.align(*args, **kwargs)

    def crop(self, *args: Any, **kwargs: Any) -> Any:
        """Crop every timestep to a mask/extent. See :meth:`DatasetCollection.crop`."""
        return self._dc.crop(*args, **kwargs)

    def to_crs(self, *args: Any, **kwargs: Any) -> Any:
        """Reproject every timestep. See :meth:`DatasetCollection.to_crs`."""
        return self._dc.to_crs(*args, **kwargs)


class _ColIO(_CollectionEngine):
    """Reading, writing and export of the stack. Accessed as ``dc.io``."""

    def to_file(self, *args: Any, **kwargs: Any) -> Any:
        """Write the stack to per-timestep files. See :meth:`DatasetCollection.to_file`."""
        return self._dc.to_file(*args, **kwargs)

    def to_zarr(self, *args: Any, **kwargs: Any) -> Any:
        """Write the stack to a Zarr store. See :meth:`DatasetCollection.to_zarr`."""
        return self._dc.to_zarr(*args, **kwargs)

    def to_netcdf(self, *args: Any, **kwargs: Any) -> Any:
        """Write the stack to a NetCDF file. See :meth:`DatasetCollection.to_netcdf`."""
        return self._dc.to_netcdf(*args, **kwargs)

    def to_kerchunk(self, *args: Any, **kwargs: Any) -> Any:
        """Write a kerchunk reference for the stack. See :meth:`DatasetCollection.to_kerchunk`."""
        return self._dc.to_kerchunk(*args, **kwargs)

    def close(self, *args: Any, **kwargs: Any) -> Any:
        """Release the stack's GDAL handles. See :meth:`DatasetCollection.close`."""
        return self._dc.close(*args, **kwargs)


class _ColGlyph(_CollectionEngine):
    """Visualization of the stack (via cleopatra). Accessed as ``dc.glyph``."""

    def plot(self, *args: Any, **kwargs: Any) -> Any:
        """Render the stack (an animation for a collection). See :meth:`DatasetCollection.plot`."""
        return self._dc.plot(*args, **kwargs)

    def animate(self, *args: Any, **kwargs: Any) -> Any:
        """Animate the stack's rasters as frames. See :meth:`DatasetCollection.animate`."""
        return self._dc.animate(*args, **kwargs)


class _ColAnalysis(_CollectionEngine):
    """Transforms across the stack. Accessed as ``dc.analysis``."""

    def apply(self, *args: Any, **kwargs: Any) -> Any:
        """Apply a ufunc across the stack. See :meth:`DatasetCollection.apply`."""
        return self._dc.apply(*args, **kwargs)

    def clip(self, *args: Any, **kwargs: Any) -> Any:
        """Clamp every timestep's values. See :meth:`DatasetCollection.clip`."""
        return self._dc.clip(*args, **kwargs)

    def merge(self, *args: Any, **kwargs: Any) -> Any:
        """Merge the stack. See :meth:`DatasetCollection.merge`."""
        return self._dc.merge(*args, **kwargs)

    def extract_series(self, *args: Any, **kwargs: Any) -> Any:
        """Extract a series at features. See :meth:`DatasetCollection.extract_series`."""
        return self._dc.extract_series(*args, **kwargs)


class _ColSeries(_CollectionEngine):
    """Operations along the time axis: reduction, selection and analytics. Accessed as `dc.series`.

    The analytics, from `mann_kendall` on, are implemented here. The reductions and selectors above
    them call the collection's method of the same name.

    Examples:
        - The running total of three steps, and the step each pixel peaks at:
            ```python
            >>> import numpy as np
            >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
            >>> geo_ref = GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326)
            >>> steps = [
            ...     Dataset.from_array(np.full((2, 2), value), geo_ref=geo_ref, no_data_value=-9999.0)
            ...     for value in (1.0, 2.0, 4.0)
            ... ]
            >>> dc = DatasetCollection(steps[0], len(steps), datasets=steps)
            >>> dc.series.cumsum().values[:, 0, 0].tolist()
            [1.0, 3.0, 7.0]
            >>> dc.series.argmax().io.read_array().tolist()
            [[2, 2], [2, 2]]

            ```
    """

    def mean(self, *args: Any, **kwargs: Any) -> Any:
        """Mean over the time axis. See :meth:`DatasetCollection.mean`."""
        return self._dc.mean(*args, **kwargs)

    def std(self, *args: Any, **kwargs: Any) -> Any:
        """Standard deviation over the time axis. See :meth:`DatasetCollection.std`."""
        return self._dc.std(*args, **kwargs)

    def sum(self, *args: Any, **kwargs: Any) -> Any:
        """Sum over the time axis. See :meth:`DatasetCollection.sum`."""
        return self._dc.sum(*args, **kwargs)

    def min(self, *args: Any, **kwargs: Any) -> Any:
        """Minimum over the time axis. See :meth:`DatasetCollection.min`."""
        return self._dc.min(*args, **kwargs)

    def max(self, *args: Any, **kwargs: Any) -> Any:
        """Maximum over the time axis. See :meth:`DatasetCollection.max`."""
        return self._dc.max(*args, **kwargs)

    def var(self, *args: Any, **kwargs: Any) -> Any:
        """Variance over the time axis. See :meth:`DatasetCollection.var`."""
        return self._dc.var(*args, **kwargs)

    def resample(self, *args: Any, **kwargs: Any) -> Any:
        """Resample the time axis by a calendar frequency. See :meth:`DatasetCollection.resample`."""
        return self._dc.resample(*args, **kwargs)

    def reduce(self, *args: Any, **kwargs: Any) -> Any:
        """Collapse the whole time axis to one grid. See :meth:`DatasetCollection.reduce`."""
        return self._dc.reduce(*args, **kwargs)

    def reduce_time(self, *args: Any, **kwargs: Any) -> Any:
        """Deprecated alias of :meth:`resample`. See :meth:`DatasetCollection.reduce_time`."""
        return self._dc.reduce_time(*args, **kwargs)

    def first(self, *args: Any, **kwargs: Any) -> Any:
        """First timestep as a Dataset. See :meth:`DatasetCollection.first`."""
        return self._dc.first(*args, **kwargs)

    def last(self, *args: Any, **kwargs: Any) -> Any:
        """Last timestep as a Dataset. See :meth:`DatasetCollection.last`."""
        return self._dc.last(*args, **kwargs)

    def iloc(self, *args: Any, **kwargs: Any) -> Any:
        """Timestep at a position as a Dataset. See :meth:`DatasetCollection.iloc`."""
        return self._dc.iloc(*args, **kwargs)

    def head(self, *args: Any, **kwargs: Any) -> Any:
        """First `n` timestep arrays. See :meth:`DatasetCollection.head`."""
        return self._dc.head(*args, **kwargs)

    def tail(self, *args: Any, **kwargs: Any) -> Any:
        """Last `n` timestep arrays. See :meth:`DatasetCollection.tail`."""
        return self._dc.tail(*args, **kwargs)

    def groupby(self, *args: Any, **kwargs: Any) -> Any:
        """Group timesteps by label (the group exposes the same reduction surface).

        See :meth:`DatasetCollection.groupby`.
        """
        return self._dc.groupby(*args, **kwargs)

    def mann_kendall(
        self, times: Sequence, *, alpha: float = DEFAULT_MANN_KENDALL_ALPHA
    ) -> Dataset:
        """Per-pixel Mann-Kendall trend test over the whole stack, grid-attached.

        The standard non-parametric trend test paired with Sen's slope for climate /
        hydrology / remote-sensing trend mapping. Runs
        :func:`~pyramids.base._timeseries.mann_kendall_axis` over the time axis of `data`
        and surfaces the existing `resample(op="sens_slope")` magnitude in one grid-attached
        :class:`~pyramids.dataset.Dataset`.

        Gaps (`NaN` and the collection's declared sentinel) are excluded per pixel; a pixel
        with fewer than 4 valid steps comes back `NaN` for `tau`, `p_value` and `direction`,
        and with fewer than 2 for `sens_slope` too. The whole stack is read into memory and
        reduced with numpy — no `[lazy]` extra is needed.

        Args:
            times: Per-timestep timestamps, length `time_length`, anything
                :func:`pandas.to_datetime` accepts. Only Sen's slope uses their spacing; the
                Mann-Kendall statistic depends on the value order alone.
            alpha: Two-sided significance level deciding the `direction` band (default `0.05`).

        Returns:
            Dataset: A grid-attached dataset whose bands are, in order, `tau`, `p_value`,
            `direction` (`-1` / `0` / `+1` for a significant decrease / no significant
            trend / significant increase at `alpha`), `sens_slope` (value-units per day).
            A multi-band stack yields these four per input band, band-major.

        Raises:
            ValueError: `len(times)` does not match `time_length`, or `times` has an
                unparseable / `NaT` entry.

        Examples:
            - A strictly increasing stack is a significant upward trend:
                ```python
                >>> coll.series.mann_kendall(times)  # doctest: +SKIP
                ```
        """
        # Validate times before the expensive per-pixel pass, matching harmonic's order.
        day_offsets = self._time_offsets(times)
        cube = self._stacked_cube()
        ndv = self._cube_nodata()
        tau, p_value, _s, direction = mann_kendall_axis(
            cube, axis=0, nodata=ndv, alpha=alpha
        )
        sens = theil_sen_axis(cube, day_offsets, axis=0, nodata=ndv)
        return self._wrap_reduced(np.stack([tau, p_value, direction, sens], axis=0))

    def harmonic(
        self,
        times: Sequence,
        *,
        n_harmonics: int = 2,
        period: float = DEFAULT_HARMONIC_PERIOD,
    ) -> Dataset:
        """Per-pixel harmonic (seasonal) decomposition over the stack, grid-attached.

        Fits `mean + linear trend + K` harmonics per pixel through
        :func:`~pyramids.base._timeseries.harmonic_axis` and returns their amplitude / phase
        plus the residual spread in one grid-attached :class:`~pyramids.dataset.Dataset`.
        Underlies phenology (green-up timing), de-seasonalising and seasonal gap-filling.

        The whole stack is read into memory and fitted with numpy — no `[lazy]` extra is
        needed. Gaps (`NaN` and the declared sentinel) are excluded per pixel; a pixel with
        fewer than `2*n_harmonics + 2` valid steps comes back `NaN` on every band.

        Args:
            times: Per-timestep timestamps, length `time_length`, anything
                :func:`pandas.to_datetime` accepts; converted to day offsets so `period` is
                read in days.
            n_harmonics: Number of harmonics `K` (`>= 1`).
            period: The fundamental period in days (default `365.25`, the annual cycle).

        Returns:
            Dataset: A grid-attached dataset of `2*n_harmonics + 1` bands in order
            `amp_1, phase_1, …, amp_K, phase_K, resid_sigma` — amplitudes in the data's units,
            phases in radians (`amp_k·cos(2πk t/period − phase_k)`), `resid_sigma` the RMS
            residual. A multi-band stack yields these per input band, band-major.

        Raises:
            ValueError: `len(times)` does not match `time_length`, `times` has an
                unparseable / `NaT` entry, or `n_harmonics` is below 1.

        Examples:
            - Fit the annual and semiannual cycle per pixel:
                ```python
                >>> coll.series.harmonic(times, n_harmonics=2)  # doctest: +SKIP
                ```
        """
        day_offsets = self._time_offsets(times)
        bands = harmonic_axis(
            self._stacked_cube(),
            day_offsets,
            axis=0,
            n_harmonics=n_harmonics,
            period=period,
            nodata=self._cube_nodata(),
        )
        return self._wrap_reduced(bands)

    def anomaly(
        self,
        times: Sequence,
        *,
        climatology: str = "month",
        z: bool = True,
    ) -> DatasetCollection:
        """Per-pixel anomaly / z-score against a per-calendar-group climatology.

        How unusual each step is versus the normal for its calendar period — the standard
        drought / heatwave / departure map. Runs
        :func:`~pyramids.base._timeseries.anomaly_axis` per pixel and, because the operation
        **keeps the time axis**, returns a new :class:`DatasetCollection` of the same length
        (hence a method, not a windowed :meth:`resample` op).

        The whole stack is read into memory and reduced with numpy — no `[lazy]` extra is
        needed. Gaps (`NaN` and the declared sentinel) stay gaps; under `z=True` a calendar
        group with fewer than two valid samples, or zero spread, yields `NaN` for its steps.
        The grouping reads the calendar off `times` directly, so a `cftime` model calendar
        (e.g. `360_day`) groups day-of-year correctly.

        Args:
            times: Per-timestep timestamps, length `time_length`. Datetime-like
                (`datetime64`, :class:`pandas.Timestamp`, or `cftime`); the calendar fields
                drive the grouping, so unlike the other methods these are **not** reduced to day
                offsets.
            climatology: `"month"` (group by calendar month) or `"doy"` (day-of-year).
            z: Standardise by each group's standard deviation (a z-score) when `True`;
                otherwise the plain anomaly `x − mu`.

        Returns:
            DatasetCollection: A collection of the same length, each timestep the anomaly of the
            input step, carrying the collection's geotransform / CRS and a `NaN` no-data value
            (anomalies are signed floats whose gaps are `NaN`).

        Raises:
            ValueError: `len(times)` does not match `time_length`; `climatology` is
                neither `"month"` nor `"doy"`; or an entry of `times` cannot be parsed as
                a date (the calendar grouping parses `times` directly, so — unlike
                :meth:`mann_kendall` / :meth:`harmonic` — an unparseable entry surfaces as
                numpy's own parse `ValueError` rather than the "unparseable / NaT" message).

        Examples:
            - Monthly standardised anomalies over a scene stack:
                ```python
                >>> coll.series.anomaly(times, climatology="month", z=True)  # doctest: +SKIP
                ```
        """
        time_list = self._check_times_length(times)
        result = anomaly_axis(
            self._stacked_cube(),
            time_list,
            axis=0,
            climatology=climatology,
            z=z,
            nodata=self._cube_nodata(),
        )
        return self._wrap_same_length(result)

    def polyfit(self, times: Sequence, deg: int) -> Dataset:
        """Per-pixel least-squares polynomial fit over the stack, grid-attached.

        Fits a degree-`deg` polynomial through each pixel's time series with
        :func:`~pyramids.base._timeseries.polyfit_axis` — the collection sibling of
        :meth:`NetCDFBase.polyfit <pyramids.netcdf.NetCDFBase.polyfit>` — and returns its coefficients
        as a grid-attached :class:`~pyramids.dataset.Dataset`. A linear fit (`deg=1`) is the
        plain trend map; higher degrees capture curvature.

        The whole stack is read into memory and fitted with numpy — no `[lazy]` extra is
        needed. Gaps (`NaN` and the declared sentinel) are excluded per pixel; a pixel with
        fewer than `deg + 1` valid steps comes back `NaN` on every coefficient.

        Args:
            times: Per-timestep timestamps, length `time_length`, anything
                :func:`pandas.to_datetime` accepts; converted to day offsets, so the slope of a
                `deg=1` fit is per day.
            deg: Polynomial degree (`>= 0`). `1` is a linear trend.

        Returns:
            Dataset: A grid-attached dataset of `deg + 1` coefficient bands, **highest power
            first** — the order :func:`numpy.polyfit` returns, so `polyfit(times, 1)` gives
            `[slope, intercept]`. A multi-band stack yields these per input band, band-major.
            Floats declaring `NaN` no-data.

        Raises:
            ValueError: `len(times)` does not match `time_length`, `times` has an
                unparseable / `NaT` entry, `deg` is negative, or the stack is shorter than
                `deg + 1` steps.

        Examples:
            - A linear trend map, slope first:
                ```python
                >>> coll.series.polyfit(times, 1)  # doctest: +SKIP
                ```
        """
        day_offsets = self._time_offsets(times)
        bands = polyfit_axis(
            self._stacked_cube(), day_offsets, deg, axis=0, nodata=self._cube_nodata()
        )
        return self._wrap_reduced(bands)

    def rank(self, *, pct: bool = False) -> DatasetCollection:
        """Per-pixel rank of each step over the whole stack, a same-length collection.

        Ranks every pixel's value against its own time series with
        :func:`~pyramids.base._timeseries.rank_axis` — the collection sibling of
        :meth:`NetCDFBase.rank <pyramids.netcdf.NetCDFBase.rank>`. Because the operation **keeps the
        time axis** (each step gets a rank), it returns a new :class:`DatasetCollection` of the
        same length rather than a single grid.

        The whole stack is read into memory and reduced with numpy — no `[lazy]` extra is
        needed. Ranks run from `1`, tied values share their mean rank, and gaps (`NaN` and
        the declared sentinel) are excluded rather than ranked — a gap stays `NaN`.

        Args:
            pct: Divide each rank by the count of valid steps in its pixel, giving values in
                `(0, 1]` instead of `1..n`.

        Returns:
            DatasetCollection: A collection of the same length, each step the rank of the input
            step, carrying the collection's geotransform / CRS and a `NaN` no-data value.

        Examples:
            - The rank series of each pixel over time:
                ```python
                >>> coll.series.rank()  # doctest: +SKIP
                ```
        """
        ranks = rank_axis(
            self._stacked_cube(), axis=0, nodata=self._cube_nodata(), pct=pct
        )
        return self._wrap_same_length(ranks)

    def diff(
        self, n: int = 1, *, times: Sequence | None = None, lazy: bool | None = None
    ) -> DatasetCollection:
        """Per-pixel discrete difference along time — the collection shortens by `n`.

        The step-to-step change over the stack (`x[t] - x[t-1]` for `n=1`), via
        :func:`~pyramids.base._reductions.diff_axis` — the collection sibling of
        :meth:`NetCDFBase.diff <pyramids.netcdf.NetCDFBase.diff>`. The returned collection has `n`
        fewer steps, each labelled with the **later** step of the pair it was built from
        (`times[n:]`), matching xarray's `diff` labelling.

        By default the whole stack is differenced in memory with numpy; with the pyramids-lazy
        backend installed it streams chunk-wise over `data` (see `lazy`). A difference that
        touches a gap (`NaN` or the declared sentinel) is a gap.

        Args:
            n: The order — how many times the difference is taken (`>= 0`). `0` returns the
                stack unchanged.
            times: Optional per-timestep timestamps, length `time_length`. When given, the
                result carries `times[n:]` as its time axis; otherwise `time` is sliced
                the same way (or stays `None`).
            lazy: Cube backing the difference — `None` (default) streams over `data` when
                the pyramids-lazy backend is installed, else reads eagerly; `True` forces the
                streaming path (raising when the backend is absent); `False` forces the eager
                read. The result is identical either way.

        Returns:
            DatasetCollection: A collection of `time_length - n` steps carrying the base
            geotransform / CRS and a `NaN` no-data value.

        Raises:
            ValueError: `n` is negative, `n >= time_length` (nothing would remain), or
                `times` is given with the wrong length.

        Examples:
            - The year-on-year change of each pixel:
                ```python
                >>> coll.series.diff(1)  # doctest: +SKIP
                ```
        """
        labels = self._check_times_length(times) if times is not None else self._dc.time
        diffs = diff_axis(self._cube(lazy=lazy), n, axis=0, nodata=self._cube_nodata())
        sliced = list(labels)[n:] if labels is not None else None
        return self._wrap_series(diffs, time=sliced)

    def cumsum(
        self, *, skipna: bool = True, lazy: bool | None = None
    ) -> DatasetCollection:
        """Per-pixel running total along time, a same-length collection.

        The cumulative sum of each pixel's series through
        :func:`~pyramids.base._reductions.cumsum_axis` — the collection sibling of
        :meth:`NetCDFBase.cumsum <pyramids.netcdf.NetCDFBase.cumsum>`. Because the running total **keeps
        the time axis**, the result is a :class:`DatasetCollection` of the same length.

        By default the whole stack is totalled in memory with numpy; with the pyramids-lazy
        backend installed it streams chunk-wise over `data` (see `lazy`).

        Args:
            skipna: Skip gaps (`True`, the default): a gap adds nothing and holds the total so
                far, and a step before a pixel's first valid cell stays `NaN` rather than
                becoming `0`. `False` adds the stored values as numpy does, gaps included.
            lazy: Cube backing the total — `None` (default) streams over `data` when the
                pyramids-lazy backend is installed, else reads eagerly; `True` forces the
                streaming path (raising when the backend is absent); `False` forces the eager
                read. The result is identical either way.

        Returns:
            DatasetCollection: A same-length collection carrying the base geotransform / CRS; a
            `NaN` no-data value when `skipna` is `True` (its gaps are `NaN`).

        Examples:
            - The accumulated total of each pixel over time:
                ```python
                >>> coll.series.cumsum()  # doctest: +SKIP
                ```
        """
        totals = cumsum_axis(
            self._cube(lazy=lazy), axis=0, nodata=self._cube_nodata(), skipna=skipna
        )
        return self._wrap_same_length(totals)

    def ffill(self, *, limit: int | None = None) -> DatasetCollection:
        """Carry each pixel's last valid value forward into the gaps after it, along time.

        Forward gap-fill through :func:`~pyramids.base._reductions.pushed` — the collection
        sibling of :meth:`NetCDFBase.ffill <pyramids.netcdf.NetCDFBase.ffill>`. The stack keeps its
        length; only gaps change, and only those with a valid step before them — a gap before a
        pixel's first valid step has nothing to take and stays a gap.

        The whole stack is read into memory and filled with numpy — no `[lazy]` extra is
        needed.

        Args:
            limit: How many consecutive gaps one valid step may fill, or `None` for no limit.
                A run longer than `limit` keeps the gaps beyond it.

        Returns:
            DatasetCollection: A same-length collection carrying the base geotransform / CRS and
            a `NaN` no-data value (a gap the fill could not reach is still `NaN`).

        Examples:
            - Carry the last observation forward over missing steps:
                ```python
                >>> coll.series.ffill()  # doctest: +SKIP
                ```
        """
        data = gaps_as_nan(self._stacked_cube(), self._cube_nodata())
        filled = pushed(data, axis=0, limit=limit, backward=False)
        return self._wrap_same_length(filled)

    def bfill(self, *, limit: int | None = None) -> DatasetCollection:
        """Carry each pixel's next valid value backward into the gaps before it, along time.

        Backward gap-fill through :func:`~pyramids.base._reductions.pushed` — the collection
        sibling of :meth:`NetCDFBase.bfill <pyramids.netcdf.NetCDFBase.bfill>`. The mirror of
        :meth:`ffill`: a gap after a pixel's last valid step has nothing to take and stays a gap.

        Args:
            limit: How many consecutive gaps one valid step may fill, or `None` for no limit.

        Returns:
            DatasetCollection: A same-length collection carrying the base geotransform / CRS and
            a `NaN` no-data value.

        Examples:
            - Carry the next observation backward over missing steps:
                ```python
                >>> coll.series.bfill()  # doctest: +SKIP
                ```
        """
        data = gaps_as_nan(self._stacked_cube(), self._cube_nodata())
        filled = pushed(data, axis=0, limit=limit, backward=True)
        return self._wrap_same_length(filled)

    def interpolate_na(
        self, times: Sequence, *, method: str = "linear", limit: int | None = None
    ) -> DatasetCollection:
        """Fill each pixel's interior gaps by interpolating along time, a same-length collection.

        Interpolates every interior gap from the valid steps around it through
        :func:`~pyramids.base._reductions.interpolated` — the collection sibling of
        :meth:`NetCDFBase.interpolate_na <pyramids.netcdf.NetCDFBase.interpolate_na>`. Leading and
        trailing gaps (nothing to bracket them) stay gaps, and a run longer than `limit` keeps
        the gaps beyond it.
        The spacing of `times` is what the interpolation is measured along, so uneven steps
        interpolate correctly.

        The whole stack is read into memory and filled with numpy — no `[lazy]` extra is
        needed.

        Args:
            times: Per-timestep timestamps, length `time_length`, anything
                :func:`pandas.to_datetime` accepts; converted to day offsets as the distance the
                interpolation is measured along.
            method: `"linear"` / `"nearest"` (filled from the two bracketing steps) or
                `"slinear"` / `"quadratic"` / `"cubic"` (a fitted curve per pixel).
            limit: How many consecutive gaps a run may fill, or `None` for no limit.

        Returns:
            DatasetCollection: A same-length collection carrying the base geotransform / CRS and
            a `NaN` no-data value (the gaps interpolation could not reach are still `NaN`).

        Raises:
            ValueError: `len(times)` does not match `time_length`, `times` has an
                unparseable / `NaT` entry, or `method` is not a supported interpolation.

        Examples:
            - Linearly fill interior gaps in each pixel's series:
                ```python
                >>> coll.series.interpolate_na(times)  # doctest: +SKIP
                ```
        """
        positions = self._time_offsets(times)
        data = gaps_as_nan(self._stacked_cube(), self._cube_nodata())
        filled = interpolated(
            data, axis=0, positions=positions, method=method, limit=limit
        )
        return self._wrap_same_length(filled)

    def rolling(
        self,
        window: int,
        how: str = "mean",
        *,
        center: bool = False,
        min_periods: int | None = None,
        q: float | None = None,
        lazy: bool | None = None,
    ) -> DatasetCollection:
        """Per-pixel moving-window statistic along time, a same-length collection.

        Each step becomes the `how` statistic of the window of steps it owns, through
        :func:`~pyramids.base._reductions.rolling_axis` — the collection sibling of
        :meth:`NetCDFBase.rolling <pyramids.netcdf.NetCDFBase.rolling>`. The window is counted in steps
        (not time distance), ends at its step (or is centred on it), and is cut at the edges, so
        the first steps own fewer cells. Because the operation **keeps the time axis**, the
        result is a :class:`DatasetCollection` of the same length.

        By default the whole stack is read into memory and reduced with numpy, needing no
        `[lazy]` extra; with the pyramids-lazy backend installed the reduction instead streams
        chunk-wise over `data` (see `lazy`), so a stack too large to hold as one cube still
        rolls. Gaps (`NaN` and the declared sentinel) are skipped; a step whose window holds
        fewer than `min_periods` valid cells is `NaN`.

        Args:
            window: Steps per window (a positive integer).
            how: The per-window statistic — `mean` (default), `sum`, `min`, `max`,
                `std`, `var`, `median`, `prod` or `quantile`.
            center: Centre each window on its step rather than ending it there.
            min_periods: Valid cells a window needs before its step holds a value; defaults to
                `window` (so an edge window with any gap is `NaN`).
            q: The quantile in `[0, 1]` for `how="quantile"`.
            lazy: Cube backing the reduction. `None` (default) streams over the dask
                `data` cube when the pyramids-lazy backend is installed and otherwise reads
                the stack eagerly; `True` forces the streaming path and raises
                :class:`OptionalPackageDoesNotExist` when the backend is absent; `False` forces
                the eager read even when the backend is installed. The result is identical either
                way — only the peak memory differs.

        Returns:
            DatasetCollection: A same-length collection carrying the base geotransform / CRS and
            a `NaN` no-data value (short / too-gappy windows are `NaN`).

        Raises:
            ValueError: `window` or `min_periods` is not a valid positive window size.
            KeyError: `how` is not a supported statistic.

        Examples:
            - A trailing 3-step moving mean:
                ```python
                >>> coll.series.rolling(3)  # doctest: +SKIP
                ```
        """
        rolled = rolling_axis(
            self._cube(lazy=lazy),
            window,
            how,
            axis=0,
            center=center,
            min_periods=min_periods,
            nodata=self._cube_nodata(),
            q=q,
        )
        return self._wrap_same_length(rolled)

    def differentiate(self, times: Sequence) -> DatasetCollection:
        """Per-pixel time derivative over the stack, a same-length collection.

        The instantaneous rate of change of each pixel's series through
        :func:`~pyramids.base._timeseries.differentiate_axis` — the collection sibling of
        :meth:`NetCDFBase.differentiate <pyramids.netcdf.NetCDFBase.differentiate>`. Uses the spacing of
        `times` (via :func:`numpy.gradient`), so an uneven cadence gives the right rate, and
        the result keeps the time axis.

        The whole stack is read into memory and differentiated with numpy — no `[lazy]` extra
        is needed. A step that reads a gap (`NaN` or the declared sentinel) comes back `NaN`.

        Args:
            times: Per-timestep timestamps, length `time_length`, anything
                :func:`pandas.to_datetime` accepts; converted to day offsets, so the rate is per
                day.

        Returns:
            DatasetCollection: A same-length collection of per-pixel rates, carrying the base
            geotransform / CRS and a `NaN` no-data value.

        Raises:
            ValueError: `len(times)` does not match `time_length`, `times` has an
                unparseable / `NaT` entry, or the stack has fewer than two steps.

        Examples:
            - The rate of change of each pixel over time:
                ```python
                >>> coll.series.differentiate(times)  # doctest: +SKIP
                ```
        """
        offsets = self._time_offsets(times)
        rate = differentiate_axis(
            self._stacked_cube(), offsets, axis=0, nodata=self._cube_nodata()
        )
        return self._wrap_same_length(rate)

    def integrate(self, times: Sequence) -> Dataset:
        """Per-pixel definite integral over the whole stack, grid-attached.

        The trapezoidal area under each pixel's series through
        :func:`~pyramids.base._timeseries.integrate_axis` — the collection sibling of
        :meth:`NetCDFBase.integrate <pyramids.netcdf.NetCDFBase.integrate>`. The time axis is consumed,
        so the result is a single grid-attached :class:`~pyramids.dataset.Dataset`.

        The whole stack is read into memory and integrated with numpy — no `[lazy]` extra is
        needed. A pixel whose series holds a gap comes back `NaN` (the integral spans a hole).

        Args:
            times: Per-timestep timestamps, length `time_length`; converted to day
                offsets, so the integral is in value-days.

        Returns:
            Dataset: One grid of the per-pixel integral, carrying the base geotransform / CRS and
            a `NaN` no-data value. A multi-band stack integrates each band.

        Raises:
            ValueError: `len(times)` does not match `time_length`, `times` has an
                unparseable / `NaT` entry, or the stack has fewer than two steps.

        Examples:
            - The accumulated value under each pixel's curve:
                ```python
                >>> coll.series.integrate(times)  # doctest: +SKIP
                ```
        """
        offsets = self._time_offsets(times)
        area = integrate_axis(
            self._stacked_cube(), offsets, axis=0, nodata=self._cube_nodata()
        )
        return Dataset.from_array(
            np.asarray(area), no_data_value=np.nan, geo_ref=self._base_geo_ref()
        )

    def cumulative_integrate(self, times: Sequence) -> DatasetCollection:
        """Per-pixel running integral over the stack, a same-length collection.

        The running trapezoidal area of each pixel's series through
        :func:`~pyramids.base._timeseries.cumulative_integrate_axis` — the collection sibling of
        :meth:`NetCDFBase.cumulative_integrate <pyramids.netcdf.NetCDFBase.cumulative_integrate>`. The
        first step is `0` (nothing accumulated yet) and the operation keeps the time axis, so
        the result is a same-length :class:`DatasetCollection`.

        The whole stack is read into memory and integrated with numpy — no `[lazy]` extra is
        needed. From the first step that reads a gap onward the running integral is `NaN`.

        Args:
            times: Per-timestep timestamps, length `time_length`; converted to day offsets.

        Returns:
            DatasetCollection: A same-length collection of the running integral, carrying the
            base geotransform / CRS and a `NaN` no-data value.

        Raises:
            ValueError: `len(times)` does not match `time_length`, `times` has an
                unparseable / `NaT` entry, or the stack has fewer than two steps.

        Examples:
            - The accumulated-so-far value at each step:
                ```python
                >>> coll.series.cumulative_integrate(times)  # doctest: +SKIP
                ```
        """
        offsets = self._time_offsets(times)
        running = cumulative_integrate_axis(
            self._stacked_cube(), offsets, axis=0, nodata=self._cube_nodata()
        )
        return self._wrap_same_length(running)

    def curvefit(self, times: Sequence, func: Any, p0: Any = None) -> Dataset:
        """Per-pixel least-squares fit of an arbitrary model over the stack, grid-attached.

        :meth:`polyfit`'s general case through
        :func:`~pyramids.base._timeseries.curvefit_axis` — the collection sibling of
        :meth:`NetCDFBase.curvefit <pyramids.netcdf.NetCDFBase.curvefit>`. Each pixel is fitted in turn
        (there is no closed form), and the fitted parameters land on a band axis, so the result
        is one grid-attached :class:`~pyramids.dataset.Dataset` of `n_params` bands in `p0`
        order.

        The whole stack is read into memory and fitted with numpy / scipy — no `[lazy]` extra
        is needed. A pixel whose fit does not converge, or with fewer valid steps than
        parameters, comes back `NaN` on every band rather than failing the whole call.

        Args:
            times: Per-timestep timestamps, length `time_length`; converted to day offsets
                as the model's `x`.
            func: The model `f(x, *params)`.
            p0: Initial parameter guess, or `None` (then the parameter count is read from
                `func`'s signature).

        Returns:
            Dataset: A grid-attached dataset of `n_params` coefficient bands, carrying the base
            geotransform / CRS and a `NaN` no-data value. A multi-band stack yields these per
            input band, band-major.

        Raises:
            ValueError: `len(times)` does not match `time_length`, `times` has an
                unparseable / `NaT` entry, or the parameter count cannot be determined from
                `func` without `p0`.

        Examples:
            - Fit a custom model per pixel:
                ```python
                >>> coll.series.curvefit(times, lambda x, a, b: a * x + b, p0=[1.0, 0.0])  # doctest: +SKIP
                ```
        """
        offsets = self._time_offsets(times)
        bands = curvefit_axis(
            self._stacked_cube(), offsets, func, p0, axis=0, nodata=self._cube_nodata()
        )
        return self._wrap_reduced(bands)

    def interp(self, times: Sequence, new_times: Sequence) -> DatasetCollection:
        """Resample the stack onto `new_times` by per-pixel linear interpolation.

        Puts each pixel's series onto new timestamps through
        :func:`~pyramids.base._timeseries.interp_axis` — the collection sibling of
        :meth:`NetCDFBase.interp <pyramids.netcdf.NetCDFBase.interp>`. **Linear and non-extrapolating**: a
        target outside the span of `times` comes back `NaN`. Gaps (`NaN` and the declared
        sentinel) are masked first, so a target next to a gap is `NaN` too rather than blended
        with the gap. The result is a new :class:`DatasetCollection` of `len(new_times)` steps
        labelled with `new_times`.

        The whole stack is read into memory and interpolated with numpy / scipy — no `[lazy]`
        extra is needed.

        Args:
            times: The stack's current per-timestep timestamps, length `time_length`.
            new_times: The timestamps to interpolate onto (any length). Put on the same numeric
                scale as `times`, so two datetime axes line up even when their units differ.

        Returns:
            DatasetCollection: A collection of `len(new_times)` resampled steps, carrying the
            base geotransform / CRS, a `NaN` no-data value, and `new_times` as its time axis.

        Raises:
            ValueError: `len(times)` does not match `time_length`; `times` or
                `new_times` has an unparseable / `NaT` entry; `new_times` is empty; or the
                stack has fewer than two steps to interpolate between.

        Examples:
            - Resample a monthly stack onto a regular 10-day cadence:
                ```python
                >>> coll.series.interp(times, new_times)  # doctest: +SKIP
                ```
        """
        time_list = self._check_times_length(times)
        index = _coerce_time_index(time_list)
        if index.isna().any():
            raise ValueError(_UNPARSEABLE_TIMES_MSG)
        target = list(new_times)
        if not target:
            raise ValueError(
                "interp: new_times is empty; pass at least one target timestamp."
            )
        if _coerce_time_index(target).isna().any():
            raise ValueError(_UNPARSEABLE_TIMES_MSG)
        # Mask the declared sentinel to NaN first, as every peer method does (and the NetCDFBase
        # `interp` sibling): otherwise `interp_axis` blends a `-9999` into the output as if it
        # were a measurement. A masked step is a gap, so `interp_axis` propagates NaN around it
        # rather than interpolating across it.
        data = gaps_as_nan(self._stacked_cube(), self._cube_nodata())
        resampled = interp_axis(data, time_list, target, axis=0)
        return self._wrap_series(resampled, time=target)

    def interp_like(
        self, times: Sequence, other: DatasetCollection
    ) -> DatasetCollection:
        """Resample the stack onto another collection's time axis (linear).

        :meth:`interp` with `new_times` taken from `other`'s `time` — the collection
        sibling of :meth:`NetCDFBase.interp_like <pyramids.netcdf.NetCDFBase.interp_like>`. Useful to put
        two collections on a common time axis before combining them.

        Args:
            times: The stack's current per-timestep timestamps, length `time_length`.
            other: The collection whose `time` axis to interpolate onto; it must carry one.

        Returns:
            DatasetCollection: A collection on `other`'s time axis (see :meth:`interp`).

        Raises:
            ValueError: `len(times)` does not match `time_length`; `times` or `other`'s `time`
                has an unparseable / `NaT` entry; the stack has fewer than two steps; or `other`
                carries no `time` axis.

        Examples:
            - Align this collection's cadence to another's:
                ```python
                >>> coll.series.interp_like(times, other)  # doctest: +SKIP
                ```
        """
        if other.time is None:
            raise ValueError(
                "interp_like: `other` carries no time axis to interpolate onto; set its "
                "`time` or use interp(times, new_times) with explicit timestamps."
            )
        return self.interp(times, other.time)

    def shift(
        self, periods: int = 1, *, fill_value: float = np.nan, lazy: bool | None = None
    ) -> DatasetCollection:
        """Move each pixel's values along time, a same-length collection.

        Shifts every pixel's series `periods` steps through
        :func:`~pyramids.base._reductions.shifted` — the collection sibling of
        :meth:`NetCDFBase.shift <pyramids.netcdf.NetCDFBase.shift>`. The stack keeps its length and its
        time axis; the vacated steps at the start (positive `periods`) or end (negative) hold
        `fill_value`.

        By default the whole stack is shifted in memory with numpy; with the pyramids-lazy backend
        installed it streams chunk-wise over `data` (see `lazy`).

        Args:
            periods: Steps to move; positive moves values later (vacates the start), negative
                earlier (vacates the end).
            fill_value: What the vacated steps hold; `NaN` by default (the result declares NaN
                no-data).
            lazy: Cube backing the shift — `None` (default) streams over `data` when the
                pyramids-lazy backend is installed, else reads eagerly; `True` forces the
                streaming path (raising when the backend is absent); `False` forces the eager
                read. The result is identical either way.

        Returns:
            DatasetCollection: A same-length collection of the shifted values, carrying the base
            geotransform / CRS and a `NaN` no-data value.

        Examples:
            - Put each step's previous value next to it (:meth:`diff` subtracts the two):
                ```python
                >>> coll.series.shift(1)  # doctest: +SKIP
                ```
        """
        shifted_cube = shifted(
            gaps_as_nan(self._cube(lazy=lazy), self._cube_nodata()),
            axis=0,
            periods=periods,
            fill=fill_value,
        )
        return self._wrap_same_length(shifted_cube)

    def cumprod(
        self, *, skipna: bool = True, lazy: bool | None = None
    ) -> DatasetCollection:
        """Per-pixel running product along time, a same-length collection.

        The cumulative product of each pixel's series through
        :func:`~pyramids.base._reductions.cumprod_axis` — the collection sibling of
        :meth:`NetCDFBase.cumprod <pyramids.netcdf.NetCDFBase.cumprod>` and the multiplicative twin of
        :meth:`cumsum`. Keeps the time axis.

        By default the whole stack is multiplied in memory with numpy; with the pyramids-lazy
        backend installed it streams chunk-wise over `data` (see `lazy`).

        Args:
            skipna: Skip gaps (`True`, the default): a gap multiplies by nothing and holds the
                product so far, and a step before a pixel's first valid cell stays `NaN` rather
                than becoming `1`. `False` multiplies the stored values as numpy does.
            lazy: Cube backing the product — `None` (default) streams over `data` when the
                pyramids-lazy backend is installed, else reads eagerly; `True` forces the
                streaming path (raising when the backend is absent); `False` forces the eager
                read. The result is identical either way.

        Returns:
            DatasetCollection: A same-length collection carrying the base geotransform / CRS; a
            `NaN` no-data value when `skipna` is `True`.

        Examples:
            - The accumulated product of each pixel over time:
                ```python
                >>> coll.series.cumprod()  # doctest: +SKIP
                ```
        """
        product = cumprod_axis(
            self._cube(lazy=lazy), axis=0, nodata=self._cube_nodata(), skipna=skipna
        )
        return self._wrap_same_length(product)

    def weighted(self, weights: Sequence, how: str = "mean") -> Dataset:
        """Per-pixel weighted reduction over the whole stack, grid-attached.

        Reduces each pixel's series with per-timestep `weights` through
        :func:`~pyramids.base._reductions.weighted_statistic` — the collection sibling of
        :meth:`NetCDFBase.weighted <pyramids.netcdf.NetCDFBase.weighted>`. The time axis is consumed, so
        the result is one grid-attached :class:`~pyramids.dataset.Dataset` (e.g. a weighted mean
        for unequal time spacing).

        The whole stack is read into memory and reduced with numpy — no `[lazy]` extra is
        needed. Gaps are excluded (they leave both weighted sums), so a weighted mean is the mean
        of the steps a pixel actually has.

        Args:
            weights: One weight per timestep, length `time_length`.
            how: The weighted statistic — `"mean"` (default), `"sum"`, `"std"`, `"var"`,
                or `"sum_of_weights"`.

        Returns:
            Dataset: One grid of the weighted statistic, carrying the base geotransform / CRS and
            a `NaN` no-data value. A multi-band stack reduces each band.

        Raises:
            ValueError: `len(weights)` does not match `time_length`, or `how` is not one of the
                statistics above.

        Examples:
            - A time-spacing-weighted mean:
                ```python
                >>> coll.series.weighted(weights)  # doctest: +SKIP
                ```
        """
        allowed = ("mean", "sum", "std", "var", "sum_of_weights")
        if how not in allowed:
            raise ValueError(f"weighted: how must be one of {allowed}, got {how!r}.")
        weight_array = np.asarray(weights, dtype="float64")
        if weight_array.shape != (self._dc._time_length,):
            raise ValueError(
                f"weights has {weight_array.shape} entries but the collection has "
                f"{self._dc._time_length} timesteps; pass one weight per timestep."
            )
        cube = self._stacked_cube()
        spread = weight_array.reshape((self._dc._time_length,) + (1,) * (cube.ndim - 1))
        result = weighted_statistic(
            cube, spread, axes=(0,), how=how, ndv=self._cube_nodata(), skipna=True
        )
        # `weighted_statistic` keeps the reduced time axis as length 1; drop it to one grid.
        return Dataset.from_array(
            np.asarray(result)[0], no_data_value=np.nan, geo_ref=self._base_geo_ref()
        )

    def pad(
        self,
        before: int = 0,
        after: int = 0,
        *,
        constant_values: float = np.nan,
    ) -> DatasetCollection:
        """Pad the time axis with constant steps, a longer collection.

        Adds `before` steps at the start and `after` at the end, each filled with
        `constant_values` — the collection sibling of
        :meth:`NetCDFBase.pad <pyramids.netcdf.NetCDFBase.pad>`. The padded steps have no timestamp, so
        the returned collection carries **no** time axis (`time=None`); re-stamp it with
        `time` if the caller knows the new coordinates.

        Args:
            before: Steps to add before the first timestep.
            after: Steps to add after the last timestep.
            constant_values: What the padded steps hold; `NaN` by default (the result declares
                NaN no-data).

        Returns:
            DatasetCollection: A collection of `time_length + before + after` steps, carrying
            the base geotransform / CRS, a `NaN` no-data value and no time axis.

        Examples:
            - Pad a stack so a rolling window has edge context:
                ```python
                >>> coll.series.pad(before=1, after=1)  # doctest: +SKIP
                ```
        """
        cube = gaps_as_nan(self._stacked_cube(), self._cube_nodata())
        pad_width = [(before, after)] + [(0, 0)] * (cube.ndim - 1)
        padded = np.pad(
            cube, pad_width, mode="constant", constant_values=constant_values
        )
        return self._wrap_series(padded, time=None)

    def dropna(self, *, how: str = "any") -> DatasetCollection:
        """Drop the timesteps whose grid is missing, a shorter collection.

        Removes timesteps along the stack through a per-step gap test — the collection sibling of
        :meth:`NetCDFBase.dropna <pyramids.netcdf.NetCDFBase.dropna>`. The surviving steps keep their
        place and their `time` label.

        Args:
            how: `"any"` (default) drops a step whose grid holds **any** gap; `"all"` drops
                only a step whose grid is **entirely** gap.

        Returns:
            DatasetCollection: A collection of the surviving steps, carrying the base geotransform
            / CRS and a `NaN` no-data value; `time` is sliced to the kept steps (or stays
            `None`).

        Raises:
            ValueError: `how` is neither `"any"` nor `"all"`, or every step was dropped.

        Examples:
            - Drop fully-missing scenes from a stack:
                ```python
                >>> coll.series.dropna(how="all")  # doctest: +SKIP
                ```
        """
        if how not in ("any", "all"):
            raise ValueError(f"dropna: how must be 'any' or 'all', got {how!r}.")
        cube = self._stacked_cube()
        gaps = np.isnan(gaps_as_nan(cube, self._cube_nodata()))
        per_step = gaps.reshape(self._dc._time_length, -1)
        drop = per_step.any(axis=1) if how == "any" else per_step.all(axis=1)
        keep = ~drop
        if not keep.any():
            raise ValueError(
                f"dropna(how={how!r}) would drop every timestep — nothing would remain."
            )
        kept = cube[keep]
        time = (
            [stamp for stamp, k in zip(self._dc.time, keep) if k]
            if self._dc.time is not None
            else None
        )
        return self._wrap_series(kept, time=time)

    def argmax(self) -> Dataset:
        """Per-pixel step index of the maximum over the stack, grid-attached.

        The collection sibling of :meth:`NetCDFBase.argmax <pyramids.netcdf.NetCDFBase.argmax>`: the
        integer step at which each pixel is largest, gaps excluded. Needs no timestamps (the
        answer is a position); use :meth:`idxmax` for the timestamp.

        Returns:
            Dataset: An `int64` grid of step indices, carrying the base geotransform / CRS and
            declaring `-1` (the value of an all-gap pixel, which has no maximum).

        Examples:
            - Which step each pixel peaks at:
                ```python
                >>> coll.series.argmax()  # doctest: +SKIP
                ```
        """
        return self._argextremum("max", None)

    def argmin(self) -> Dataset:
        """Per-pixel step index of the minimum over the stack, grid-attached.

        The collection sibling of :meth:`NetCDFBase.argmin <pyramids.netcdf.NetCDFBase.argmin>`; the
        minimum counterpart of :meth:`argmax`.

        Returns:
            Dataset: An `int64` grid of step indices declaring `-1` for an all-gap pixel.
        """
        return self._argextremum("min", None)

    def idxmax(self, times: Sequence) -> Dataset:
        """Per-pixel day offset at which the maximum occurs, grid-attached.

        The collection sibling of :meth:`NetCDFBase.idxmax <pyramids.netcdf.NetCDFBase.idxmax>` and the
        standard phenology map ("when does each pixel peak"). Reports the day offset from
        `times[0]` at each pixel's maximum, gaps excluded.

        Args:
            times: Per-timestep timestamps, length `time_length`; the result is the day
                offset of the peak.

        Returns:
            Dataset: A float grid of day offsets, carrying the base geotransform / CRS and
            declaring `NaN` for an all-gap pixel (which has no maximum).

        Raises:
            ValueError: `len(times)` does not match `time_length`, or `times` has an
                unparseable / `NaT` entry.

        Examples:
            - The green-up timing map of a stack:
                ```python
                >>> coll.series.idxmax(times)  # doctest: +SKIP
                ```
        """
        return self._argextremum("max", times)

    def idxmin(self, times: Sequence) -> Dataset:
        """Per-pixel day offset at which the minimum occurs, grid-attached.

        The collection sibling of :meth:`NetCDFBase.idxmin <pyramids.netcdf.NetCDFBase.idxmin>`; the
        minimum counterpart of :meth:`idxmax`.

        Args:
            times: Per-timestep timestamps, length `time_length`.

        Returns:
            Dataset: A float grid of day offsets declaring `NaN` for an all-gap pixel.

        Raises:
            ValueError: `len(times)` does not match `time_length`, or `times` has an
                unparseable / `NaT` entry.
        """
        return self._argextremum("min", times)

    def rolling_exp(self, alpha: float, how: str = "mean") -> DatasetCollection:
        """Per-pixel exponentially-weighted moving reduction along time, a same-length collection.

        Smooths each pixel's series with an EWM through
        :func:`~pyramids.base._reductions.rolling_exp_axis` — the collection sibling of
        :meth:`NetCDFBase.rolling_exp <pyramids.netcdf.NetCDFBase.rolling_exp>` and :meth:`rolling`'s
        infinite-window counterpart. Every earlier step is weighted, decaying geometrically
        (pandas' adjusted EWM), so unlike :meth:`rolling` it never fully forgets and loses no
        edge steps. Keeps the time axis.

        The whole stack is read into memory and smoothed with pandas — no `[lazy]` extra is
        needed. A gap contributes nothing and the decay carries through it, but the gap step
        itself stays `NaN` (an unobserved scene is not fabricated); `std` / `var` are
        `NaN` at the first step.

        Args:
            alpha: The smoothing factor, `0 < alpha <= 1`; larger forgets faster.
            how: The reduction — `"mean"` (default), `"sum"`, `"std"` or `"var"`.

        Returns:
            DatasetCollection: A same-length collection of the smoothed values, carrying the base
            geotransform / CRS and a `NaN` no-data value.

        Raises:
            ValueError: `alpha` is not in `(0, 1]`, or `how` is not one of the reductions above.

        Examples:
            - Exponentially smooth a noisy stack:
                ```python
                >>> coll.series.rolling_exp(0.5)  # doctest: +SKIP
                ```
        """
        if not 0 < alpha <= 1:
            raise ValueError(f"rolling_exp: alpha must be in (0, 1], got {alpha}.")
        allowed = ("mean", "sum", "std", "var")
        if how not in allowed:
            raise ValueError(f"rolling_exp: how must be one of {allowed}, got {how!r}.")
        smoothed = rolling_exp_axis(
            self._stacked_cube(), alpha, how, axis=0, nodata=self._cube_nodata()
        )
        return self._wrap_same_length(smoothed)

    def _argextremum(self, extreme: str, times: Sequence | None) -> Dataset:
        """Shared body of :meth:`argmax` / :meth:`argmin` / :meth:`idxmax` / :meth:`idxmin`.

        Finds the per-pixel extremum position with
        :func:`~pyramids.base._timeseries.argextremum_axis`. `times is None` answers the step
        **index** (`arg*`, int grid declaring `-1` for an all-gap pixel); a `times` answers
        the **day offset** at the extremum (`idx*`, float grid declaring `NaN`).
        """
        positions, missing = argextremum_axis(
            self._stacked_cube(),
            axis=0,
            extreme=extreme,
            nodata=self._cube_nodata(),
            skipna=True,
        )
        if times is None:
            grid = np.where(missing, -1, positions).astype("int64")
            return Dataset.from_array(
                grid, no_data_value=-1, geo_ref=self._base_geo_ref()
            )
        offsets = self._time_offsets(times)
        grid = np.where(missing, np.nan, offsets[positions])
        return Dataset.from_array(
            np.asarray(grid, dtype="float64"),
            no_data_value=np.nan,
            geo_ref=self._base_geo_ref(),
        )

    def _check_times_length(self, times: Sequence) -> list[Any]:
        """`times` as a list, after checking it has one entry per timestep.

        The length guard every per-pixel analytic shares. :meth:`anomaly` stops here because it
        reads the calendar off `times` directly; the fitting methods go on through
        :meth:`_time_offsets`.
        """
        time_list = list(times)
        if len(time_list) != self._dc._time_length:
            raise ValueError(
                f"times has {len(time_list)} entries but the collection has "
                f"{self._dc._time_length} timesteps."
            )
        return time_list

    def _time_offsets(self, times: Sequence) -> np.typing.NDArray:
        """Day offsets from the first timestamp, after the length + NaT guards.

        The coordinate the fitting / trend kernels want: :meth:`_check_times_length`, then a
        parse that rejects a `NaT` entry (`_UNPARSEABLE_TIMES_MSG`), then the elapsed
        days from `times[0]` as float64. Validated before the expensive per-pixel pass.
        """
        index = _coerce_time_index(self._check_times_length(times))
        if index.isna().any():
            raise ValueError(_UNPARSEABLE_TIMES_MSG)
        return np.asarray((index - index[0]) / np.timedelta64(1, "D"), dtype="float64")

    def _wrap_reduced(self, bands: np.typing.NDArray) -> Dataset:
        """A stat-major kernel result as one grid-attached :class:`~pyramids.dataset.Dataset`.

        The shared tail of the axis-collapsing analytics (:meth:`mann_kendall`,
        :meth:`harmonic`, :meth:`polyfit`): a single-band stack's `(stat, rows, cols)` is
        already band order, while a multi-band stack's `(stat, band, rows, cols)` is reordered
        **band-major** — all stats of band 0, then band 1, … — by moving the band axis outermost
        before flattening it with the stat axis. The kernels write gaps as `NaN`, so the result
        declares `NaN` no-data, not the base's numeric sentinel (which never appears in a
        statistic / coefficient / amplitude band).
        """
        arr = (
            bands
            if bands.ndim == 3
            else np.moveaxis(bands, 0, 1).reshape(-1, *bands.shape[2:])
        )
        return Dataset.from_array(
            arr, no_data_value=np.nan, geo_ref=self._base_geo_ref()
        )

    def _wrap_series(self, cube: Any, *, time: Sequence | None) -> DatasetCollection:
        """A time-major kernel result as a :class:`DatasetCollection` of `cube`'s own length.

        Each step of a `(steps, [band,] rows, cols)` cube becomes one scene, carrying the base
        geotransform / CRS and a `NaN` no-data value; the returned collection's length is read
        from the cube, so a length-changing op (:meth:`diff`) passes a shorter cube and the
        matching `time`.

        A lazy (dask) cube from the `lazy` analytics is collapsed in a **single** boundary
        `compute` here — `np.asarray` over the whole cube, not once per step — so a cumulative
        op does not recompute its growing prefix graph T times. For an eager numpy cube
        `np.asarray` is a no-op, so the per-step slicing below stays a cheap view.
        """
        geo_ref = self._base_geo_ref()
        cube = np.asarray(cube)
        length = int(cube.shape[0])
        scenes = [
            Dataset.from_array(cube[step], no_data_value=np.nan, geo_ref=geo_ref)
            for step in range(length)
        ]
        return DatasetCollection(scenes[0], length, datasets=scenes, time=time)

    def _wrap_same_length(self, cube: Any) -> DatasetCollection:
        """A time-major kernel result as a same-length :class:`DatasetCollection`.

        The shared tail of the axis-preserving analytics (:meth:`anomaly`, :meth:`rank`,
        :meth:`cumsum`): each step of a `(time, [band,] rows, cols)` cube becomes one scene and
        the collection keeps `time`.
        """
        return self._wrap_series(cube, time=self._dc.time)

    def _base_geo_ref(self) -> GeoReference:
        """The base template's geotransform + CRS as a :class:`GeoReference`.

        Shared by the per-pixel analytics (:meth:`mann_kendall`, :meth:`harmonic`,
        :meth:`anomaly`) when wrapping their float results, which declare `NaN` no-data.
        """
        return GeoReference(
            geo=self._dc._base.geotransform,
            epsg=crs_spec(self._dc._base.epsg, self._dc._base.crs),
        )

    def _stacked_cube(self) -> np.typing.NDArray:
        """The whole stack read eagerly into one `(time, [band,] rows, cols)` numpy cube.

        Reads each timestep's array through its :class:`~pyramids.dataset.Dataset` (plain GDAL
        I/O, no dask), so the per-pixel temporal analytics (:meth:`mann_kendall`,
        :meth:`harmonic`, :meth:`anomaly`) run without the `[lazy]` backend that
        `data` requires. The band axis is present only for a multi-band stack.

        Raises:
            ValueError: The collection has no timesteps. Its `_stack_timesteps` answers that with a
                zero-length cube, which is right for a read. Here some analytics would make a
                result out of it: :meth:`pad` a collection of one empty step, and
                :meth:`weighted` a grid of gaps.
        """
        self._refuse_an_empty_collection()
        return self._dc._stack_timesteps(self._dc.datasets, band=None)

    def _refuse_an_empty_collection(self) -> None:
        """Raise when there is no timestep to compute along.

        Raises:
            ValueError: The collection has no timesteps.
        """
        if self._dc.time_length == 0:
            raise ValueError(
                "cannot compute along the time axis of an empty collection "
                "(time_length == 0)."
            )

    def _cube(self, *, lazy: bool | None = None) -> Any:
        """The stack as a dask cube (streaming) or an eager numpy cube, for the along-time analytics.

        The seam the streaming-friendly analytics (e.g. :meth:`rolling`) read instead of
        :meth:`_stacked_cube`, so the per-pixel reduction kernels — which dispatch on either a
        numpy or a dask array — build a deferred, chunk-wise graph over `data` when the lazy
        backend is present and collapse it only at the result boundary, rather than holding the
        whole stack in memory at once.

        Args:
            lazy: `None` (default) auto-selects — the dask `data` cube when the
                pyramids-lazy backend is installed, else the eager :meth:`_stacked_cube`. `True`
                forces the dask cube and raises :class:`OptionalPackageDoesNotExist` when the
                backend is absent. `False` forces the eager cube even when the backend is
                installed (skip the dask scheduler for a stack that fits in memory).

        Returns:
            A dask `(time, [band,] rows, cols)` cube, or the eager numpy equivalent.

        Raises:
            OptionalPackageDoesNotExist: `lazy` is `True` and there is no backend.
            ValueError: The collection has no timesteps, whichever cube is asked for.
        """
        if lazy is True or (lazy is None and _lazy_backend_available()):
            self._refuse_an_empty_collection()
            cube = self._dc.data
        else:
            cube = self._stacked_cube()
        return cube

    def _cube_nodata(self) -> Any:
        """The collection's declared no-data value for :meth:`_stacked_cube`, `None` if NaN.

        The analytics already treat `NaN` as a gap through `numpy`'s finiteness checks, so a
        `NaN` sentinel needs no separate masking and is reported as `None`; a numeric
        sentinel (e.g. `-9999`) is returned so the kernels exclude it.
        """
        ndv = self._dc._base.no_data_value[0]
        if ndv is None or (isinstance(ndv, float) and np.isnan(ndv)):
            return None
        return ndv


class DatasetCollection(CFHistoryMixin):
    """Time-stacked collection of co-registered rasters.

    Holds N rasters that share a spatial template (rows, columns,
    cell size, CRS) and exposes them as a single logical "cube"
    along a time axis. Used for multi-temporal analysis (a daily
    precipitation series, an annual NDVI stack, a model output
    forecast, …).

    The class operates through **two distinct backing paths**, each
    serving a different concern. Understanding which methods route
    through which is the key to using the class correctly.

    Path A — per-timestep `gdal.Dataset` handles (`self._datasets`)
        Backing store is a list of lazy `Dataset` instances, one
        per timestep, populated by the `datasets` property on first
        access. Each `Dataset.read_file(path)` opens a gdal handle
        but does not read pixels — the cost per timestep is one file
        descriptor + a small metadata read. Pixel data flows
        block-by-block through GDAL when downstream methods invoke
        `read_array` / `crop` / `to_crs` etc.

        Methods that route through Path A:

        * `iloc(i)`, `__getitem__`, `__setitem__`,
          `head`, `tail`, `first`, `last`,
          `values` (read-side: derived per-call cube),
          `values=` (write-side: rebuilds the list with
          `Dataset.from_array(...)` per slice).
        * Per-timestep ops: `crop`, `to_crs`, `align`,
          `apply`, `clip`.
          Each loops the handles via `_apply_operator` and
          produces a new collection wrapping the per-timestep
          results. `to_file` loops them too, writes one file
          per timestep and returns the paths.
        * Visualisation: `plot` materialises the cube on demand
          via `np.stack([ds.io.read_array() for ds in datasets])`.

        Works for both **file-backed** and **in-memory** collections.
        After a mutating op (in-place `crop`, `apply`,
        `__setitem__`, `values =`), the collection is in-memory
        and Path A continues to work because the new `Dataset`
        instances live in the GDAL `MEM` driver.

    Path B — dask graph over file paths (`self._files`)
        Backing store is a list of file path strings. The `data`
        property assembles a `dask.array.Array` of shape
        `(time, bands, rows, cols)` by stacking a spatially-tiled
        per-timestep array (:func:`_lazy_timestep`) along time.
        Workers re-open each path on demand via a process-cached
        `CachingFileManager` — gdal handles never cross the
        pickle boundary, only path strings do. This is what makes
        the path scale to `dask.distributed` clusters and to
        cubes larger than RAM.

        Methods that route through Path B:

        * Reductions over the time axis: `mean`, `sum`, `min`,
          `max`, `std`, `var` (all via `_reduce`);
          `groupby(...).<reduction>(...)`.
        * Out-of-process writes: `to_zarr` (streams the cube to
          a Zarr store; never holds it all in RAM), `to_kerchunk`
          (pure metadata pass; reads only a few bytes per file).

        Works for **file-backed** collections only. After a mutating
        op clears `_files`, Path B raises a clean
        `RuntimeError("DatasetCollection.data requires a
        file-backed collection. Use DatasetCollection.from_files(...)
        to construct one.")`.

    Boundary between the two paths
        The two paths read different attributes (`_datasets` vs
        `_files`) — they are not parallel views of the same store
        and cannot drift. The collection moves from "file-backed +
        usable from both paths" to "in-memory + Path A only" the
        moment a mutating op runs. The transition is explicit
        (`_files = None`) and Path B raises clearly when called
        on an in-memory collection. There is no silent disagreement.

        The cost split is also explicit:

        * Path A holds N file descriptors for the lifetime of the
          collection; reads happen synchronously per-method.
        * Path B holds zero handles at rest; reads happen inside
          dask tasks and share the process-global LRU
          (`pyramids.base._file_manager.FILE_CACHE`, default 128
          handles) — workers re-using the same path hit the same
          cache slot regardless of which dask task opened it first.

    Pickle
        `__getstate__` drops the lazy `_datasets` cache so
        pickle stores only the canonical metadata + paths. The
        post-unpickle instance re-opens lazily on first access.
        gdal handles never cross the pickle boundary, by design.

    See Also:
        :class:`pyramids.dataset.Dataset` — the per-timestep raster
            wrapped by Path A and read on demand by Path B.
        :class:`_GroupedCollection` — Path B view returned by
            `groupby`.
    """

    def __init__(
        self,
        src: Dataset,
        time_length: int,
        files: list[str] | None = None,
        *,
        time: Sequence | None = None,
        meta: RasterMeta | None = None,
        datasets: list[Dataset] | None = None,
        gdal_env: dict[str, str] | None = None,
        open_options: list[str] | None = None,
        zarr_store: Any = None,
    ):
        """Construct DatasetCollection object.

        Args:
            src: Template :class:`~pyramids.dataset.Dataset` (also
                serves as the timestep when no per-file Datasets are
                given).
            time_length: Number of timesteps in the collection.
            files: Optional list of file paths backing each timestep.
                When given, per-timestep ops open each path as a lazy
                :class:`~pyramids.dataset.Dataset` on first access.
            time: Optional per-timestep time coordinate, length
                ``time_length`` (e.g. the dates parsed from the file
                names by :meth:`from_files`). Exposed via the
                :attr:`time` property and used by :meth:`plot` as the
                default animation frame labels. ``None`` (the default)
                leaves the collection without a time axis, so ``plot``
                falls back to an index axis.
            meta: Optional :class:`RasterMeta` snapshot. When omitted,
                a snapshot is derived eagerly from `src` so downstream
                lazy paths can access geo metadata without
                reopening the template every call.
            datasets: Optional list of pre-opened
                :class:`~pyramids.dataset.Dataset` handles, one per
                timestep. When given, takes precedence over `files`
                and `time_length` for per-timestep access. Used
                internally by :meth:`to_crs` / :meth:`crop` /
                :meth:`align` to wrap the result of per-timestep ops
                without re-opening any files.
            gdal_env: Optional GDAL config (e.g. a signer's
                `gdal_env()`) installed around **every** open of the
                backing files — both the eager template open and each
                lazy per-timestep read on Path A (`datasets`) and Path B
                (`data` dask graph). Lets a signed / Requester-Pays
                collection (from :meth:`from_stac`) authenticate its
                reads. A plain dict so it survives pickling to dask
                workers. `None`/empty means no extra config.
        """
        self._base = src
        # CF `history` provenance chain (#1706): a collection starts with an empty chain
        # (it is built from rasters, not read from a CF file); mutating ops append lines
        # and the cube writer stamps them onto the written NetCDFBase. A result an op builds
        # inherits this chain via `CFHistoryMixin._inherit_cf_history`.
        self._init_cf_history()
        # Materialised before anything reads it: the credential gate below
        # iterates `files`, and a generator consumed there left the collection
        # silently empty. `is not None` rather than truthiness, so a container
        # with no boolean truth value (a numpy array of paths) does not raise.
        if isinstance(files, (str, Path)):
            # `list("a.tif")` is five characters, not one path. The signature
            # says `list[str]`, so say so rather than silently build a
            # collection of single-character filenames.
            raise TypeError(
                f"files must be a sequence of paths, not a single "
                f"{type(files).__name__}; pass [{files!r}] for one file."
            )
        files = list(files) if files is not None else None
        self._files = files
        self._time_length = time_length
        self._time: list | None = None
        self.time = time  # validates length + materialises a generator (see setter)
        self._meta = meta if meta is not None else RasterMeta.from_dataset(src)
        # Same capture as `RasterBase`, and gated the same way: a pathless
        # `with CloudConfig(extra=env):` around the construction cannot scope its
        # credentials to a bucket, but every lazy timestep read below knows its
        # own file, so they are taken now and re-installed per read against that
        # path (#983). Only when a file actually names an object store -- a
        # collection of local rasters must not carry a cloud secret it can never
        # use into its reads or its pickle recipe.
        # Whether the config below was captured from an ambient block rather
        # than handed over by the caller. An explicit `gdal_env=` is a
        # deliberate instruction and reaches every timestep verbatim; a captured
        # one is only meant for the timesteps that actually read an object store.
        # Kept apart because they are gated differently. What the caller passed
        # is an instruction and reaches every timestep verbatim -- `from_files`
        # supplies a behaviour-only env (`GDAL_DISABLE_READDIR_ON_OPEN`) that a
        # local timestep still needs. What was captured from an ambient block is
        # an inference, and only the timesteps that read an object store get it.
        # Conflating the two either disabled the capture entirely or stripped
        # the behaviour keys off local reads.
        self._explicit_env: dict[str, str] = dict(gdal_env) if gdal_env else {}
        supplied_credentials = any(
            key in _PATH_SCOPED_KEYS for key in self._explicit_env
        )
        self._captured_env: dict[str, str] = (
            _ambient_options()
            if not supplied_credentials
            and any(_bucket_prefix(_as_source(one)) for one in (files or []))
            else {}
        )
        self._env_captured: bool = bool(self._captured_env)
        self._gdal_env: dict[str, str] = {**self._captured_env, **self._explicit_env}
        # GDAL open options every per-file open in this collection carries,
        # mirroring _gdal_env (#1025). Stored as a tuple for parity with
        # RasterBase._open_options (hashable, stable) — it is only ever read.
        self._open_options: tuple[str, ...] = (
            tuple(open_options) if open_options else ()
        )
        # When set (by from_zarr), the lazy `data` cube reads directly from this
        # resolved Zarr store instead of stacking per-file reads.
        self._zarr_store = zarr_store
        # The engine accessors (dc.spatial, dc.io, …) are properties, defined below.
        # Cached lazy list of per-timestep Datasets. Populated on
        # first access via the `datasets` property: from `datasets=`
        # (caller-provided), then `files=` (open each path), then a
        # `[src] * time_length` fallback for legacy call sites that
        # don't pass either.
        self._datasets: list[Dataset] | None = (
            list(datasets) if datasets is not None else None
        )
        # Lazy per-index handle cache for the point accessors (first/last/iloc/[i]),
        # so reading one timestep opens one file instead of all N via `datasets`
        # (ARC-44). Only used before the bulk `_datasets` list is materialised.
        self._handle_cache: dict[int, Dataset] = {}
        # Optional per-timestep provenance dicts, one per timestep, attached by
        # `from_stac(properties=...)` through `_attach_time_attrs`. Deliberately a
        # plain list of plain dicts (never a labelled-coordinate layer) so it
        # pickles to dask workers and serialises to Zarr/netCDF untouched.
        self._time_attrs: list[dict[str, Any]] | None = None

    def __getstate__(self):
        """Pickle state — drop the lazy `_datasets` cache.

        Each `Dataset` in the cache wraps a live gdal handle that
        cannot be pickled. Stripping the cache forces the
        post-unpickle instance to re-open files on demand. The
        on-disk paths in `_files` are the canonical truth.
        """
        state = self.__dict__.copy()
        state["_datasets"] = None
        state["_handle_cache"] = {}
        return state

    @property
    def spatial(self) -> _ColSpatial:
        """Stack-wide spatial engine: align/crop/to_crs each timestep (``dc.spatial``)."""
        return _ColSpatial(self)

    @property
    def io(self) -> _ColIO:
        """Stack I/O engine: to_file/to_zarr/to_netcdf/close (`dc.io`)."""
        return _ColIO(self)

    @property
    def glyph(self) -> _ColGlyph:
        """Stack visualization engine: plot/animate (``dc.glyph``)."""
        return _ColGlyph(self)

    @property
    def analysis(self) -> _ColAnalysis:
        """Stack transform engine: apply/merge (``dc.analysis``)."""
        return _ColAnalysis(self)

    @property
    def series(self) -> _ColSeries:
        """Time-axis engine: reductions, selectors and analytics over time (`dc.series`)."""
        return _ColSeries(self)

    @property
    def datasets(self) -> list[Dataset]:
        """Lazy list of per-timestep :class:`Dataset` handles.

        Populates on first access. Three sources, in priority order:

        1. Caller-provided `datasets=` argument to ``__init__``
           (used by per-timestep ops to wrap their results).
        2. `files=` argument — each path opened as a lazy gdal
           handle via :meth:`Dataset.read_file`.
        3. Fallback for legacy ``DatasetCollection(src, time_length=N)``
           constructions with neither ``files`` nor ``datasets`` —
           the template ``src`` is replicated ``time_length`` times.

        The cache is per-instance and lives until the collection is
        garbage-collected. It is dropped on pickle (see
        :meth:`__getstate__`).
        """
        if self._datasets is None:
            if self._files is not None:
                # H4: install the persisted signer env (Requester-Pays / bearer /
                # SAS) around every per-timestep open so a signed file-backed
                # collection authenticates its Path A reads, not just the
                # template open in from_files. A no-op when _gdal_env is empty.
                # It is also handed to each Dataset, so the env is re-installed
                # around their *reads* too: the open alone does not cover a
                # per-thread or lazy-chunk read, which re-opens the file.
                # Per file, not per collection: passing the env explicitly
                # bypasses `RasterBase`'s own gate, so a mixed local+remote set
                # would hand every local timestep a cloud secret and pickle it
                # into that timestep's recipe.
                with cloud_config_from_env(
                    self._gdal_env,
                    path=[_as_source(one) for one in self._files],
                    defer=self._env_captured,
                ):
                    self._datasets = [
                        Dataset.read_file(
                            str(p),
                            gdal_env=self._env_for(p),
                            open_options=self._open_options or None,
                        )
                        for p in self._files
                    ]
            else:
                self._datasets = [self._base] * self._time_length
            # The bulk list supersedes the per-index point-accessor cache; drop it so
            # a file opened by first/last/iloc is not held open twice (L2).
            self._handle_cache.clear()
        return self._datasets

    def _env_for(self, path: Any) -> dict[str, str] | None:
        """The captured config to hand one timestep, or `None` for a local file.

        The collection's config is passed explicitly to each per-timestep
        `Dataset.read_file`, which overrides that dataset's own credential gate.
        For a config this collection *captured* from an ambient block, a mixed
        local/remote set would therefore give its local timesteps a cloud secret
        they can never use and serialise it into their pickle recipes, so the
        gate is applied again here, per file. A config the caller passed
        explicitly is left alone — that is an instruction, not an inference.

        Args:
            path: The timestep's path.

        Returns:
            dict[str, str] | None: The captured config when `path` names an
            object store, otherwise `None`.
        """
        captured = self._captured_env if _bucket_prefix(_as_source(path)) else {}
        merged = {**captured, **self._explicit_env}
        return merged or None

    def _dataset_at(self, i: int) -> Dataset:
        """Return the single timestep at index ``i``, opening only that file (ARC-44).

        For a file-backed collection this opens (and caches) just index ``i``'s
        handle instead of materialising all N via the :attr:`datasets` property — so
        :meth:`first` / :meth:`last` / :meth:`iloc` / ``collection[i]`` read one file,
        not the whole set. Once the bulk cache exists (or for a legacy in-memory
        collection) it defers to that.

        Args:
            i: Timestep index; negatives count from the end.

        Returns:
            Dataset: The handle at position ``i``.
        """
        if self._datasets is not None:
            return self._datasets[i]
        if self._files is None:
            # Legacy `DatasetCollection(src, time_length=N)`: every slot is the base.
            return self._base
        idx = range(self._time_length)[i]  # normalise negatives + bounds-check
        handle = self._handle_cache.get(idx)
        if handle is None:
            with cloud_config_from_env(
                self._gdal_env,
                path=_as_source(self._files[idx]),
                defer=self._env_captured,
            ):
                handle = Dataset.read_file(
                    str(self._files[idx]),
                    gdal_env=self._env_for(self._files[idx]),
                    open_options=self._open_options or None,
                )
            self._handle_cache[idx] = handle
        return handle

    def _summary(self) -> dict[str, Any]:
        """Fields shared by :meth:`__str__` / :meth:`__repr__`.

        Never raises: the geo-attributes are read behind a guard so a
        half-built or already-closed collection still produces a usable
        representation (a `__repr__` that raises makes debugging painful).
        Missing values are left out of the returned dict.
        """
        fields: dict[str, Any] = {
            "time_length": self._time_length,
            "files": len(self._files) if self._files is not None else None,
        }
        try:
            fields["dims"] = f"{self.rows}x{self.columns}"
            fields["epsg"] = self._base.epsg
            fields["cell_size"] = self._base.cell_size
            fields["nodata"] = self._base.no_data_value[0]
        except Exception:  # nosec B110 # pragma: no cover - defensive: repr must not raise
            pass
        return fields

    def __repr__(self) -> str:
        """Concise, unambiguous single-line representation for developers."""
        fields = self._summary()
        backing = (
            f"files={fields['files']}" if fields["files"] is not None else "in-memory"
        )
        return (
            f"{type(self).__name__}(time_length={fields['time_length']}, "
            f"{backing}, dims={fields.get('dims', '?')}, "
            f"epsg={fields.get('epsg', '?')})"
        )

    def __str__(self) -> str:
        """Human-readable multi-line summary of the collection."""
        fields = self._summary()
        backing = (
            f"Files:       {fields['files']}"
            if fields["files"] is not None
            else "Backing:     in-memory"
        )
        return textwrap.dedent(
            f"""\
            {type(self).__name__}
              {backing}
              Time length: {fields['time_length']}
              Dimensions:  {fields.get('dims', '?')} (rows x cols)
              EPSG:        {fields.get('epsg', '?')}
              Cell size:   {fields.get('cell_size', '?')}
              NoData:      {fields.get('nodata', '?')}"""
        )

    def close(self) -> None:
        """Release every open GDAL handle held by the collection.

        Closes the base template plus every cached per-timestep handle (the
        lazy :attr:`datasets` list and the per-index handle cache), then clears
        the caches. Idempotent — :meth:`Dataset.close` is a no-op after the
        first call — but the collection should not be read again afterwards.
        Prefer the context-manager form (``with DatasetCollection.from_files(...)
        as dc: ...``) so the handles are released on scope exit.

        Ownership: ``close`` closes the ``base`` :class:`~pyramids.dataset.Dataset`
        too. For a collection built by :meth:`from_files` / :meth:`from_stac` the
        base is opened internally, so this is what you want. But if you built the
        collection from a :class:`Dataset` you still hold —
        ``DatasetCollection(my_ds, n)`` — ``close`` (and therefore the ``with``
        block) closes ``my_ds`` as well: the collection takes ownership of the
        base. Do not ``close`` such a collection, or pass a base you are willing
        to hand over, if you need ``my_ds`` afterwards.

        A :meth:`from_zarr` collection's resolved store is dropped here (so it can
        be garbage-collected) but not explicitly closed — a Zarr store is not a
        GDAL handle; if it wraps something with its own resources, close that
        yourself.
        """
        handles = [self._base, *(self._datasets or []), *self._handle_cache.values()]
        for dataset in handles:
            if dataset is not None:
                dataset.close()
        self._datasets = None
        self._handle_cache = {}
        self._zarr_store = None

    def __enter__(self) -> DatasetCollection:
        """Enter a context whose exit releases the collection's handles.

        The collection takes ownership of its handles — including the ``base``
        (see :meth:`close`). Wrap a collection you built from your own
        :class:`~pyramids.dataset.Dataset` in ``with`` only if you are willing to
        let that base be closed on exit.
        """
        return self

    def __exit__(self, *exc: object) -> None:
        """Close all handles on context exit (see :meth:`close` for ownership)."""
        self.close()

    @property
    def base(self) -> Dataset:
        """base.

        Base Dataset
        """
        return self._base

    @property
    def open_options(self) -> list[str]:
        """GDAL open options every per-file open in this collection carries.

        Empty when the collection was built without any (#1025).
        """
        return list(self._open_options)

    @property
    def files(self):
        """Files."""
        return self._files

    @property
    def time_length(self) -> int:
        """Length of the dataset."""
        return self._time_length

    @property
    def time(self) -> list | None:
        """Per-timestep time coordinate, or ``None`` when unset.

        Populated by :meth:`from_files` from the dates parsed out of
        the file names, or assigned directly (any sequence of length
        :attr:`time_length` — dates, years, labels). :meth:`plot` uses it as the
        default animation frame labels, so an animated collection is labelled by
        its real dates instead of ``0 … N-1`` when a time axis is present.
        """
        return self._time

    @time.setter
    def time(self, value: Sequence | None) -> None:
        """Set (or clear) the time coordinate; length must match ``time_length``."""
        if value is not None:
            # Materialise generators / iterators before the length check so a
            # lazy sequence raises the clear length error, not a bare TypeError.
            value = list(value)
            if len(value) != self._time_length:
                raise ValueError(
                    f"time has length {len(value)} but the collection has "
                    f"{self._time_length} timesteps."
                )
        self._time = value

    @property
    def time_attrs(self) -> list[dict[str, Any]] | None:
        """Per-timestep attribute dicts, or ``None`` when none were attached.

        One plain dict per timestep (so ``len(time_attrs) == time_length``),
        carrying the STAC Item ``properties`` that
        :meth:`from_stac` was asked for via its ``properties=`` argument —
        ``eo:cloud_cover``, ``datetime``, ``sat:relative_orbit``, … Filtering a
        cube by provenance is then a plain comprehension over the indices::

            coll = DatasetCollection.from_stac(items, asset="B04",
                                               properties=["eo:cloud_cover"])
            clear = [i for i, a in enumerate(coll.time_attrs)
                     if (a.get("eo:cloud_cover") or 0) < 20]
            cube = coll.values[clear]

        ``None`` is the default and the unchanged state: nothing attaches
        attributes except ``from_stac(properties=...)``. The store is
        deliberately a flat list of dicts rather than a labelled-coordinate
        layer, and is read-only — a derived collection (the result of
        :meth:`crop` / :meth:`to_crs` / :meth:`align` / any other per-timestep
        op) starts out with ``None`` again, because an op is free to change the
        timestep count.

        Read-only is enforced, not merely asked for: each read returns a deep
        copy, so ``coll.time_attrs[0]["eo:cloud_cover"] = 0`` and
        ``coll.time_attrs.append({})`` both act on the snapshot and leave the
        collection untouched — the second would otherwise desynchronise the
        store from :attr:`time_length`. The copy is deep because STAC properties
        nest (``proj:transform``, ``eo:bands``), and a per-entry shallow copy
        would still hand out the live inner lists. Bind the result once rather
        than re-reading it in a loop if the cube is long.

        Returns:
            list[dict] | None: One plain dict per timestep, in timestep order
                (``time_attrs[i]`` describes ``datasets[i]``), holding the STAC
                Item ``properties`` that were requested — a deep copy of the
                store, so mutating it is a no-op on the collection. ``None``
                when nothing attached any — a collection built by any route
                other than :meth:`from_stac`, a ``from_stac`` call made without
                ``properties=``, and a collection derived from one by
                :meth:`crop` / :meth:`to_crs` / :meth:`align`.
        """
        attrs = None if self._time_attrs is None else copy.deepcopy(self._time_attrs)
        return attrs

    def _attach_time_attrs(self, attrs: Sequence[dict[str, Any]] | None) -> None:
        """Attach (or clear) the per-timestep attribute dicts.

        Private because :attr:`time_attrs` is a read-only view: the only
        supported producer is :func:`pyramids.dataset._stac.from_stac`, which
        calls this once the final timestep count is known.

        The entries are deep-copied in, the same depth :attr:`time_attrs` copies
        out: the dicts handed here come straight off the STAC Items' nested
        ``properties``, so a shallow copy would leave the collection sharing the
        Items' inner lists and a later edit to an Item would rewrite the cube's
        metadata.

        Args:
            attrs: One dict per timestep, or ``None`` to clear.

        Raises:
            ValueError: ``attrs`` does not have exactly :attr:`time_length`
                entries.
        """
        if attrs is None:
            self._time_attrs = None
        else:
            materialised = [copy.deepcopy(dict(entry)) for entry in attrs]
            if len(materialised) != self._time_length:
                raise ValueError(
                    f"time_attrs has length {len(materialised)} but the collection "
                    f"has {self._time_length} timesteps."
                )
            self._time_attrs = materialised

    @property
    def rows(self):
        """Number of rows."""
        return self._base.rows

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape `(time_length, rows, columns)`.

        The first element counts timesteps. On a `Dataset` the same place counts bands.
        """
        return self.time_length, self.rows, self.columns

    @property
    def columns(self):
        """Number of columns."""
        return self._base.columns

    @classmethod
    def from_dataset(cls, dataset: Dataset, time_length: int) -> DatasetCollection:
        """Build an in-memory collection from a template Dataset.

        Creates a scaffold of ``time_length`` timesteps that all share
        ``dataset``'s geobox (CRS, geotransform, dtype) and has no backing
        files — the values are filled in memory. Contrast with the data-source
        readers :meth:`from_files`, :meth:`from_stac`, and :meth:`from_zarr`.

        Args:
            dataset: Template :class:`~pyramids.dataset.Dataset` supplying the
                geobox; it also serves as the single timestep until values are
                set.
            time_length: Number of timesteps in the collection.

        Returns:
            DatasetCollection: An in-memory collection whose ``files`` is
            ``None``.

        Examples:
            - Scaffold a 3-timestep collection from a template raster:

              ```python
              >>> from pyramids.dataset import Dataset, DatasetCollection
              >>> template = Dataset.read_file("dem.tif")  # doctest: +SKIP
              >>> cube = DatasetCollection.from_dataset(template, 3)  # doctest: +SKIP
              >>> cube.time_length  # doctest: +SKIP
              3

              ```
            - The scaffold is in memory, so it has no backing files:

              ```python
              >>> from pyramids.dataset import Dataset, DatasetCollection
              >>> template = Dataset.read_file("dem.tif")  # doctest: +SKIP
              >>> cube = DatasetCollection.from_dataset(template, 5)  # doctest: +SKIP
              >>> cube.files is None  # doctest: +SKIP
              True

              ```

        See Also:
            from_files: Build a collection from rasters on disk.
            from_zarr: Build a collection from a Zarr store.
            from_stac: Build a collection from a STAC query.
        """
        return cls(dataset, time_length)

    def groupby(self, time_labels: Sequence[Hashable]) -> _GroupedCollection:
        """Group time steps by per-timestep label.

        Returns a view exposing the same reduction surface as
        :class:`DatasetCollection` (`mean / sum / min / max / std /
        var`); each reduction runs once per unique label over the
        subset of timesteps carrying that label.

        Note:
            Each reduction evaluates all groups in a single `dask.compute`,
            so every source chunk is read once, but peak memory scales with the
            number of groups computed in parallel. For very high-cardinality
            groupings (hundreds of labels) prefer coarser labels or reduce in
            batches.

        Args:
            time_labels: Sequence of length `self.time_length` — each
                entry is the group label for the corresponding file
                (e.g. `["Jan", "Jan", "Feb", "Feb",...]` or integer
                month numbers for monthly groupings).

        Returns:
            _GroupedCollection: Lightweight view with `.mean()` etc.
            Each call returns a dict `{label: np.ndarray}`.

        Raises:
            ValueError: When `len(time_labels)!= self.time_length`.
        """
        if len(time_labels) != self._time_length:
            raise ValueError(
                f"time_labels length {len(time_labels)} does not match "
                f"time_length {self._time_length}"
            )
        return _GroupedCollection(self, list(time_labels))

    def resample(
        self,
        times: Sequence,
        *,
        freq: str,
        op: str = "mean",
        skipna: bool = True,
        q: float | None = None,
        origin: str | pd.Timestamp | datetime | None = None,
        min_count: int = 0,
    ) -> list[tuple[Any, Dataset]]:
        """Resample the time axis by a calendar frequency, grid-attached.

        Buckets the timesteps by a pandas offset alias (`"1MS"`, `"7D"`,
        `"6h"`, …), reduces each window with `op`, and wraps every window's
        result back into a :class:`~pyramids.dataset.Dataset` carrying the
        collection's geotransform / CRS — so callers get
        ready-to-write rasters instead of a bare `{label: ndarray}` dict.

        The per-timestep timestamps are supplied by the caller (`times`)
        because a :class:`DatasetCollection` does not itself carry a time
        coordinate. It needs the optional pyramids-lazy backend.

        Every window is evaluated in a single :func:`dask.compute`, so each
        source chunk is read once regardless of op.

        A cell is a gap when it is `NaN` or holds the no-data number that its band
        declares (e.g. `-9999`); a timestep that declares none is read with the number
        of the collection. A cell without a value in a window is `NaN` for every op,
        also for `"sum"`, and the returned :class:`~pyramids.dataset.Dataset` declares
        `NaN` as its no-data value. Whole numbers have no `NaN`, so a stack of them that
        declares a number gives `float64`. One that declares none has no gaps, and its
        `"sum"`, `"min"` and `"max"` stay whole numbers.

        Args:
            times: Per-timestep timestamps, length `self.time_length`. Any
                value :func:`pandas.to_datetime` accepts (`datetime`,
                `"2022-01-01"`, `pandas.Timestamp`, a `DatetimeIndex`, …),
                aligned with the collection's timestep order. Strings that mix
                precisions (fractional and whole seconds) or differing UTC
                offsets are parsed per element, so a heterogeneous scene-stack
                list does not need pre-normalising. Because each string is parsed
                independently, pass unambiguous (preferably ISO 8601) strings — a
                locale-ambiguous `DD/MM` vs `MM/DD` list may be read with mixed
                conventions rather than rejected; in a parse that must fall back,
                naive elements of a naive/aware mix are read as UTC; and integer
                epochs follow pandas' default nanosecond unit.
            freq: A pandas offset alias naming the window size, e.g. `"1MS"`
                (month start), `"7D"` (weekly), `"1D"`, `"6h"`.
            op: Reduction operation. The associative statistics `"mean"`
                (default), `"sum"`, `"min"`, `"max"`, `"std"`,
                `"var"`; the holistic `"median"`; `"percentile"` (needs
                `q` in `(0, 100]`) or its `[0, 1]` twin `"quantile"`
                (needs `q` in `(0, 1]`); `"mode"` (per-pixel modal value,
                NaN-aware, smallest value on a tie); and the per-pixel slope
                over the window's timestamps, `"trend"` (least squares) or
                `"sens_slope"` (Theil–Sen), both in value-units per day.
                `"sens_slope"` forms the full `O(T²)` pairwise-slope set per
                window, so it is heavier than `"trend"` on a long window.
            skipna: When `True` (default) ignore the gaps in each window. When
                `False`, any gap in a pixel's window makes that pixel
                `NaN` for every op **except** `mode` (the associative six and
                `median` / `quantile` / `percentile` propagate it, and the
                trend ops treat the pixel as a gap). Under `skipna=True` the
                trend ops need at least two timesteps with a value. `mode` is
                always NaN-aware (a gap is never a mode), so its result does not
                depend on `skipna`.
            q: The level for `op="percentile"` (`0 < q <= 100`) or
                `op="quantile"` (`0 < q <= 1`). Required for those two ops
                and rejected for every other op.
            origin: Anchors the fixed-width bins (passed to :class:`pandas.Grouper`,
                normalised for timezone). Left `None` (default) the bins keep
                pandas' default epoch/`"start_day"` anchoring, so a window request
                spanning the full range (e.g. `freq=f"{span_days}D"`) can still
                split in two when the extreme timestamps straddle an epoch-anchored
                boundary. Pass `"start"` (or an explicit
                :class:`~pandas.Timestamp`, e.g. `times.min()`) to anchor the
                first bin on `times.min()` and collapse such a request to a single
                whole-window bucket. A tz-aware `Timestamp` is accepted for a
                tz-aware index: bucketing runs in UTC, and window labels are
                returned in the index's timezone.
            min_count: Minimum number of valid samples a window needs for a cell to
                carry a value; a window with fewer resolves to `NaN` (the float
                no-data) instead of a statistic computed from too few samples. `0`
                (default) gates nothing and leaves today's behaviour unchanged, and
                it is only meaningful with `skipna=True` (ignored otherwise).
                A gap, `NaN` or the declared number, is not a valid sample. This emits
                a window built from one of ~30 expected daily inputs as missing rather than a
                confident-looking value. Mirrors the `min_count` of
                :meth:`pandas.DataFrame.sum` / :meth:`xarray.DataArray.sum`,
                generalised here to every op.

        Returns:
            list[tuple[Any, Dataset]]: `(window_label, dataset)` pairs, one
            per non-empty window, sorted by window label. `window_label` is
            the :class:`pandas.Timestamp` at the window's left edge; each
            `dataset` is a grid-attached reduction of that window.

        Raises:
            ValueError: `op` is not a supported reduction; `q` is missing,
                out of range, or supplied for an op that takes none;
                `len(times)` does not match :attr:`time_length`; `times`
                contains an unparseable / `NaT` entry; or `min_count` is
                negative.
            TypeError: `min_count` is not an integer.

        Examples:
            - Two January days collapse to one monthly median window; the
              per-pixel median of day 0 and day 1 is their mean:
                ```python
                >>> import os, tempfile
                >>> import numpy as np
                >>> import pandas as pd
                >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
                >>> d = tempfile.mkdtemp()
                >>> paths = []
                >>> for i in range(2):
                ...     p = os.path.join(d, f"day{i}.tif")
                ...     Dataset.from_array(
                ...         np.array([[1.0, 2.0], [3.0, 4.0]]) + 2 * i,
                ...         geo_ref=GeoReference(
                ...             top_left_corner=(0, 0), cell_size=1.0, epsg=4326
                ...         ),
                ...         path=p,
                ...     ).close()
                ...     paths.append(p)
                >>> coll = DatasetCollection.from_files(paths)
                >>> times = pd.date_range("2022-01-01", periods=2, freq="1D")
                >>> windows = coll.resample(times, freq="1MS", op="median")  # doctest: +SKIP
                >>> len(windows)  # one January window  # doctest: +SKIP
                1
                >>> label, ds = windows[0]  # doctest: +SKIP
                >>> ds.io.read_array().tolist()  # median of day0 and day1, per pixel  # doctest: +SKIP
                [[2.0, 3.0], [4.0, 5.0]]

                ```
            - A yearly 90th percentile and a per-pixel linear trend:
                ```python
                >>> p90 = coll.resample(times, freq="1YS", op="percentile", q=90)  # doctest: +SKIP
                >>> slope = coll.resample(times, freq="1YS", op="trend")  # doctest: +SKIP

                ```
            - Anchor a span-wide window on `times.min()` so it stays a single
              bucket instead of splitting on an epoch-aligned boundary:
                ```python
                >>> span = coll.resample(times, freq="30D", op="median", origin="start")  # doctest: +SKIP

                ```
        """
        validate_time_op(op, q)
        validate_min_count(min_count)
        time_list = list(times)
        if len(time_list) != self._time_length:
            raise ValueError(
                f"times has {len(time_list)} entries but the collection has "
                f"{self._time_length} timesteps."
            )

        index = _coerce_time_index(time_list)
        if index.isna().any():
            raise ValueError(_UNPARSEABLE_TIMES_MSG)
        # When an anchor is requested on a tz-aware index we bucket on a UTC-naive
        # copy of the index — and a matching UTC-naive origin — for all frequencies,
        # then map each window label back to the index timezone. This is motivated
        # by pandas ignoring Grouper's origin= for a Day frequency on a tz-aware
        # index (the satellite-scene case), but applying it uniformly also gives
        # even, DST-free bins at sub-day frequencies; UTC has no DST, so the label
        # round-trip never lands on a nonexistent/ambiguous wall time.
        tz = index.tz
        anchored_tz = origin is not None and tz is not None
        group_index = (
            index.tz_convert("UTC").tz_localize(None) if anchored_tz else index
        )
        positions = pd.Series(np.arange(len(index)), index=group_index)
        window_labels: list[Any] = [None] * len(index)
        grouper_kwargs: dict[str, Any] = {"freq": freq}
        if origin is not None:
            grouper_kwargs["origin"] = _normalize_origin(origin, tz)
        for window_key, members in positions.groupby(pd.Grouper(**grouper_kwargs)):
            label = (
                window_key.tz_localize("UTC").tz_convert(tz)
                if anchored_tz
                else window_key
            )
            for pos in members.to_numpy():
                window_labels[int(pos)] = label

        reduced = _grouped_reduce_time(
            self._time_cube(nan_gaps=True),
            np.asarray(window_labels),
            sorted(set(window_labels)),
            op,
            skipna=skipna,
            q=q,
            index=index,
            min_count=min_count,
        )

        result: list[tuple[Any, Dataset]] = []
        for label in sorted(reduced):
            dataset = self._reduced_dataset(np.asarray(reduced[label]))
            result.append((label, dataset))
        return result

    def reduce_time(self, *args: Any, **kwargs: Any) -> list[tuple[Any, Dataset]]:
        """Deprecated alias of :meth:`resample`.

        ``reduce_time`` was renamed to :meth:`resample`: it buckets the time axis by a calendar
        frequency and reduces each window, which is a resample, not a whole-axis reduce. The old
        name still forwards here but emits a :class:`DeprecationWarning` and will be removed in a
        later release. Use :meth:`resample` (same arguments and behaviour), or :meth:`reduce` to
        collapse the whole axis to a single grid.

        Args:
            *args: Positional arguments forwarded verbatim to :meth:`resample`.
            **kwargs: Keyword arguments forwarded verbatim to :meth:`resample`.

        Returns:
            list[tuple[Any, Dataset]]: Whatever :meth:`resample` returns.
        """
        warnings.warn(
            "DatasetCollection.reduce_time is deprecated and was renamed to "
            "DatasetCollection.resample (same arguments and behaviour); it will be removed in a "
            "later release. Use resample instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.resample(*args, **kwargs)

    def mann_kendall(
        self, times: Sequence, *, alpha: float = DEFAULT_MANN_KENDALL_ALPHA
    ) -> Dataset:
        """Per-pixel Mann-Kendall trend test over the whole stack, grid-attached.

        Calls `dc.series.mann_kendall`, which documents the arguments and the result.
        """
        return self.series.mann_kendall(times, alpha=alpha)

    def harmonic(
        self,
        times: Sequence,
        *,
        n_harmonics: int = 2,
        period: float = DEFAULT_HARMONIC_PERIOD,
    ) -> Dataset:
        """Per-pixel harmonic (seasonal) decomposition over the stack, grid-attached.

        Calls `dc.series.harmonic`, which documents the arguments and the result.
        """
        return self.series.harmonic(times, n_harmonics=n_harmonics, period=period)

    def anomaly(
        self,
        times: Sequence,
        *,
        climatology: str = "month",
        z: bool = True,
    ) -> DatasetCollection:
        """Per-pixel anomaly / z-score against a per-calendar-group climatology.

        Calls `dc.series.anomaly`, which documents the arguments and the result.
        """
        return self.series.anomaly(times, climatology=climatology, z=z)

    def polyfit(self, times: Sequence, deg: int) -> Dataset:
        """Per-pixel least-squares polynomial fit over the stack, grid-attached.

        Calls `dc.series.polyfit`, which documents the arguments and the result.
        """
        return self.series.polyfit(times, deg)

    def rank(self, *, pct: bool = False) -> DatasetCollection:
        """Per-pixel rank of each step over the whole stack, a same-length collection.

        Calls `dc.series.rank`, which documents the arguments and the result.
        """
        return self.series.rank(pct=pct)

    def diff(
        self, n: int = 1, *, times: Sequence | None = None, lazy: bool | None = None
    ) -> DatasetCollection:
        """Per-pixel discrete difference along time — the collection shortens by `n`.

        Calls `dc.series.diff`, which documents the arguments and the result.
        """
        return self.series.diff(n, times=times, lazy=lazy)

    def cumsum(
        self, *, skipna: bool = True, lazy: bool | None = None
    ) -> DatasetCollection:
        """Per-pixel running total along time, a same-length collection.

        Calls `dc.series.cumsum`, which documents the arguments and the result.
        """
        return self.series.cumsum(skipna=skipna, lazy=lazy)

    def ffill(self, *, limit: int | None = None) -> DatasetCollection:
        """Carry each pixel's last valid value forward into the gaps after it, along time.

        Calls `dc.series.ffill`, which documents the arguments and the result.
        """
        return self.series.ffill(limit=limit)

    def bfill(self, *, limit: int | None = None) -> DatasetCollection:
        """Carry each pixel's next valid value backward into the gaps before it, along time.

        Calls `dc.series.bfill`, which documents the arguments and the result.
        """
        return self.series.bfill(limit=limit)

    def interpolate_na(
        self, times: Sequence, *, method: str = "linear", limit: int | None = None
    ) -> DatasetCollection:
        """Fill each pixel's interior gaps by interpolating along time, a same-length collection.

        Calls `dc.series.interpolate_na`, which documents the arguments and the result.
        """
        return self.series.interpolate_na(times, method=method, limit=limit)

    def rolling(
        self,
        window: int,
        how: str = "mean",
        *,
        center: bool = False,
        min_periods: int | None = None,
        q: float | None = None,
        lazy: bool | None = None,
    ) -> DatasetCollection:
        """Per-pixel moving-window statistic along time, a same-length collection.

        Calls `dc.series.rolling`, which documents the arguments and the result.
        """
        return self.series.rolling(
            window, how, center=center, min_periods=min_periods, q=q, lazy=lazy
        )

    def differentiate(self, times: Sequence) -> DatasetCollection:
        """Per-pixel time derivative over the stack, a same-length collection.

        Calls `dc.series.differentiate`, which documents the arguments and the result.
        """
        return self.series.differentiate(times)

    def integrate(self, times: Sequence) -> Dataset:
        """Per-pixel definite integral over the whole stack, grid-attached.

        Calls `dc.series.integrate`, which documents the arguments and the result.
        """
        return self.series.integrate(times)

    def cumulative_integrate(self, times: Sequence) -> DatasetCollection:
        """Per-pixel running integral over the stack, a same-length collection.

        Calls `dc.series.cumulative_integrate`, which documents the arguments and the result.
        """
        return self.series.cumulative_integrate(times)

    def curvefit(self, times: Sequence, func: Any, p0: Any = None) -> Dataset:
        """Per-pixel least-squares fit of an arbitrary model over the stack, grid-attached.

        Calls `dc.series.curvefit`, which documents the arguments and the result.
        """
        return self.series.curvefit(times, func, p0)

    def interp(self, times: Sequence, new_times: Sequence) -> DatasetCollection:
        """Resample the stack onto `new_times` by per-pixel linear interpolation.

        Calls `dc.series.interp`, which documents the arguments and the result.
        """
        return self.series.interp(times, new_times)

    def interp_like(
        self, times: Sequence, other: DatasetCollection
    ) -> DatasetCollection:
        """Resample the stack onto another collection's time axis (linear).

        Calls `dc.series.interp_like`, which documents the arguments and the result.
        """
        return self.series.interp_like(times, other)

    def shift(
        self, periods: int = 1, *, fill_value: float = np.nan, lazy: bool | None = None
    ) -> DatasetCollection:
        """Move each pixel's values along time, a same-length collection.

        Calls `dc.series.shift`, which documents the arguments and the result.
        """
        return self.series.shift(periods, fill_value=fill_value, lazy=lazy)

    def cumprod(
        self, *, skipna: bool = True, lazy: bool | None = None
    ) -> DatasetCollection:
        """Per-pixel running product along time, a same-length collection.

        Calls `dc.series.cumprod`, which documents the arguments and the result.
        """
        return self.series.cumprod(skipna=skipna, lazy=lazy)

    def weighted(self, weights: Sequence, how: str = "mean") -> Dataset:
        """Per-pixel weighted reduction over the whole stack, grid-attached.

        Calls `dc.series.weighted`, which documents the arguments and the result.
        """
        return self.series.weighted(weights, how)

    def pad(
        self,
        before: int = 0,
        after: int = 0,
        *,
        constant_values: float = np.nan,
    ) -> DatasetCollection:
        """Pad the time axis with constant steps, a longer collection.

        Calls `dc.series.pad`, which documents the arguments and the result.
        """
        return self.series.pad(before, after, constant_values=constant_values)

    def dropna(self, *, how: str = "any") -> DatasetCollection:
        """Drop the timesteps whose grid is missing, a shorter collection.

        Calls `dc.series.dropna`, which documents the arguments and the result.
        """
        return self.series.dropna(how=how)

    def argmax(self) -> Dataset:
        """Per-pixel step index of the maximum over the stack, grid-attached.

        Calls `dc.series.argmax`, which documents the arguments and the result.
        """
        return self.series.argmax()

    def argmin(self) -> Dataset:
        """Per-pixel step index of the minimum over the stack, grid-attached.

        Calls `dc.series.argmin`, which documents the arguments and the result.
        """
        return self.series.argmin()

    def idxmax(self, times: Sequence) -> Dataset:
        """Per-pixel day offset at which the maximum occurs, grid-attached.

        Calls `dc.series.idxmax`, which documents the arguments and the result.
        """
        return self.series.idxmax(times)

    def idxmin(self, times: Sequence) -> Dataset:
        """Per-pixel day offset at which the minimum occurs, grid-attached.

        Calls `dc.series.idxmin`, which documents the arguments and the result.
        """
        return self.series.idxmin(times)

    def rolling_exp(self, alpha: float, how: str = "mean") -> DatasetCollection:
        """Per-pixel exponentially-weighted moving reduction along time, a same-length collection.

        Calls `dc.series.rolling_exp`, which documents the arguments and the result.
        """
        return self.series.rolling_exp(alpha, how)

    def _reduce(self, op_name: str, *, skipna: bool) -> np.typing.NDArray:
        """Reduce the whole time axis with one of the six associative operations.

        Args:
            op_name: One of `mean`, `sum`, `min`, `max`, `std` and `var`.
            skipna: Leave the gaps out. When `False`, a cell with a gap is NaN.

        Returns:
            np.ndarray: The `(bands, rows, cols)` reduction, with NaN where a cell has no value.
        """
        func = require_backend_method(
            "resolve_dask_op", "DatasetCollection reductions"
        )(op_name, skipna=skipna)
        cube = self._time_cube(nan_gaps=True)
        result = func(cube, axis=0)
        result = _gap_where_nothing_was_added(result, cube, op_name, skipna)
        with _no_remarks_about_empty_cells():
            return np.asarray(result.compute())

    def _reduced_dataset(self, arr: np.typing.NDArray) -> Dataset:
        """Wrap a reduction over time, and declare the gaps it holds.

        Args:
            arr: The reduction, with NaN in its gaps.

        Returns:
            Dataset: The reduction on the collection's grid. Its no-data value is NaN, or the one
            of the collection for whole numbers.
        """
        floating = np.issubdtype(arr.dtype, np.floating)
        return self._mem_dataset_from_array(
            arr, no_data_value=np.nan if floating else INHERIT_NO_DATA
        )

    def _mem_dataset_from_array(
        self,
        arr: np.typing.NDArray,
        source: Dataset | None = None,
        no_data_value: Any = INHERIT_NO_DATA,
    ) -> Dataset:
        """Build an in-memory `Dataset` from `arr`, reusing a source's georef.

        Preserves `arr`'s own dtype — cloning the template would cast through the
        base's dtype and silently lossy-round (e.g. a float32 base rounding a float64
        input). `source` defaults to the collection's base template; pass a
        per-timestep dataset (e.g. from :meth:`iloc`) when writing slices at their
        own georeferencing.

        Args:
            arr: The array to wrap.
            source: The `Dataset` whose geotransform / CRS / no-data value are
                copied. Defaults to `self._base`.
            no_data_value: The no-data value to declare. Defaults to the one of `source`.

        Returns:
            Dataset: A new in-memory dataset carrying `arr`'s dtype and
            `source`'s georeferencing.
        """
        src = self._base if source is None else source
        if no_data_value is INHERIT_NO_DATA:
            no_data_value = src.no_data_value[0]
        # epsg is None only for a no-EPSG CRS reported as such (a NetCDFBase geostationary
        # grid); from_array raises CRSError on None, so fall back to the WKT.
        # No-op for a plain Dataset (reports 4326) (#706).
        return Dataset.from_array(
            arr,
            no_data_value=no_data_value,
            geo_ref=GeoReference(
                geo=src.geotransform, epsg=crs_spec(src.epsg, src.crs)
            ),
        )

    def _require_files(self, method: str) -> list[str]:
        """Guard a method that needs a file-backed collection.

        Args:
            method: The public method name, interpolated into the error message.

        Returns:
            list[str]: The collection's non-empty ``files`` list (also narrows the
            type for the caller).

        Raises:
            RuntimeError: The collection has no ``files`` list. This guards the
                ``to_zarr`` / ``to_kerchunk`` export methods that still need
                files; :attr:`data` itself no longer uses it — since #1349 it
                also stacks an in-memory (``datasets=``-backed) collection.
        """
        if self._files is None or len(self._files) == 0:
            raise RuntimeError(
                f"DatasetCollection.{method} requires a file-backed collection. "
                "Use DatasetCollection.from_files(...) to construct one."
            )
        return self._files

    def reduce(
        self,
        op: str = "mean",
        times: Sequence | None = None,
        *,
        q: float | None = None,
        skipna: bool = True,
    ) -> Dataset:
        """Collapse the whole time axis to one grid-attached :class:`~pyramids.dataset.Dataset`.

        The whole-axis counterpart of :meth:`resample` (which reduces per calendar window): every
        timestep folds into a single output grid. Unlike the bare-array reducers
        (:meth:`mean` / :meth:`sum` / …, which return an `ndarray` for the six associative ops),
        this exposes **every** :data:`~pyramids.dataset._reduce_ops.TIME_REDUCE_OPS` op — including
        the holistic `median` / `quantile` / `percentile` / `mode` and the trend ops
        `trend` / `sens_slope` — and wraps the result as a `Dataset` carrying the collection's
        geotransform / CRS.

        The six associative ops share :meth:`mean`'s compute, so `reduce("mean")` equals
        :meth:`mean` wrapped in a `Dataset`. The holistic ops run :meth:`resample`'s machinery
        over a single all-encompassing window. Like :meth:`resample` it needs the optional
        pyramids-lazy backend, and leaves out the cells that are `NaN` or hold the declared no-data
        number. The result has `NaN` where a cell has no value, and declares it.

        Args:
            op: One of :data:`~pyramids.dataset._reduce_ops.TIME_REDUCE_OPS` — the six associative
                statistics `mean` (default), `sum`, `min`, `max`, `std`, `var`; the
                holistic `median` / `quantile` / `percentile` / `mode`; or the per-pixel
                slope `trend` (least squares) / `sens_slope` (Theil–Sen), in value-units per day.
            times: Per-timestep timestamps, length :attr:`time_length`, anything
                :func:`pandas.to_datetime` accepts. **Required** for `trend` / `sens_slope` (they
                need the timestep spacing); ignored by every other op.
            q: The level for `op="percentile"` (`0 < q <= 100`) or `op="quantile"`
                (`0 < q <= 1`). Required for those two and rejected for every other op.
            skipna: When `True` (default) ignore the gaps; see :meth:`resample` for the per-op
                `skipna` semantics.

        Returns:
            Dataset: One grid-attached reduction of the whole stack. For a multi-band stack the
            bands are reduced independently.

        Raises:
            ValueError: `op` is not a supported reduction; `q` is missing / out of range /
                supplied for an op that takes none; `op` is a trend op but `times` is `None`;
                or `times` is given but its length does not match :attr:`time_length` or it holds
                an unparseable / `NaT` entry.

        Examples:
            - The whole-axis median of the stack as one dataset:
                ```python
                >>> coll.reduce("median")  # doctest: +SKIP
                ```
        """
        validate_time_op(op, q)
        length = self._time_length
        if op in _TREND_OPS and times is None:
            raise ValueError(
                f"reduce(op={op!r}) needs times: the per-pixel slope is measured against the "
                "timestep spacing."
            )
        # Validate `times` whenever it is given, before the op split, so the Raises contract
        # holds for every op (not only the holistic ones) and matches `resample`'s check.
        index = None
        if times is not None:
            time_list = list(times)
            if len(time_list) != length:
                raise ValueError(
                    f"times has {len(time_list)} entries but the collection has "
                    f"{length} timesteps."
                )
            index = _coerce_time_index(time_list)
            if index.isna().any():
                raise ValueError(_UNPARSEABLE_TIMES_MSG)
        if op in CORE_REDUCER_NAMES:
            bands = np.asarray(self._reduce(op, skipna=skipna))
        else:
            # A non-trend op never reads the index; a length-correct placeholder keeps the one
            # `_grouped_reduce_time` code path uniform when no times were supplied.
            grouping_index = (
                index if index is not None else _coerce_time_index(list(range(length)))
            )
            reduced = _grouped_reduce_time(
                self._time_cube(nan_gaps=True),
                np.zeros(length, dtype=int),
                [0],
                op,
                skipna=skipna,
                q=q,
                index=grouping_index,
            )
            bands = np.asarray(reduced[0])
        return self._reduced_dataset(bands)

    def mean(self, *, skipna: bool = True) -> np.typing.NDArray:
        """Element-wise mean across the time axis.

        Args:
            skipna: When True (default) skip the gaps: `NaN` and the
                declared no-data number. Otherwise a cell with a gap is
                `NaN`.

        Returns:
            np.ndarray: Mean array of shape `(bands, rows, cols)`.
        """
        return self._reduce("mean", skipna=skipna)

    def sum(self, *, skipna: bool = True) -> np.typing.NDArray:
        """Element-wise sum across the time axis.

        A cell without any value is `NaN` with either `skipna`, and not 0.

        Args:
            skipna: See :meth:`mean`.

        Returns:
            np.ndarray: Sum array of shape `(bands, rows, cols)`.

        Examples:
            - Two days of rain. The second cell has a gap on one of them, the third on both:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
                >>> geo = GeoReference(top_left_corner=(0, 1), cell_size=1.0, epsg=4326)
                >>> rain = [
                ...     Dataset.from_array(np.array([day]), geo_ref=geo, no_data_value=-9999.0)
                ...     for day in ([1.0, 1.0, -9999.0], [10.0, -9999.0, -9999.0])
                ... ]
                >>> stack = DatasetCollection(rain[0], time_length=2, datasets=rain)
                >>> stack.sum().tolist()  # doctest: +SKIP
                [[[11.0, 1.0, nan]]]

                ```
        """
        return self._reduce("sum", skipna=skipna)

    def min(self, *, skipna: bool = True) -> np.typing.NDArray:
        """Element-wise minimum across the time axis. See :meth:`mean`."""
        return self._reduce("min", skipna=skipna)

    def max(self, *, skipna: bool = True) -> np.typing.NDArray:
        """Element-wise maximum across the time axis. See :meth:`mean`."""
        return self._reduce("max", skipna=skipna)

    def std(self, *, skipna: bool = True) -> np.typing.NDArray:
        """Element-wise standard deviation across the time axis. See :meth:`mean`."""
        return self._reduce("std", skipna=skipna)

    def var(self, *, skipna: bool = True) -> np.typing.NDArray:
        """Element-wise variance across the time axis. See :meth:`mean`."""
        return self._reduce("var", skipna=skipna)

    @property
    def data(self) -> Any:
        """Return a lazy `dask.array.Array` of shape `(T, B, R, C)`.

        Each timestep is a spatially-tiled dask array whose blocks read only their
        own window via :class:`~pyramids.base._file_manager.CachingFileManager`
        (see :func:`_lazy_timestep`), stacked along time — so a time-axis reduction
        tiles spatially and a raster larger than RAM is read tile-by-tile rather than
        all at once. Workers never serialise a `gdal.Dataset`; only the file path
        crosses the pickle boundary, keeping the graph safe under dask.distributed.

        A file-backed cube is in physical units, like `values` / `head` / `tail`: each
        timestep is unpacked with its own file's `scale_factor` / `add_offset`, per band
        (see :func:`_unpack_lazy_timestep`), so the temporal reductions built on it
        (`mean`, `sum`, the grouped ones) answer in the same units as a read. The
        array is `float64` when any timestep is packed. The no-data sentinel is not
        masked here -- on a packed timestep it is transformed like every other cell. Only
        the temporal reductions leave those cells out. A
        Zarr-backed cube is returned as the store holds it. An in-memory collection
        (built with `datasets=`, or the legacy `DatasetCollection(src, time_length=N)`
        replicate-base form) is supported too (#1349): its resident per-timestep arrays
        are stacked directly over the time axis (see :meth:`_in_memory_cube`), so
        `resample` and the grouped reducers work without a file or Zarr store. The
        `to_zarr` / `to_kerchunk` export methods still require a file-backed collection
        (`to_file` does not — it iterates the per-timestep datasets).

        Returns:
            dask.array.Array: The lazy `(T, B, R, C)` cube.

        Raises:
            ImportError: If the optional `dask` extra is not
                installed.
            RuntimeError: If the collection has no timesteps to stack (an empty
                in-memory collection).

        Examples:
            - A packed stack is lazy and physical, so a reduction over it agrees with
              a read:
                ```python
                >>> import os, tempfile
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
                >>> d = tempfile.mkdtemp()
                >>> paths = []
                >>> for i in range(2):
                ...     p = os.path.join(d, f"t{i}.tif")
                ...     step = Dataset.from_array(
                ...         np.array([[100, 200], [300, 400]], dtype="int16") * (i + 1),
                ...         geo_ref=GeoReference(
                ...             top_left_corner=(0, 0), cell_size=1.0, epsg=4326
                ...         ),
                ...         path=p,
                ...     )
                ...     step.bands.scale = [0.01]
                ...     step.close()
                ...     paths.append(p)
                >>> col = DatasetCollection.from_files(paths)
                >>> col.data.shape, col.data.dtype  # doctest: +SKIP
                ((2, 1, 2, 2), dtype('float64'))
                >>> col.data[:, 0, 0, 0].compute().tolist()  # doctest: +SKIP
                [1.0, 2.0]
                >>> col.mean()[0].tolist()  # doctest: +SKIP
                [[1.5, 3.0], [4.5, 6.0]]

                ```
            - An in-memory (`datasets=`-backed) collection stacks its resident
              scenes over time — no files or Zarr store needed (#1349):
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
                >>> geo = GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326)
                >>> scenes = [
                ...     Dataset.from_array(np.full((2, 2), float(v)), geo_ref=geo)
                ...     for v in (1, 2, 3)
                ... ]
                >>> col = DatasetCollection(scenes[0], time_length=3, datasets=scenes)
                >>> col.data.shape  # doctest: +SKIP
                (3, 1, 2, 2)
                >>> col.data[:, 0, 0, 0].compute().tolist()  # doctest: +SKIP
                [1.0, 2.0, 3.0]

                ```
        """
        return self._time_cube()

    def _time_cube(self, *, nan_gaps: bool = False) -> Any:
        """Build the cube of :attr:`data`, for the reductions with NaN in its gaps.

        Args:
            nan_gaps: Replace the cells that hold the no-data number of their band with NaN, which
                is the only gap that the reductions skip.

        Returns:
            dask.array.Array: The lazy `(T, B, R, C)` cube. With `nan_gaps`, whole numbers are
            `float64` when a band declares a number.
        """
        if self._zarr_store is not None:
            # Zarr-backed cube (from_zarr): read the 4-D (T, B, R, C) array
            # lazily straight from the store — no per-file stacking. The dask from_zarr read
            # is assembled by the pyramids-lazy backend.
            cube = require_backend_method("read_zarr_cube", _DATA_OP)(self._zarr_store)
            return _gaps_to_nan(cube, self._base.no_data_value) if nan_gaps else cube
        if self._files is None or len(self._files) == 0:
            # In-memory collection (#1349): no store and no file list -- a
            # datasets=-backed collection, or the legacy replicate-base
            # DatasetCollection(src, time_length=N). The per-timestep Datasets
            # are resident, so stack their physical arrays over time.
            return self._in_memory_cube(nan_gaps=nan_gaps)
        meta = self._meta
        # ARC-45: build each timestep as a spatially-tiled dask array (windowed reads
        # via _read_chunk) and stack along time, so a reduction tiles spatially and a
        # single raster larger than RAM is read tile-by-tile instead of all at once.
        # One IO lock per distinct path (L4): duplicate paths share a FILE_CACHE
        # handle, so their tile reads must serialise on the same lock. The lock is
        # keyed by a path-derived token (L1) so *separate* `.data` graphs over the
        # same path share one underlying mutex too (SerializableLock dedupes by
        # token process-wide) — not just chunks within this one graph. The local
        # dict keeps object identity within this graph.
        path_locks: dict[str, Any] = {}
        per_step = [
            _lazy_timestep(
                path,
                meta,
                self._gdal_env,
                path_locks.setdefault(str(path), default_lock(f"data:{path}")),
                open_options=self._open_options or None,
                numbers=self._base.no_data_value if nan_gaps else None,
            )
            for path in self._files
        ]
        return require_backend_method("stack_lazy", _DATA_OP)(per_step, axis=0)

    def _in_memory_cube(self, *, nan_gaps: bool = False) -> Any:
        """Stack the resident per-timestep datasets into the `(T, B, R, C)` cube.

        The in-memory path for :attr:`data` (#1349): a collection built with
        in-memory per-timestep `Dataset`s (`datasets=`, or the legacy
        replicate-base `DatasetCollection(src, time_length=N)`) — rather than
        `from_files` / `from_zarr`. Each scene's physical array
        (:meth:`pyramids.dataset.engines.io._IO.read_array`, unpacked, like the file-backed path) is read
        **eagerly** and wrapped as one whole-scene chunk, then stacked over the
        time axis; only the stack is lazy. So `resample` and the grouped
        reducers run on the resident stack with no on-disk round-trip for
        genuinely in-memory scenes — a scene that is itself a file-backed
        `Dataset` handle passed via `datasets=` is read from disk here.

        Args:
            nan_gaps: See :meth:`_time_cube`.

        Returns:
            dask.array.Array: The lazy `(T, B, R, C)` cube over the resident
            datasets, band axis always present even for a single-band stack. Each
            scene keeps its own physical dtype; a mixed-dtype stack takes the
            dtype NumPy/dask promote the scenes to (as the file-backed path does).

        Raises:
            RuntimeError: The collection has no timesteps to stack.
            AlignmentError: A timestep's array shape does not match the
                collection template `(band_count, rows, cols)` — the
                `datasets=` scenes are not co-registered.
        """
        datasets = self.datasets
        if not datasets:
            raise RuntimeError(
                "DatasetCollection.data requires at least one timestep; this "
                "collection holds no datasets."
            )
        expected = tuple(self._meta.shape)
        per_step = []
        for index, ds in enumerate(datasets):
            arr = np.asarray(ds._read_array(unpack=not nan_gaps))
            if arr.ndim == 2:
                # A single-band read drops the band axis; restore it rather than
                # blind-reshaping, so a transposed scene cannot be silently
                # reinterpreted into the template shape.
                arr = arr[np.newaxis, ...]
            if arr.shape != expected:
                raise AlignmentError(
                    f"DatasetCollection.data: timestep {index} has shape "
                    f"{arr.shape}, expected {expected} to match the collection "
                    f"template; the datasets= scenes must be co-registered."
                )
            if nan_gaps:
                numbers = _own_or_shared(ds.no_data_value, self._base.no_data_value)
                pairs = [ds._effective_packing(band) for band in range(len(arr))]
                arr = _unpack_bands(_gaps_to_nan(arr, numbers), pairs)
            per_step.append(
                require_backend_method("from_array_lazy", _DATA_OP)(
                    arr, chunks=expected
                )
            )
        return require_backend_method("stack_lazy", _DATA_OP)(per_step, axis=0)

    @property
    def meta(self) -> RasterMeta:
        """Return the picklable :class:`RasterMeta` snapshot.

        Always accessible without reopening the template dataset — a
        snapshot is derived eagerly at construction (see
        :meth:`__init__`) so downstream lazy paths can read geobox +
        dtype metadata without paying a GDAL-open cost per call, and
        so the whole collection pickles cleanly even if the
        `_base` Dataset handle is closed or points at a /vsimem/
        file.
        """
        return self._meta

    def to_kerchunk(
        self,
        output_path: str | Path,
        *,
        concat_dim: str = "time",
    ) -> dict:
        """Emit a combined kerchunk JSON manifest for the collection.

        Produces a single JSON sidecar that points at every timestep's
        source file — downstream consumers open the entire cube as a
        lazy Zarr-backed cube with zero data rewrite.

        Currently routes through
        :func:`pyramids.netcdf._kerchunk_facade.combine_kerchunk`, which
        handles NetCDF/HDF5 sources. GeoTIFF backing is a follow-on
        (kerchunk's tiff support requires `tifffile`).

        Args:
            output_path: Path where the manifest JSON is written.
            concat_dim: Dimension along which to concatenate per-file
                coordinates. Default `"time"`.

        Returns:
            dict: The combined manifest.

        Raises:
            ImportError: When kerchunk is not installed.
            RuntimeError: When the collection has no files list.
        """
        files = self._require_files("to_kerchunk")
        # current backend only handles HDF5 / NetCDFBase. Detect
        # GeoTIFF inputs and raise a clear NotImplementedError rather
        # than letting kerchunk.hdf produce a confusing failure mode.
        geotiff_exts = {".tif", ".tiff", ".cog"}
        geotiff_files = [
            p
            for p in files
            if any(str(p).lower().endswith(ext) for ext in geotiff_exts)
        ]
        if geotiff_files:
            raise NotImplementedError(
                "to_kerchunk currently supports NetCDFBase / HDF5 source files "
                "only. GeoTIFF support requires kerchunk.tiff + the "
                "tifffile backend which is not yet wired up. Offending "
                f"files: {geotiff_files[:3]}"
                f"{' ...' if len(geotiff_files) > 3 else ''}"
            )
        return require_compute_backend().combine_kerchunk(
            files,
            output_path,
            concat_dims=(concat_dim,),
            identical_dims=(),
        )

    def to_zarr(
        self,
        store: str | Path,
        *,
        compute: bool = True,
        mode: str = "w",
        storage_options: dict | None = None,
        compressor: Any = "auto",
        append_dim: str | None = None,
        region: dict | None = None,
    ) -> None | Delayed:
        """Serialise the 4-D `(T, B, R, C)` cube to a Zarr store.

        Each dask chunk in `self.data` lands in an independent Zarr
        chunk file — the only truly parallel raster output path pyramids
        offers. Geobox metadata (epsg, geotransform, nodata, band_names,
        time_length) is written as attributes on the root group + the
        `data` array following the standard `crs_wkt` / `GeoTransform`
        attribute convention, so downstream GeoZarr readers can
        reconstruct the geobox without pyramids.

        Args:
            store: Target store (path, fsspec URL, or zarr.Store).
            compute: `True` (default) writes immediately; `False`
                returns a :class:`dask.delayed.Delayed`. For an `append_dim`
                write the deferred task streams the region write on the
                synchronous scheduler internally, so the returned `Delayed` is
                safe to compute under any scheduler (threaded / distributed)
                without a nested-compute deadlock.
            mode: Zarr open mode. `"w"` (default) writes a fresh cube;
                `"a"` is only valid together with `append_dim` or `region`
                (incremental writes — see those args). `mode="a"` on its own
                raises `ValueError`.
            storage_options: Optional dict forwarded to
                :func:`fsspec.get_mapper` for cloud stores.
            compressor: Zarr codec(s) for the `data` array. `"auto"` (default)
                keeps zarr's default codec; pass a zarr-v3 codec / list to
                override, or `None` for an uncompressed array.

        Returns:
            `None` on `compute=True`; a :class:`dask.delayed.Delayed`
            on `compute=False`.

        Note:
            Unlike :meth:`to_netcdf`, this writer does not emit a `time`
            coordinate — only `time_length` as an attribute. A collection's
            :attr:`time` (calendar) axis is therefore not carried into the Zarr
            store; use :meth:`to_netcdf` when the calendar axis must round-trip.

            The store holds the cells in physical units, and declares the no-data number
            that the first file stores. The gaps of a packed file, and of a file that
            declares another number, do not match it, so the reductions of a collection
            from :meth:`from_zarr` count them as data. Reduce such files themselves.

        Raises:
            OptionalPackageDoesNotExist: When the pyramids-lazy backend is not
                installed.
            RuntimeError: When the collection has no files list.
        """
        # Dispatch to the lazy compute backend (pyramids-lazy); raises the branded
        # OptionalPackageDoesNotExist when no backend is installed.
        # The backend is structurally typed, so its return widens to Any; this method's contract
        # (kept from main's annotation) is `Delayed | None`.
        return cast(
            "Delayed | None",
            require_compute_backend().write_collection_to_zarr(
                self,
                store,
                compute=compute,
                mode=mode,
                storage_options=storage_options,
                compressor=compressor,
                append_dim=append_dim,
                region=region,
            ),
        )

    def to_netcdf(
        self,
        path: str | Path,
        *,
        time_dim: str = "time",
        time_coords: Sequence[Any] | None = None,
        var_per_band: bool = True,
    ) -> None:
        """Write the collection's ``(T, B, Y, X)`` cube to a single NetCDFBase.

        Streams the cube one timestep at a time into a GDAL
        multidimensional NetCDFBase written by pyramids' own GDAL writer — no
        third-party NetCDFBase engine plug-in, and the full T×B×Y×X array is
        never held in memory (peak is a single timestep plus the
        coordinate axes). The result is a self-describing NetCDFBase with one
        variable per band (``CF-1.8`` ``Conventions`` attr; geobox attached
        as ``crs_wkt`` / ``GeoTransform`` root attrs).

        For very large cubes :meth:`to_zarr` is still preferred (chunked +
        compressed, resumable), but ``to_netcdf`` no longer materialises
        the whole cube up front.

        No-data values are written as a ``nodata`` attribute on the root
        group and on each data variable. GDAL's multidim NetCDF writer
        rejects CF's standard ``_FillValue`` attribute via this code
        path, so the round-trip uses ``nodata`` for compatibility.

        CF packing (`scale_factor` / `add_offset`) decides how the values are
        stored. When one recipe describes every slab a variable will hold --
        every timestep packed alike and, for the single 4-D `data` variable,
        every band too -- the stored counts are written at the collection's own
        dtype (:attr:`meta.dtype`, the template raster's) with that recipe as the
        variable's `scale_factor` / `add_offset`, taken from the timesteps
        rather than the template; the file reads back in physical units. An
        unpacked collection is written the same way, without a recipe. When no
        single recipe fits -- timesteps packed differently, or bands packed
        differently under `var_per_band=False` -- the cube is materialised
        instead: physical `float64` values, no recipe, and `NaN` as both the
        gaps and the declared no-data, since one sentinel cannot name gaps
        whose physical value differs from one timestep to the next.

        Each timestep is cast to the chosen dtype; on a co-registered stack
        (all timesteps sharing the template's dtype — what :meth:`from_files`
        with `validate=True` enforces) a compact write casts nothing. A
        timestep whose grid or band count differs from the template raises
        :class:`AlignmentError`.

        Args:
            path: Output ``.nc`` path.
            time_dim: Name of the time dimension. Default ``"time"``.
            time_coords: Sequence of length ``time_length`` for the
                time axis values (e.g. ``pd.date_range(...)``). ``None``
                (default) falls back to the collection's own :attr:`time`
                axis when it has one (a dated stack read by
                :meth:`from_files`), otherwise emits a 0..T-1
                integer index with a ``note`` attr explaining it is
                positional, not calendar.
            var_per_band: When ``True`` (default), each band becomes its
                own data variable named after :attr:`meta.band_names`
                — CF-friendly and what :func:`aggregate_netcdf`-style
                consumers usually expect. When ``False``, one 4-D
                ``data`` variable is written with a ``band`` coordinate
                — saner for hyperspectral cubes with hundreds of bands.

        Raises:
            ValueError: When ``len(time_coords) != self.time_length``, or the
                collection is empty (``time_length == 0``).
            AlignmentError: When a timestep's shape or band count differs from
                the collection template.
            RuntimeError: When the GDAL NetCDF writer fails to write the
                file.

        Examples:
            - Stack two single-band rasters into one NetCDFBase and reopen it:
                ```python
                >>> import os, tempfile
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
                >>> from pyramids.netcdf import NetCDFBase
                >>> d = tempfile.mkdtemp()
                >>> paths = []
                >>> for i in range(2):
                ...     arr = (np.arange(20, dtype="int16").reshape(4, 5) + 100 * i)
                ...     p = os.path.join(d, f"t{i}.tif")
                ...     _ = Dataset.from_array(
                ...         arr,
                ...         geo_ref=GeoReference(
                ...             top_left_corner=(0, 0), cell_size=0.05, epsg=4326
                ...         ),
                ...         no_data_value=-9999,
                ...         path=p,
                ...     ).close()
                ...     paths.append(p)
                >>> col = DatasetCollection.from_files(paths)
                >>> out = os.path.join(d, "cube.nc")
                >>> col.to_netcdf(out)
                >>> nc = NetCDFBase.read_file(out)
                >>> "Band_1" in nc.variables
                True
                >>> nc.epsg
                4326

                ```
            - Timesteps packed differently cannot share one recipe, so the cube is
              materialised as physical `float64` values with `NaN` gaps:
                ```python
                >>> import os, tempfile
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
                >>> from pyramids.netcdf import NetCDFBase
                >>> d = tempfile.mkdtemp()
                >>> paths = []
                >>> for i, scale in enumerate([0.5, 0.25]):
                ...     p = os.path.join(d, f"t{i}.tif")
                ...     step = Dataset.from_array(
                ...         np.array([[100, -9999], [300, 400]], dtype="int16"),
                ...         geo_ref=GeoReference(
                ...             top_left_corner=(0, 0), cell_size=1.0, epsg=4326
                ...         ),
                ...         no_data_value=-9999,
                ...         path=p,
                ...     )
                ...     step.bands.scale = [scale]
                ...     step.close()
                ...     paths.append(p)
                >>> out = os.path.join(d, "cube.nc")
                >>> DatasetCollection.from_files(paths).to_netcdf(out)
                >>> band = NetCDFBase.read_file(out).get_variable("Band_1")
                >>> band.dtype[0], band.io.read_array()[:, 0].tolist()
                ('float64', [[50.0, nan], [25.0, nan]])

                ```

        See Also:
            - :meth:`to_zarr`: parallel chunk-by-chunk writer; preferred
              for very large cubes.
            - :meth:`to_kerchunk`: emit a sidecar that points back at
              the source files without rewriting data.
            - :meth:`pyramids.netcdf.NetCDFBase.read_file`: reopen the
              written file as a pyramids NetCDFBase.
        """
        # Local import breaks the dataset.collection <-> netcdf._cube_netcdf_writer cycle:
        # `pyramids.netcdf` imports `pyramids.dataset`.
        from pyramids.netcdf._cube_netcdf_writer import CubeNetCDFWriter

        CubeNetCDFWriter(self).write(
            path,
            time_dim=time_dim,
            time_coords=time_coords,
            var_per_band=var_per_band,
        )

    @classmethod
    def from_stac(
        cls,
        items: Any,
        asset: str | Sequence[str],
        *,
        patch_url: Callable[[str], str] | None = None,
        bbox: tuple | None = None,
        max_items: int | None = None,
        signer: Any = None,
        alternate: str | Sequence[str] | None = None,
        groupby: str | Callable[[Any], Hashable] | None = None,
        alignment: Alignment | None = None,
        tolerance: ReadTolerance | None = None,
        fusion: GroupFusion | None = None,
        read: AssetRead | None = None,
        provenance: CubeProvenance | None = None,
    ) -> DatasetCollection:
        """Build a collection from a STAC ItemCollection.

        Thin forwarder to :func:`pyramids.dataset._stac.from_stac`.
        Duck-typed — accepts :class:`pystac.Item` objects, raw JSON
        dicts, or any iterable of items with `.assets` + `.bbox`
        semantics. pyramids does not depend on pystac.

        The five option objects (`alignment`, `tolerance`, `fusion`, `read`,
        `provenance`) each default every field, so `None` means "all defaults
        for that group" and `DatasetCollection.from_stac(items, "B04")` is
        unchanged.

        Args:
            items: Iterable of STAC Items (pystac objects, raw JSON
                dicts, or any duck-typed equivalent).
            asset: A single asset key (`str`) for a single-asset time
                stack, or a sequence of keys (e.g. `["B04", "B03",
                "B02"]`) to stack those assets band-wise into one
                multi-band raster per timestep (band order = sequence
                order).
            patch_url: Optional low-level callable rewriting each href
                (runs before `signer`).
            bbox: **input filter**, `(minx, miny, maxx, maxy)` in
                **lon/lat** (EPSG:4326). Selects *which STAC items* are read:
                items whose footprint doesn't intersect it are dropped before
                their hrefs are resolved, and items without a bbox (or with an
                empty one) are kept. It does **not** clip the output — that
                is :attr:`~pyramids.dataset.stac_options.Alignment.grid`'s
                bounds (see :class:`~pyramids.dataset.Grid`). (Note the
                difference from odc-stac, where `bbox` sets the output extent.)
            max_items: cap the number of items consumed (after
                bbox filtering). Useful for quick-look workflows.
            signer: Optional signer (e.g. a
                :class:`pyramids.stac.signers.Signer`). Its
                `sign_href` rewrites every asset href and its
                `gdal_env()` is captured onto the returned collection so
                every read of the backing files authenticates — making
                Requester-Pays / bearer / SAS catalogs work through
                `from_stac`. See :func:`pyramids.dataset._stac.from_stac`.
            alternate: `alternate-assets` key (`"s3"`), or keys in preference
                order (`["s3", "gs"]`), naming the mirror to read instead of the
                canonical href — the same choice
                :func:`pyramids.stac.load_asset` offers. An asset without a
                matching mirror falls back to its canonical href. `None`
                (default) always uses the canonical href.
            groupby: How to collapse items into timesteps. `None` (default)
                keeps **one timestep per item** — the generic behaviour. Any
                other value buckets the items and mosaics each bucket into one
                timestep (single-asset only), emitting buckets in sorted-key
                order.

                `"solar_day"` produces **one timestep per acquisition date**,
                fusing all items that belong to the same satellite overpass.
                This is for **tiled optical Earth-observation** catalogs
                (Sentinel-2, Landsat, HLS, MODIS), where a single pass over an
                area of interest is delivered as many separate granules/tiles —
                without grouping you would get N tile-timesteps for what is
                really one acquisition.

                *Mechanism.* Each item's "solar day" is its UTC timestamp shifted
                by `centroid_longitude / 15` hours (15° of longitude ≈ 1 hour of
                local solar time), reduced to a calendar date. The longitude
                shift keeps one overpass on a single date instead of splitting it
                across the UTC-midnight boundary. Items sharing a solar day are
                mosaicked with `merge_rasters(method=...)` — `"first"` by
                default, so first-valid pixel wins where tiles overlap. The
                resulting `time_length` is the number of distinct solar days, in
                chronological order.

                Use it when you want an analysis-ready, one-timestep-per-date
                stack from tiled imagery over an AOI that spans several tiles.
                Do **not** use it for non-overpass data (climate model output,
                already-mosaicked products) — there `groupby=None` is correct.

                The other accepted forms are `"id"` (one group per item id),
                `"time"` (one group per distinct item datetime), any other
                string (an item **property key**, e.g. `"sat:relative_orbit"` —
                an item lacking it raises), and a **callable** `(item) ->
                hashable` for anything else. pyramids' callable takes **one**
                argument, unlike odc-stac's 3-arg
                `(pystac.Item, ParsedItem, index)`.

                *Precedence.* `"solar_day"`, `"id"` and `"time"` are reserved
                and always win over a property of the same name; reach such a
                property through a callable
                (`groupby=lambda item: item["properties"]["time"]`).
            alignment: Which grid the cube's pixels land on and how they get
                there — the target **output grid** every timestep is
                warped/aligned onto, whether a mixed-resolution multi-asset
                item may be resampled onto its first asset's grid at all, and
                the algorithm that does it. See
                :class:`~pyramids.dataset.stac_options.Alignment`; `None`
                (default) keeps each timestep's native grid and resamples a
                multi-asset item on nearest neighbour.
            tolerance: What to do with an item whose asset is not usable — one
                the item never declared (`skip_missing`), and one it declares
                but that will not open (`errors_as_nodata`). See
                :class:`~pyramids.dataset.stac_options.ReadTolerance`; `None`
                (default) raises on both.
            fusion: How a group's overlapping pixels resolve into one timestep
                — the mosaic `method`, or a `fuse_func` that replaces it.
                Grouped modes only; either one combined with `groupby=None`
                raises rather than being silently ignored. See
                :class:`~pyramids.dataset.stac_options.GroupFusion`; `None`
                (default) is the first-valid-pixel mosaic.
            read: How each asset's values and metadata are normalised on the
                way in — `rescale` to physical units, and a `cfg` mapping
                supplying the per-asset metadata and band aliases a thin
                catalog omits. Either one materialises the affected timestep
                rather than reading it lazily. See
                :class:`~pyramids.dataset.stac_options.AssetRead`; `None`
                (default) reads stored counts through the asset URLs.
            provenance: What STAC metadata rides along on the built cube — the
                per-timestep `properties` attribute table read back through
                :attr:`time_attrs`, and whether a multi-asset band axis is
                named from `eo:bands`. See
                :class:`~pyramids.dataset.stac_options.CubeProvenance`; `None`
                (default) attaches nothing and keeps the asset keys as band
                names.

        Returns:
            DatasetCollection: File-backed collection (or grid-aligned
            collection when a non-empty `Alignment(grid=...)` is given).

        Examples:
            - Stack two local items into a single-asset cube — one timestep per item,
              in item order:
                ```python
                >>> import os, tempfile
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
                >>> folder = tempfile.mkdtemp()
                >>> items = []
                >>> for index in range(2):
                ...     path = os.path.join(folder, f"t{index}.tif")
                ...     Dataset.from_array(
                ...         np.full((2, 2), float(index + 1), dtype="float32"),
                ...         geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
                ...     ).io.to_file(path)
                ...     items.append(
                ...         {
                ...             "id": f"t{index}",
                ...             "bbox": [0.0, 0.0, 2.0, 2.0],
                ...             "properties": {
                ...                 "datetime": f"2023-06-0{index + 1}T00:00:00Z",
                ...                 "orbit": 1,
                ...             },
                ...             "assets": {"data": {"href": path}},
                ...         }
                ...     )
                >>> cube = DatasetCollection.from_stac(items, "data")
                >>> cube.time_length
                2
                >>> cube.rows, cube.columns
                (2, 2)
                >>> cube.values[:, 0, 0].tolist()
                [1.0, 2.0]

                ```
            - Group both items onto one timestep and mosaic them with `"max"` instead of
              the first-valid-pixel default:
                ```python
                >>> import os, tempfile
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
                >>> from pyramids.stac import GroupFusion
                >>> folder = tempfile.mkdtemp()
                >>> items = []
                >>> for index in range(2):
                ...     path = os.path.join(folder, f"t{index}.tif")
                ...     Dataset.from_array(
                ...         np.full((2, 2), float(index + 1), dtype="float32"),
                ...         geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
                ...     ).io.to_file(path)
                ...     items.append(
                ...         {
                ...             "id": f"t{index}",
                ...             "bbox": [0.0, 0.0, 2.0, 2.0],
                ...             "properties": {
                ...                 "datetime": f"2023-06-0{index + 1}T00:00:00Z",
                ...                 "orbit": 1,
                ...             },
                ...             "assets": {"data": {"href": path}},
                ...         }
                ...     )
                >>> cube = DatasetCollection.from_stac(
                ...     items, "data", groupby="orbit", fusion=GroupFusion(method="max")
                ... )
                >>> cube.time_length
                1
                >>> cube.values[:, 0, 0].tolist()
                [2.0]

                ```
            - A sequence of asset keys stacks them band-wise, in sequence order, into one
              raster per timestep:
                ```python
                >>> import os, tempfile
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
                >>> folder = tempfile.mkdtemp()
                >>> assets = {}
                >>> for key, value in (("red", 10.0), ("nir", 20.0)):
                ...     path = os.path.join(folder, f"{key}.tif")
                ...     Dataset.from_array(
                ...         np.full((2, 2), value, dtype="float32"),
                ...         geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
                ...     ).io.to_file(path)
                ...     assets[key] = {"href": path}
                >>> item = {
                ...     "id": "m0",
                ...     "bbox": [0.0, 0.0, 2.0, 2.0],
                ...     "properties": {"datetime": "2023-06-01T00:00:00Z"},
                ...     "assets": assets,
                ... }
                >>> cube = DatasetCollection.from_stac([item], ["red", "nir"])
                >>> cube.iloc(0).band_names
                ['red', 'nir']
                >>> cube.iloc(0).io.read_array()[:, 0, 0].tolist()
                [10.0, 20.0]

                ```
            - Read the `s3` mirror an asset advertises instead of its canonical href:
                ```python
                >>> import os, tempfile
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
                >>> folder = tempfile.mkdtemp()
                >>> paths = {}
                >>> for name, value in (("https", 1.0), ("s3", 2.0)):
                ...     paths[name] = os.path.join(folder, f"{name}.tif")
                ...     Dataset.from_array(
                ...         np.full((2, 2), value, dtype="float32"),
                ...         geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
                ...     ).io.to_file(paths[name])
                >>> asset = {"href": paths["https"], "alternate": {"s3": {"href": paths["s3"]}}}
                >>> items = [{"id": "m0", "assets": {"data": asset}}]
                >>> DatasetCollection.from_stac(items, "data").values[:, 0, 0].tolist()
                [1.0]
                >>> cube = DatasetCollection.from_stac(items, "data", alternate="s3")
                >>> cube.values[:, 0, 0].tolist()
                [2.0]

                ```
            - A fusion rule with no `groupby` is refused rather than silently ignored:
                ```python
                >>> from pyramids.dataset import DatasetCollection
                >>> from pyramids.stac import GroupFusion
                >>> DatasetCollection.from_stac(  # doctest: +ELLIPSIS
                ...     [], "data", fusion=GroupFusion(method="max")
                ... )
                Traceback (most recent call last):
                    ...
                ValueError: method='max' only applies to a grouped mosaic; ...

                ```

        See Also:
            - pyramids.dataset.stac_options.Alignment: which grid the pixels land on.
            - pyramids.dataset.stac_options.ReadTolerance: what an unusable asset costs.
            - pyramids.dataset.stac_options.GroupFusion: how a group's overlaps resolve.
            - pyramids.dataset.stac_options.AssetRead: what the reader fixes up on the way in.
            - pyramids.dataset.stac_options.CubeProvenance: what metadata rides along.
            - Dataset.io.to_stac_item: the inverse — a raster described as an Item.
        """
        return _from_stac(
            items,
            asset,
            patch_url=patch_url,
            bbox=bbox,
            max_items=max_items,
            signer=signer,
            alternate=alternate,
            groupby=groupby,
            alignment=alignment,
            tolerance=tolerance,
            fusion=fusion,
            read=read,
            provenance=provenance,
        )

    @classmethod
    def from_point(
        cls,
        lat: float,
        lon: float,
        *,
        collection: str,
        bands: str | Sequence[str],
        start_date: str,
        end_date: str,
        edge_size: int,
        resolution: float,
        units: str = "px",
        stac: str | None = None,
        query: Any = None,
        signer: Any = None,
        **options: Unpack[PointCubeOptions],
    ) -> DatasetCollection:
        """Build a point-centred STAC cube (cubo-style convenience constructor).

        Thin forwarder to :func:`pyramids.dataset._stac.from_point`: reprojects
        `(lat, lon)` to its local UTM, snaps to the `resolution` grid, expands to
        an `edge_size`-pixel (or -metre) square AOI, searches `collection` over
        that AOI + date range, and stacks the `bands` via :meth:`from_stac` —
        resampling every timestep onto that exact local-UTM grid (through an
        internally built :class:`~pyramids.dataset.Grid`).

        Args:
            lat: Center latitude in degrees (EPSG:4326).
            lon: Center longitude in degrees (EPSG:4326).
            collection: STAC collection id to search.
            bands: A single asset key or a sequence (multi-asset band axis).
            start_date: Search start (`YYYY-MM-DD` / RFC 3339).
            end_date: Search end (`YYYY-MM-DD` / RFC 3339).
            edge_size: Cube side length, in pixels (`units="px"`) or metres.
            resolution: Pixel size in metres.
            units: `"px"` (default) or `"m"`.
            stac: STAC API root URL; `None` uses the Planetary Computer default.
            query: Optional STAC `query` extension dict.
            signer: Optional signer, forwarded to the search and the reads.
            **options: How the cube is built from the items: `align` (`True` by
                default) resamples a multi-asset item onto its first asset's
                grid, and `alternate` (`None` by default) names the
                `alternate-assets` mirror to read (see :meth:`from_stac`).

        Returns:
            DatasetCollection: A time-stacked cube over the point AOI, on the
            exact `edge_size`×`edge_size` local-UTM grid.

        Raises:
            TypeError: When `options` holds a name other than `align` or
                `alternate`.
            ValueError: When `units`, `start_date` or `end_date` is invalid, or
                the search yields no items.
        """
        kwargs: dict[str, Any] = {
            "collection": collection,
            "bands": bands,
            "start_date": start_date,
            "end_date": end_date,
            "edge_size": edge_size,
            "resolution": resolution,
            "units": units,
            "query": query,
            "signer": signer,
            **options,
        }
        if stac is not None:
            kwargs["stac"] = stac
        return _from_point(lat, lon, **kwargs)

    @classmethod
    def from_files(
        cls,
        files: str | Path | Sequence[str | Path],
        *,
        glob: str = _DEFAULT_GLOB,
        date_format: str | None = None,
        date_regex: str | None = None,
        order_regex: str | None = None,
        start: datetime | int | None = None,
        end: datetime | int | None = None,
        meta: RasterMeta | None = None,
        gdal_env: dict[str, str] | None = None,
        open_options: dict[str, str] | list[str] | tuple[str, ...] | None = None,
        validate: bool = False,
    ) -> DatasetCollection:
        r"""Build a collection from a folder of rasters or an explicit list of files.

        `files` may be a directory (its entries matching `glob` are read) or a
        sequence of paths. Only the first file is opened eagerly (to derive
        :class:`RasterMeta`); the rest are opened lazily on demand.

        For a folder with no GDAL sidecars (`.aux.xml` / `.ovr` / ..., see
        :data:`_SIDECAR_SUFFIXES`), the reader defaults
        `GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR` so each raster open skips GDAL's
        per-open directory rescan. On high-latency network storage (SMB / NFS) that
        rescan is a remote listing per file and otherwise dominates the read — the cost
        scales with the folder size, not the file size. The default is applied only when
        the single directory listing this method already performs confirms there is no
        sidecar to discover; a folder that has any, an explicit file / sequence, or an
        explicit `gdal_env` value, leaves the rescan on. The sidecar set
        (:data:`_SIDECAR_SUFFIXES`, matched case-insensitively) covers the common
        raster companions; for an exotic format whose companion is not listed, pass
        `gdal_env` explicitly to keep the rescan on.

        When `date_format` is given, a date is parsed out of each file *name* and
        the timesteps are sorted by it, and those dates become the collection's
        :attr:`time` axis (used by :meth:`plot` as the frame labels). `start` /
        `end` then keep only the timesteps in that inclusive date range.

        Args:
            files: A folder (`str` / :class:`~pathlib.Path`, globbed with `glob`)
                or an explicit sequence of file paths.
            glob: :mod:`fnmatch` pattern selecting the rasters when `files` is a
                folder (default `"*.tif"`; e.g. `"*.tif*"`, `"S2_*.tif"`).
                Ignored for a list. Sidecars (`.aux.xml` / `.prj`) do not match.
            date_format: :func:`~datetime.datetime.strptime` format of the date in
                the file names, e.g. `"%Y.%m.%d"`. When given, the timesteps are
                sorted by that date and it becomes the time axis. `None` (default)
                keeps the files in their given order with no time axis.
            date_regex: Where the date sits in each file name. Only used with
                `date_format`. `None` (default) takes the first text that has the
                form of `date_format` and is not a part of a longer number, so
                `"%Y%m%d%H%M%S"` reads `rain_20221105120000.tif`. Two forms are also
                read from a longer number: ten digits, such as `"%Y%m%d%H"`, and
                `"%Y-%m-%d"` with any separator. Pass a pattern for another date in a
                longer number, and for a format with names such as `"%d%b%Y"`.
            order_regex: Numeric-order mode (mutually exclusive with `date_format`).
                When given, an **integer** is parsed from each file *name* with this
                regex, the timesteps are sorted ascending by it, and those integers
                become the collection's axis. `None` (default) leaves numeric ordering off.
            start: Inclusive lower bound to keep a subset — a :class:`~datetime.datetime`
                with `date_format`, or an `int` with `order_regex`. Needs one of
                those two; a bare `start` / `end` with neither raises.
            end: Inclusive upper bound; see `start`.
            meta: Optional pre-computed :class:`RasterMeta`; derived from the first
                file when omitted.
            gdal_env: Optional GDAL config (e.g. a signer's `gdal_env()`) installed
                around every open of the backing files, including the eager template
                open, and persisted on the collection for the lazy reads. Any key here
                overrides the sidecar-scan default described above (e.g. pass
                `{"GDAL_DISABLE_READDIR_ON_OPEN": "FALSE"}` to force the rescan on).
            open_options: GDAL open options (mapping or `["KEY=VALUE"]`)
                applied to every per-file open in the collection, mirroring
                `gdal_env` (#1025). Default `None`.
            validate: When `True`, check every file's header shape/dtype against the
                template and raise :class:`AlignmentError` on a mismatch instead of
                lazily corrupting the cube. Default `False`.

        Returns:
            DatasetCollection: A collection whose `time_length` is the number of
            (kept) files.

        Raises:
            FileNotFoundError: `files` is a folder that does not exist or matched no
                file, or `start` / `end` exclude every file.
            ValueError: `files` is an empty list; `date_format` and `order_regex`
                are both given; `start` / `end` given with neither; or the
                `date_format` / `date_regex` / `order_regex` matches no key in a
                file name.
            AlignmentError: `validate=True` and a file's header does not match.

        Examples:
            - Read a folder, unordered:

              ```python
              >>> from pyramids.dataset import DatasetCollection
              >>> cube = DatasetCollection.from_files("rasters")  # doctest: +SKIP

              ```
            - Read a folder ordered by the date in the file names:

              ```python
              >>> from pyramids.dataset import DatasetCollection
              >>> cube = DatasetCollection.from_files(  # doctest: +SKIP
              ...     "rasters", date_format="%Y.%m.%d"
              ... )

              ```
            - Read names that have a date and a time without separators:

              ```python
              >>> import os, tempfile
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
              >>> path = os.path.join(tempfile.mkdtemp(), "rain_20221105120000.tif")
              >>> Dataset.from_array(
              ...     np.ones((2, 2)),
              ...     geo_ref=GeoReference(top_left_corner=(0, 2), cell_size=1.0, epsg=4326),
              ...     path=path,
              ... ).close()
              >>> cube = DatasetCollection.from_files([path], date_format="%Y%m%d%H%M%S")
              >>> print(cube.time[0])
              2022-11-05 12:00:00

              ```
            - Override the sidecar-scan default — force GDAL's per-open rescan back
              on for a folder whose companions are not in the recognised set:

              ```python
              >>> from pyramids.dataset import DatasetCollection
              >>> cube = DatasetCollection.from_files(  # doctest: +SKIP
              ...     "rasters",
              ...     gdal_env={"GDAL_DISABLE_READDIR_ON_OPEN": "FALSE"},
              ... )

              ```
        """
        resolved, scan_safe = cls._resolve_files_and_scan_safe(files, glob)
        # On high-latency network storage GDAL's per-open directory rescan (for
        # sidecar discovery) dominates the read; skip it when the folder has none.
        # A caller's gdal_env value always wins over this auto-default.
        effective_env: dict[str, str] = (
            {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"} if scan_safe else {}
        )
        effective_env.update(gdal_env or {})
        if date_format is not None and order_regex is not None:
            raise ValueError(
                "from_files received both date_format and order_regex; they are "
                "mutually exclusive — date_format sorts by a parsed date, order_regex "
                "sorts by a parsed integer."
            )
        time_axis: list[datetime] | list[int] | None = None
        if date_format is not None:
            keys: list[Any] = [
                cls._parse_date(Path(f).name, date_regex, date_format) for f in resolved
            ]
            resolved, time_axis = cls._sort_and_range_filter(resolved, keys, start, end)
        elif order_regex is not None:
            # Numeric-order mode: order by an integer parsed from each file name.
            keys = [cls._parse_number(Path(f).name, order_regex) for f in resolved]
            resolved, time_axis = cls._sort_and_range_filter(resolved, keys, start, end)
        elif start is not None or end is not None:
            raise ValueError(
                "start/end filtering needs date_format or order_regex to parse the "
                "file-name key"
            )
        return cls._build(
            resolved,
            time_axis,
            meta=meta,
            gdal_env=effective_env or None,
            validate=validate,
            open_options=_io.normalize_open_options(open_options),
        )

    @classmethod
    def _build(
        cls,
        files: list[str],
        time_axis: list[datetime] | list[int] | None,
        *,
        meta: RasterMeta | None,
        gdal_env: dict[str, str] | None,
        validate: bool,
        open_options: list[str] | None = None,
    ) -> DatasetCollection:
        """Open the first file as the template and construct the collection.

        :meth:`from_files` builds its lazy collection here (only the first file opened
        eagerly), with an optional pre-computed `time_axis`.
        """
        with cloud_config_from_env(gdal_env, path=list(files)):
            # The template is reachable as `collection.base`, and the legacy
            # `DatasetCollection(src, N)` shape replicates it as every timestep, so it
            # needs the env for its own reads too — not just this open.
            template = Dataset.read_file(
                files[0], gdal_env=gdal_env, open_options=open_options
            )
            if meta is None:
                meta = RasterMeta.from_dataset(template)
        if validate:
            cls._validate_headers(files, meta, gdal_env, open_options)
        return cls(
            template,
            len(files),
            files=files,
            time=time_axis,
            meta=meta,
            gdal_env=gdal_env,
            open_options=open_options,
        )

    @staticmethod
    def _resolve_files(
        files: str | Path | Sequence[str | Path], glob: str
    ) -> list[str]:
        """Resolve ``files`` to a list of path strings.

        A ``str`` / :class:`~pathlib.Path` pointing at a directory globs its entries
        matching ``glob``, returned sorted by name (a deterministic base order); one
        pointing at a single file is wrapped in a one-element list. A sequence is
        returned as-is — order preserved, so callers such as ``from_stac`` keep their
        temporally-ordered list.
        """
        return DatasetCollection._resolve_files_and_scan_safe(files, glob)[0]

    @staticmethod
    def _resolve_files_and_scan_safe(
        files: str | Path | Sequence[str | Path], glob: str
    ) -> tuple[list[str], bool]:
        """Resolve ``files`` and report whether GDAL's per-open directory scan is skippable.

        Returns ``(resolved, scan_safe)``. ``resolved`` is the path list documented on
        :meth:`_resolve_files`. ``scan_safe`` is ``True`` **only** when ``files`` is a
        folder that a single :meth:`~pathlib.Path.iterdir` listing shows holds no GDAL
        sidecars (:data:`_SIDECAR_SUFFIXES` — ``.aux.xml`` / ``.ovr`` / ...); then
        :meth:`from_files` may safely default ``GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR``
        so each raster open skips the (remote-latency-bound) directory rescan. For a
        single explicit file or a sequence there is no listing to trust, so ``scan_safe``
        is ``False`` — leave the rescan on, so any real sidecar is still discovered.
        """
        if isinstance(files, (str, Path)):
            folder = Path(files)
            if not folder.exists():
                raise FileNotFoundError(f"The path does not exist: {folder}")
            if folder.is_file():
                resolved, scan_safe = [str(folder)], False
            else:
                entries = list(folder.iterdir())
                resolved = sorted(
                    str(folder / entry.name)
                    for entry in entries
                    if fnmatch.fnmatch(entry.name, glob)
                )
                if not resolved:
                    raise FileNotFoundError(
                        f"No file in {folder} matched glob {glob!r}"
                    )
                # Match case-insensitively: the target filesystems (Windows / macOS)
                # are case-insensitive and GDAL discovers a sidecar regardless of its
                # extension case, so an uppercase ``DATA.TIF.OVR`` must still block the
                # scan-skip. ``_SIDECAR_SUFFIXES`` is lower-case.
                scan_safe = not any(
                    entry.name.lower().endswith(_SIDECAR_SUFFIXES) for entry in entries
                )
        else:
            resolved = [str(p) for p in files]
            if not resolved:
                raise ValueError("files must contain at least one path")
            scan_safe = False
        return resolved, scan_safe

    @staticmethod
    def _parse_date(name: str, regex: str | None, fmt: str) -> datetime:
        """Return the date in `name`: the `regex` match, or the text of the form of `fmt`."""
        if regex is None:
            text = _date_text(name, fmt)
        else:
            match = re.search(regex, name)
            if match is None:
                raise ValueError(f"date pattern {regex!r} matched no date in {name!r}")
            text = match.group()
        return datetime.strptime(text, fmt)

    @staticmethod
    def _parse_number(name: str, regex: str) -> int:
        """Return the integer in ``name`` — the ``regex`` match (from_files ``order_regex``)."""
        match = re.search(regex, name)
        if match is None:
            raise ValueError(f"regex {regex!r} matched no number in {name!r}")
        return int(match.group())

    @staticmethod
    def _sort_and_range_filter(
        files: list[str],
        keys: list[Any],
        start: Any,
        end: Any,
    ) -> tuple[list[str], list[Any]]:
        """Sort ``files`` by ``keys`` ascending, then keep the inclusive ``[start, end]`` range.

        Shared by :meth:`from_files`' date (``date_format``) and numeric (``order_regex``)
        ordering: ``keys`` are the per-file sort keys (``datetime`` for dates, ``int`` for the
        order mode) and ``start`` / ``end`` are inclusive bounds of the same type — either may
        be ``None`` for an open bound.

        Args:
            files: The resolved file paths, parallel to ``keys``.
            keys: One sort key per file.
            start: Inclusive lower bound, or ``None``.
            end: Inclusive upper bound, or ``None``.

        Returns:
            tuple: ``(files, keys)`` sorted ascending by key and filtered to the range.

        Raises:
            FileNotFoundError: a ``start`` / ``end`` range that excludes every file.
        """
        order = sorted(range(len(files)), key=keys.__getitem__)
        files = [files[i] for i in order]
        keys = [keys[i] for i in order]
        if start is not None or end is not None:
            kept = [
                (f, k)
                for f, k in zip(files, keys)
                if (start is None or k >= start) and (end is None or k <= end)
            ]
            if not kept:
                raise FileNotFoundError(_EMPTY_RANGE_MSG)
            files = [f for f, _ in kept]
            keys = [k for _, k in kept]
        return files, keys

    @staticmethod
    def _validate_headers(
        files: list[str],
        meta: RasterMeta,
        gdal_env: dict[str, str] | None,
        open_options: list[str] | None = None,
    ) -> None:
        """Check every file's header (shape, dtype, geotransform, CRS) matches ``meta``.

        Reads each file's header only (no pixels) and raises :class:`AlignmentError`
        on the first mismatch, naming the offending path — so a heterogeneous or
        misaligned input fails at construction instead of silently corrupting the lazy
        cube (which stacks per-file pixels positionally and stamps only the first
        file's geobox on every timestep). Geotransform and CRS are checked as well as
        shape/dtype, since two same-shape rasters with a shifted extent or a different
        CRS would otherwise mis-georeference the cube. Opt-in via
        ``from_files(validate=True)`` because it touches every file.

        Raises:
            AlignmentError: A file's shape, dtype, geotransform, or CRS does not match
                the template.
        """
        expected_dtype = str(np.dtype(meta.dtype))
        with cloud_config_from_env(gdal_env, path=list(files)):
            for path in files:
                ds = Dataset.read_file(
                    path, gdal_env=gdal_env, open_options=open_options
                )
                try:
                    fm = RasterMeta.from_dataset(ds)
                finally:
                    ds.close()
                if fm.shape != meta.shape:
                    mismatch = f"shape {fm.shape} != {meta.shape}"
                elif str(np.dtype(fm.dtype)) != expected_dtype:
                    mismatch = f"dtype {np.dtype(fm.dtype)} != {expected_dtype}"
                elif not np.allclose(
                    fm.transform, meta.transform, rtol=1e-9, atol=1e-6
                ):
                    mismatch = f"geotransform {fm.transform} != {meta.transform}"
                elif not _crs_equal(fm.crs, meta.crs):
                    first_crs = fm.crs.to_string() if fm.crs is not None else "no CRS"
                    this_crs = (
                        meta.crs.to_string() if meta.crs is not None else "no CRS"
                    )
                    mismatch = f"CRS {first_crs} != {this_crs}"
                else:
                    continue
                raise AlignmentError(
                    f"header mismatch in {path!r}: {mismatch}. All files in a "
                    f"DatasetCollection must share (band, rows, cols), dtype, "
                    f"geotransform, and CRS."
                )

    @classmethod
    def from_zarr(
        cls,
        store: str | Path | Any,
        *,
        storage_options: dict | None = None,
    ) -> DatasetCollection:
        """Open a pyramids-written cube Zarr store into a lazy DatasetCollection.

        Inverse of :meth:`to_zarr`. The 4-D ``(time, band, y, x)`` ``data`` array
        is read lazily straight from the store (via :func:`dask.array.from_zarr`),
        and the geobox (CRS / transform / nodata / band names) is recovered from
        the GeoZarr ``spatial_ref`` mapping. Legacy flat-attr stores still read,
        with a ``DeprecationWarning``.

        Args:
            store: Input store — path / fsspec URL / ``zarr.storage.Store``.
            storage_options: Optional fsspec options forwarded to
                :func:`fsspec.get_mapper` for cloud stores.

        Returns:
            DatasetCollection: A zarr-backed collection whose ``.data`` reads the
            cube lazily from the store and whose ``time_length`` matches it.

        Raises:
            OptionalPackageDoesNotExist: When the ``pyramids-lazy`` backend is missing.
        """
        # Dispatch to the lazy compute backend (pyramids-lazy); raises the branded
        # OptionalPackageDoesNotExist when no backend is installed.
        return cast(
            "DatasetCollection",
            require_compute_backend().read_collection_from_zarr(
                cls, store, storage_options=storage_options
            ),
        )

    @classmethod
    def from_archive(
        cls,
        url_or_path: str | Path,
        *,
        kind: str = "auto",
        member_glob: str = "*",
        meta: RasterMeta | None = None,
        open_options: dict[str, str] | list[str] | tuple[str, ...] | None = None,
    ) -> DatasetCollection:
        """Build a collection from the raster members of an archive.

        Lists the archive's members (locally or over the network — a remote ZIP
        is read via the chained ``/vsizip//vsicurl/…`` path) and hands them to
        :meth:`from_files`, so each matching member becomes one timestep. Only
        the first member is opened eagerly; the rest are opened on demand.

        For "merge all members into one multi-band :class:`Dataset`" (bands,
        not timesteps) use :meth:`pyramids.dataset.Dataset.from_archive`.

        The archive's file name must carry a recognised extension (``.zip`` /
        `.tar` / `.tar.gz` / `.tgz` / `.gz`) -- GDAL's archive handlers key off the
        extension. An extension-less download URL (e.g. an Earth Engine
        ``getDownloadURL`` ending in ``:getPixels``) must first be fetched and
        saved with a ``.zip`` name (or written to ``/vsimem/<name>.zip`` via
        :func:`osgeo.gdal.FileFromMemBuffer`) before calling this.

        Args:
            url_or_path: Path or URL of the archive (`.zip` / `.tar` /
                `.tar.gz` / `.tgz` / `.gz`).
            kind: Archive kind — ``"zip"``, ``"tar"`` (also ``"tar.gz"`` /
                ``"tgz"``), ``"gzip"`` (also ``"gz"``), or ``"auto"`` (default,
                infer from the extension).
            member_glob: :mod:`fnmatch` pattern selecting which members to
                include, applied to top-level member names and sorted. Default
                ``"*"`` (all). Pass e.g. ``"*.tif"`` to skip sidecar files.
            meta: Optional pre-computed :class:`RasterMeta` for the timesteps.
            open_options: GDAL open options (mapping or ``["KEY=VALUE"]``) applied
                to every per-member open, forwarded to :meth:`from_files`. Default
                ``None`` — no options (#1025).

        Returns:
            DatasetCollection: A collection whose ``time_length`` is the number
            of matching members.

        Raises:
            FileFormatNotSupportedError: ``kind="auto"`` and the extension is
                not recognised, or the archive could not be listed.
            FileNotFoundError: No member matched ``member_glob``.
            ValueError: ``kind`` is not a recognised archive kind.
        """
        dir_vsi = _io._archive_dir_vsi(url_or_path, kind)
        members = _io._archive_members(dir_vsi, member_glob)
        member_paths = [f"{dir_vsi}/{m}" for m in members]
        return cls.from_files(member_paths, meta=meta, open_options=open_options)

    @property
    def values(self) -> np.typing.NDArray:
        """Materialise the per-timestep arrays as a 3D numpy cube.

        **Derived, not cached.** Every access reads each timestep's
        first band via :meth:`pyramids.dataset.engines.io._IO.read_array` and stacks the
        result into ``(time, rows, cols)``. There is no stored cube
        that can drift from the canonical :attr:`datasets` source;
        callers that want repeated access should hold the returned
        array locally.

        Returns:
            np.ndarray: A fresh ``(time_length, rows, cols)`` float
                array each call.
        """
        return self._stack_timesteps(self.datasets)

    @values.setter
    def values(self, val: np.ndarray) -> None:
        """Replace per-timestep Datasets with MEM Datasets built from a 3D array.

        Each slice ``val[i]`` becomes a new MEM-backed
        :class:`~pyramids.dataset.Dataset` cloned from the base
        template's georef with the slice written into band 1.
        Replaces — does not merge with — any current
        :attr:`datasets`. ``_files`` is cleared because the in-memory
        result no longer corresponds to the disk paths.

        Args:
            val: A ``(time_length, rows, cols)`` numpy array.

        Raises:
            ValueError: If ``val`` is not 3D, or if its first axis
                length disagrees with the existing :attr:`time_length`
                (when the collection has already been sized).
        """
        if val.ndim != 3:
            raise ValueError(
                f"values must be a 3D array (time, rows, cols); got shape {val.shape}"
            )
        if (
            self._datasets is not None
            and self._datasets
            and val.shape[0] != self._time_length
        ):
            raise ValueError(
                f"The dimension of the new data: {val.shape}, differs "
                f"from the dimension of the original dataset: "
                f"({self._time_length}, {self.rows}, {self.columns}); "
                f"please redefine the base Dataset and dataset_length first"
            )
        # Build a fresh MEM Dataset per timestep from the INPUT array via
        # _mem_dataset_from_array (preserves the input dtype instead of casting
        # through the base template's dtype).
        new_datasets = [
            self._mem_dataset_from_array(val[i]) for i in range(val.shape[0])
        ]
        self._datasets = new_datasets
        self._time_length = val.shape[0]
        self._files = None

    def __getitem__(self, key: int | slice) -> np.typing.NDArray:
        """Return one or more timestep arrays, indexed along the time axis.

        Equivalent to ``self.values[key]`` but with one slight
        optimisation: an integer ``key`` reads only that timestep's
        Dataset (never materialises the full cube).

        Args:
            key: Integer index or slice along the time axis.

        Returns:
            np.ndarray: A 2D array (single int) or a 3D array (slice).
        """
        # read_array() is called with no chunks=, so it always returns a plain
        # ndarray (the dask.Array arm of ArrayLike is unreachable here); numpy's
        # __getitem__ stub returns Any for a general index.
        if isinstance(key, numbers.Integral):
            return cast(
                np.typing.NDArray, self._dataset_at(int(key)).io.read_array(band=0)
            )
        return cast(np.typing.NDArray, self.values[key])

    def __setitem__(self, key: int, value: np.ndarray) -> None:
        """Replace a single timestep's Dataset with a MEM Dataset built from ``value``.

        Args:
            key (int): Integer index along the time axis.
            value (np.ndarray): A 2D ``(rows, cols)`` array, or a multi-band
                ``(bands, rows, cols)`` array — only the last two axes (the
                spatial dimensions) are validated against the collection.

        Raises:
            TypeError: If ``key`` is not an integer (slice assignment
                is not supported; rebuild the collection instead).
            ValueError: If ``value``'s last two axes do not match the
                collection's ``(rows, columns)``.
        """
        if not isinstance(key, numbers.Integral):
            raise TypeError(
                f"DatasetCollection.__setitem__ only accepts an integer "
                f"index along the time axis; got {type(key).__name__}. "
                f"Rebuild the collection if you need bulk replacement."
            )
        if value.shape[-2:] != (self.rows, self.columns):
            raise ValueError(
                f"array shape {value.shape} does not match the collection's "
                f"({self.rows}, {self.columns}); its last two axes must be "
                f"(rows, cols). Assigning would break timestep alignment."
            )
        # Materialise the cache (so we have a list to modify) without building the
        # full cube. _mem_dataset_from_array preserves the input array's dtype (a
        # CreateCopy on the base would cast through the base's dtype).
        datasets = self.datasets
        datasets[int(key)] = self._mem_dataset_from_array(value)
        # The mutation breaks the disk correspondence for that slot;
        # if the user mutates any timestep, the lazy reductions can no
        # longer trust ``_files``. Drop the path list so they fall
        # through to the in-memory handles instead.
        self._files = None

    def __len__(self):
        """Number of timesteps in the collection."""
        return self._time_length

    def __iter__(self):
        """Iterate over per-timestep band-0 arrays (matches the legacy API).

        Opens one timestep at a time via :meth:`_dataset_at` rather than
        materialising every handle through :attr:`datasets`, so a partial
        iteration (e.g. ``next(iter(dc))``) reads a single file, not all N.
        """
        for i in range(self._time_length):
            yield self._dataset_at(i).io.read_array(band=0)

    def _stack_timesteps(
        self, datasets: list[Dataset], band: int | None = 0
    ) -> np.typing.NDArray:
        """Stack each dataset's array into a cube with time on the leading axis.

        The one place that does it: :attr:`values`, :meth:`head`, :meth:`tail`,
        the renders in :meth:`plot` and the analytics of `dc.series` all come here. An
        empty list is answered with an empty cube, because `np.stack` refuses one
        with "need at least one array to stack", which names neither the
        collection nor the timestep that was missing.

        The empty array carries the dtype a non-empty read would return -- the
        collection's own (from :attr:`meta`), or `float64` when any band the request
        reads (`band`, or every band for `band=None`) is CF-packed on the base dataset
        and so reads unpacked -- rather than NumPy's default, so `head(0)` / `tail(0)`
        match the dtype of a non-empty selection (N1). Taking the dataset list as an
        argument is what lets `head` / `tail` read only the timesteps they
        selected instead of materialising the whole cube via :attr:`values`.

        An empty cube is a legitimate answer for a *read* -- `values`, `head`,
        `tail` -- and not for a render, which has no frames to draw, or for an
        analytic, which has nothing to compute on. `plot` and the analytics
        refuse an empty collection themselves.

        Args:
            datasets: One `Dataset` per timestep to stack, in time order.
            band: The band to read from each, or `None` for every band -- which
                the RGB time-lapse needs, and which makes the result
                `(time, bands, rows, cols)` rather than `(time, rows, cols)`.

        Returns:
            np.typing.NDArray: The stacked cube, in physical units where a timestep
                is packed, or -- when `datasets` is empty -- a zero-length array with
                the rank and dtype that read would have had (`(0, rows, cols)`, or
                `(0, bands, rows, cols)` for `band=None` on a multi-band collection).
        """
        if not datasets:
            # Shaped to match what a non-empty read of the same request would
            # return, so a caller that branches on rank is not told its bands
            # are wrong when its collection is merely empty: `band=None` on a
            # multi-band collection produces `(time, bands, rows, cols)`, so the
            # empty form of that is 4-D, not 3-D. The RGB animation used to
            # report "got 3-D ... pass rgb only with a multi-band temporal
            # stack" for an empty collection; :meth:`plot` now refuses one
            # by name before it gets that far, so the shape here is only about
            # rank.
            shape: tuple[int, ...] = (0, self.rows, self.columns)
            if band is None and self.base.band_count > 1:
                shape = (0, self.base.band_count, self.rows, self.columns)
            # And the dtype a non-empty read of the same request would return, for
            # the same reason as the rank. On a packed collection the stack below
            # comes back `float64` while `_meta.dtype` is the stored `int16`, so
            # `head(0).dtype` and `head(1).dtype` disagreed.
            empty_dtype = np.dtype(self._meta.dtype)
            bands = [band] if band is not None else range(self.base.band_count)
            if any(
                not _is_identity_packing(*self.base._effective_packing(index))
                for index in bands
            ):
                empty_dtype = np.dtype("float64")
            return np.empty(shape, dtype=empty_dtype)
        return np.stack([ds.io.read_array(band=band) for ds in datasets], axis=0)

    def head(self, n: int = 5) -> np.typing.NDArray:
        """First ``n`` timestep arrays as a 3D numpy slice.

        Reads only the first ``n`` timesteps — each opened on demand via
        :meth:`_dataset_at`, so a file-backed collection opens ``n`` files rather
        than all ``time_length`` — instead of materialising the whole cube.

        Args:
            n (int): Number of timesteps. Defaults to 5.

        Returns:
            np.ndarray: ``(min(n, time_length), rows, cols)`` array.
        """
        return self._stack_timesteps(
            [self._dataset_at(j) for j in range(self._time_length)[:n]]
        )

    def tail(self, n: int = -5) -> np.typing.NDArray:
        """Last ``abs(n)`` timestep arrays as a 3D numpy slice.

        Returns the last ``abs(n)`` timesteps regardless of the sign of ``n`` — so
        both ``tail(5)`` and the legacy default ``tail(-5)`` give the last 5 — and
        reads only those timesteps rather than materialising the whole cube.

        Note: this corrects the previous behaviour where a *positive* ``n`` skipped
        the first ``n`` rows instead of returning the last ``n`` (ARC-46). ``tail(0)``
        returns an empty ``(0, rows, cols)`` array ("last zero"), whereas the old
        ``values[0:]`` returned every timestep.

        Args:
            n (int): Number of trailing timesteps; the sign is ignored. Defaults to
                ``-5`` (last 5).

        Returns:
            np.ndarray: ``(min(abs(n), time_length), rows, cols)`` array.
        """
        keep = min(abs(n), self.time_length)
        indices = range(self.time_length - keep, self.time_length)
        return self._stack_timesteps([self._dataset_at(j) for j in indices])

    def first(self) -> Dataset:
        """First timestep as a :class:`Dataset` (lazy handle).

        Consistent with :meth:`iloc` and :meth:`last`, which also return ``Dataset``
        handles. Pixel values are not loaded; call
        :meth:`~pyramids.dataset.engines.io._IO.read_array` on the result for the 2-D array.

        Returns:
            Dataset: The lazy ``Dataset`` at position ``0``. Equivalent to ``iloc(0)``.
            Call ``cube.first().read_array(band=0)`` to get the first timestep's 2-D array
            (what this method returned before it was changed to yield a ``Dataset``).
        """
        return self._dataset_at(0)

    def last(self) -> Dataset:
        """Last timestep as a :class:`Dataset` (lazy handle).

        Consistent with :meth:`iloc` and :meth:`first`, which also return ``Dataset``
        handles. Pixel values are not loaded; call
        :meth:`~pyramids.dataset.engines.io._IO.read_array` on the result for the 2-D array.

        Returns:
            Dataset: The lazy ``Dataset`` at position ``-1``. Equivalent to ``iloc(-1)``.
            Call ``cube.last().read_array(band=0)`` to get the last timestep's 2-D array
            (what this method returned before it was changed to yield a ``Dataset``).
        """
        return self._dataset_at(-1)

    def iloc(self, i: int) -> Dataset:
        """Return the ``Dataset`` at position ``i``.

        Args:
            i (int):
                Index of the timestep to access.

        Returns:
            Dataset: The lazy ``Dataset`` handle at position ``i``.
            Pixel values are not loaded — they're read on demand when
            the caller invokes a method on the returned Dataset.
        """
        return self._dataset_at(i)

    def extract_series(
        self,
        features: FeatureCollection | gpd.GeoDataFrame,
        *,
        reducer: str = "mean",
        band: int = 0,
        name: str = "value",
    ) -> SamplingDataset:
        """Read a series at ``features``, one value per timestep per feature.

        The cube is ``(time, y, x)``; this collapses the two spatial dimensions at each feature
        and keeps time, which is the opposite of :attr:`series` (time reductions that keep space).

        How a feature is reduced follows its geometry:

        - **Point** features read the containing pixel, and land in the result's ``stations``.
        - **Polygon** features reduce over the pixels inside -- zonal statistics over time -- and
          land in ``zones``, because an aggregate over an area is neither a sample at a point nor
          a quantity integrated across a line.

        The polygon path **delegates** to :func:`pyramids.dataset.ops._zonal.zonal_stats`, once
        per timestep, rather than reimplementing zonal maths here. That is the same route this
        class's own deprecated ``zonal_stats`` alias already points callers at, and the only
        place that logic is allowed to live.

        Args:
            features: The locations to read at. Must be a single geometry kind -- all points or
                all polygons.
            reducer: The statistic for polygon features, passed to ``zonal_stats``. One of
                ``"mean"``, ``"sum"``, ``"min"``, ``"max"``, ``"std"``, ``"var"``, ``"count"``.
                Ignored for point features, which read one pixel and have nothing to reduce.
            band: Which band of each timestep to read.
            name: The name of the single variable in the result.

        Returns:
            SamplingDataset: Shape ``(n_timestep, n_feature)``, with the collection's
            :attr:`time` as the axis when it has one and positional indices otherwise. The
            variable carries the source's nodata sentinel, so a feature that reads outside the
            rasters is excluded from a later :meth:`~pyramids.feature.series.SamplingDataset.reduce`
            rather than averaged in as if it were a measurement.

        Raises:
            ValueError: ``features`` mixes geometry kinds, carries line geometry (a
                cross-section, whose flux this does not compute), or ``reducer`` is not one
                ``zonal_stats`` accepts. A POLYGON set in another CRS also raises here, while
                a point set in another CRS does not -- see below.

        Notes:
            The two halves take different CRS policies, deliberately. Points given in another
            CRS are reprojected into the rasters'; polygons must already be in it, and
            ``zonal_stats`` refuses a mismatch. Reprojecting a zone boundary changes which pixels
            fall inside it, so the aggregate would quietly be taken over a different area than
            the caller drew -- whereas moving a point only changes where it is read.
        """
        kind, geometry = series_location_kind(features)
        reducer_name = checked_reducer(reducer)
        rows = [
            self._extract_one_step(self.iloc(step), features, kind, reducer_name, band)
            for step in range(len(self))
        ]
        values = np.vstack(rows) if rows else np.empty((0, len(features)))
        first = self.iloc(0)
        group = as_named_locations(features, kind, crs=crs_spec(first.epsg, first.crs))
        variable = SamplingVariable(
            name=name,
            location=kind,
            shape=tuple(int(size) for size in values.shape),
            # Declare the source's sentinel, as the single-raster path already does. Without it
            # an out-of-extent read is just a number: `reduce(np.mean)` returned 2147483648.0 as
            # a gauge's mean, which is a sentinel presented as a measurement (M3).
            nodata=_common_sentinel(first.no_data_value),
            _data=values,
        )
        return SamplingDataset(
            stations=group if kind == STATION else None,
            cross_sections=None,
            zones=group if kind == ZONE else None,
            variables={name: variable},
            axis=SeriesAxis(values=self._series_axis_values(), name="time"),
            crs_wkt=None if group.crs is None else group.crs.to_wkt(),
            global_attributes={"geometry": geometry},
        )

    def _series_axis_values(self) -> np.ndarray:
        """The axis values for :meth:`extract_series`.

        Uses the collection's own :attr:`time` when it has one, so a stack read from dated file
        names is labelled by its real dates. Falls back to positional indices, which is still the
        time axis -- just an unlabelled one -- rather than inventing dates.

        Returns:
            numpy.ndarray: One value per timestep.
        """
        stamps = self.time
        if stamps is None:
            return np.arange(len(self), dtype="int64")
        return np.asarray(stamps)

    @staticmethod
    def _extract_one_step(
        dataset: Dataset,
        features: FeatureCollection | gpd.GeoDataFrame,
        kind: str,
        reducer: str,
        band: int,
    ) -> np.ndarray:
        """One timestep's values at every feature.

        Args:
            dataset: The timestep to read.
            features: The locations.
            kind: ``station`` for points, ``zone`` for polygons.
            reducer: The zonal statistic, for polygons.
            band: Which band to read.

        Returns:
            numpy.ndarray: One value per feature, in the features' own row order.
        """
        # A SLICE, not an index: `sentinels[band:band + 1]` cannot raise IndexError whatever
        # `band` is, so the safety is in the expression instead of in a guard a reader (or a
        # static analyser) has to connect to it. Named `fill_value` because `sentinel` was
        # reported as shadowing a builtin.
        sentinels: list[Any] = list(dataset.no_data_value or [])
        fill_value = next(iter(sentinels[band : band + 1]), None)
        if kind == STATION:
            sampled = np.asarray(
                dataset.analysis.sample(features, bands=[band])
            ).reshape(-1)
            values = _mask_band_sentinel(sampled, fill_value)
        else:
            table = dataset.analysis.zonal_stats(features, stats=(reducer,), band=band)
            values = _mask_band_sentinel(
                np.asarray(table[reducer], dtype="float64"), fill_value
            )
        return values

    def _validate_rgb_animation(
        self, rgb: list[int], exclude_value: Any | None
    ) -> None:
        """Validate the ``rgb`` band layout for an RGB time-lapse (issue #538).

        Args:
            rgb: The band indices requested for the true-colour composite.
            exclude_value: The caller's ``exclude_value`` (ignored for RGB frames;
                a non-``None`` value warns because true-colour frames are not masked).

        Raises:
            ValueError: If ``rgb`` is not 3 or 4 indices, has a negative index, or asks
                for more bands than the collection's datasets carry.
        """
        if len(rgb) not in (3, 4):
            raise ValueError(
                f"rgb must list 3 band indices (RGB) or 4 (RGBA), got "
                f"{rgb!r} with {len(rgb)} entries."
            )
        if min(rgb) < 0:
            raise ValueError(f"rgb band indices must be non-negative, got {rgb!r}.")
        if exclude_value is not None:
            warnings.warn(
                "exclude_value is ignored for RGB animations; true-colour "
                "frames are not masked. Drop exclude_value, or render a "
                "single band to mask by no-data.",
                UserWarning,
                stacklevel=3,
            )
        needed = max(rgb) + 1
        if self.base.band_count < needed:
            raise ValueError(
                f"rgb={rgb} needs at least {needed} bands, but the "
                f"collection's datasets have {self.base.band_count}."
            )

    def animate(self, *args: Any, **kwargs: Any) -> ArrayGlyph:
        """Animate the collection's rasters as successive frames (issue #1380).

        :meth:`plot` on a collection **is** the animation — it renders the stack of band
        slices as frames rather than a single picture. This is that method under the name the
        other classes use (:meth:`Dataset.animate`, :meth:`NetCDFBase.animate`,
        :meth:`pyramids.netcdf.ugrid.engines.glyph._MeshGlyph.animate`), so the capability is discoverable by one name across
        the four; the arguments and conventions are :meth:`plot`'s, documented there.

        Args:
            *args: Positional arguments forwarded to :meth:`plot`.
            **kwargs: Keyword arguments forwarded to :meth:`plot`.

        Returns:
            cleopatra.glyphs.gridded.array_glyph.ArrayGlyph: Whatever :meth:`plot` returns.

        See Also:
            plot: The same rendering, and where the arguments are documented.
        """
        return self.plot(*args, **kwargs)

    def _render_animation_backend(
        self,
        backend: str,
        *,
        band: int,
        exclude_value: Any,
        rgb_options: dict | None,
        basemap: Any,
        colorbar: Any,
        points: Any,
        color: Any,
        contour: Any,
        cells: Any,
        data_style: Any,
        frame_label: Any,
        animation_axis_values: Any,
        extra: Any,
    ) -> Any:
        """Render the collection animation through a non-matplotlib plot backend.

        Hoisted out of :meth:`plot` so the facade stays within the cognitive-complexity budget.
        Rejects the matplotlib-only render groups, forwards the backend-agnostic data-selection
        arguments (dropping unset and default values), and dispatches with ``animate=True``.

        Args:
            backend: The non-matplotlib backend name (already known to be non-``"matplotlib"``).
            band: The band to render; forwarded only when changed from its ``0`` default.
            exclude_value: No-data value to mask, forwarded when set.
            rgb_options: Grouped true-colour options, forwarded when set.
            basemap: Reference-layer spec, forwarded when set.
            colorbar: ``bool`` forwarded as-is; a ``ColorBar`` instance is rejected.
            points: Raster-index point overlay — rejected (matplotlib-only).
            color: Colour-scale spec — rejected (matplotlib-only).
            contour: Contour spec — rejected (matplotlib-only).
            cells: Per-cell annotation spec — rejected (matplotlib-only).
            data_style: Relief/hillshade spec — rejected (matplotlib-only).
            frame_label: Animation caption spec — rejected (matplotlib-only).
            animation_axis_values: Per-frame labels, forwarded when set.
            extra: The caller's remaining ``**kwargs``, forwarded verbatim.

        Returns:
            The backend's own object (e.g. a digitalearth web/3-D animation).
        """
        reject_mpl_only_params(
            backend,
            color=color,
            contour=contour,
            cells=cells,
            data_style=data_style,
            points=points,
            frame_label=frame_label,
            colorbar=colorbar if is_colorbar_spec(colorbar) else None,
        )
        forwarded = forward_kwargs(
            band=None if band == 0 else band,
            exclude_value=exclude_value,
            rgb_options=rgb_options,
            basemap=basemap,
            colorbar=None if is_colorbar_spec(colorbar) else colorbar,
            animation_axis_values=animation_axis_values,
        )
        return render_via_backend(self, backend, animate=True, **forwarded, **extra)

    def plot(
        self,
        band: int = 0,
        exclude_value: Any | None = None,
        rgb_options: dict | None = None,
        basemap: bool | str | dict[str, Any] | Basemap | None = None,
        frame_label: FrameLabel | None = None,
        colorbar: bool | ColorBar | None = None,
        points: np.ndarray | PointOverlay | None = None,
        color: ColorScaling | None = None,
        contour: Contour | None = None,
        cells: CellValues | None = None,
        data_style: DataStyle | None = None,
        animation_axis_values: Any = None,
        *,
        backend: str = "matplotlib",
        fig: Figure | None = None,
        ax: Axes | None = None,
        **kwargs: Unpack[AnimateKwargs],
    ) -> ArrayGlyph:
        r"""Render the collection as an animated stack of band slices.

            - read the values stored in a given band across every
              `Dataset` in the collection and hand the resulting
              `(time, rows, cols)` array to cleopatra's animation
              path; or, when `rgb` is set, composite the requested
              bands per timestep into a true-colour
              `(time, rows, cols, 3)` stack for an RGB time-lapse.

        Implementation note: this method is a thin caller around the
        shared :func:`pyramids.dataset._plot_helpers.render_array`
        helper. For the single-band default it stacks one band per
        `Dataset` into a 3-D `(time, rows, cols)` array; when
        `rgb` is given it stacks the full multi-band array per
        `Dataset` into a 4-D `(time, bands, rows, cols)` array and
        the helper composites the true-colour frames. Both forward to
        `render_array(..., mode="animate", animation_axis_values=...)`.
        The duplicated `ArrayGlyph` construction that used to live
        here is gone — the helper owns the cleopatra dispatch and the
        same code path serves the single-frame `Dataset.plot` and the
        multi-panel `NetCDFBase.plot` facets. See
        :mod:`pyramids.dataset._plot_helpers` for the three-mode
        contract.

        Args:
            band (int):
                The band you want to get its data. Default is 0.
                Ignored when `rgb` is set (RGB reads every band).
            backend (str, optional):
                Renderer backend. `"matplotlib"` (default) draws the animation through
                cleopatra and returns an `ArrayGlyph`. Any other name (e.g.
                `"interactive"` / `"3d"` / `"web"`) is routed to a registered
                `pyramids.plot_backends` plugin — in practice `digitalearth` — with
                `animate=True`, and returns that backend's own object. The matplotlib-only
                render groups (`color` / `contour` / `cells` / `data_style` /
                `points` / `frame_label` / a `ColorBar` instance) then raise a
                :class:`ValueError` if set, and `fig` / `ax` do not apply. Requires the
                backend's package installed.
            exclude_value (Any):
                Value to exclude from the plot, in addition to the no-data
                cells. Default is None. The frames are physical values (a
                CF-packed band is unpacked), so this is compared against
                those, and the base raster's sentinel is handed to cleopatra
                in the same units. Ignored when `rgb` is set (true-colour
                frames are not masked); passing it together with `rgb` emits
                a :class:`UserWarning`.
            rgb_options (dict, optional):
                Grouped Sentinel-imagery options for a true-colour time-lapse (mirrors
                :meth:`Dataset.plot`). Accepted keys: `"rgb"` (band indices
                `[red, green, blue(, alpha)]` — every timestep renders as an RGB frame,
                a `(time, rows, cols, 3)` animation with no colorbar; each `Dataset`
                must carry at least `max(rgb) + 1` bands), `"surface_reflectance"`
                (scale for normalising RGB bands, e.g. `10000` for Sentinel-2),
                `"cutoff"` (per-band clip values), `"percentile"` (percentile stretch,
                takes precedence over `surface_reflectance`). Default `None`
                (single-band colormapped animation).
            basemap (bool, str, or Basemap, optional):
                Reference layer under the animation, dispatched by type. `True`
                or a tile-provider string (e.g. `"CartoDB.Positron"`) overlays a
                pyramids web-tile basemap; a `pyramids.plot.Basemap(relief=...,
                features=...)` draws a shaded-relief /
                coastline layer instead. The base raster's CRS is supplied
                automatically. Default `None` (no basemap). Requires the
                `[viz]` extra.
            frame_label (FrameLabel, optional):
                Typed per-frame label spec `pyramids.plot.FrameLabel(...)`
                that styles the animation's frame caption
                (colour, size, placement). `animation_axis_values` sets the
                label *text* per frame; `frame_label` styles it. Default
                `None` (cleopatra's default frame label).
            colorbar (bool or ColorBar, optional):
                Colour-bar spec `pyramids.plot.ColorBar(label=…, length=…,
                orientation=…, label_size=…, label_rotation=…, label_location=…,
                ticks_spacing=…)`. The loose `cbar_*` / `ticks_spacing` kwargs it
                replaces were removed — passing one now raises a :class:`ValueError`.
                `False` hides it, `None` uses the default. Default `None`.
            points (np.ndarray or PointOverlay, optional):
                Point overlay. A 3-column array `(value, row, col)` draws unstyled
                points; to style them pass a `pyramids.plot.PointOverlay(points,
                color=…, size=…, label_color=…, label_size=…)` instead (the loose
                `point_*` / `pid_*` styling kwargs were removed). Default `None`.
            color (ColorScaling, optional):
                Colour-scale spec `pyramids.plot.ColorScaling` (linear / power / sym-log /
                boundary / midpoint norm), e.g. `ColorScaling.power(gamma=0.7)`. Default
                `None`.
            contour (Contour, optional):
                Contour-line spec `pyramids.plot.Contour(levels=…, labels=…, label_kw=…)`.
                Default `None`.
            cells (CellValues, optional):
                Per-cell value annotation `pyramids.plot.CellValues(show=…, size=…,
                background_threshold=…)`. Default `None`.
            data_style (DataStyle, optional):
                Data-style / relief spec `pyramids.plot.DataStyle(style=…, hillshade=…)`.
                Default `None`.
            animation_axis_values (sequence, optional):
                Per-frame labels for the animation, one per timestep. Defaults to the
                collection's `time` axis when set (e.g. dates parsed by
                `from_files`), else `range(time_length)` (index labels).
                Pass a sequence to override (e.g. `range(2000, 2024)`); it must carry
                exactly one label per timestep or a :class:`ValueError` is raised.
                Default `None`.
            fig (matplotlib.figure.Figure, optional):
                Draw into this figure instead of creating one. Pass it alongside `ax`;
                supplying `fig` on its own currently raises inside cleopatra
                (serapeum-org/cleopatra#326). Default is `None`.
            ax (matplotlib.axes.Axes, optional):
                Animate into these axes instead of creating them, so the time-lapse can
                sit in a caller-owned layout (e.g. one panel of a `plt.subplots` grid).
                An axes already carries its figure, so `ax` on its own is sufficient.
                Default is `None`.
            **kwargs:
                Still-loose cleopatra render kwargs (colour-scale, contour, and cell-value
                styling moved onto the `color` / `contour` / `cells` params above):

                | Parameter                  | Type                  | Description |
                |----------------------------|-----------------------|-------------|
                | figsize                    | tuple, optional       | Figure size. Default is `(8, 8)`. |
                | title                      | str, optional         | Title of the plot. Default is `'Total Discharge'`. |
                | title_size                 | int, optional         | Title size. Default is `15`. |
                | cmap                       | str, optional         | Color map style. Default is `'coolwarm_r'`. |
                | interval                   | int, optional         | Frame delay in ms, 1 or more. Default is `200`. |


        Returns:
            ArrayGlyph: A plotting/animation handle (from cleopatra.ArrayGlyph).
                For the single-band default its `arr` is the
                `(time, rows, cols)` stack and it carries a colorbar; for
                an RGB time-lapse its `arr` is the composited
                `(time, rows, cols, 3)` stack and `cbar` is `None`.

        Raises:
            ValueError: When the collection is empty (`time_length == 0`),
                so there are no frames to animate; when `rgb` does not list
                exactly 3 (RGB) or 4 (RGBA) band indices, when any index is
                negative, or when the collection's datasets carry fewer than
                `max(rgb) + 1` bands; when the `interval` between frames is
                less than 1. Also raised (via `_unpack_rgb_options`) for an
                unknown key in `rgb_options`.

        Warns:
            UserWarning: When `exclude_value` is passed together with
                `rgb` — true-colour frames are not masked, so the value is
                ignored.

        Examples:
            - Animate a single band across the collection's timesteps. The
              call is tagged `+SKIP` because it renders through cleopatra /
              matplotlib (the optional `[viz]` extra):

                ```python
                >>> from pyramids.dataset import DatasetCollection
                >>> cube = DatasetCollection.from_files(  # doctest: +SKIP
                ...     "tests/data/geotiff/rhine"
                ... )
                >>> glyph = cube.plot(band=0)  # doctest: +SKIP
                >>> glyph.arr.ndim  # doctest: +SKIP
                3

                ```
            - Composite a true-colour time-lapse from three bands via the
              grouped `rgb_options` form. Every timestep becomes one RGB
              frame, so the rendered stack is `(time, rows, cols, 3)` with
              no colorbar:

                ```python
                >>> from pyramids.dataset import DatasetCollection
                >>> cube = DatasetCollection.from_files(  # doctest: +SKIP
                ...     "tests/data/geotiff/sentinel"
                ... )
                >>> glyph = cube.plot(  # doctest: +SKIP
                ...     rgb_options={"rgb": [0, 1, 2], "percentile": 2}
                ... )
                >>> glyph.cbar is None  # doctest: +SKIP
                True

                ```

        See Also:
            - :meth:`pyramids.dataset.Dataset.plot`: The single-frame
              renderer (still or RGB still) for one `Dataset`; shares the
              `rgb_options` contract via `_unpack_rgb_options`.
            - :func:`pyramids.dataset._plot_helpers.render_array`: The shared
              cleopatra dispatch that composites the true-colour frames for
              the animate path.
        """
        # An empty collection has nothing to animate. Read accessors return an
        # empty cube for it, which is a sensible answer for a read and not for
        # a render: the zero-length stack used to reach cleopatra and come back
        # as "zero-size array to reduction operation minimum which has no
        # identity", naming neither the collection nor the reason.
        if self.time_length == 0:
            raise ValueError(
                "plot: cannot render an empty collection (time_length == 0)."
            )
        # cleopatra takes an `interval`, but its `AnimateKwargs` does not list it.
        require_frame_interval(cast("float | None", kwargs.get("interval")))
        if backend != "matplotlib":
            # A non-matplotlib backend returns its own object, not an ArrayGlyph; the annotation
            # documents the default (matplotlib) contract.
            return self._render_animation_backend(  # type: ignore[no-any-return]
                backend,
                band=band,
                exclude_value=exclude_value,
                rgb_options=rgb_options,
                basemap=basemap,
                colorbar=colorbar,
                points=points,
                color=color,
                contour=contour,
                cells=cells,
                data_style=data_style,
                frame_label=frame_label,
                animation_axis_values=animation_axis_values,
                extra=kwargs,
            )
        # Unpack the grouped ``rgb_options`` exactly as ``Dataset.plot`` does, so both
        # facades share one RGB-parameter contract.
        rgb, surface_reflectance, cutoff, percentile = Dataset._unpack_rgb_options(
            rgb_options
        )
        # Frame labels for the animation. Default to the collection's time axis
        # when it has one (e.g. dates parsed from the file names by
        # from_files), else a plain index axis. An explicit
        # ``animation_axis_values`` in ``**kwargs`` overrides both — popped once
        # here so it can't collide with the value the render_array call sites
        # below pass positionally. (issue #693)
        default_labels = (
            list(self.time) if self.time is not None else list(range(self.time_length))
        )
        axis_values = (
            default_labels if animation_axis_values is None else animation_axis_values
        )
        if not hasattr(axis_values, "__len__"):
            axis_values = list(axis_values)  # materialise a generator override
        # An explicit override must carry exactly one label per frame; the
        # defaults are correct-length by construction, but a wrong-length
        # override would otherwise be forwarded verbatim to cleopatra and
        # silently mislabel / truncate the animation. Fail fast instead.
        require_one_label_per_frame(len(axis_values), self.time_length)
        # Styling kwargs forwarded once to both render paths as render_array's
        # ``**kwargs``. ``basemap`` / ``basemap_epsg`` are RenderRequest fields
        # (set on the request below), not styling kwargs. ``frame_label`` is only
        # forwarded when set, so cleopatra keeps its default per-frame label
        # otherwise.
        animate_extras: dict[str, Any] = {
            "colorbar": colorbar,
            "points": points,
        }
        if frame_label is not None:
            animate_extras["frame_label"] = frame_label
        # Fold the explicitly-set cleopatra render groups in; unset ones are dropped so
        # they do not override cleopatra's backend default for that group.
        animate_extras.update(
            nonnull_group_kwargs(
                color=color, contour=contour, cells=cells, data_style=data_style
            )
        )
        # Materialise the cube on demand for plotting. The render helper
        # expects a single (time, rows, cols) numpy array; reading each
        # Dataset's band into one stacked array is fine for a plot call
        # (the user explicitly asked to render). Delegates the cleopatra
        # call to :func:`render_array` (D-2 — shared with `Analysis.plot`).
        # The stack's spatial domain, which every timestep shares -- the
        # collection is co-registered by construction. `Analysis.plot` has
        # always passed this, and the two `RenderRequest`s below did not, so a
        # collection rendered on pixel indices where the identical single-raster
        # call rendered on world coordinates. `basemap=` was accepted here all
        # the same, with no extent to place it against.
        extent = list(self.base.total_bounds)
        if rgb is not None:
            # RGB time-lapse: read the FULL multi-band array per timestep and
            # stack to (time, bands, rows, cols); render_array composites the
            # true-colour frames. The band layout is validated in a helper so a
            # misshapen ``rgb`` raises a clear error instead of cleopatra silently
            # collapsing the time axis into the colour channels (issue #538).
            self._validate_rgb_animation(rgb, exclude_value)
            data = self._stack_timesteps(self.datasets, band=None)
            return render_array(
                RenderRequest(
                    arr=data,
                    extent=extent,
                    rgb=RgbSpec(
                        rgb=rgb,
                        surface_reflectance=surface_reflectance,
                        cutoff=cutoff,
                        percentile=percentile,
                    ),
                    mode=ModeSpec(mode="animate", animation_axis_values=axis_values),
                    ax=ax,
                    fig=fig,
                    basemap=basemap,
                    basemap_epsg=self.base.epsg,
                    basemap_crs_wkt=self.base.crs,
                ),
                **animate_extras,
                **kwargs,
            )
        data = self._stack_timesteps(self.datasets, band=band)
        # Sanitise an unset no-data value (``None``) to ``np.nan`` before
        # building the exclusion list — mirrors ``Analysis.plot`` (the
        # ``Dataset.plot`` engine). A raw ``None`` would reach cleopatra as
        # ``[None]`` and crash in ``np.isclose(array, None)`` (``array - None``).
        # ``np.nan`` masks nothing, so a collection of nodata-less rasters (e.g.
        # Google Earth Engine exports) renders every cell instead of raising.
        #
        # The sentinel in the units `data` is in. `_stack_timesteps` reads through
        # `read_array`, so on a packed collection the gap holds `-98.49`, and handing
        # cleopatra the stored `-9999` masked nothing -- the gap was drawn as data and
        # stretched the colour scale down to it.
        physical = self.base.analysis._physical_no_data(band)
        no_data_value = np.nan if physical is None else physical
        exclude_value = build_exclude_list(no_data_value, exclude_value)
        return render_array(
            RenderRequest(
                arr=data,
                extent=extent,
                exclude_value=exclude_value,
                mode=ModeSpec(mode="animate", animation_axis_values=axis_values),
                ax=ax,
                fig=fig,
                basemap=basemap,
                basemap_epsg=self.base.epsg,
                basemap_crs_wkt=self.base.crs,
            ),
            **animate_extras,
            **kwargs,
        )

    def to_file(
        self,
        path: str | Path | list[str | Path],
        driver: str = "geotiff",
        band: int = 0,
        *,
        pattern: str | None = None,
        name: str = "slice",
        overwrite: bool = True,
        **driver_options: Any,
    ) -> list[Path]:
        """Write every timestep of the collection to disk, one file per step.

        Each timestep is streamed straight to its output file via
        :meth:`pyramids.dataset.engines.io._IO.to_file`, whose GDAL `CreateCopy` makes no extra full
        copy: a file-backed slice is read block-by-block (peak ~one block, never
        a whole scene), and an already-in-memory slice is copied once by
        `CreateCopy` instead of three times by the old
        `read_array()` + `_mem_dataset_from_array()` round-trip. Either way
        the per-timestep handle is not repointed at the output. (The one
        exception: a NetCDF variable-subset slice is materialized in place by
        the write path before the copy — a full in-memory read GDAL requires to
        window a multidim view — so such a handle is mutated. Today's
        collections yield GeoTIFF/MEM handles, so this does not arise in
        practice.)

        Args:
            path (str | Path | list[str | Path]):
                A single directory — the timesteps are written as `0.<ext>` …
                `<N-1>.<ext>` and the directory is created if missing — or an
                explicit list of one path per timestep.
            driver (str):
                Output driver, given either as a catalog key (`"geotiff"`
                (default), `"ascii"`, `"cog"`) or as the GDAL short name for the
                same entry (`"GTiff"`, `"AAIGrid"`, `"COG"`) — the two spellings
                are accepted interchangeably, as :meth:`pyramids.dataset.engines.io._IO.to_file` already
                does. Both `"cog"` and `"COG"` route each slice through the COG
                writer (:meth:`pyramids.dataset.engines.COG.to_cog`), naming the
                files `.tif` (a COG is a GeoTIFF) — making `"cog"` a first-class
                driver here like `driver="COG"` on the scalar `ds.io.to_file`
                (the collection resolves the catalog key first, so it accepts
                the lower-case spelling too). For the
                directory form, every other driver must have a catalog file
                extension (it names the per-timestep files); an extension-less
                non-COG driver is refused rather than producing files called
                `0.None`. With an explicit list of paths each file's own
                extension decides its format, and an extension-less driver is
                accepted there, where it has nothing to name.
            band (int):
                Band index to write; used only by single-band drivers such as
                `"ascii"` and ignored by GeoTIFF (which writes every band).
                Must be 0 with `driver="cog"` (a COG writes all bands).
                Default is 0.
            pattern (str, optional, keyword-only):
                Filename template for the **directory** form, with `{name}` and
                `{i}` (zero-paddable, e.g. `{i:04d}`) placeholders — e.g.
                `"{name}_{i:04d}.tif"`. `None` (default) keeps the legacy
                `"{i}.{ext}"` naming. The `{t}` placeholder is reserved and
                raises :class:`ValueError`. The name carries the output
                extension, and for a **non-COG** driver that extension decides
                the written format (the `driver` then only selects the default
                extension used when `pattern is None`); a non-COG pattern must
                therefore carry a usable extension. For `driver="cog"` the
                extension must be `.tif`/`.tiff`. Ignored (with `name`) when
                `path` is an explicit list of paths.
            name (str, optional, keyword-only):
                Replacement for `{name}` in `pattern`. Default `"slice"`. Has no
                effect when `pattern is None` (the legacy `"{i}.{ext}"` naming
                carries no `{name}`) or when `path` is an explicit list.
            overwrite (bool, optional, keyword-only):
                When `False`, refuse to replace an existing target
                (:class:`FileExistsError`). Default `True` (always replace).
            **driver_options:
                Extra options forwarded to the COG writer; valid only with
                `driver="cog"` (passing them with any other driver raises
                :class:`TypeError`).

        Returns:
            list[Path]: The written file paths, in timestep order.

        Raises:
            ValueError: `path` is a list whose length differs from
                :attr:`time_length`; `driver="cog"` with a non-zero `band`;
                or a `{t}` placeholder in `pattern`.
            TypeError: `**driver_options` were passed with a non-COG driver.
            DriverNotExistError: `driver` is neither a catalog key nor a GDAL
                short name in the catalog; or `path` is a directory and
                `driver` is a known, non-COG driver the catalog lists no
                extension for, leaving nothing to build file names from.

        Examples:
            - Save to a directory — one file per timestep:

              ```python
              >>> import os, tempfile
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
              >>> src = Dataset.from_array(
              ...     np.ones((5, 5), dtype="float32"),
              ...     geo_ref=GeoReference(top_left_corner=(0, 5), cell_size=1.0, epsg=4326),
              ... )
              >>> collection = DatasetCollection.from_dataset(src, 3)
              >>> out_dir = tempfile.mkdtemp()
              >>> paths = collection.to_file(out_dir)
              >>> len(paths)
              3
              >>> sorted(os.listdir(out_dir))
              ['0.tif', '1.tif', '2.tif']

              ```
            - Save to explicit per-timestep paths and read one slice back:

              ```python
              >>> import os, tempfile
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, DatasetCollection
              >>> src = Dataset.from_array(
              ...     np.full((4, 4), 7.0, dtype="float32"),
              ...     geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
              ... )
              >>> collection = DatasetCollection.from_dataset(src, 2)
              >>> out_dir = tempfile.mkdtemp()
              >>> paths = [os.path.join(out_dir, f"slice_{i}.tif") for i in range(2)]
              >>> written = collection.to_file(paths)
              >>> arr = Dataset.read_file(paths[0]).io.read_array()
              >>> float(arr.max())
              7.0

              ```
            - The GDAL short name is accepted wherever the catalog key is:

              ```python
              >>> import os, tempfile
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
              >>> src = Dataset.from_array(
              ...     np.ones((3, 3), dtype="float32"),
              ...     geo_ref=GeoReference(top_left_corner=(0, 3), cell_size=1.0, epsg=4326),
              ... )
              >>> collection = DatasetCollection.from_dataset(src, 2)
              >>> out_dir = tempfile.mkdtemp()
              >>> paths = collection.to_file(out_dir, driver="GTiff")
              >>> sorted(os.listdir(out_dir))
              ['0.tif', '1.tif']

              ```
            - Write each timestep as a Cloud Optimized GeoTIFF with `driver="cog"`:

              ```python
              >>> import tempfile
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
              >>> src = Dataset.from_array(
              ...     np.ones((3, 3), dtype="float32"),
              ...     geo_ref=GeoReference(top_left_corner=(0, 3), cell_size=1.0, epsg=4326),
              ... )
              >>> collection = DatasetCollection.from_dataset(src, 2)
              >>> paths = collection.to_file(tempfile.mkdtemp(), driver="cog")
              >>> [p.name for p in paths]
              ['0.tif', '1.tif']

              ```
        """
        # Accept a GDAL short name ("GTiff") as well as a catalog key ("geotiff"), as the
        # scalar writer does; "cog"/"COG" resolve to the COG route via `_resolve_stack_targets`.
        driver = CATALOG.resolve_key(driver)
        is_cog = driver == "cog"
        if is_cog and band != 0:
            # Mirror the wording of the scalar `ds.io.to_file(driver="COG")` for a consistent
            # cross-surface contract.
            raise ValueError(
                "driver='cog' does not support the 'band' argument — a COG always writes all "
                f"source bands; band must be 0, got band={band}."
            )
        if driver_options and not is_cog:
            raise TypeError(
                f"to_file() got unexpected keyword arguments {sorted(driver_options)}; "
                "extra driver options apply only to driver='cog'."
            )
        targets = self._resolve_stack_targets(
            path, driver, is_cog=is_cog, pattern=pattern, name=name
        )

        # Stream each timestep straight to disk via the shared per-timestep loop. For the COG
        # driver route each slice through the COG writer (matching the scalar
        # `ds.io.to_file(driver="COG")`); every other driver writes via `ds.io.to_file`,
        # whose GDAL CreateCopy makes no extra full copy and infers the format from the
        # per-path extension. reopen=False keeps iloc(i)'s borrowed handle unmutated. The
        # written paths are the useful result for a stack, so return them (a strict superset
        # of the old `None`).
        if is_cog:

            def _writer(slice_ds: Any, target: Path) -> Any:
                return slice_ds.cog.to_cog(target, **driver_options)

        else:

            def _writer(slice_ds: Any, target: Path) -> Any:
                return slice_ds.io.to_file(target, band=band, reopen=False)

        return self._write_stack(targets, _writer, overwrite=overwrite)

    def _resolve_stack_targets(
        self,
        path: str | Path | list[str | Path],
        driver: str,
        *,
        is_cog: bool,
        pattern: str | None,
        name: str,
    ) -> list[str]:
        """Resolve the one-per-timestep output paths for :meth:`to_file`.

        Builds the target list from either a directory (deriving `<i>.<ext>` names, or a
        `pattern` template) or an explicit per-timestep list, creating the output directory,
        and validates that COG targets carry a `.tif`/`.tiff` extension. Factored out of
        `to_file` to keep that method's branching (and cognitive complexity) low.

        Args:
            path: A directory, or an explicit list of one path per timestep.
            driver: The already-resolved catalog key.
            is_cog: Whether the COG route was selected.
            pattern: Directory-form filename template, or `None` for `<i>.<ext>` naming.
            name: Replacement for `{name}` in `pattern`.

        Returns:
            list[str]: One output path per timestep, in order.

        Raises:
            ValueError: `path` is a list whose length differs from `time_length`; a `{t}`
                placeholder in `pattern`; or a COG target not ending in `.tif`/`.tiff`.
            DriverNotExistError: directory form with no `pattern` and a non-COG driver whose
                catalog entry has no file extension.
        """
        if isinstance(path, (str, Path)):
            targets = self._directory_target_names(
                Path(path), driver, is_cog=is_cog, pattern=pattern, name=name
            )
        else:
            if len(path) != self.time_length:
                raise ValueError(
                    f"Length of the given paths: {len(path)} does not equal number of rasters in the data cube: {self.time_length}"
                )
            targets = [str(Path(p)) for p in path]
            parent = Path(targets[0]).parent
            if not parent.exists():
                parent.mkdir(parents=True, exist_ok=True)

        # A COG is a GeoTIFF and the COG writer ignores the target's extension, so refuse a
        # non-.tif/.tiff target rather than silently writing COG bytes into a mislabeled file
        # (e.g. a `.asc` path or a `{i}.dat` pattern), across both the directory and list forms.
        if is_cog:
            mislabeled = [
                t for t in targets if Path(t).suffix.lower() not in (".tif", ".tiff")
            ]
            if mislabeled:
                raise ValueError(
                    "driver='cog' writes Cloud-Optimized GeoTIFFs, so every target must end "
                    f"in .tif or .tiff; got {mislabeled}. Use a .tif path/pattern or a "
                    "different driver."
                )
        return targets

    def _directory_target_names(
        self,
        out_dir: Path,
        driver: str,
        *,
        is_cog: bool,
        pattern: str | None,
        name: str,
    ) -> list[str]:
        """Build the directory-form per-timestep file names, creating the directory.

        With a `pattern` the names come entirely from it (the output extension then decides
        the written format for a non-COG driver). Without one, names are `<i>.<ext>`: a COG
        is a GeoTIFF (`.tif`); every other driver needs its catalog extension, and an
        extension-less non-COG driver is refused (it cannot name `0.None`).

        Raises:
            ValueError: a `{t}` placeholder in `pattern`.
            DriverNotExistError: no `pattern` and a non-COG driver with no catalog extension.
        """
        if pattern is not None and "{t}" in pattern:
            raise ValueError(
                "{t} placeholder not yet supported; DatasetCollection has no time-axis "
                "coord. Use {i} for integer index."
            )
        if not out_dir.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
        if pattern is not None:
            return [
                str(out_dir / pattern.format(name=name, i=i))
                for i in range(self.time_length)
            ]
        if is_cog:
            ext: str | None = "tif"
        else:
            ext = CATALOG.get_extension(driver)
            if ext is None:
                raise DriverNotExistError(
                    f"The driver {driver!r} has no file extension in the catalog, so "
                    "per-timestep file names cannot be built from a directory. Pass "
                    "an explicit list of paths instead, or use a driver with a known "
                    "extension."
                )
        return [str(out_dir / f"{i}.{ext}") for i in range(self.time_length)]

    def _write_stack(
        self,
        targets: Sequence[str | Path],
        writer: Callable[[Any, Path], Any],
        *,
        overwrite: bool = False,
    ) -> list[Path]:
        """Write each timestep's slice to its target, returning the paths written.

        The per-timestep loop behind `to_file`: for each timestep `i`, hand the slice `iloc(i)`
        and its target `Path` to `writer`, then collect the target. With `overwrite=False` an
        existing target raises `FileExistsError` before the write. `to_file` passes its own
        `overwrite` on, and returns the collected paths.

        Args:
            targets: One output path per timestep, in order; its length is the cube's
                `time_length`.
            writer: Called as `writer(slice_dataset, target_path)` to write one slice.
            overwrite: When `False` (default), refuse to replace an existing target.

        Returns:
            list[Path]: The targets written, in timestep order.

        Raises:
            FileExistsError: `overwrite=False` and a target already exists.
        """
        written: list[Path] = []
        for i, target in enumerate(targets):
            target = Path(target)
            if not overwrite and target.exists():
                raise FileExistsError(
                    f"{target} exists; pass overwrite=True to replace."
                )
            writer(self.iloc(i), target)
            written.append(target)
        return written

    def to_crs(
        self,
        to_epsg: int | str | Any = 3857,
        method: str = DEFAULT_RESAMPLING,
        maintain_alignment: bool = False,
        inplace: bool = False,
        *,
        compute: bool = True,
    ) -> DatasetCollection | None | Delayed:
        """Reproject every timestep to a target CRS.

        Args:
            to_epsg (int | str | pyproj.CRS):
                Target CRS in any form :meth:`pyproj.CRS.from_user_input`
                accepts — EPSG int (``3857``), authority string
                (``"EPSG:3857"``, ``"ESRI:54030"``), proj4 / WKT, or a
                :class:`pyproj.CRS`. CRSes without an EPSG code (orthographic,
                Robinson, Mollweide) are warped directly against the spatial
                reference. Default ``3857`` (WGS84 web mercator).
            method (str):
                Resampling method, case-insensitive. Default is "nearest neighbor".
                Allowed values: "nearest" (alias "nearest neighbor"),
                "bilinear", "cubic", "cubic_spline", "lanczos", "average",
                "mode", "max", "min", "med", "q1", "q3", "sum", and "rms"
                (the GDAL warp algorithms; "sum"/"rms" need GDAL >= 3.1/3.3).
                See https://gisgeography.com/raster-resampling/.
            maintain_alignment (bool):
                True to maintain the number of rows and columns of the
                raster the same after reprojection. Default is False.
            inplace (bool):
                If True, mutate this collection in place and return None.
                If False (default), return a new `DatasetCollection`.
            compute (bool):
                If True (default), reproject every timestep eagerly. If False, defer
                the whole reproject into one `dask.delayed.Delayed` that builds the
                reprojected `DatasetCollection` when computed — so a many-raster
                collection reprojects in a single graph (ARC-54). Keyword-only;
                cannot be combined with `inplace=True`. The deferred results are
                MEM-backed (in-memory GDAL warps) and so cannot be pickled to
                `dask.distributed` workers — compute it on the local / threaded
                scheduler.

        Returns:
            DatasetCollection | None | dask.delayed.Delayed: A new collection when
            `inplace=False`; `None` when `inplace=True`; a `Delayed` when
            `compute=False`.

            The result carries this collection's time axis when it still
            describes it -- one dataset out per dataset in, so the lengths
            normally match. Previously the result's `time` was always
            `None`, so anything branching on `collection.time is None`, or
            writing the result with `to_netcdf` / `to_zarr`, sees a time
            coordinate where it saw none before.

        Examples:
            - Reproject every timestep to EPSG:3857 and keep the result:

              ```python
              >>> reprojected = collection.to_crs(to_epsg=3857)  # doctest: +SKIP

              ```
            - Reproject in place:

              ```python
              >>> collection.to_crs(to_epsg=3857, inplace=True)  # doctest: +SKIP

              ```
        """
        epsg = _target_epsg(to_epsg)
        if epsg is not None:
            # Plan-once: build one Reprojector and reuse it across every timestep, so
            # a compute=False call defers the whole reproject into one dask graph
            # (ARC-54).
            op = Reprojector(epsg, method=method, maintain_alignment=maintain_alignment)

            def per_step(ds: Dataset, do_compute: bool) -> Any:
                return op(ds, compute=do_compute)
        else:
            # A target CRS with no EPSG code (orthographic / Robinson / …) cannot go
            # through Reprojector (int-EPSG only); reproject each timestep directly.
            per_step = _named_op(
                "spatial.to_crs",
                to_epsg,
                method=method,
                maintain_alignment=maintain_alignment,
            )

        return self._apply_operator(per_step, inplace=inplace, compute=compute)

    def crop(
        self,
        mask: gpd.GeoDataFrame | FeatureCollection | Dataset | None = None,
        inplace: bool = False,
        touch: bool = True,
        *,
        bbox: Bbox | list[float] | None = None,
        epsg: Any = None,
        all_touched: bool = False,
        compute: bool = True,
    ) -> DatasetCollection | None | Delayed:
        """Crop every timestep against `mask` or a `bbox`.

        Args:
            mask (GeoDataFrame | FeatureCollection | Dataset | None):
                A table of polygons, or a raster whose no-data cells are cut
                out. Mutually exclusive with `bbox`; exactly one of the two
                must be supplied. Polygons without a CRS are read in the CRS
                of the collection.
            inplace (bool):
                If True, mutate this collection in place and return None.
                If False (default), return a new `DatasetCollection`.
            touch (bool):
                What `False` leaves out. A cell is kept when the polygon
                holds its centre, and `False` also leaves out a cell that
                sticks out of the bounding box of the polygon. To keep the
                cells that the polygon only touches, pass
                `all_touched=True`. With a `bbox`, `True` keeps every cell
                that the box overlaps already. A raster mask takes no notice
                of it. Default is True.
            bbox (Bbox | list[float] | None, keyword-only):
                `(west, south, east, north)` quadruple in the CRS named by
                `epsg`. Every cell that the box overlaps is kept, as in the
                crop of one raster. Mutually exclusive with `mask`.
            epsg (Any, keyword-only):
                CRS for `bbox` — anything `geopandas` accepts. Defaults to
                the collection's own CRS.
            all_touched (bool, keyword-only):
                Keep every cell that the polygon touches, and not only those
                whose centre it holds. A `bbox` does so already. Default is
                False.
            compute: Whether to run the operation now. `True` (the default)
                applies it immediately. `False` returns a dask `Delayed`
                that produces the result when computed, so several
                operations can be chained and run once; it needs the
                `pyramids-lazy` backend.

        Returns:
            DatasetCollection | None | Delayed: A new collection when
            `inplace=False`; `None` when `inplace=True`; or a dask
            `Delayed` wrapping either of those when `compute=False`.

            The result carries this collection's time axis when it still
            describes it -- one dataset out per dataset in, so the lengths
            normally match. Previously the result's `time` was always
            `None`, so anything branching on `collection.time is None`, or
            writing the result with `to_netcdf` / `to_zarr`, sees a time
            coordinate where it saw none before.

        Raises:
            ValueError: Both `mask` and `bbox` are given, or `all_touched=True`
                is given with `touch=False` or with a raster `mask`. Also,
                `touch=False` with a polygon whose bounding box holds no
                whole cell.
            TypeError: Neither `mask` nor `bbox` is given.

        Examples:
            - Crop every timestep against another dataset used as a mask:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, DatasetCollection, GeoReference
              >>> mask = Dataset.from_array(
              ...     np.ones((10, 10), dtype="int16"),
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.05, epsg=4326),
              ... )
              >>> collection = DatasetCollection.from_dataset(mask, 3)
              >>> cropped = collection.crop(mask=mask)
              >>> cropped.time_length
              3

              ```

            - Crop every timestep using a `(W, S, E, N)` bbox tuple — the FC
              is built once and reused across timesteps:

              ```python
              >>> import os, tempfile
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, DatasetCollection
              >>> d = tempfile.mkdtemp()
              >>> paths = []
              >>> for t in range(2):
              ...     p = os.path.join(d, f"t{t}.tif")
              ...     _ = Dataset.from_array(
              ...         (np.arange(100, dtype="int16").reshape(10, 10) * (t + 1)),
              ...         geo_ref=GeoReference(
              ...             top_left_corner=(0, 0), cell_size=0.05, epsg=4326
              ...         ),
              ...         path=p,
              ...     ).close()
              ...     paths.append(p)
              >>> col = DatasetCollection.from_files(paths)
              >>> cropped = col.crop(bbox=(0.1, -0.2, 0.2, -0.1))
              >>> cropped.time_length
              2
              >>> cropped.base.shape
              (1, 2, 2)

              ```
        """
        if bbox is not None:
            if mask is not None:
                raise ValueError("crop accepts either `mask` or `bbox`, not both")
            crs = epsg if epsg is not None else self._base.epsg
            mask = FeatureCollection.from_bbox(bbox, epsg=crs)
        if mask is None:
            raise TypeError(
                "crop requires a `mask` or a `bbox` (west, south, east, north)"
            )
        check_all_touched(mask, touch, all_touched)
        # A box keeps every cell that it overlaps, as on one raster. `touch=False` asks for less.
        touched = all_touched or (bbox is not None and touch)
        return self._apply_operator(
            _named_op("spatial.crop", mask, touch=touch, all_touched=touched),
            inplace=inplace,
            compute=compute,
        )

    @stamps_history(
        lambda self, a, k: f"align(method={k.get('method', DEFAULT_RESAMPLING)!r})"
    )
    def align(
        self,
        alignment_src: Dataset,
        inplace: bool = False,
        *,
        method: str = DEFAULT_RESAMPLING,
        compute: bool = True,
    ) -> DatasetCollection | None | Delayed:
        """Align every timestep to `alignment_src`.

        Matches the coordinate system, the number of rows and columns,
        and the cell size of every timestep raster to `alignment_src`.

        Args:
            alignment_src (Dataset):
                Dataset to use as the spatial template (CRS, rows, columns).
            inplace (bool):
                If True, mutate this collection in place and return None.
                If False (default), return a new `DatasetCollection`.
            method (str):
                Resampling method applied to every timestep, case-insensitive. Default is "nearest neighbor",
                so existing behaviour is unchanged. Accepts the same algorithm names as
                :meth:`pyramids.dataset.engines.spatial._Spatial.align` / :meth:`pyramids.dataset.engines.spatial._Spatial.to_crs`. Keyword-only.
            compute (bool):
                If True (default), align every timestep eagerly. If False, defer the
                whole align into one `dask.delayed.Delayed` that builds the aligned
                `DatasetCollection` when computed (ARC-54). Keyword-only; cannot be
                combined with `inplace=True`. The deferred results are MEM-backed and
                cannot be pickled to `dask.distributed` workers — compute it on the
                local / threaded scheduler.

        Returns:
            DatasetCollection | None | dask.delayed.Delayed: A new collection when
            `inplace=False`; `None` when `inplace=True`; a `Delayed` when
            `compute=False`.

            The result carries this collection's time axis when it still
            describes it -- one dataset out per dataset in, so the lengths
            normally match. Previously the result's `time` was always
            `None`, so anything branching on `collection.time is None`, or
            writing the result with `to_netcdf` / `to_zarr`, sees a time
            coordinate where it saw none before.

        Raises:
            TypeError: `alignment_src` is not a `Dataset`, or `method` is not a string.
            ValueError: `method` is not one of the supported interpolation methods, or
                `compute=False` is combined with `inplace=True`.

        Examples:
            - Align every timestep to a DEM template:

              ```python
              >>> aligned = collection.align(dem_dataset)  # doctest: +SKIP

              ```

            - Align with bilinear resampling instead of nearest neighbor:

              ```python
              >>> aligned = collection.align(dem_dataset, method="bilinear")  # doctest: +SKIP

              ```
        """
        if not isinstance(alignment_src, Dataset):
            raise TypeError("alignment_src input should be a Dataset object")
        # Validate the method here so an invalid name fails fast at call time,
        # matching `Dataset.spatial.align` and the `Raises:` contract above — regardless of
        # `compute` (the deferred graph would otherwise only raise at `.compute()`)
        # or timestep count (an empty collection never runs a per-step align).
        resolve_resampling(method)
        if alignment_src.epsg is not None:
            # Plan-once: one Aligner reused across every timestep (ARC-54).
            op = Aligner(alignment_src, method=method)

            def per_step(ds: Dataset, do_compute: bool) -> Any:
                return op(ds, compute=do_compute)
        else:
            # A reference with no EPSG code can't go through Aligner; align directly.
            per_step = _named_op("spatial.align", alignment_src, method=method)

        return self._apply_operator(per_step, inplace=inplace, compute=compute)

    def _finalize_per_timestep_result(
        self,
        new_datasets: list[Dataset],
        *,
        inplace: bool,
    ) -> DatasetCollection | None:
        """Wire a list of new per-timestep Datasets into a collection.

        Centralises the inplace / non-inplace contract used by
        :meth:`to_crs`, :meth:`crop`, and :meth:`align` so the three
        share a single decision point.

        Args:
            new_datasets: One ``Dataset`` per timestep — the output of
                the per-timestep op.
            inplace: When True, replace this collection's handles in
                place (and rebind ``_base`` to the first new handle).
                When False, return a new collection wrapping the list.
        """
        if inplace:
            self._datasets = new_datasets
            self._base = new_datasets[0]
            self._files = None  # In-memory results no longer correspond to disk paths.
            return None
        return DatasetCollection._wrap_datasets(
            new_datasets, **self._derived_kwargs(len(new_datasets))
        )

    def _derived_kwargs(self, length: int) -> dict[str, Any]:
        """Collection metadata that survives a per-timestep operation.

        Only the time axis, and only when it still describes the result. A
        per-timestep op returns one dataset per input, so the lengths normally
        match -- but the guard matters, because a stale `_time` (one that no
        longer matches the handle count) would otherwise be stamped onto the
        new collection and make the mismatch harder to find.

        Deliberately narrow: `gdal_env`, `open_options` and `meta` are not
        carried. Each has its own staleness question, and answering them here
        would widen a structural change into a behavioural one.

        Args:
            length: Number of datasets in the result.

        Returns:
            dict[str, Any]: Keyword arguments for :meth:`_wrap_datasets`.
        """
        time = self._time
        return {
            "time": list(time) if (time is not None and len(time) == length) else None
        }

    @staticmethod
    def _wrap_datasets(
        datasets: list[Dataset], *, time: list | None = None
    ) -> DatasetCollection:
        """Wrap per-timestep Datasets into a collection.

        Shared by the eager arm of :meth:`_finalize_per_timestep_result` and the
        deferred arm of :meth:`_apply_operator`, which built the identical
        collection separately. A staticmethod referenced by qualified name so
        the ``compute=False`` :func:`dask.delayed` can pickle it.

        Args:
            datasets: One `Dataset` per timestep.
            time: Time axis to carry onto the result, when it still describes it.

        Returns:
            DatasetCollection: A collection over `datasets`.

        Notes:
            The timesteps are reconciled onto one sentinel first -- see
            :func:`_agree_on_one_sentinel`. Steps that declare a no-data value
            inherit it and agree already, so this costs nothing for them.
            `to_crs`, `align` and `crop` derive a fill for a step that declares
            none, against its own values, so they can produce a stack that
            disagrees.
        """
        _agree_on_one_sentinel(datasets)
        collection = DatasetCollection(
            datasets[0], time_length=len(datasets), datasets=datasets
        )
        if time is not None:
            # Assigned past the public `time` setter, which would re-validate
            # the length. `_derived_kwargs` has already done that -- it is the
            # only producer of this argument, and it passes `None` rather than
            # a mismatched axis. Going through the setter here would re-run
            # the same check on every wrap for no new information; if a second
            # producer ever appears, it must make the same guarantee or this
            # should become `collection.time = time`.
            collection._time = time
        return collection

    def _apply_operator(
        self, per_step: Any, *, inplace: bool, compute: bool
    ) -> DatasetCollection | None | Delayed:
        """Apply a per-timestep reproject/align op, eagerly or as a deferred graph.

        ``per_step(ds, compute)`` returns a :class:`~pyramids.dataset.Dataset` when
        ``compute`` is ``True`` and a :class:`dask.delayed.Delayed` when ``False``.
        Eager results are finalised into a collection (respecting ``inplace``); the
        deferred path returns a ``Delayed`` that builds the whole reprojected /
        aligned collection when computed — so a 365-raster reproject is assembled into
        one dask graph and computed once (ARC-54).

        Raises:
            ValueError: ``compute=False`` combined with ``inplace=True``.
            OptionalPackageDoesNotExist: ``compute=False`` with no pyramids-lazy backend
                installed to defer the work.
            ImportError: ``compute=False`` with the backend installed but its ``dask``
                dependency missing.
        """
        if compute:
            new_datasets = [per_step(ds, True) for ds in self.datasets]
            return self._finalize_per_timestep_result(new_datasets, inplace=inplace)
        if inplace:
            raise ValueError("compute=False cannot be combined with inplace=True.")
        # Resolved before the loop, so a missing backend fails once and uniformly
        # rather than from inside whichever per-timestep arm ran first.
        delayed = require_backend_method(
            "delayed", "DatasetCollection operations (compute=False)"
        )
        delayeds = [per_step(ds, False) for ds in self.datasets]
        derived = self._derived_kwargs(len(delayeds))
        return cast(
            "Delayed",
            delayed(DatasetCollection._wrap_datasets, delayeds, **derived),
        )

    def merge(
        self,
        dst: str | Path,
        no_data_value: Any = INHERIT_NO_DATA,
        init: float | int | str = "nan",
        n: float | int | str = "nan",
        method: str = "last",
        *,
        bbox: Sequence[float] | None = None,
        bbox_crs: int | str | None = None,
    ) -> None:
        """Merge this collection's timesteps into one raster.

        File-backed collections merge their on-disk paths directly.
        In-memory collections (legacy `DatasetCollection(src,
        time_length=N)` constructions, anything produced by
        `crop(inplace=False)` / `apply()` / `to_crs(inplace=False)` /
        `align(inplace=False)`) are first staged through a temp
        directory, merged, and the staging directory is removed
        before the call returns.

        Args:
            dst (str | Path):
                Path to the output raster.
            no_data_value (float | int | str | None):
                Nodata marker stamped on the output bands. Omitted means
                inherit it from the timesteps, exactly as
                :func:`~pyramids.dataset.merge.merge_rasters` does -- this
                method is a thin wrapper over it, so the two must not disagree
                about what an omitted argument means (#1086). The first
                timestep that declares a value wins, and a disagreement warns.
                When none declares one, what happens turns on the timesteps'
                footprints: a collection whose timesteps share one grid covers
                every pixel of it, so there is nothing for a marker to mark and
                an integer mosaic is written declaring nothing (measured). A
                floating one still declares ``NaN``, as do ``method="min"``,
                ``"max"`` and ``"sum"``, which write Float64. Only timesteps
                that leave a gap between them earn a chosen sentinel. Pass a
                value to override all of that, or ``None`` for no marker at all.
                Whichever marker is settled on also fills the pixels no timestep
                covers, so `init` keeps them only when you name it yourself.
            init (float | int | str):
                Pre-initialize the output image bands with these
                values. However, it is not marked as the nodata
                value in the output file. If only one value is
                given, the same value is used in all the bands.
            n (float | int | str):
                Ignore pixels from files being merged in with this
                pixel value.
            method (str):
                Overlap-resolution rule passed to
                :func:`~pyramids.dataset.merge.merge_rasters`: one of
                ``"first"``, ``"last"`` (default), ``"min"``, ``"max"``,
                ``"sum"``, ``"count"`` or ``"mean"``. ``"first"``/``"last"``
                are z-order composites (the first / last timestep covering a
                pixel wins); the rest reduce across every timestep overlapping
                the pixel, ignoring no-data -- ``"count"`` reporting how many
                timesteps contributed a valid value and ``"mean"`` dividing the
                total by that same count.
            bbox (Sequence[float] | None):
                Optional ``(west, south, east, north)`` window, forwarded to
                :func:`~pyramids.dataset.merge.merge_rasters`. ``None`` (default)
                merges the full extent.

                For a **file-backed** collection this restricts what is read rather
                than cropping afterwards, which is what makes a small area of
                interest cheap to pull from remote timesteps. For an **in-memory**
                collection it only narrows the output: every timestep is staged to
                disk at full extent before the merge runs, so nothing is saved on
                the read.
            bbox_crs (int | str | None):
                CRS of ``bbox``; ``None`` (default) means it is already in the
                mosaic's CRS.

        Returns:
            None

        Raises:
            TypeError: ``bbox`` is not four numbers.
            ValueError: ``bbox`` is malformed, does not overlap the mosaic, or
                cannot be projected into the mosaic's CRS. Validation happens
                before any I/O.
        """
        if self._files:
            merge_rasters(
                self._files,
                dst,
                no_data_value=no_data_value,
                init=init,
                n=n,
                method=method,
                bbox=bbox,
                bbox_crs=bbox_crs,
            )
            return
        # In-memory collection (legacy `DatasetCollection(src,
        # time_length=N)` or anything returned by
        # `crop(inplace=False)` / `apply()` / `to_crs(inplace=False)` /
        # `align(inplace=False)`). Stage each timestep through a
        # tempfile, merge the temp paths, then drop the staging
        # directory. The tempfile pass is unavoidable: gdal_merge /
        # BuildVRT both take on-disk paths.
        with tempfile.TemporaryDirectory(prefix="pyramids-merge-") as staging:
            staging_path = Path(staging)
            self.to_file(staging_path, driver="geotiff")
            staged_files = sorted(staging_path.glob(_DEFAULT_GLOB))
            merge_rasters(
                [str(p) for p in staged_files],
                dst,
                no_data_value=no_data_value,
                init=init,
                n=n,
                method=method,
                bbox=bbox,
                bbox_crs=bbox_crs,
            )

    @stamps_history(
        lambda self, a, k: (
            f"apply(ufunc={getattr(a[0], '__name__', repr(a[0])) if a else '?'})"
        )
    )
    def apply(
        self, ufunc: Callable, *, inplace: bool = False, compute: bool = True
    ) -> DatasetCollection | None | Delayed:
        """Apply a function to every timestep raster.

        Each timestep `Dataset.analysis.apply(ufunc)` runs over the
        in-domain cells of its band; the result is a new
        `Dataset`. The list of new `Datasets` is wrapped in a
        new collection (out-of-place) or replaces this collection's
        handles (inplace).

        Out-of-place is the default — the previous in-place
        signature mutated a shared numpy cube; with the
        `Dataset`-list backing there is no shared cube to mutate
        and per-timestep ops always produce a new `Dataset`.

        Args:
            ufunc (Callable):
                Callable universal function (builtin or user defined). See
                https://numpy.org/doc/stable/reference/ufuncs.html
                To create a ufunc from a normal function: https://numpy.org/doc/stable/reference/generated/numpy.frompyfunc.html
            inplace (bool):
                When True, replace this collection's per-timestep
                `Dataset` handles with the new outputs and return
                `None`. When False (default), return a new
                `DatasetCollection` wrapping the new outputs.

            compute: Whether to run the operation now. `True` (the default)
                applies it immediately. `False` returns a dask `Delayed`
                that produces the result when computed, so several
                operations can be chained and run once; it needs the
                `pyramids-lazy` backend.

        Returns:
            DatasetCollection | None | Delayed: A new collection when
            `inplace=False`; `None` when `inplace=True`; or a dask
            `Delayed` wrapping either of those when `compute=False`.

            The result carries this collection's time axis when it still
            describes it -- one dataset out per dataset in, so the lengths
            normally match. Previously the result's `time` was always
            `None`, so anything branching on `collection.time is None`, or
            writing the result with `to_netcdf` / `to_zarr`, sees a time
            coordinate where it saw none before.

        Examples:
            - Apply a simple modulo operation to each value:

              ```python
              >>> def func(val):
              ...    return val % 2
              >>> ufunc = np.frompyfunc(func, 1, 1)
              >>> result = collection.apply(ufunc)  # doctest: +SKIP

              ```
        """
        if not callable(ufunc):
            raise TypeError("The Second argument should be a function")
        return self._apply_operator(
            _named_op("analysis.apply", ufunc), inplace=inplace, compute=compute
        )

    def clip(
        self,
        min: Any = None,
        max: Any = None,
        *,
        inplace: bool = False,
        compute: bool = True,
        bound_names: tuple[str, str] = ("min", "max"),
    ) -> DatasetCollection | None | Delayed:
        """Bound every timestep's values to `[min, max]`; a gap stays a gap.

        Each timestep runs the per-raster `analysis.clip`, so the gap handling and the
        bound validation are the raster ones rather than a second implementation: the
        no-data cells are left out of the clamping and re-marked afterwards. Clamping
        through `analysis.apply` with a ufunc does not do that -- it hands the raw band
        over, so a declared `-9999` is lifted to `min` and a gap becomes a measurement
        (#1851).

        `clip` clamps values and `spatial.crop` subsets geometry, the same rule the rest
        of the package follows.

        Args:
            min: The lower bound, or `None` for none. Named as xarray names it.
            max: The upper bound, or `None` for none.
            inplace: Replace this collection's rasters instead of returning a new
                collection. Default is False.
            compute: Evaluate now. `False` returns a `dask` `Delayed`. Default is True.
            bound_names: The `(lower, upper)` names the bounds are given in the error
                messages, defaulting to `("min", "max")`; a CLI caller passes
                `("--lower", "--upper")`.

        Returns:
            DatasetCollection | None | Delayed: A new collection, `None` when `inplace`,
            or a `Delayed` when `compute=False`.

        Raises:
            ValueError: Neither bound is given, `min` is above `max`, or a bound is NaN.
            TypeError: A bound is not a real number.

        Examples:
            - Clamp a stack into `[2, 6]`:
                ```python
                >>> clamped = collection.clip(2, 6)  # doctest: +SKIP

                ```
        """
        return self._apply_operator(
            _named_op("analysis.clip", min, max, bound_names=bound_names),
            inplace=inplace,
            compute=compute,
        )


# CF `history` provenance (#1706): stamp every data-transforming cube op that returns a
# `DatasetCollection`, so a processing chain records itself and `to_netcdf` writes the log.
# `align` / `apply` carry richer labels via inline `@stamps_history(...)` decorators on their
# definitions; the rest record their method name. Pure structural / metadata ops
# (`rename_*`, `set_global_attribute`, ...) and constructors (`from_*`) are intentionally
# excluded — CF `history` is a data-processing log, and a relabel must round-trip verbatim.
for _cf_history_op in (
    "anomaly",
    "bfill",
    "clip",
    "crop",
    "cumprod",
    "cumsum",
    "cumulative_integrate",
    "diff",
    "differentiate",
    "dropna",
    "ffill",
    "interp",
    "interp_like",
    "interpolate_na",
    "pad",
    "rank",
    "rolling",
    "rolling_exp",
    "shift",
    "to_crs",
):
    setattr(
        DatasetCollection,
        _cf_history_op,
        stamps_history()(getattr(DatasetCollection, _cf_history_op)),
    )
del _cf_history_op
