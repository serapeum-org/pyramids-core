"""The operations along a band dimension, against expectations frozen into this repo.

These were computed by calling xarray on the exported variable. #1798 removed that: each
expectation is stated here and was checked against xarray's answer before the call was deleted.

The fixture's positional encoding (see `_frozen`) is what makes that compact. Along `time` the
values are `1000*t + c` for a constant plane `c`, so:

- an order statistic of a window is `1000*<that statistic of the window's POSITIONS> + c`, and
  `_windows` states which positions each output step covers -- which is rolling's edge contract,
  not a restatement of its values;
- `std` and `var` drop the plane entirely, being shift-invariant;
- a `sum` carries the plane once per member, and a `prod` multiplies the members out;
- a first difference is the place value itself, `1000.0`, and any higher order is `0.0`;
- `cumsum` at step `i` is `1000*i*(i+1)/2 + (i+1)*c`;
- the ramp is monotone, so `argmin`/`argmax` are the first and last positions everywhere.

Gap behaviour cannot come from that encoding -- the main fixture has none -- so it is compared on
a `(time=5, x=4)` store built for it, small enough to carry its expectations as literal tables
(`GAP_ROLLING` and friends), captured from xarray once.

Deliberate differences, pinned rather than hidden. Those that used to be demonstrated by calling
xarray are now stated as literals, which is the same claim without the dependency:

- A rebuilt container names its spatial axes `y` / `x`, where the source says `lat` / `lon`; the
  names are mapped back here and the coordinate values under them compared.
- `rolling(..., how="count")` marks a window with fewer valid cells than `min_periods` `-1`, its
  declared no-data value, rather than NaN: a count is `int64` here.
- `argmin` / `argmax` answer `-1` for a slice with no valid cell, where an unmasked
  implementation raises `ValueError: All-NaN slice encountered`; `idxmin` / `idxmax` answer NaN.
- `cumsum` is no-data before a column's first valid cell, not `0.0`: a running total of nothing
  is not zero.
- `diff(n=2, label="lower")` labels every order as asked, so it holds the leading stamps and
  equals differencing twice with `label="lower"`. That is the contract; a library that forwarded
  `label` to the first difference only would label them differently, and #1793 is what happens
  when a test asserts the other library's choice instead of ours.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
from pyramids.netcdf.engines.interop import _public_spatial_names
from tests.netcdf.parity import _frozen
from tests.netcdf.parity._catalogue import open_fixture
from tests.netcdf.parity._harness import ParityView, assert_parity, from_pyramids

pytestmark = pytest.mark.core

FIXTURE = _frozen.FIXTURE
VARIABLE = _frozen.VARIABLE

#: Each band dimension's place value in the encoding, its axis coordinates, and its axis number.
_PLACE = {"time": _frozen.TIME_PLACE, "pressure_level": _frozen.LEVEL_PLACE}
_AXIS = {"time": _frozen.TIME_OFFSETS, "pressure_level": _frozen.LEVELS}
_AXIS_INDEX = {"time": 0, "pressure_level": 1}


@pytest.fixture(scope="module")
def container():
    """The synthetic `(time=4, pressure_level=3, lat=5, lon=6)` store, opened once."""
    return open_fixture(FIXTURE)


def _pyramids_side(result, variable: str = VARIABLE) -> ParityView:
    """The pyramids side of a result container, its spatial axes named as the source's.

    Args:
        result: The container the operation returned.
        variable: The variable to compare.

    Returns:
        ParityView: The pyramids side, read under the axis names the result carries.
    """
    cube = result.get_variable(variable)
    band_dims = tuple(cube._band_dim_names)
    # The result carries the source's own spatial names since #1180; relabelling `y` / `x`
    # here was covering for the rebuild renaming them.
    row, column = _public_spatial_names(cube)
    return from_pyramids(
        result,
        variable,
        dims_override=(*band_dims, row, column),
        coords_override={
            row: result.get_dimension_values(row),
            column: result.get_dimension_values(column),
        },
    )


def _expected_side(
    values: np.ndarray,
    labels: dict[str, np.ndarray] | None = None,
    dtype: np.dtype | None = None,
    dims: tuple[str, ...] = _frozen.DIMS,
) -> ParityView:
    """Wrap a frozen expectation as the non-pyramids side of a comparison.

    Args:
        values: The expected array, north-up and float64.
        labels: Band-axis coordinates that differ from the fixture's, keyed by dimension --
            which is how a shortening operation (`diff`) states its surviving stamps.
        dtype: The dtype to record; float64 when omitted.
        dims: The dimension names of `values`; the full `DIMS` unless the operation collapsed
            one, as `arg*` / `idx*` and a band-dimension `weighted` do.

    Returns:
        ParityView: The expected side, with `gaps` taken from the NaNs in `values`.
    """
    values = np.asarray(values, dtype=np.float64)
    available = {
        "time": np.asarray(_frozen.TIME_OFFSETS),
        "pressure_level": np.asarray(_frozen.LEVELS),
        "lat": np.asarray(_frozen.LAT_NORTH_UP),
        "lon": np.asarray(_frozen.LON),
    }
    available.update({name: np.asarray(v) for name, v in (labels or {}).items()})
    return ParityView(
        values=values,
        gaps=np.isnan(values),
        dims=tuple(dims),
        coords={name: available[name] for name in dims},
        dtype=np.dtype(dtype if dtype is not None else np.float64),
    )


def _collapsed(dim: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """The dims and shape left after an operation collapses `dim`.

    Args:
        dim: The band dimension the operation searched or reduced away.

    Returns:
        tuple: The surviving dimension names and the matching shape.
    """
    pairs = [
        (name, size)
        for name, size in zip(_frozen.DIMS, _frozen.cube().shape)
        if name != dim
    ]
    return tuple(name for name, _ in pairs), tuple(size for _, size in pairs)


def _constant_plane(dim: str) -> np.ndarray:
    """The cube with `dim`'s contribution removed, i.e. its slice at position 0.

    Args:
        dim: The band dimension an operation runs along.

    Returns:
        np.ndarray: The constant every step of `dim` is offset from.
    """
    return _frozen.cube()[0] if dim == "time" else _frozen.cube()[:, 0]


def _windows(
    size: int, window: int, center: bool, min_periods: int | None
) -> list[list[int] | None]:
    """The axis positions each rolling output step covers, or `None` where it is too short.

    This is rolling's edge contract written out: a trailing window ends at the current step, a
    centred one of width `w` reaches `(w - 1) // 2` forward -- so an even centred window looks
    one step further back than forward -- and a step is empty unless it holds `min_periods`
    members, which defaults to the whole window. Verified against xarray for all sixteen
    `(window, center, min_periods)` combinations before it replaced the call (#1798).

    Args:
        size: Length of the axis.
        window: Steps per window.
        center: Whether windows are centred.
        min_periods: Members a window needs, or `None` for a whole window.

    Returns:
        list[list[int] | None]: One entry per output step.
    """
    required = window if min_periods is None else min_periods
    forward = (window - 1) // 2 if center else 0
    steps: list[list[int] | None] = []
    for position in range(size):
        stop = position + forward + 1
        members = list(range(max(stop - window, 0), min(stop, size)))
        steps.append(members if len(members) >= required else None)
    return steps


def _window_statistic(positions: np.ndarray, how: str, plane: np.ndarray, place: float):
    """One window's expected values, from the statistic of its positions.

    Args:
        positions: The axis positions the window covers.
        how: The statistic.
        plane: The constant the axis's steps are offset from.
        place: The axis's place value in the encoding.

    Returns:
        np.ndarray: The window's expected plane.

    Raises:
        AssertionError: If `how` is not a statistic this fixture freezes.
    """
    if how == "count":
        result = np.full(plane.shape, float(len(positions)))
    elif how == "sum":
        result = place * positions.sum() + len(positions) * plane
    elif how in {"std", "var"}:
        # Shift-invariant, so the plane cancels; `var` scales by the square.
        statistic = np.std(positions) if how == "std" else np.var(positions)
        scale = place if how == "std" else place**2
        result = np.full(plane.shape, scale * float(statistic))
    elif how == "prod":
        result = np.ones(plane.shape)
        for position in positions:
            result = result * (place * position + plane)
    elif how in {"mean", "min", "max", "median"}:
        result = place * float(getattr(np, how)(positions)) + plane
    else:  # pragma: no cover - a new statistic must state its expectation here
        raise AssertionError(f"no frozen expectation for rolling statistic {how!r}")
    return result


def _rolled(
    dim: str, window: int, center: bool, min_periods: int | None, how: str
) -> np.ndarray:
    """The expected result of rolling `dim`.

    Args:
        dim: The band dimension to roll.
        window: Steps per window.
        center: Whether windows are centred.
        min_periods: Members a window needs.
        how: The statistic.

    Returns:
        np.ndarray: The expected array, shaped like the cube.
    """
    plane = _constant_plane(dim)
    place = _PLACE[dim]
    empty = np.full(plane.shape, np.nan)
    steps = [
        empty
        if members is None
        else _window_statistic(np.asarray(members, dtype=np.float64), how, plane, place)
        for members in _windows(len(_AXIS[dim]), window, center, min_periods)
    ]
    return np.stack(steps, axis=_AXIS_INDEX[dim])


def _shifted(periods: int, fill: float) -> np.ndarray:
    """The expected result of shifting `time` by `periods`.

    Args:
        periods: Steps to move; positive moves later, negative earlier.
        fill: What the vacated steps hold.

    Returns:
        np.ndarray: The expected array, shaped like the cube.

    Test scenario:
        A distance at or past the axis length vacates every step, which is why the slice bounds
        are clamped rather than assumed to overlap.
    """
    cube = _frozen.cube()
    expected = np.full_like(cube, fill)
    kept = len(cube) - abs(periods)
    if kept > 0:
        if periods > 0:
            expected[periods:] = cube[:kept]
        elif periods < 0:
            expected[:kept] = cube[-periods:]
        else:
            expected = cube.copy()
    return expected


NAN = np.nan

#: `(time=5, x=4)`: an all-gap column, one with a gap, one with a gap and a zero, one with none.
GAPPED_COLUMNS = np.array(
    [
        [NAN, 1.0, 3.0, 2.0],
        [NAN, NAN, 0.0, 4.0],
        [NAN, 5.0, 6.0, 8.0],
        [NAN, 2.0, NAN, 1.0],
        [NAN, 7.0, 9.0, 3.0],
    ]
)
GAP_TIME_VALUES = [0.0, 6.0, 12.0, 18.0, 24.0]


@pytest.fixture(scope="module")
def gapped():
    """A one-row `(time=5, x=4)` store with gaps: an all-gap column, one gap, and none."""
    return NetCDFBase.from_array(
        GAPPED_COLUMNS.reshape(5, 1, 4),
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
        variable_name="v",
        no_data_value=NAN,
        dims=ExtraDimensions(name="time", values=GAP_TIME_VALUES),
    )


#: Rolling `GAPPED_COLUMNS` over trailing windows of three, per `(how, min_periods)`. Captured
#: from xarray once and frozen (#1798). `min_periods=None` is the strict form -- a window with
#: any gap is empty -- so its tables are the sparsest, and that contrast is the point of keeping
#: all three.
GAP_ROLLING = {
    ("mean", None): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 3.0, 4.666666666666667),
        (NAN, NAN, NAN, 4.333333333333333),
        (NAN, 4.666666666666667, NAN, 4.0),
    ),
    ("mean", 1): (
        (NAN, 1.0, 3.0, 2.0),
        (NAN, 1.0, 1.5, 3.0),
        (NAN, 3.0, 3.0, 4.666666666666667),
        (NAN, 3.5, 3.0, 4.333333333333333),
        (NAN, 4.666666666666667, 7.5, 4.0),
    ),
    ("mean", 2): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 1.5, 3.0),
        (NAN, 3.0, 3.0, 4.666666666666667),
        (NAN, 3.5, 3.0, 4.333333333333333),
        (NAN, 4.666666666666667, 7.5, 4.0),
    ),
    ("sum", None): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 9.0, 14.0),
        (NAN, NAN, NAN, 13.0),
        (NAN, 14.0, NAN, 12.0),
    ),
    ("sum", 1): (
        (NAN, 1.0, 3.0, 2.0),
        (NAN, 1.0, 3.0, 6.0),
        (NAN, 6.0, 9.0, 14.0),
        (NAN, 7.0, 6.0, 13.0),
        (NAN, 14.0, 15.0, 12.0),
    ),
    ("sum", 2): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 3.0, 6.0),
        (NAN, 6.0, 9.0, 14.0),
        (NAN, 7.0, 6.0, 13.0),
        (NAN, 14.0, 15.0, 12.0),
    ),
    ("min", None): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 0.0, 2.0),
        (NAN, NAN, NAN, 1.0),
        (NAN, 2.0, NAN, 1.0),
    ),
    ("min", 1): (
        (NAN, 1.0, 3.0, 2.0),
        (NAN, 1.0, 0.0, 2.0),
        (NAN, 1.0, 0.0, 2.0),
        (NAN, 2.0, 0.0, 1.0),
        (NAN, 2.0, 6.0, 1.0),
    ),
    ("min", 2): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 0.0, 2.0),
        (NAN, 1.0, 0.0, 2.0),
        (NAN, 2.0, 0.0, 1.0),
        (NAN, 2.0, 6.0, 1.0),
    ),
    ("max", None): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 6.0, 8.0),
        (NAN, NAN, NAN, 8.0),
        (NAN, 7.0, NAN, 8.0),
    ),
    ("max", 1): (
        (NAN, 1.0, 3.0, 2.0),
        (NAN, 1.0, 3.0, 4.0),
        (NAN, 5.0, 6.0, 8.0),
        (NAN, 5.0, 6.0, 8.0),
        (NAN, 7.0, 9.0, 8.0),
    ),
    ("max", 2): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 3.0, 4.0),
        (NAN, 5.0, 6.0, 8.0),
        (NAN, 5.0, 6.0, 8.0),
        (NAN, 7.0, 9.0, 8.0),
    ),
    ("std", None): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 2.449489742783178, 2.494438257849294),
        (NAN, NAN, NAN, 2.8674417556808756),
        (NAN, 2.0548046676563256, NAN, 2.943920288775949),
    ),
    ("std", 1): (
        (NAN, 0.0, 0.0, 0.0),
        (NAN, 0.0, 1.5, 1.0),
        (NAN, 2.0, 2.449489742783178, 2.494438257849294),
        (NAN, 1.5, 3.0, 2.8674417556808756),
        (NAN, 2.0548046676563256, 1.5, 2.943920288775949),
    ),
    ("std", 2): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 1.5, 1.0),
        (NAN, 2.0, 2.449489742783178, 2.494438257849294),
        (NAN, 1.5, 3.0, 2.8674417556808756),
        (NAN, 2.0548046676563256, 1.5, 2.943920288775949),
    ),
    ("var", None): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 6.0, 6.222222222222221),
        (NAN, NAN, NAN, 8.222222222222221),
        (NAN, 4.222222222222222, NAN, 8.666666666666666),
    ),
    ("var", 1): (
        (NAN, 0.0, 0.0, 0.0),
        (NAN, 0.0, 2.25, 1.0),
        (NAN, 4.0, 6.0, 6.222222222222221),
        (NAN, 2.25, 9.0, 8.222222222222221),
        (NAN, 4.222222222222222, 2.25, 8.666666666666666),
    ),
    ("var", 2): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 2.25, 1.0),
        (NAN, 4.0, 6.0, 6.222222222222221),
        (NAN, 2.25, 9.0, 8.222222222222221),
        (NAN, 4.222222222222222, 2.25, 8.666666666666666),
    ),
    ("median", None): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 3.0, 4.0),
        (NAN, NAN, NAN, 4.0),
        (NAN, 5.0, NAN, 3.0),
    ),
    ("median", 1): (
        (NAN, 1.0, 3.0, 2.0),
        (NAN, 1.0, 1.5, 3.0),
        (NAN, 3.0, 3.0, 4.0),
        (NAN, 3.5, 3.0, 4.0),
        (NAN, 5.0, 7.5, 3.0),
    ),
    ("median", 2): (
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, 1.5, 3.0),
        (NAN, 3.0, 3.0, 4.0),
        (NAN, 3.5, 3.0, 4.0),
        (NAN, 5.0, 7.5, 3.0),
    ),
}

#: `count` over the same windows with `min_periods=2`. NaN marks a step with too few members --
#: where pyramids answers its no-data `-1`, which is the pinned difference below.
GAP_ROLLING_COUNT = (
    (NAN, NAN, NAN, NAN),
    (NAN, NAN, 2.0, 2.0),
    (NAN, 2.0, 3.0, 3.0),
    (NAN, 2.0, 2.0, 3.0),
    (NAN, 3.0, 2.0, 3.0),
)

#: `diff` over the gapped columns: a difference touching a gap is a gap.
GAP_DIFF = {
    1: (
        (NAN, NAN, -3.0, 2.0),
        (NAN, NAN, 6.0, 4.0),
        (NAN, -3.0, NAN, -7.0),
        (NAN, 5.0, NAN, 2.0),
    ),
    2: ((NAN, NAN, 9.0, 2.0), (NAN, NAN, NAN, -11.0), (NAN, 8.0, NAN, 9.0)),
}

#: `shift`: the gaps move with the values they belong to, and the vacated steps are gaps.
GAP_SHIFT = {
    1: (
        (NAN, NAN, NAN, NAN),
        (NAN, 1.0, 3.0, 2.0),
        (NAN, NAN, 0.0, 4.0),
        (NAN, 5.0, 6.0, 8.0),
        (NAN, 2.0, NAN, 1.0),
    ),
    -2: (
        (NAN, 5.0, 6.0, 8.0),
        (NAN, 2.0, NAN, 1.0),
        (NAN, 7.0, 9.0, 3.0),
        (NAN, NAN, NAN, NAN),
        (NAN, NAN, NAN, NAN),
    ),
}

#: `cumsum` as an unmasked implementation reports it: `0.0` before a column's first valid cell,
#: and `0.0` throughout the all-gap column. pyramids answers no-data in exactly those places,
#: which is what `test_cumsum_is_a_gap_before_the_first_value` asserts against this table.
GAP_CUMSUM_UNMASKED = (
    (0.0, 1.0, 3.0, 2.0),
    (0.0, 1.0, 3.0, 6.0),
    (0.0, 6.0, 9.0, 14.0),
    (0.0, 8.0, 9.0, 15.0),
    (0.0, 15.0, 18.0, 18.0),
)

#: `idx*` over the gapped columns: the time coordinate at the extremum, NaN for the empty column.
GAP_IDXMIN = (NAN, 0.0, 6.0, 18.0)
GAP_IDXMAX = (NAN, 24.0, 24.0, 12.0)
#: `arg*` for the three columns that hold data; the all-gap column's `-1` is asserted separately.
GAP_ARGMIN_WITH_DATA = (0, 1, 3)
GAP_ARGMAX_WITH_DATA = (4, 4, 2)


def _columns(values) -> np.ndarray:
    """A result's `(time, x)` values as float64.

    Args:
        values: The pyramids values of shape `(time, 1, x)`.

    Returns:
        np.ndarray: The `(time, x)` values.
    """
    return np.asarray(values, dtype=np.float64)[:, 0, :]


class TestRolling:
    """`rolling` matches the frozen window expectations, edges included."""

    @pytest.mark.parametrize("window", [1, 2, 3, 4])
    @pytest.mark.parametrize("center", [False, True])
    @pytest.mark.parametrize("min_periods", [None, 1])
    def test_mean_over_every_window(self, container, window, center, min_periods):
        """The mean for windows 1-4 on the four-step `time` axis, both alignments.

        Args:
            container: The opened store.
            window: Steps per window.
            center: Whether windows are centred.
            min_periods: Valid cells a window needs, or `None` for a whole window.

        Test scenario:
            The edges are where rolling implementations diverge: the default `min_periods`
            makes them no-data, `min_periods=1` makes them a mean over the cut window, and an
            even centred window reaches one step further back than forward. `_windows` states
            which positions each step covers, and all sixteen combinations were checked against
            xarray before that replaced the call.
        """
        result = container.rolling(
            "time", window, center=center, min_periods=min_periods
        )
        expected = _rolled("time", window, center, min_periods, "mean")
        assert_parity(
            _pyramids_side(result), _expected_side(expected), dtype=np.float64
        )

    @pytest.mark.parametrize(
        "how", ["sum", "min", "max", "std", "var", "median", "prod"]
    )
    def test_every_statistic(self, container, how):
        """Each statistic over centred windows of three with `min_periods=2`.

        Args:
            container: The opened store.
            how: The statistic.

        Test scenario:
            `std` and `var` are the interesting ones: the plane cancels out of them, so their
            expectation is a constant per window and a wrong window would show as a wrong
            constant rather than a wrong offset.
        """
        result = container.rolling("time", 3, how=how, center=True, min_periods=2)
        expected = _rolled("time", 3, True, 2, how)
        assert_parity(
            _pyramids_side(result), _expected_side(expected), dtype=np.float64
        )

    def test_the_inner_dimension(self, container):
        """Rolling `pressure_level`, the inner band dimension, where a wrong layout would show.

        Args:
            container: The opened store.
        """
        result = container.rolling("pressure_level", 2, min_periods=1)
        expected = _rolled("pressure_level", 2, False, 1, "mean")
        assert_parity(
            _pyramids_side(result), _expected_side(expected), dtype=np.float64
        )

    def test_count_with_whole_windows(self, container):
        """`count` over windows of two with `min_periods=1`, where no window is short.

        Args:
            container: The opened store.
        """
        result = container.rolling("time", 2, how="count", min_periods=1)
        expected = _rolled("time", 2, False, 1, "count")
        assert_parity(_pyramids_side(result), _expected_side(expected), dtype=np.int64)


class TestRollingOnGaps:
    """On data with gaps, rolling matches the frozen tables, the pinned `count` aside."""

    @pytest.mark.parametrize(
        "how", ["mean", "sum", "min", "max", "std", "var", "median"]
    )
    @pytest.mark.parametrize("min_periods", [None, 1, 2])
    def test_statistics_skip_gaps_the_same_way(self, gapped, how, min_periods):
        """Every column, the all-gap one included, equals its frozen expectation.

        Args:
            gapped: The gapped store.
            how: The statistic.
            min_periods: Valid cells a window needs.
        """
        ours = _columns(
            gapped.rolling("time", 3, how=how, min_periods=min_periods)
            .get_variable("v")
            .read_array()
            .reshape(5, 1, 4)
        )
        np.testing.assert_allclose(
            ours,
            np.asarray(GAP_ROLLING[(how, min_periods)]),
            equal_nan=True,
            err_msg=f"rolling {how} (min_periods={min_periods}) left its frozen expectation",
        )

    def test_a_short_count_is_minus_one(self, gapped):
        """`count` agrees wherever a window is long enough, and is `-1` where it is not.

        Args:
            gapped: The gapped store.

        Test scenario:
            A count is `int64` here, so a short window cannot be NaN; it takes the declared
            no-data `-1` instead. `GAP_ROLLING_COUNT` marks those steps NaN, which is what an
            unmasked float implementation reports, so the two halves of the comparison come
            from one table.
        """
        ours = _columns(
            gapped.rolling("time", 3, how="count", min_periods=2)
            .get_variable("v")
            .read_array()
            .reshape(5, 1, 4)
        )
        expected = np.asarray(GAP_ROLLING_COUNT)
        short = np.isnan(expected)
        assert short.any(), expected
        assert np.all(ours[short] == -1), (
            f"a window below min_periods must be the no-data -1: {ours}"
        )
        np.testing.assert_array_equal(ours[~short], expected[~short])


class TestDiff:
    """`diff` matches the frozen differences, the labels included."""

    @pytest.mark.parametrize(
        ("n", "label"),
        [
            pytest.param(1, "upper", id="1-upper"),
            pytest.param(1, "lower", id="1-lower"),
            pytest.param(2, "upper", id="2-upper"),
            pytest.param(3, "upper", id="3-upper"),
        ],
    )
    def test_order_and_label(self, container, n, label):
        """Each order and label, against the difference the encoding gives.

        Args:
            container: The opened store.
            n: The order.
            label: Which step labels each difference.

        Test scenario:
            The ramp makes this sharp: a first difference along `time` is the place value
            `1000.0` at every cell, and any higher order is exactly `0.0`. A result that
            differenced the wrong axis, or the right axis twice, would not be constant.
        """
        result = container.diff("time", n, label=label)
        steps = _frozen.N_TIME - n
        value = _PLACE["time"] if n == 1 else 0.0
        expected = np.full((steps, *_frozen.cube().shape[1:]), float(value))
        offsets = np.asarray(_frozen.TIME_OFFSETS)
        stamps = offsets[n:] if label == "upper" else offsets[:-n]
        assert_parity(
            _pyramids_side(result),
            _expected_side(expected, labels={"time": stamps}),
            dtype=np.float64,
        )

    def test_a_second_lower_labelled_difference_labels_every_order(self, container):
        """`diff(n=2, label="lower")` keeps the leading stamps, as differencing twice does.

        Args:
            container: The opened store.

        Test scenario:
            Ours labels an n=2 lower difference the way differencing twice with `label="lower"`
            does -- it holds `[0.0, 6.0]`, the first two stamps, not the last two.

            This used to assert that xarray's own `n=2, label="lower"` DISAGREED with
            differencing twice, because xarray passed `label` to the first difference and
            recursed without it. That was an upstream quirk and it is gone: measured on the two
            versions, `diff(n=2, label="lower")` over `time=[0,3,6,9]` labels `[3.0, 6.0]` on
            xarray 2026.7.0 and `[0.0, 3.0]` on 2026.12.0. Asserting the quirk made this test
            fail against any xarray new enough to have fixed it -- which the conda env had not
            reached, so it only showed up on a wheel install resolving from PyPI (#1793). Our
            own labelling is the contract, so that is now all this asserts.
        """
        result = container.diff("time", 2, label="lower")
        variable = result.get_variable(VARIABLE)

        stamps = variable._band_dim_values_map["time"]
        assert stamps == list(_frozen.TIME_OFFSETS[:2]), (
            f"a lower-labelled n=2 difference must keep the leading stamps, got {stamps}"
        )
        read = np.asarray(variable.read_array(), dtype=np.float64)
        np.testing.assert_allclose(
            read.ravel(),
            np.zeros(read.size),
            err_msg="differencing a linear ramp twice is zero everywhere",
        )

    def test_the_inner_dimension(self, container):
        """Differencing `pressure_level`, the inner band dimension.

        Args:
            container: The opened store.
        """
        result = container.diff("pressure_level")
        shape = (_frozen.N_TIME, _frozen.N_LEVEL - 1, _frozen.N_ROW, _frozen.N_COL)
        expected = np.full(shape, _PLACE["pressure_level"])
        assert_parity(
            _pyramids_side(result),
            _expected_side(expected, labels={"pressure_level": _frozen.LEVELS[1:]}),
            dtype=np.float64,
        )


class TestCumsum:
    """`cumsum` matches the frozen running total on data without gaps."""

    @pytest.mark.parametrize("dim", ["time", "pressure_level"])
    def test_running_total(self, container, dim):
        """The running total along either band dimension.

        Args:
            container: The opened store.
            dim: The dimension totalled.

        Test scenario:
            Summing `place*t + c` up to step `i` gives `place*i*(i+1)/2 + (i+1)*c`, so the
            constant accumulates once per step -- the part a total that reset, or that summed
            the wrong axis, would get wrong.
        """
        result = container.cumsum(dim)
        plane = _constant_plane(dim)
        place = _PLACE[dim]
        steps = [
            place * (position * (position + 1) / 2) + (position + 1) * plane
            for position in range(len(_AXIS[dim]))
        ]
        expected = np.stack(steps, axis=_AXIS_INDEX[dim])
        assert_parity(
            _pyramids_side(result), _expected_side(expected), dtype=np.float64
        )


class TestShift:
    """`shift` matches the frozen result, the vacated steps included."""

    @pytest.mark.parametrize("periods", [1, -1, 2, 4, -5])
    def test_every_distance(self, container, periods):
        """Each distance, including one at and one past the length of `time`.

        Args:
            container: The opened store.
            periods: Steps to move.

        Test scenario:
            `periods=4` moves the whole axis out and `periods=-5` moves it past the end, so
            both must leave every step vacated -- an off-by-one there would keep a band.
        """
        result = container.shift("time", periods)
        expected = _shifted(periods, np.nan)
        assert_parity(
            _pyramids_side(result), _expected_side(expected), dtype=np.float64
        )

    def test_a_fill_value(self, container):
        """`fill_value=0.0` fills the vacated step instead of leaving a gap.

        Args:
            container: The opened store.
        """
        result = container.shift("time", 1, fill_value=0.0)
        assert_parity(
            _pyramids_side(result), _expected_side(_shifted(1, 0.0)), dtype=np.float64
        )


class TestOrderedOperationsOnGaps:
    """With gaps, `diff` and `shift` match the frozen tables; `cumsum` states its difference."""

    @pytest.mark.parametrize("n", [1, 2])
    def test_diff_propagates_gaps_the_same_way(self, gapped, n):
        """A difference touching a gap is a gap.

        Args:
            gapped: The gapped store.
            n: The order.
        """
        ours = _columns(
            gapped.diff("time", n).get_variable("v").read_array().reshape(5 - n, 1, 4)
        )
        np.testing.assert_allclose(
            ours,
            np.asarray(GAP_DIFF[n]),
            equal_nan=True,
            err_msg=f"diff n={n} left its frozen expectation",
        )

    @pytest.mark.parametrize("periods", [1, -2])
    def test_shift_moves_gaps_with_their_data(self, gapped, periods):
        """The gaps move with the values they belong to.

        Args:
            gapped: The gapped store.
            periods: Steps to move.
        """
        ours = _columns(
            gapped.shift("time", periods)
            .get_variable("v")
            .read_array()
            .reshape(5, 1, 4)
        )
        np.testing.assert_allclose(
            ours,
            np.asarray(GAP_SHIFT[periods]),
            equal_nan=True,
            err_msg=f"shift {periods} left its frozen expectation",
        )

    def test_cumsum_is_a_gap_before_the_first_value(self, gapped):
        """The totals match from a column's first valid cell on; before it they are no-data.

        Args:
            gapped: The gapped store.

        Test scenario:
            `GAP_CUMSUM_UNMASKED` is what an implementation that ignores the mask reports --
            `0.0` before the first value, and `0.0` throughout the all-gap column. pyramids
            answers no-data in exactly those cells, which is the same decision `reduce(how=
            "sum")` makes on an empty column: a running total of nothing is not zero.
        """
        ours = _columns(
            gapped.cumsum("time").get_variable("v").read_array().reshape(5, 1, 4)
        )
        unmasked = np.asarray(GAP_CUMSUM_UNMASKED)
        before = np.isnan(ours)
        assert before.any(), ours
        assert np.all(unmasked[before] == 0.0), (
            "every cell pyramids leaves no-data must be one the unmasked total calls 0.0"
        )
        np.testing.assert_allclose(ours[~before], unmasked[~before])


class TestExtremum:
    """`arg*` and `idx*` match the frozen positions where every slice has a value."""

    @pytest.mark.parametrize(
        ("member", "dim", "position"),
        [
            pytest.param("argmin", "time", 0, id="argmin-time"),
            pytest.param("argmax", "time", _frozen.N_TIME - 1, id="argmax-time"),
            pytest.param("argmin", "pressure_level", 0, id="argmin-level"),
            pytest.param(
                "argmax", "pressure_level", _frozen.N_LEVEL - 1, id="argmax-level"
            ),
        ],
    )
    def test_positions(self, container, member, dim, position):
        """The position of the extremum along either band dimension.

        Args:
            container: The opened store.
            member: `"argmin"` or `"argmax"`.
            dim: The dimension searched.
            position: The position the encoding puts the extremum at.

        Test scenario:
            The encoding increases with every axis, so the minimum is at the first position and
            the maximum at the last, at every cell. That makes a wrong axis or a reversed search
            visible as a uniform wrong answer rather than a scattered one.
        """
        result = getattr(container, member)(dim)
        dims, shape = _collapsed(dim)
        expected = np.full(shape, float(position))
        assert_parity(
            _pyramids_side(result), _expected_side(expected, dims=dims), dtype=np.int64
        )

    @pytest.mark.parametrize(
        ("member", "dim", "coordinate"),
        [
            pytest.param("idxmin", "time", _frozen.TIME_OFFSETS[0], id="idxmin-time"),
            pytest.param("idxmax", "time", _frozen.TIME_OFFSETS[-1], id="idxmax-time"),
            pytest.param(
                "idxmin", "pressure_level", _frozen.LEVELS[0], id="idxmin-lvl"
            ),
            pytest.param(
                "idxmax", "pressure_level", _frozen.LEVELS[-1], id="idxmax-lvl"
            ),
        ],
    )
    def test_coordinates(self, container, member, dim, coordinate):
        """The coordinate at the extremum along either band dimension.

        Args:
            container: The opened store.
            member: `"idxmin"` or `"idxmax"`.
            dim: The dimension searched.
            coordinate: The axis value at the extremum's position.

        Test scenario:
            `idx*` reports the label where `arg*` reports the position, so this is what catches
            a correct position carried under the wrong stamp -- `pressure_level` descends
            (1000, 850, 500), so its minimum sits at the LARGEST coordinate.
        """
        result = getattr(container, member)(dim)
        dims, shape = _collapsed(dim)
        expected = np.full(shape, float(coordinate))
        assert_parity(
            _pyramids_side(result),
            _expected_side(expected, dims=dims),
            dtype=np.float64,
        )


class TestExtremumOnGaps:
    """With an all-gap column, `idx*` is NaN and `arg*` answers where an unmasked search fails."""

    @pytest.mark.parametrize(
        ("member", "expected"),
        [
            pytest.param("idxmin", GAP_IDXMIN, id="idxmin"),
            pytest.param("idxmax", GAP_IDXMAX, id="idxmax"),
        ],
    )
    def test_a_coordinate_is_nan_for_an_all_gap_column(self, gapped, member, expected):
        """The all-gap column is NaN; the rest carry the time coordinate of their extremum.

        Args:
            gapped: The gapped store.
            member: `"idxmin"` or `"idxmax"`.
            expected: The frozen per-column coordinates.
        """
        ours = np.asarray(
            getattr(gapped, member)("time").get_variable("v").read_array(),
            dtype=np.float64,
        ).ravel()
        np.testing.assert_allclose(ours, np.asarray(expected), equal_nan=True)
        assert np.isnan(ours[0]), (
            f"{member} of an all-gap column must be NaN, got {ours}"
        )

    @pytest.mark.parametrize(
        ("member", "with_data"),
        [
            pytest.param("argmin", GAP_ARGMIN_WITH_DATA, id="argmin"),
            pytest.param("argmax", GAP_ARGMAX_WITH_DATA, id="argmax"),
        ],
    )
    def test_a_position_is_minus_one_for_an_all_gap_column(
        self, gapped, member, with_data
    ):
        """`arg*` answers `-1` for the all-gap column rather than refusing the whole array.

        Args:
            gapped: The gapped store.
            member: `"argmin"` or `"argmax"`.
            with_data: The frozen positions for the three columns that hold data.

        Test scenario:
            An unmasked search raises `ValueError: All-NaN slice encountered` here and returns
            nothing at all, so one empty column costs the answer for every other. Reporting the
            no-data `-1` for that column keeps the rest usable, and the frozen positions pin
            that the rest really are unaffected.
        """
        ours = np.asarray(
            getattr(gapped, member)("time").get_variable("v").read_array()
        ).ravel()
        assert ours[0] == -1, (
            f"{member} of an all-gap column must be the no-data -1, got {ours}"
        )
        np.testing.assert_array_equal(ours[1:], np.asarray(with_data))


#: `weighted` over `(lat, lon)` with cos-latitude weights. The mean is separable like everything
#: else -- `base + 1000*t + 100*p` -- while the weights-only statistics are constant across the
#: cube. Captured from xarray once and frozen (#1798).
WEIGHTED_MEAN_BASE = 22.185658201122
WEIGHTED_SUM_OF_WEIGHTS = 22.287554104662
WEIGHTED_STD = 14.239915774442
WEIGHTED_VAR = 202.775201263193
#: The plain unweighted mean of the grid: `10*mean(rows) + mean(columns)` = `20 + 2.5`.
UNIFORM_MEAN_BASE = 22.5


def _per_band(base: float) -> np.ndarray:
    """A `(time, pressure_level)` table of `base` offset by each band's place value.

    Args:
        base: The value at `time=0, pressure_level=0`.

    Returns:
        np.ndarray: Shaped `(N_TIME, N_LEVEL)`.
    """
    times = np.arange(_frozen.N_TIME, dtype=np.float64)[:, None]
    levels = np.arange(_frozen.N_LEVEL, dtype=np.float64)[None, :]
    return base + _frozen.TIME_PLACE * times + _frozen.LEVEL_PLACE * levels


class TestWeighted:
    """`weighted` matches the frozen weighted statistics, cos-latitude weights included."""

    @pytest.mark.parametrize("how", ["mean", "sum", "sum_of_weights", "std", "var"])
    def test_area_weighted_over_the_grid(self, container, how):
        """Each statistic over `(lat, lon)` with cos-latitude weights, per step and level.

        Args:
            container: The opened store.
            how: The statistic.

        Test scenario:
            `sum_of_weights`, `std` and `var` do not depend on where the plane sits, so they are
            one constant across the whole cube; `mean` and `sum` do, and carry the band offsets.
            A weighting applied along the wrong axis would break the constants first.
        """
        if how == "mean":
            expected = _per_band(WEIGHTED_MEAN_BASE)
        elif how == "sum":
            expected = _per_band(WEIGHTED_MEAN_BASE) * WEIGHTED_SUM_OF_WEIGHTS
        else:
            constant = {
                "sum_of_weights": WEIGHTED_SUM_OF_WEIGHTS,
                "std": WEIGHTED_STD,
                "var": WEIGHTED_VAR,
            }[how]
            expected = np.full((_frozen.N_TIME, _frozen.N_LEVEL), constant)

        result = container.weighted("area", how=how)
        ours = np.asarray(
            result.get_variable(VARIABLE).read_array(), dtype=np.float64
        ).reshape(expected.shape)
        np.testing.assert_allclose(ours, expected, rtol=1e-9)

    def test_weighted_over_a_band_dimension(self, container):
        """Weighting `time` with one weight per step keeps the grid and uses the weights.

        Args:
            container: The opened store.

        Test scenario:
            Weights `[1, 2, 3, 4]` put the weighted mean of the positions at 2.0 rather than the
            unweighted 1.5, so a result that ignored the weights would be a whole place value out.
        """
        weights = np.array([1.0, 2.0, 3.0, 4.0])
        positions = np.arange(_frozen.N_TIME, dtype=np.float64)
        centre = float(np.average(positions, weights=weights))
        expected = _frozen.TIME_PLACE * centre + _constant_plane("time")

        result = container.weighted(weights, "time")
        dims, _ = _collapsed("time")
        assert_parity(
            _pyramids_side(result),
            _expected_side(expected, dims=dims),
            dtype=np.float64,
        )

    def test_uniform_weights_equal_the_unweighted_mean(self, container):
        """Equal weights give the plain grid mean, not the cos-latitude one.

        Args:
            container: The opened store.

        Test scenario:
            The two differ -- 22.5 against 22.1857 at the first band -- so this separates
            "applied the weights given" from "applied the default area weights".
        """
        expected = _per_band(UNIFORM_MEAN_BASE)
        result = container.weighted(np.ones((_frozen.N_ROW, 1)), how="mean")
        ours = np.asarray(
            result.get_variable(VARIABLE).read_array(), dtype=np.float64
        ).reshape(expected.shape)
        np.testing.assert_allclose(ours, expected, rtol=1e-12)
