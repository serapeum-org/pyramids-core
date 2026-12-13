"""`reduce`'s new reducers and `coarsen`, against expectations frozen into this repo.

These were computed by calling xarray -- `median`, `quantile`, `prod`, `count`, `all`, `any` and
`coarsen(...)` on the exported variable. #1798 removed that: each expectation is now stated here,
and was checked against xarray's answer on both band dimensions before the call was deleted.

Two things make that cheap rather than a transcription of 90-cell tables. The fixture holds a
positional encoding (see `_frozen`), so collapsing a band dimension is separable -- an order
statistic of `1000*t + c` is `1000*<that statistic of the indices> + c` -- and `_reduced` spells
the closed form for each reducer, including the two that are not separable (`prod` multiplies the
four steps out; `all` is false only where the surviving constant is itself 0). For `coarsen`,
`WINDOW_POSITIONS` states which positions each window groups, which *is* the boundary contract:
`exact` requires an even division, `trim` drops the short tail, `pad` keeps it as a window of
whatever real steps it holds.

Six deliberate differences, pinned rather than hidden. Four were previously demonstrated by
calling xarray and are now stated as literals, which is the same claim without the dependency:

- `all` / `any` are a `uint8` 0/1 band here, because GDAL has no boolean band type. The values
  are compared, the dtype is not.
- `coarsen(boundary="trim")` with a window longer than the axis is refused here, where the
  convention is to return an empty array -- a variable with no bands cannot be built. Not
  exercised.
- A reduced container names its spatial axes `y` / `x` where the source says `lat` / `lon`.
  Every `reduce` result is rebuilt through `from_array`, which names them so. The names are
  mapped back here and the coordinate *values* under them are still compared.
- On a slice with no valid cell, `sum` and `prod` answer no-data, not the empty sum `0.0` and
  empty product `1.0`: pyramids does not invent a value for a column it has no data for.
- On a slice with no valid cell, `all` and `any` answer `255`, their no-data value, rather than
  being vacuously true.
- `any` treats a gap as absent, so `[0, NaN, 0]` answers `0` rather than reading NaN as truthy.
  `all` agrees on that column either way, since the zeros decide it.

The main fixture has no gaps at all, so the gap behaviour is compared on a store built for it
(`TestGapsAgainstXarray`), whose five columns are small enough to carry their expectations as
literals -- `GAP_EXPECTATIONS` and friends, captured from xarray once.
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


@pytest.fixture(scope="module")
def container():
    """The synthetic `(time=4, pressure_level=3, lat=5, lon=6)` store, opened once."""
    return open_fixture(FIXTURE)


def _pyramids_side(result) -> ParityView:
    """The pyramids side of a reduced container, read under the axis names it carries.

    The relabelling this used to do — `y` / `x` renamed to `lat` / `lon` — was covering for
    #1180: a rebuild named its grid `y` / `x` whatever the source called it. The result now
    carries the source's own names, so the axes are read under them.

    Args:
        result: The container `reduce` or `coarsen` returned.

    Returns:
        ParityView: The pyramids side, carrying the result's coordinate values under the
        result's own axis names.
    """
    variable = result.get_variable(VARIABLE)
    band_dims = tuple(variable._band_dim_names)
    row, column = _public_spatial_names(variable)
    return from_pyramids(
        result,
        VARIABLE,
        dims_override=(*band_dims, row, column),
        coords_override={
            row: result.get_dimension_values(row),
            column: result.get_dimension_values(column),
        },
    )


#: Each band dimension's place value in the fixture's encoding, and its axis coordinates.
_PLACE = {"time": _frozen.TIME_PLACE, "pressure_level": _frozen.LEVEL_PLACE}
_AXIS = {"time": _frozen.TIME_OFFSETS, "pressure_level": _frozen.LEVELS}
#: The axis a band dimension occupies in `(time, pressure_level, lat, lon)`.
_AXIS_INDEX = {"time": 0, "pressure_level": 1}


def _surviving_dims(dim: str) -> tuple[str, ...]:
    """The dimension names left after collapsing `dim`.

    Args:
        dim: The band dimension being collapsed.

    Returns:
        tuple[str, ...]: `DIMS` without `dim`.
    """
    return tuple(name for name in _frozen.DIMS if name != dim)


def _collapsed_plane(dim: str) -> np.ndarray:
    """The cube with `dim`'s contribution removed, i.e. its slice at index 0.

    Args:
        dim: The band dimension being collapsed.

    Returns:
        np.ndarray: The constant every window of `dim` is offset from.
    """
    return _frozen.cube()[0] if dim == "time" else _frozen.cube()[:, 0]


def _reduced(dim: str, how: str, q: float | None = None) -> np.ndarray:
    """The expected result of collapsing `dim` with `how`, as a closed form.

    The fixture's positional encoding makes most reducers separable: along `time` the values are
    `1000*t + c` for a constant `c`, so an order statistic of them is `1000*<that statistic of
    the indices> + c`. `prod` and `all` are not separable and get their own closed form; each was
    checked against xarray's answer before this replaced the call (#1798).

    Args:
        dim: The band dimension to collapse.
        how: The reducer.
        q: The quantile, for `how="quantile"`.

    Returns:
        np.ndarray: The expected array, shaped like the cube without `dim`.

    Raises:
        AssertionError: If `how` is not one of the reducers this fixture freezes.
    """
    plane = _collapsed_plane(dim)
    place = _PLACE[dim]
    indices = np.arange(len(_AXIS[dim]), dtype=np.float64)
    if how == "median":
        result = place * float(np.median(indices)) + plane
    elif how == "quantile":
        result = place * float(np.quantile(indices, q)) + plane
    elif how == "count":
        result = np.full(plane.shape, float(len(indices)))
    elif how == "prod":
        result = plane.copy()
        for index in indices[1:]:
            result = result * (place * index + plane)
    elif how == "all":
        # Every step is non-zero except the one cell the encoding puts at exactly 0, which is
        # the `time=0, pressure_level=0` corner of the bottom row -- so `all` is false only
        # where the surviving constant is itself 0.
        result = (plane != 0.0).astype(np.float64)
    elif how == "any":
        # No gaps and at least one non-zero step everywhere, so `any` is true throughout.
        result = np.ones(plane.shape, dtype=np.float64)
    else:  # pragma: no cover - a new reducer must state its expectation here
        raise AssertionError(f"no frozen expectation for reducer {how!r}")
    return result


def _expected_side(
    values: np.ndarray,
    dims: tuple[str, ...],
    coords: dict[str, np.ndarray],
    dtype: np.dtype | None = None,
) -> ParityView:
    """Wrap a frozen expectation as the non-pyramids side of a comparison.

    Args:
        values: The expected array, north-up and float64.
        dims: Its dimension names.
        coords: Its dimension coordinates.
        dtype: The dtype to record; float64 when omitted.

    Returns:
        ParityView: The expected side, with `gaps` taken from the NaNs in `values`.
    """
    values = np.asarray(values, dtype=np.float64)
    return ParityView(
        values=values,
        gaps=np.isnan(values),
        dims=tuple(dims),
        coords={name: np.asarray(value) for name, value in coords.items()},
        dtype=np.dtype(dtype if dtype is not None else np.float64),
    )


def _reduced_side(dim: str, how: str, q: float | None = None, dtype=None) -> ParityView:
    """The expected side for collapsing `dim` with `how`.

    Args:
        dim: The band dimension to collapse.
        how: The reducer.
        q: The quantile, for `how="quantile"`.
        dtype: The dtype to record; float64 when omitted.

    Returns:
        ParityView: The frozen expectation, with the surviving axes' coordinates.
    """
    surviving = _surviving_dims(dim)
    coords = {
        name: np.asarray(
            _AXIS[name]
            if name in _AXIS
            else (_frozen.LAT_NORTH_UP if name == "lat" else _frozen.LON)
        )
        for name in surviving
    }
    return _expected_side(_reduced(dim, how, q), surviving, coords, dtype)


#: `(how, kwargs)` for each reducer; the expectation comes from `_reduced`, which states the
#: closed form the fixture's encoding gives. Every one was checked against xarray's answer on
#: both band dimensions before the call was removed (#1798).
REDUCERS = [
    pytest.param("median", {}, id="median"),
    pytest.param("prod", {}, id="prod"),
    pytest.param("quantile", {"q": 0.25}, id="q25"),
    pytest.param("quantile", {"q": 0.5}, id="q50"),
    pytest.param("quantile", {"q": 0.75}, id="q75"),
    pytest.param("count", {}, id="count"),
    pytest.param("all", {}, id="all"),
    pytest.param("any", {}, id="any"),
]


class TestReduceMatchesXarray:
    """Each new reducer, collapsed along either band dimension, agrees with xarray."""

    @pytest.mark.parametrize("dim", ["time", "pressure_level"])
    @pytest.mark.parametrize(("how", "kwargs"), REDUCERS)
    def test_collapsing_a_dimension(self, container, dim, how, kwargs):
        """`nc.reduce(dim, how)` equals the frozen closed form for that reducer along `dim`.

        Args:
            container: The opened store.
            dim: The band dimension to collapse.
            how: The pyramids reducer.
            kwargs: Extra arguments for `reduce`.

        Test scenario:
            Both band dimensions, because collapsing the inner one strides through the flat
            band list rather than taking a contiguous run — a wrong layout shows there and
            nowhere else.
        """
        result = container.reduce(dim, how, **kwargs)
        pyramids_side = _pyramids_side(result)
        assert_parity(pyramids_side, _reduced_side(dim, how, kwargs.get("q")))

    def test_count_is_an_integer(self, container):
        """`count` reports `int64`, not the float64 the other reducers promote to.

        Args:
            container: The opened store.

        Test scenario:
            A count of cells is a count, and the promotion every other reducer makes would be
            the wrong contract for it. The `dtype=` argument is what asserts that.
        """
        pyramids_side = _pyramids_side(container.reduce("time", "count"))
        expected = _reduced_side("time", "count", dtype=np.int64)
        assert_parity(pyramids_side, expected, dtype=np.int64)
        assert expected.dtype == np.int64, expected.dtype


#: The window each `(dim, window, boundary)` groups the axis into, as POSITIONS along it. This
#: table *is* the boundary contract: `exact` requires an even division, `trim` drops the short
#: tail, and `pad` keeps it as a window of whatever real steps it holds -- which on a 4-step axis
#: means `window=5` yields one window of all four, not a padded fifth. Each group list was
#: checked against xarray's own coarsen before the call was removed (#1798).
WINDOW_POSITIONS = {
    ("time", 1, "exact"): ([0], [1], [2], [3]),
    ("time", 2, "exact"): ([0, 1], [2, 3]),
    ("time", 3, "trim"): ([0, 1, 2],),
    ("time", 3, "pad"): ([0, 1, 2], [3]),
    ("time", 5, "pad"): ([0, 1, 2, 3],),
    ("pressure_level", 2, "pad"): ([0, 1], [2]),
    ("pressure_level", 2, "trim"): ([0, 1],),
}

COARSENINGS = [
    pytest.param("time", 1, "exact", "mean", id="time-1-exact"),
    pytest.param("time", 2, "exact", "mean", id="time-2-exact"),
    pytest.param("time", 3, "trim", "mean", id="time-3-trim"),
    pytest.param("time", 3, "pad", "mean", id="time-3-pad"),
    pytest.param("time", 5, "pad", "mean", id="time-5-pad"),
    pytest.param("time", 3, "pad", "max", id="time-3-pad-max"),
    pytest.param("time", 3, "pad", "count", id="time-3-pad-count"),
    pytest.param("pressure_level", 2, "pad", "mean", id="level-2-pad"),
    pytest.param("pressure_level", 2, "trim", "sum", id="level-2-trim-sum"),
]


def _coarsened_side(dim: str, window: int, boundary: str, how: str) -> ParityView:
    """The expected side for coarsening `dim` into windows of `window`.

    Args:
        dim: The band dimension to coarsen.
        window: Steps per window.
        boundary: The boundary mode, which selects the grouping from `WINDOW_POSITIONS`.
        how: The reducer applied to each window.

    Returns:
        ParityView: The frozen expectation, each window labelled with the mean of its members'
        coordinates — the labelling that distinguishes `coarsen` from `reduce(groupby=...)`.

    Raises:
        AssertionError: If `how` is not one of the reducers this fixture freezes.
    """
    groups = WINDOW_POSITIONS[(dim, window, boundary)]
    plane = _collapsed_plane(dim)
    place = _PLACE[dim]
    per_window = []
    for group in groups:
        positions = np.asarray(group, dtype=np.float64)
        if how == "count":
            per_window.append(np.full(plane.shape, float(len(group))))
        elif how == "sum":
            # A sum carries the constant once per member, not once.
            per_window.append(place * positions.sum() + len(group) * plane)
        elif how in {"mean", "max", "min", "median"}:
            statistic = getattr(np, how)(positions)
            per_window.append(place * float(statistic) + plane)
        else:  # pragma: no cover - a new reducer must state its expectation here
            raise AssertionError(f"no frozen expectation for coarsen reducer {how!r}")
    values = np.stack(per_window, axis=_AXIS_INDEX[dim])

    axis_values = np.asarray(_AXIS[dim], dtype=np.float64)
    labels = np.asarray([axis_values[list(group)].mean() for group in groups])
    coords = {
        "time": np.asarray(_frozen.TIME_OFFSETS),
        "pressure_level": np.asarray(_frozen.LEVELS),
        "lat": np.asarray(_frozen.LAT_NORTH_UP),
        "lon": np.asarray(_frozen.LON),
    }
    coords[dim] = labels
    return _expected_side(values, _frozen.DIMS, coords)


class TestCoarsenMatchesXarray:
    """`coarsen` agrees with xarray's `coarsen(...).<how>()`, coordinates included."""

    @pytest.mark.parametrize(("dim", "window", "boundary", "how"), COARSENINGS)
    def test_values_and_window_labels(self, container, dim, window, boundary, how):
        """Every boundary mode, on the outer and the inner band dimension.

        Args:
            container: The opened store.
            dim: The band dimension to coarsen.
            window: Steps per window.
            boundary: The boundary mode.
            how: The reducer applied to each window.

        Test scenario:
            The coordinate check is the one that separates `coarsen` from
            `reduce(groupby=...)`: both hold the same cells, but only `coarsen` labels a
            window with the mean of its members. The inner dimension is where a wrong band
            layout would show. The expected grouping is `WINDOW_POSITIONS`, which states the
            boundary contract directly instead of asking another library to demonstrate it.
        """
        result = container.coarsen(dim, window, boundary=boundary, how=how)
        pyramids_side = _pyramids_side(result)
        assert_parity(pyramids_side, _coarsened_side(dim, window, boundary, how))


NAN = np.nan
#: `(time=3, x=5)` columns: all gap, one gap, a zero, all valid, and `[0, NaN, 0]`.
GAPPED_COLUMNS = np.array(
    [
        [NAN, 1.0, 3.0, 2.0, 0.0],
        [NAN, NAN, 0.0, 4.0, NAN],
        [NAN, 5.0, 6.0, 8.0, 0.0],
    ]
)
ALL_GAP, ONE_GAP, WITH_ZERO, ALL_VALID, ZERO_GAP_ZERO = range(5)

#: The expected reduction of each column of `GAPPED_COLUMNS` along `time`, gap-skipping.
#: Captured from xarray's answer and frozen (#1798), so the five columns -- all-gap, one-gap,
#: a-zero, all-valid, and `[0, NaN, 0]` -- still pin exactly what they pinned before.
GAP_EXPECTATIONS = {
    "mean": (NAN, 3.0, 3.0, 4.666666666666667, 0.0),
    "median": (NAN, 3.0, 3.0, 4.0, 0.0),
    "min": (NAN, 1.0, 0.0, 2.0, 0.0),
    "max": (NAN, 5.0, 6.0, 8.0, 0.0),
    "std": (NAN, 2.0, 2.449489742783178, 2.494438257849294, 0.0),
    "var": (NAN, 4.0, 6.0, 6.222222222222221, 0.0),
    "q50": (NAN, 3.0, 3.0, 4.0, 0.0),
    "count": (0.0, 2.0, 3.0, 3.0, 2.0),
}

#: What a gap-skipping reducer answers for each column with data, where pyramids and the
#: identity-returning convention agree. The all-gap column is the deliberate difference and is
#: asserted separately.
GAP_SUM = (6.0, 9.0, 14.0, 0.0)
GAP_PROD = (5.0, 0.0, 64.0, 0.0)

#: `all` / `any` over the columns that hold data, as 0/1.
GAP_ALL = (1.0, 0.0, 1.0, 0.0)
GAP_ANY = (1.0, 1.0, 1.0, 1.0)


@pytest.fixture(scope="module")
def gapped():
    """A one-row store holding `GAPPED_COLUMNS`, with NaN declared as its no-data value."""
    return NetCDFBase.from_array(
        GAPPED_COLUMNS.reshape(3, 1, 5),
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
        variable_name="v",
        no_data_value=NAN,
        dims=ExtraDimensions(name="time", values=[0.0, 6.0, 12.0]),
    )


def _columns(result) -> np.ndarray:
    """One reduced value per column, as float64.

    Args:
        result: A reduced container, or an xarray result along the five columns.

    Returns:
        np.ndarray: The five values.
    """
    if isinstance(result, NetCDFBase):
        values = result.get_variable("v").read_array()
    else:
        values = result.values
    return np.asarray(values, dtype=np.float64).ravel()


class TestGapsAgainstXarray:
    """On data with gaps, every reducer matches xarray except where a difference is pinned."""

    @pytest.mark.parametrize(
        ("how", "kwargs", "key"),
        [
            pytest.param("mean", {}, "mean", id="mean"),
            pytest.param("median", {}, "median", id="median"),
            pytest.param("min", {}, "min", id="min"),
            pytest.param("max", {}, "max", id="max"),
            pytest.param("std", {}, "std", id="std"),
            pytest.param("var", {}, "var", id="var"),
            pytest.param("quantile", {"q": 0.5}, "q50", id="q50"),
            pytest.param("count", {}, "count", id="count"),
        ],
    )
    def test_every_column_matches(self, gapped, how, kwargs, key):
        """The five columns, the all-gap one included, equal the frozen expectation.

        Args:
            gapped: The gapped store.
            how: The pyramids reducer.
            kwargs: Extra arguments for `reduce`.
            key: The row of `GAP_EXPECTATIONS` holding this reducer's answer.

        Test scenario:
            `std` and `var` are the ones worth having a committed number for: they are
            population statistics here (ddof=0), and a switch to the sample form would change
            the all-valid column from 2.494... to 3.055... while every other column stayed put.
        """
        ours = _columns(gapped.reduce("time", how, **kwargs))
        np.testing.assert_allclose(
            ours,
            np.asarray(GAP_EXPECTATIONS[key]),
            equal_nan=True,
            err_msg=f"{how} no longer matches its frozen per-column expectation",
        )

    @pytest.mark.parametrize(
        ("how", "with_data", "identity"),
        [
            pytest.param("sum", GAP_SUM, 0.0, id="sum"),
            pytest.param("prod", GAP_PROD, 1.0, id="prod"),
        ],
    )
    def test_an_all_gap_column_is_no_data_not_the_identity(
        self, gapped, how, with_data, identity
    ):
        """`sum` / `prod` answer no-data for a column with no data, not the empty identity.

        Args:
            gapped: The gapped store.
            how: `"sum"` or `"prod"`.
            with_data: The frozen answer for the four columns that hold data.
            identity: The operation's identity — `0.0` for a sum, `1.0` for a product — which
                is what the convention this deliberately departs from would answer.

        Test scenario:
            The columns with data are ordinary and are pinned as such; the all-gap column is
            the decision. Returning `identity` there would claim a total for a column pyramids
            has no data for, so it reports no-data instead. The contrast is recorded as a
            literal rather than demonstrated by calling another library (#1798).
        """
        ours = _columns(gapped.reduce("time", how))
        has_data = [ONE_GAP, WITH_ZERO, ALL_VALID, ZERO_GAP_ZERO]
        np.testing.assert_allclose(
            ours[has_data],
            np.asarray(with_data),
            err_msg=f"{how} changed on a column that holds data",
        )
        assert np.isnan(ours[ALL_GAP]), (
            f"{how} of an all-gap column must be no-data, not the identity {identity}: {ours}"
        )

    @pytest.mark.parametrize(
        ("how", "with_data"),
        [
            pytest.param("all", GAP_ALL[:3], id="all"),
            pytest.param("any", GAP_ANY[:3], id="any"),
        ],
    )
    def test_an_all_gap_column_is_255_not_true(self, gapped, how, with_data):
        """`all` / `any` mark the empty column no-data (`255`) rather than vacuously true.

        Args:
            gapped: The gapped store.
            how: `"all"` or `"any"`.
            with_data: The frozen 0/1 answers for the three columns that hold data.

        Test scenario:
            `all` over nothing is vacuously true and `any` over nothing is conventionally true
            as well, which is what a boolean reducer that ignores the mask answers. Here the
            mask decides: no data means no answer, spelled `255` because GDAL has no boolean
            band type.
        """
        ours = _columns(gapped.reduce("time", how))
        np.testing.assert_array_equal(
            ours[[ONE_GAP, WITH_ZERO, ALL_VALID]],
            np.asarray(with_data),
            err_msg=f"{how} changed on a column that holds data",
        )
        assert ours[ALL_GAP] == 255, (
            f"{how} of an all-gap column must be the no-data 255, not true: {ours}"
        )

    def test_any_treats_a_gap_as_absent_not_as_true(self, gapped):
        """`any` over `[0, NaN, 0]` is `0`: the gap is absent data, not a truthy value.

        Args:
            gapped: The gapped store.

        Test scenario:
            This is the column that separates "skips gaps" from "reads NaN as non-zero". A
            reducer doing the latter answers true here, because NaN != 0. `all` cannot tell the
            two apart — the zeros decide it either way — so only `any` is diagnostic, and it is
            the reason the column exists.
        """
        assert _columns(gapped.reduce("time", "any"))[ZERO_GAP_ZERO] == 0, (
            "a gap is absent data, so `any` over [0, NaN, 0] must be false"
        )
        assert _columns(gapped.reduce("time", "all"))[ZERO_GAP_ZERO] == 0, (
            "`all` over [0, NaN, 0] is false on the zeros alone"
        )
