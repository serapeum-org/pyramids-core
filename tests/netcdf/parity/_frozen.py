"""The parity fixtures' expectations, frozen into this repo instead of recomputed by xarray.

Issue #1798: a parity test that calls xarray to learn the answer makes xarray the specification
for pyramids' own behaviour. #1793 showed the cost -- xarray corrected a `diff(label="lower")`
labelling quirk and a pyramids release was blocked by a test asserting the old quirk, with no
change in this repo.

What makes freezing cheap here is the fixture. `cf__5v__1d4-4d1__y-asc.nc` holds a positional
encoding, verified against the file rather than assumed:

    temperature[t, p, y, x] == 1000*t + 100*p + 10*y + x        (as stored, latitude ascending)

So no expectation needs a committed 360-cell table. Read north-up, the y term counts down from
the last row, and an operation **along a band dimension** is separable: `time` contributes
`1000*f(window)` and every other axis contributes the same constant plane it started with.
A whole expected cube is therefore one short tuple -- the statistic applied to the band
*indices* -- handed to `along_time` or `along_level`.

These helpers describe the fixture, not any library's behaviour: `base_view` is asserted
field-for-field against `to_xr`'s live output by
`tests/netcdf/parity/test_frozen_matches_the_export.py`, which is the one place xarray still
runs for this data, so a fixture regenerated with different values fails loudly rather than
quietly agreeing with a stale table.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from tests.netcdf.parity._harness import ParityView

FIXTURE = "cf__5v__1d4-4d1__y-asc.nc"
VARIABLE = "temperature"

#: `(time, pressure_level, lat, lon)`.
SHAPE = (4, 3, 5, 6)
N_TIME, N_LEVEL, N_ROW, N_COL = SHAPE

DIMS = ("time", "pressure_level", "lat", "lon")

#: Raw CF offsets, the form `decode_times=False` and `get_dimension_values` both present.
TIME_OFFSETS = (0.0, 6.0, 12.0, 18.0)
LEVELS = (1000.0, 850.0, 500.0)
#: Latitude north-up, the raster order both sides are normalised onto (the file stores it ascending).
LAT_NORTH_UP = (44.0, 43.0, 42.0, 41.0, 40.0)
LON = (-10.0, -9.0, -8.0, -7.0, -6.0, -5.0)

#: `time` as instants: 2024-01-01T00:00Z every six hours, in nanoseconds since the epoch.
TIME_INSTANTS = (
    1704067200000000000,
    1704088800000000000,
    1704110400000000000,
    1704132000000000000,
)

#: Place value of one step along each axis in the encoding above.
TIME_PLACE, LEVEL_PLACE, ROW_PLACE, COL_PLACE = 1000.0, 100.0, 10.0, 1.0


def cube() -> np.ndarray:
    """The whole variable as pyramids and xarray both read it: north-up, float64.

    Returns:
        np.ndarray: Shaped `SHAPE`, equal to `1000*t + 100*p + 10*(N_ROW - 1 - y) + x`.
    """
    time, level, row, column = np.meshgrid(
        *(np.arange(size, dtype=np.float64) for size in SHAPE), indexing="ij"
    )
    return (
        TIME_PLACE * time
        + LEVEL_PLACE * level
        + ROW_PLACE * (N_ROW - 1 - row)
        + COL_PLACE * column
    )


def stored_cube() -> np.ndarray:
    """The variable as the FILE holds it: latitude ascending, before any normalisation.

    Returns:
        np.ndarray: `cube()` with its rows reversed, i.e. `1000*t + 100*p + 10*y + x`.

    Test scenario:
        This is what an un-normalised reader sees. It exists so the orientation test can show
        that pyramids' north-up read really does differ from the stored order, without asking
        another library to produce the stored order.
    """
    return cube()[:, :, ::-1, :]


def plane() -> np.ndarray:
    """The part of the encoding that an operation along `time` leaves untouched.

    Returns:
        np.ndarray: Shaped `(1, N_LEVEL, N_ROW, N_COL)`, equal to `cube()` with its time term
        removed, ready to broadcast against a per-step column.
    """
    return cube()[:1]


def along_time(per_step: Iterable[float]) -> np.ndarray:
    """Build the expected cube for an operation along `time` from its per-step statistic.

    Args:
        per_step: The statistic applied to the *time indices* for each output step -- `np.nan`
            for a step the operation leaves empty. Its length sets the output's time extent,
            so a shortening operation (`diff`, `coarsen`) passes a shorter sequence.

    Returns:
        np.ndarray: Shaped `(len(per_step), N_LEVEL, N_ROW, N_COL)`.

    Examples:
        - A centred rolling mean of three steps averages the indices at each position:

          ```python
          >>> from tests.netcdf.parity._frozen import along_time, cube
          >>> expected = along_time([0.5, 1.0, 2.0, 2.5])
          >>> expected.shape
          (4, 3, 5, 6)
          >>> float(expected[0, 0, 0, 0] - cube()[0, 0, 0, 0])
          500.0

          ```
    """
    steps = np.asarray(list(per_step), dtype=np.float64)
    return TIME_PLACE * steps[:, None, None, None] + plane()


def along_level(per_step: Iterable[float]) -> np.ndarray:
    """Build the expected cube for an operation along `pressure_level`.

    Args:
        per_step: The statistic applied to the *level indices* for each output level, `np.nan`
            where the operation leaves the level empty.

    Returns:
        np.ndarray: Shaped `(N_TIME, len(per_step), N_ROW, N_COL)`.
    """
    steps = np.asarray(list(per_step), dtype=np.float64)
    constant = cube()[:, :1]
    return LEVEL_PLACE * steps[None, :, None, None] + constant


def view(
    values: np.ndarray,
    *,
    dims: Sequence[str] = DIMS,
    coords: dict[str, Sequence[float]] | None = None,
    decoded: dict[str, Sequence[int]] | None = None,
) -> ParityView:
    """Wrap frozen values as the expected side of a comparison.

    Args:
        values: The expected array, north-up and float64.
        dims: Its dimension names.
        coords: Its dimension coordinates; defaults to the whole fixture's.
        decoded: Its time axis as instants; defaults to the whole fixture's.

    Returns:
        ParityView: The frozen side, with `gaps` taken from the NaNs in `values`.
    """
    if coords is None:
        coords = {
            "time": TIME_OFFSETS,
            "pressure_level": LEVELS,
            "lat": LAT_NORTH_UP,
            "lon": LON,
        }
    if decoded is None:
        decoded = {"time": TIME_INSTANTS}
    return ParityView(
        values=values,
        gaps=np.isnan(values),
        dims=tuple(dims),
        coords={name: np.asarray(value) for name, value in coords.items()},
        dtype=np.dtype(np.float64),
        decoded_coords={name: np.asarray(value) for name, value in decoded.items()},
    )


def base_view() -> ParityView:
    """The whole variable, frozen -- the replacement for `to_xr(container, VARIABLE)`.

    Returns:
        ParityView: Field-for-field equal to the live export, as the frozen-fixture test proves.
    """
    return view(cube())
