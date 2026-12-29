"""Following a flow: the integration that the tracers of a raster and of a mesh share.

A tracer supplies the velocity at a position and a moment. What is here steps the positions on, and
finds the two moments of a series that a moment lies between. It knows neither rasters nor meshes.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

# Ceiling on how many steps one `trace_streamlines` call may integrate. The default step
# is half a cell divided by the field's fastest cell, so a single QC spike -- or any
# outlier -- sets the step for every parcel: a 50x50 field of 1 m/s with one 500 m/s cell
# asked for 49,000 steps over a day, for parcels that never move faster than 1 m/s. This
# bounds that the way `_AUTO_TILE_BYTES` above bounds `to_geodataframe`'s whole-array
# read. Measured at the ceiling: one path is 20,001 vertices x 2 coords x 8 B = 313 KB,
# and the position history for the default 200 seeds is 61 MB, which `np.stack` then
# copies once more before the geometries are built. That is the per-call peak the figure
# is chosen against.
_MAX_STEPS = 20_000


def _integrate_paths(
    velocity: Callable[
        [np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    count: int,
    seconds_per_step: float,
    start_time: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carry every parcel forward with fourth-order Runge-Kutta, together.

    One array-wide step per iteration rather than one parcel at a time, so a field with
    200 seeds costs 200-wide arithmetic rather than 200 passes. A parcel stops when any
    of the four stages, or the landing position, falls outside the usable domain; its
    position is then frozen and its vertex count stops growing, which is how a path keeps
    what it traced before it stopped.

    Args:
        velocity: Returns `(dx, dy, usable)` in CRS units per second at the given
            positions and moment. A steady field ignores the moment.
        x_pos: Starting x coordinates, one per parcel.
        y_pos: Starting y coordinates, one per parcel.
        count: How many steps to integrate.
        seconds_per_step: The step, in seconds. Negative traces the flow backwards.
        start_time: The moment the first vertex sits at, in the units the `velocity`
            callable reads.

    Returns:
        tuple: `(track_x, track_y, vertices)` -- the position history as
        `(parcel, step)` arrays, and how many leading vertices of each row are real.
    """
    moment = start_time
    _, _, alive = velocity(x_pos, y_pos, moment)
    history_x = [x_pos.copy()]
    history_y = [y_pos.copy()]
    vertices = np.ones(x_pos.size, dtype="int64")
    half = seconds_per_step / 2
    for _ in range(count):
        # Every parcel steps together, so the stage time is one scalar for all of them.
        # A steady field's closure ignores it and the four stages collapse to the
        # autonomous scheme, bit for bit -- which is what keeps `trace_streamlines`
        # unchanged by this argument.
        k1_x, k1_y, ok_1 = velocity(x_pos, y_pos, moment)
        k2_x, k2_y, ok_2 = velocity(
            x_pos + k1_x * half, y_pos + k1_y * half, moment + half
        )
        k3_x, k3_y, ok_3 = velocity(
            x_pos + k2_x * half, y_pos + k2_y * half, moment + half
        )
        k4_x, k4_y, ok_4 = velocity(
            x_pos + k3_x * seconds_per_step,
            y_pos + k3_y * seconds_per_step,
            moment + seconds_per_step,
        )
        next_x = x_pos + (k1_x + 2 * k2_x + 2 * k3_x + k4_x) * seconds_per_step / 6
        next_y = y_pos + (k1_y + 2 * k2_y + 2 * k3_y + k4_y) * seconds_per_step / 6
        _, _, ok_landing = velocity(next_x, next_y, moment + seconds_per_step)
        moved = alive & ok_1 & ok_2 & ok_3 & ok_4 & ok_landing
        x_pos = np.where(moved, next_x, x_pos)
        y_pos = np.where(moved, next_y, y_pos)
        alive = moved
        vertices = vertices + moved
        history_x.append(x_pos.copy())
        history_y.append(y_pos.copy())
        moment = moment + seconds_per_step
        if not alive.any():
            # Every parcel has stopped; the remaining steps would append identical frozen
            # positions that the per-path vertex counts already exclude.
            break
    tracks = (np.stack(history_x, axis=1), np.stack(history_y, axis=1), vertices)
    return tracks


def _time_bracket(times: np.ndarray, moment: float) -> tuple[int, int, float]:
    """The two time steps a moment falls between, and how far it is along.

    Args:
        times: When each step holds, ascending.
        moment: The moment to locate, in the same units.

    Returns:
        tuple: `(lower, upper, weight)` -- the indices either side and the fraction from
        the lower one, so a reader is `(1 - weight) * lower + weight * upper`. Outside the
        covered span both indices are the nearer end and the weight is 0.0, which holds
        that end.
    """
    upper = int(np.searchsorted(times, moment, side="right"))
    if upper <= 0:
        bracket = (0, 0, 0.0)
    elif upper >= times.size:
        bracket = (times.size - 1, times.size - 1, 0.0)
    else:
        span = times[upper] - times[upper - 1]
        bracket = (upper - 1, upper, float((moment - times[upper - 1]) / span))
    return bracket
