"""Pixel-grid sizing shared by the readers that turn an extent into a shape, or labels into a step.

`span / resolution`, rounded and floored at one pixel, is the same arithmetic
wherever a reader decides how many pixels an extent becomes. It lives here
rather than in `_coverage`, whose scope is the coverage readers and which owns
the HTTP-fetch ceiling those readers apply on top.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def cell_step(centres: Any) -> float:
    """The step from one cell to the next that fits a whole axis.

    The steps of a Gaussian grid are not quite equal. With the first one the error adds up from cell
    to cell, and the far end is about a row off (#2172). The mean one puts both ends in place.

    Args:
        centres: The coordinate of each cell of a row or a column, two or more.

    Returns:
        float: The mean step, negative for an axis that descends. It is the first step for an axis
        that goes up and down, such as longitudes that cross the seam, for its ends say nothing.

    Examples:
        - The steps of these latitudes are 10, 11 and 12 degrees:
            ```python
            >>> from pyramids.base._grid import cell_step
            >>> cell_step([40.0, 30.0, 19.0, 7.0])
            -11.0

            ```
        - Longitudes that cross the seam are 5 degrees apart:
            ```python
            >>> from pyramids.base._grid import cell_step
            >>> cell_step([170.0, 175.0, -180.0, -175.0])
            5.0

            ```
    """
    values = np.asarray(centres, dtype="float64")
    steps = np.diff(values)
    if np.all(steps > 0) or np.all(steps < 0):
        step = (values[-1] - values[0]) / steps.size
    else:
        step = steps[0]
    return float(step)


def grid_size(
    span_x: float,
    span_y: float,
    res: tuple[float, float],
    *,
    max_px: int | None,
) -> tuple[int, int]:
    """Pixel dimensions of an extent at a given resolution.

    Rounds half-to-even, matching Python's `round`, and clamps each axis to at
    least one pixel so a sub-pixel extent still yields a readable grid rather
    than a zero-sized one.

    `max_px` has no default on purpose. Whether a ceiling applies, and what it
    is, belongs to the caller: the coverage readers cap a remote fetch, while a
    local sizing has no reason to.

    Args:
        span_x: Extent width in CRS units.
        span_y: Extent height in CRS units.
        res: `(x_resolution, y_resolution)` in CRS units per pixel.
        max_px: Ceiling for either axis, or `None` for no ceiling.

    Returns:
        tuple[int, int]: `(width, height)` in pixels.

    Raises:
        ValueError: A resolution component is not a strictly positive finite
            number, or a dimension exceeds `max_px`.

    Examples:
        - A ten-unit extent at unit resolution:
            ```python
            >>> from pyramids.base._grid import grid_size
            >>> grid_size(10.0, 5.0, (1.0, 1.0), max_px=None)
            (10, 5)

            ```
        - A sub-pixel extent still yields one pixel:
            ```python
            >>> from pyramids.base._grid import grid_size
            >>> grid_size(0.1, 0.1, (1.0, 1.0), max_px=None)
            (1, 1)

            ```
        - A ceiling is enforced when one is given:
            ```python
            >>> from pyramids.base._grid import grid_size
            >>> grid_size(1000.0, 10.0, (1.0, 1.0), max_px=100)
            Traceback (most recent call last):
                ...
            ValueError: requested read exceeds the 100 px limit: 1000x10

            ```

    See Also:
        pyramids.dataset.window.Window.from_bounds: Sizes a window from a bbox
            and a geotransform, when the caller has a grid to snap to rather
            than a bare span and resolution.
    """
    x_res, y_res = res
    # Finite as well as positive. `<= 0` alone lets both through: `nan` fails every
    # comparison and reaches `round()`, which raises "cannot convert float NaN to
    # integer", and `inf` divides to 0.0, which the clamp below turns into a 1x1 grid
    # with no error at all.
    if not all(math.isfinite(value) and value > 0 for value in (x_res, y_res)):
        raise ValueError(
            f"resolution must be a strictly positive, finite number on each axis, "
            f"got {res!r}"
        )
    width = max(1, round(span_x / x_res))
    height = max(1, round(span_y / y_res))
    if max_px is not None and (width > max_px or height > max_px):
        raise ValueError(
            f"requested read exceeds the {max_px} px limit: {width}x{height}"
        )
    return width, height
