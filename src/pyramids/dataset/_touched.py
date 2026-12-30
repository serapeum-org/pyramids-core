"""When a crop can keep every cell that a polygon touches."""

from __future__ import annotations

from typing import Any

from pyramids.dataset.abstract_dataset import RasterBase


def check_all_touched(mask: Any, touch: bool, all_touched: bool) -> None:
    """Refuse `all_touched=True` next to arguments that say otherwise.

    The crops of a raster, of a NetCDF store and of a collection share it. The last two ask before
    they go over their variables or time steps.

    Args:
        mask: The mask of the crop, or `None` when a `bbox` is given.
        touch: The `touch` of the crop.
        all_touched: The `all_touched` of the crop.

    Raises:
        ValueError: `touch` is `False`, or the mask is a raster.

    Examples:
        - The defaults, and the keyword on its own, are fine:
            ```python
            >>> from pyramids.dataset._touched import check_all_touched
            >>> check_all_touched(None, touch=False, all_touched=False)
            >>> check_all_touched(None, touch=True, all_touched=True)

            ```
        - `touch=False` leaves out cells that the keyword keeps:
            ```python
            >>> from pyramids.dataset._touched import check_all_touched
            >>> check_all_touched(None, touch=False, all_touched=True)
            Traceback (most recent call last):
                ...
            ValueError: crop(touch=False, all_touched=True) contradicts itself: ...

            ```
    """
    if all_touched and not touch:
        raise ValueError(
            "crop(touch=False, all_touched=True) contradicts itself: `touch=False` leaves out "
            "cells that `all_touched=True` keeps. Pass one of the two."
        )
    if all_touched and isinstance(mask, RasterBase):
        raise ValueError(
            "crop(all_touched=True) needs a polygon or a `bbox`: a raster mask says itself which "
            "cells to keep."
        )
