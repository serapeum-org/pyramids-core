"""The :class:`Grid` target-grid specification for collection constructors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from pyramids.base._bbox import Bbox


@dataclass(frozen=True, slots=True)
class Grid:
    """Target output grid for a reprojected / aligned collection.

    Describes the grid every timestep is warped onto — currently by
    :meth:`~pyramids.dataset.DatasetCollection.from_stac`. It has three states:

    * **empty** (every field left at its default) — no reprojection; each
      timestep keeps its native grid.
    * **template** (``like``) — match an existing
      :class:`~pyramids.dataset.Dataset`'s CRS + geotransform + shape exactly.
    * **explicit** (``crs`` + ``resolution`` + ``bounds``, all three) — build a
      grid from those values, with the extent snapped by ``anchor``.

    ``like`` and the ``crs`` / ``resolution`` / ``bounds`` trio are mutually
    exclusive, and the trio is all-or-nothing (there is no inference of a
    missing member). These invariants are enforced at construction, so an
    invalid combination raises here rather than deep inside a constructor.

    Args:
        like: An existing :class:`~pyramids.dataset.Dataset` whose grid to copy,
            or ``None``.
        crs: Target CRS (EPSG int like ``32633``, or a CRS string) for an
            explicit grid.
        resolution: Target pixel size, in the target CRS's units.
        bounds: Target ``(minx, miny, maxx, maxy)`` extent, expressed in ``crs``
            (not lon/lat).
        anchor: Grid-snap rule for the explicit grid. Only ``"edge"`` is
            supported today (pixel edges snap to multiples of ``resolution`` so
            independently built grids co-register).

    Raises:
        ValueError: ``like`` is combined with any of ``crs`` / ``resolution`` /
            ``bounds``; the explicit trio is given only partially; ``anchor``
            is not ``"edge"``; or ``resolution`` is not a positive, finite number.

    Examples:
        - An explicit target grid:

          ```python
          >>> from pyramids.dataset import Grid
          >>> grid = Grid(crs=32633, resolution=10, bounds=(0, 0, 1000, 1000))
          >>> grid.is_empty
          False

          ```
        - An empty grid means "keep the native grid":

          ```python
          >>> from pyramids.dataset import Grid
          >>> Grid().is_empty
          True

          ```
        - Mixing the two modes is rejected:

          ```python
          >>> from pyramids.dataset import Grid
          >>> Grid(crs=32633, resolution=10)
          Traceback (most recent call last):
              ...
          ValueError: Grid: crs, resolution, and bounds must all be given together (or use like=).

          ```
    """

    like: Any = None
    crs: int | str | None = None
    resolution: float | None = None
    bounds: Bbox | None = None
    anchor: str = "edge"

    def __post_init__(self) -> None:
        """Validate the mutually-exclusive modes, the anchor and the resolution.

        Raises:
            ValueError: If `like` is combined with `crs`/`resolution`/`bounds`, if those
                three are not all given together, if `anchor` is not ``"edge"``, or if
                `resolution` is not a positive, finite number.
        """
        given = [v is not None for v in (self.crs, self.resolution, self.bounds)]
        if self.like is not None and any(given):
            raise ValueError(
                "Grid: like= is mutually exclusive with crs/resolution/bounds."
            )
        if self.like is None and any(given) and not all(given):
            raise ValueError(
                "Grid: crs, resolution, and bounds must all be given together "
                "(or use like=)."
            )
        if self.anchor != "edge":
            raise ValueError(f"Grid: anchor must be 'edge', got {self.anchor!r}.")
        if self.resolution is not None and not (
            math.isfinite(self.resolution) and self.resolution > 0.0
        ):
            # Checked here because this is the only placement that catches all four
            # degenerate values. A negative resolution used to be accepted and align a
            # whole cube onto a 1x1 template; zero and nan never reached the shared
            # `grid_size` guard at all, dying earlier in the floor/ceil snap with a
            # `ZeroDivisionError` and "cannot convert float NaN to integer" -- messages
            # that name neither the argument nor the value the caller passed.
            raise ValueError(
                f"Grid: resolution must be a positive, finite number, got "
                f"{self.resolution!r}."
            )

    @property
    def is_empty(self) -> bool:
        """Whether no target grid is specified (the native grid is kept)."""
        return (
            self.like is None
            and self.crs is None
            and self.resolution is None
            and self.bounds is None
        )
