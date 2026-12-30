"""The dimensions that the bands of a raster run over.

A raster has bands, and a NetCDF variable has dimensions. The variable on `(time, level, lat, lon)`
has one band for each `(time, level)` pair, the last dimension fastest. :class:`BandAxes` says which
dimensions those are, how long each is, and what its steps are called.

It is one frozen value. A result therefore shares it with its source, and an operation that changes
the layout makes a new one.

Kept under `base` because a plain `Dataset` carries one too, on its way into a NetCDF store.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class BandAxis:
    """One of the dimensions that the bands run over.

    Attributes:
        name: The dimension. Two axes of a variable may have the same one, as in a kernel on
            `(time, level, level)`.
        size: Its length.
        labels: The coordinate of each step, or `None` for a dimension without coordinates.

    Raises:
        ValueError: There are more or fewer labels than steps.
    """

    name: str
    size: int
    labels: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        """Refuse labels that do not go with the steps."""
        if self.labels is not None and len(self.labels) != self.size:
            raise ValueError(
                f"{self.name!r} has {self.size} steps and {len(self.labels)} labels."
            )


@dataclass(frozen=True)
class BandAxes:
    """The dimensions that the bands of a raster run over, in storage order.

    Attributes:
        axes: The dimensions. None for a raster whose bands stand for no dimension.

    Examples:
        - The bands of a variable on `(time, level)`, and of the same variable at one level:
            ```python
            >>> from pyramids.base._band_axes import BandAxes
            >>> layout = BandAxes.of(["time", "level"], [2, 3], {"level": [1000, 850, 500]})
            >>> layout.names, layout.sizes, layout.band_count
            (('time', 'level'), (2, 3), 6)
            >>> dict(layout.cut(1, [2]).labels)
            {'time': None, 'level': [500]}

            ```
        - Each axis has labels of its own, also when two have the same name:
            ```python
            >>> from pyramids.base._band_axes import BandAxes
            >>> kernel = BandAxes.of(["k", "k"], [3, 3], {"k": [1000, 850, 500]})
            >>> [axis.labels for axis in kernel.cut(0, [1]).axes]
            [(850,), (1000, 850, 500)]

            ```
    """

    axes: tuple[BandAxis, ...] = ()

    @classmethod
    def of(
        cls,
        names: Iterable[str],
        sizes: Iterable[int],
        labels: Mapping[str, Sequence[Any] | None],
    ) -> BandAxes:
        """A layout from the names, the lengths and the labels of its dimensions.

        Args:
            names: The dimensions, in storage order.
            sizes: Their lengths.
            labels: The coordinates of each dimension. One that is missing here, or whose labels
                are not as many as its steps, has none.

        Returns:
            BandAxes: The layout.
        """
        return cls(
            tuple(
                BandAxis(name, int(size), _fitting(labels.get(name), int(size)))
                for name, size in zip(names, sizes, strict=True)
            )
        )

    @cached_property
    def names(self) -> tuple[str, ...]:
        """The dimensions."""
        return tuple(axis.name for axis in self.axes)

    @cached_property
    def sizes(self) -> tuple[int, ...]:
        """Their lengths."""
        return tuple(axis.size for axis in self.axes)

    @property
    def labels(self) -> Mapping[str, list[Any] | None]:
        """The coordinates of each dimension, by its name. Read only.

        The lists are new ones each time, so editing one changes no layout. Of two axes with the
        same name it holds those of the first, which is the one that every operation along a
        dimension works on.
        """
        found: dict[str, list[Any] | None] = {}
        for axis in self.axes:
            found.setdefault(
                axis.name, None if axis.labels is None else list(axis.labels)
            )
        return MappingProxyType(found)

    @property
    def band_count(self) -> int:
        """How many bands a raster on these dimensions has."""
        return math.prod(self.sizes)

    def first_labels(self, band_count: int) -> list[Any] | None:
        """The labels of the first dimension, while they are those of the bands there are.

        Args:
            band_count: How many bands the raster has. An operation on the raster may have changed
                that.

        Returns:
            list[Any] | None: The labels, or `None` when the first dimension has none, when there
            is no dimension, and when the raster has another number of bands.
        """
        labels = self.axes[0].labels if self.axes else None
        current = band_count in (self.band_count, 0)
        return list(labels) if labels is not None and current else None

    def cut(self, index: int, positions: Sequence[int]) -> BandAxes:
        """The layout after keeping some steps of one axis.

        Args:
            index: The axis.
            positions: The steps that are kept, in their new order.

        Returns:
            BandAxes: The layout. The other axes are as they were.
        """
        axis = self.axes[index]
        labels = (
            None
            if axis.labels is None
            else tuple(axis.labels[int(position)] for position in positions)
        )
        kept = BandAxis(axis.name, len(positions), labels)
        return BandAxes((*self.axes[:index], kept, *self.axes[index + 1 :]))

    def without(self, indices: Iterable[int]) -> BandAxes:
        """The layout after removing some axes.

        Args:
            indices: The axes that are removed.

        Returns:
            BandAxes: The layout.
        """
        gone = set(indices)
        return BandAxes(
            tuple(axis for index, axis in enumerate(self.axes) if index not in gone)
        )

    def labelled(self, labels: Mapping[str, Sequence[Any] | None]) -> BandAxes:
        """The layout with other labels on some of its dimensions.

        Args:
            labels: The new coordinates, by dimension. `None` takes them away. An axis that has
                another length than its new labels keeps its own: after `cut` one of two axes with
                the same name may be shorter than the other.

        Returns:
            BandAxes: The layout.
        """
        return BandAxes(
            tuple(
                axis
                if axis.name not in labels or not _fits(labels[axis.name], axis.size)
                else replace(axis, labels=_fitting(labels[axis.name], axis.size))
                for axis in self.axes
            )
        )

    def renamed(self, names: Iterable[str]) -> BandAxes:
        """The layout with other names, one for each axis.

        Args:
            names: The new names, in storage order.

        Returns:
            BandAxes: The layout.
        """
        return BandAxes(
            tuple(
                replace(axis, name=name)
                for axis, name in zip(self.axes, names, strict=True)
            )
        )


def _fits(labels: Sequence[Any] | None, size: int) -> bool:
    """Whether labels can be those of a dimension of this length; no labels fit any."""
    return labels is None or len(labels) == size


def _fitting(labels: Sequence[Any] | None, size: int) -> tuple[Any, ...] | None:
    """The labels as a tuple, or `None` when there are none or they are not `size` many."""
    return tuple(labels) if labels is not None and _fits(labels, size) else None
