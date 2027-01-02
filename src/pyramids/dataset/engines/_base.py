"""Base classes shared by every engine in :mod:`pyramids.dataset.engines`.

Defines :class:`_Engine`, the holder of the dataset that every public
engine class subclasses, plus the pickle placeholder used when a
caller pickles an engine directly. Also exposes the module-level
`logger` that staticmethods (which have no `self._ds` to reach
the Dataset's logger through) fall back on.

Which classes have engines, and what an engine has to own, is recorded in
`docs/adr/0008-engine-ownership.md`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from pyramids.base.crs import sr_from_epsg

if TYPE_CHECKING:
    from pyramids.dataset.abstract_dataset import RasterBase

# Every engine is parameterised by the concrete dataset it collaborates with:
# the raster engines bind `_Engine["Dataset"]`, the netCDF engines
# `_Engine["NetCDFBase"]`. This lets the type checker resolve `self._ds.<attr>`
# against the right surface (e.g. NetCDFBase-only members on the netCDF engines).
# Bound to the `RasterBase` ABC that `Dataset`/`NetCDFBase` extend.
_DatasetT = TypeVar("_DatasetT", bound="RasterBase")


# Module-level logger used by engine staticmethods that have no
# `self._ds` to reach the Dataset's logger through.
logger = logging.getLogger("pyramids.dataset.engines")


class _Placeholder:
    """Stand-in returned by `_Engine.__reduce__`.

    Exists only as the unpickle target for a directly-pickled engine.
    A `Dataset` stores no engine, so its own pickle never holds one:
    each accessor builds a new engine when it is read.
    """


def _recreate_placeholder() -> _Placeholder:
    return _Placeholder()


class _Engine(Generic[_DatasetT]):
    """Base class for every Dataset collaborator.

    Holds a plain reference to the parent `Dataset`, so that
    `Dataset.read_file(path).io.read_array()` keeps the temporary
    dataset alive for the call. That makes no cycle: the accessors
    (`ds.io`, `ds.spatial`, ...) are properties that build a new engine
    each time, and the dataset stores none. A cycle would delay the
    release of the GDAL handle until the collector ran, long enough to
    fail a file unlink on Windows.

    An accessor registered by a plugin **is** stored on the dataset, so
    it is given a `weakref.proxy` instead, which reads the same.

    Also overrides `__reduce__` so direct engine pickling
    (`pickle.dumps(ds.io)`) produces a placeholder rather than a
    circular pickle through `_ds`.
    """

    # Single-slot class. Forbids extra attributes (catches typos
    # and accidental state on engines) but still allows reassigning
    # the slot itself.
    __slots__ = ("_ds",)

    # Typed as the dataset, also when a plugin accessor holds a proxy to one, so
    # the checker resolves `self._ds.crs`, `self._ds.io.read_array(...)`, etc.
    _ds: _DatasetT

    def __init__(self, ds: _DatasetT) -> None:
        # Stored exactly as given: the dataset itself, or a plugin accessor's proxy to it.
        self._ds = ds

    def _undeclared_crs(self) -> str:
        """The CRS that the dataset knows but its raster does not declare.

        A NetCDF variable can take its CRS from its axes, or from `set_crs`, and its raster
        does not always keep it. A result that GDAL builds from that raster alone loses it.

        Returns:
            str: The CRS as WKT; empty when the raster declares one, or when there is none.
        """
        wkt = ""
        if not self._ds.raster.GetProjection():
            wkt = self._ds.crs or ""
            if not wkt and self._ds.epsg:
                wkt = sr_from_epsg(self._ds.epsg).ExportToWkt()
        return wkt

    def __reduce__(self) -> tuple[Any, tuple]:
        return (_recreate_placeholder, ())
