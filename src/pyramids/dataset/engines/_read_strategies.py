"""Read-path strategies for ``Dataset.read_array``.

``read_array`` picks exactly one read path from the resolved options: lazy
(``chunks``), decimated (``out_shape``), boundless, thread-safe, or the default
eager read. Each path is a :class:`ReadStrategy` that (a) declares when it
:meth:`matches` a :class:`~pyramids.dataset.engines._read_request.ReadRequest`,
(b) enforces its own per-path preconditions, (c) performs the read against the IO
engine, and (d) names the array backend it produces. The dispatch collapses to:
pick the first matching strategy, read, record the backend.

The per-path preconditions live here (rather than on ``ReadRequest``) because they
depend on the *resolved* ``window`` — the value ``read_array`` computes from
``bbox``/``window`` and a polygon-to-pixel conversion just before dispatch and
passes to :meth:`ReadStrategy.read` alongside the request. The strategy order in
:data:`READ_STRATEGIES` reproduces the original ``if/elif`` ladder exactly, so a
multi-option input still resolves to the same path; the decimated and boundless
paths now also honour ``masked=True`` (building the mask from their own read),
while the remaining precondition errors — ``chunks`` or ``threadsafe`` with
``masked``, ``chunks`` with a ``window`` — still fire from the same path.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from geopandas.geodataframe import GeoDataFrame

from pyramids.dataset.engines._read_request import ReadRequest
from pyramids.dataset.engines._validate import validate_band_index

if TYPE_CHECKING:
    from pyramids.dataset.engines.io import _IO


class ReadStrategy(ABC):
    """One read path: when it applies, how it reads, and what backend it yields.

    Attributes:
        backend: The array backend a successful read on this path produces —
            ``"numpy"`` for eager paths, ``"dask"`` for the lazy path. Recorded on
            the dataset after the read so ``Dataset`` reports the right backend.

    Examples:
        - Selecting the path for a chunked (lazy) request picks the dask backend:
            ```python
            >>> from pyramids.dataset.engines._read_request import ReadRequest
            >>> from pyramids.dataset.engines._read_strategies import READ_STRATEGIES
            >>> req = ReadRequest(
            ...     band=0, chunks=4, lock=None, out_shape=None,
            ...     resampling="nearest", boundless=False, fill_value=None,
            ...     masked=False, unpack=False, threadsafe=False,
            ... )
            >>> next(s for s in READ_STRATEGIES if s.matches(req)).backend
            'dask'

            ```
        - A plain request falls through to the eager (numpy) path:
            ```python
            >>> from pyramids.dataset.engines._read_request import ReadRequest
            >>> from pyramids.dataset.engines._read_strategies import READ_STRATEGIES
            >>> req = ReadRequest(
            ...     band=0, chunks=None, lock=None, out_shape=None,
            ...     resampling="nearest", boundless=False, fill_value=None,
            ...     masked=False, unpack=False, threadsafe=False,
            ... )
            >>> next(s for s in READ_STRATEGIES if s.matches(req)).backend
            'numpy'

            ```
    """

    backend: str

    @abstractmethod
    def matches(self, req: ReadRequest) -> bool:
        """Return whether this strategy handles ``req``'s option combination."""

    @abstractmethod
    def read(self, io: _IO, req: ReadRequest, window: Any) -> Any:
        """Validate this path's preconditions and read through ``io``.

        Args:
            io: The IO engine bound to the dataset being read.
            req: The validated option bundle selecting this path.
            window: The resolved read window — a pixel ``Window``, a
                ``GeoDataFrame`` (an unconverted geometry window handed to the
                boundless path), a ``[col_off, row_off, cols, rows]`` list, or
                ``None`` for a full read.
        """


class LazyRead(ReadStrategy):
    """Dask-backed lazy read, selected by ``chunks=``."""

    backend = "dask"

    def matches(self, req: ReadRequest) -> bool:
        """Match when a dask ``chunks`` spec was given."""
        return req.chunks is not None

    def read(self, io: _IO, req: ReadRequest, window: Any) -> Any:
        """Reject eager-only pairings, then build the lazy array."""
        if window is not None:
            raise ValueError(
                "read_array(chunks=..., window=...) is not supported; "
                "read lazily and slice the resulting dask array instead."
            )
        if req.out_shape is not None:
            raise NotImplementedError(
                "read_array(out_shape=...) is not supported together with "
                "chunks=; decimate eagerly, or coarsen the dask array."
            )
        if req.masked:
            raise NotImplementedError(
                "read_array(masked=True) is not supported together with "
                "chunks=; read eagerly, or mask the dask array yourself."
            )
        # ``matches`` only selected this path because a chunk spec was given.
        assert req.chunks is not None
        return io._lazy_read_array(
            band=req.band, chunks=req.chunks, lock=req.lock, threadsafe=req.threadsafe
        )


class DecimatedRead(ReadStrategy):
    """Overview-decimated read, selected by ``out_shape=``."""

    backend = "numpy"

    def matches(self, req: ReadRequest) -> bool:
        """Match when a decimated ``out_shape`` was given."""
        return req.out_shape is not None

    def read(self, io: _IO, req: ReadRequest, window: Any) -> Any:
        """Read at the requested shape, masking the decimated read when asked."""
        # ``matches`` only selected this path because an out_shape was given.
        assert req.out_shape is not None
        arr = io._decimated_read(req.band, window, req.out_shape, req.resampling)
        if req.masked:
            # The mask comes from the same decimated read: the no-data comparison
            # on the decimated stored values plus the mask band decimated to the
            # same buffer size (``_band_mask`` sizes it to ``arr.shape``). It thus
            # equals the decimated read's sentinel cells, which is an approximate
            # no-data mask -- a blending ``resampling`` erodes no-data regions and
            # ``nearest`` subsamples them, so neither preserves scattered no-data
            # (see ``read_array``); read at native resolution for an exact mask.
            arr = io._to_masked(arr, req.band, window=window)
        return arr


class BoundlessRead(ReadStrategy):
    """Edge-padded windowed read, selected by ``boundless=True``."""

    backend = "numpy"

    def matches(self, req: ReadRequest) -> bool:
        """Match when boundless padding was requested."""
        return req.boundless

    def read(self, io: _IO, req: ReadRequest, window: Any) -> Any:
        """Require a pixel window, pad-read, and mask padding + invalid pixels when asked."""
        if window is None:
            raise ValueError(
                "read_array(boundless=True) requires a window; a full read "
                "cannot extend past the raster."
            )
        if isinstance(window, GeoDataFrame):
            raise ValueError(
                "boundless reads need a pixel window (Window or "
                "[col_off, row_off, cols, rows] list); geometry windows "
                "are clipped by definition."
            )
        return io._boundless_read(req.band, window, req.fill_value, masked=req.masked)


class ThreadsafeRead(ReadStrategy):
    """Eager read via a private per-thread handle, selected by ``threadsafe=True``."""

    backend = "numpy"

    def matches(self, req: ReadRequest) -> bool:
        """Match when a per-thread isolated read was requested."""
        return req.threadsafe

    def read(self, io: _IO, req: ReadRequest, window: Any) -> Any:
        """Reject masked thread-safe reads, then read via the per-thread handle."""
        if req.masked:
            raise NotImplementedError(
                "read_array(threadsafe=True) is not supported together "
                "with masked=True; the mask band would be read from the "
                "shared handle, defeating the per-thread isolation. Read "
                "masked without threadsafe, or mask the result yourself."
            )
        return io._threadsafe_eager_read(band=req.band, window=window)


class EagerRead(ReadStrategy):
    """The default eager read on the shared handle; matches everything else."""

    backend = "numpy"

    def matches(self, req: ReadRequest) -> bool:
        """Always match — this is the fallback path."""
        return True

    def read(self, io: _IO, req: ReadRequest, window: Any) -> Any:
        """Read all bands or a single band directly, optionally masking the result."""
        # Function-scoped to break the io -> _read_strategies -> io cycle: `io.py`
        # imports `READ_STRATEGIES` from this module at import time, so naming
        # `_stack_bands` at module level fails with "cannot import name
        # '_stack_bands' from partially initialized module".
        from pyramids.dataset.engines.io import _stack_bands

        band = req.band
        # The shared handle is used directly here; the captured cloud config is
        # already installed by read_array's @under_gdal_env decorator.
        if not (band is None and io._ds.band_count > 1):
            validate_band_index(band, io._ds.band_count)

        def read_one(index: int) -> Any:
            """Read band `index` whole, or through the already-resolved window.

            `window` is a resolved pixel window (a `Window` or a
            `[col_off, row_off, cols, rows]` list -- any geometry window was converted
            to one before dispatch), so `_read_block` applies the identical window to
            every band without re-parsing its dimensions here.
            """
            if window is None:
                return io._ds._iloc(index).ReadAsArray()
            return io._read_block(index, window)

        # `_stack_bands` owns what `band=None` means -- every band stacked on a leading
        # axis, or one band read flat, with `None` on a single-band raster meaning band
        # 0. This site spelled that rule out again across two nested branches.
        arr: Any = _stack_bands(read_one, band, io._ds.band_count)
        if req.masked:
            arr = io._to_masked(arr, band, window=window)
        return arr


READ_STRATEGIES: tuple[ReadStrategy, ...] = (
    LazyRead(),
    DecimatedRead(),
    BoundlessRead(),
    ThreadsafeRead(),
    EagerRead(),
)
"""The read paths in selection order (first :meth:`~ReadStrategy.matches` wins).

The order reproduces ``read_array``'s original ``if chunks / elif out_shape / elif
boundless / elif threadsafe / else`` ladder, so multi-option inputs still resolve
to the same path and raise the same precondition errors (the ones that remain
after the decimated and boundless paths gained ``masked=True`` support).
"""
