"""A window-addressable write view of one raster band (issue #1774).

`dask.array.store` drives a write by assigning each computed block into a
target with numpy-style `__setitem__`; it needs nothing else from the object
(it never reads `shape` or `dtype`). `_IO.write_array` cannot serve that role:
it is a whole-call API that hands its argument straight to GDAL, which
requires a materialised `numpy.ndarray`.

:class:`WriteTarget` is that missing seam. It converts a `(row_slice,
col_slice)` key into a GDAL offset and writes the block there, holding a lock
for the duration so concurrent block writes to one GDAL handle serialise.

The lock matters because a GDAL dataset handle is not thread-safe for
concurrent writes. `dask.array.store` locks by default, but a caller driving
the target from a bare thread pool does not, so the target locks itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pyramids.base._errors import OutOfBoundsError
from pyramids.base._locks import DummyLock

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pyramids.dataset.dataset import Dataset


class WriteTarget:
    """A `__setitem__`-addressable view of one band, for `dask.array.store`.

    Args:
        dataset: The dataset to write into. Must be opened for writing.
        band: Zero-based band index this target writes.
        lock: A lock acquired around every write. `None` means no extra
            locking -- pass :meth:`~pyramids.dataset.engines.io._IO.write_lock`
            (what `_IO.write_target` does by default) or let
            `dask.array.store` supply one.

    Examples:
        - Assigning a block writes it at that window:
            ```python
            >>> import numpy as np, tempfile, os
            >>> from pyramids.dataset import Dataset, GeoReference
            >>> path = os.path.join(tempfile.mkdtemp(), "target.tif")
            >>> ds = Dataset.create(
            ...     4, 4, dtype="float32",
            ...     geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326),
            ...     no_data_value=-9999.0, path=path,
            ... )
            >>> target = ds.io.write_target()
            >>> target[0:2, 0:2] = np.ones((2, 2), dtype="float32")
            >>> np.asarray(ds.io.read_array())[0:2, 0:2].tolist()
            [[1.0, 1.0], [1.0, 1.0]]

            ```
    """

    def __init__(self, dataset: Dataset, band: int = 0, lock: Any = None) -> None:
        self._ds = dataset
        self._band = band
        self._lock = DummyLock() if lock is None else lock

    @property
    def shape(self) -> tuple[int, int]:
        """The band's `(rows, columns)`."""
        return (self._ds.rows, self._ds.columns)

    @property
    def dtype(self) -> np.dtype:
        """The band's numpy dtype."""
        return np.dtype(self._ds.numpy_dtype[self._band])

    def __repr__(self) -> str:
        """Name the dataset band and shape this target writes into."""
        return f"WriteTarget(band={self._band}, shape={self.shape})"

    def flush(self) -> None:
        """Push the dataset's block cache out to the file.

        `__setitem__` flushes only the band it wrote, and for a GTiff that does not flush
        the file's directory. Flushing the dataset per block would cost throughput, so a
        caller driving `dask.array.store` against this target directly calls this once the
        store finishes; :meth:`~pyramids.dataset.engines.io._IO.write_array` does it for
        you on the lazy path. Note this is GDAL's `FlushCache`, not a close: whether
        another handle then sees the blocks of a still-open dataset is driver- and
        platform-dependent.
        """
        self._ds._raster.FlushCache()

    def __setitem__(self, key: Any, value: Any) -> None:
        """Write `value` into the window `key` names.

        Args:
            key: A `(row_slice, col_slice)` tuple -- what `dask.array.store`
                passes -- or a single slice, taken as rows over every column.
                Steps other than `1` are refused; GDAL writes contiguous
                windows only.
            value: The block to write, of the window's shape.

        Raises:
            TypeError: `key` is not a slice or a tuple of slices, or carries a step.
            OutOfBoundsError: The window falls outside the raster.
            ValueError: `value`'s shape does not match the window.
        """
        row_slice, col_slice = self._normalise_key(key)
        row_off, n_rows = self._bounds(row_slice, self._ds.rows, "row")
        col_off, n_cols = self._bounds(col_slice, self._ds.columns, "column")

        block = np.asarray(value)
        # Compare the whole shape, not just the trailing two axes: a `(1, rows, cols)`
        # or `(bands, rows, cols)` block satisfies a trailing-axes check and then dies
        # inside GDAL with a bare "expected array of dim 2".
        if block.shape != (n_rows, n_cols):
            raise ValueError(
                f"block shape {block.shape} does not match the window "
                f"({n_rows}, {n_cols}) named by {key!r}."
            )

        with self._lock:
            gdal_band = self._ds._raster.GetRasterBand(self._band + 1)
            gdal_band.WriteArray(block, xoff=col_off, yoff=row_off)
            gdal_band.FlushCache()

    @staticmethod
    def _normalise_key(key: Any) -> tuple[slice, slice]:
        """Return `key` as a `(row_slice, col_slice)` pair."""
        if isinstance(key, slice):
            resolved = (key, slice(None))
        elif (
            isinstance(key, tuple)
            and len(key) == 2
            and all(isinstance(part, slice) for part in key)
        ):
            resolved = (key[0], key[1])
        else:
            raise TypeError(
                f"a write target is addressed with a slice or a (row_slice, col_slice) "
                f"tuple, got {key!r}."
            )
        return resolved

    @staticmethod
    def _bounds(part: slice, extent: int, axis: str) -> tuple[int, int]:
        """Return `(offset, length)` for `part` over an axis of `extent` cells."""
        if part.step not in (None, 1):
            raise TypeError(
                f"a write target writes contiguous windows; {axis} slice step "
                f"{part.step!r} is not supported."
            )
        offset = 0 if part.start is None else int(part.start)
        stop = extent if part.stop is None else int(part.stop)
        if offset < 0 or stop > extent or stop < offset:
            raise OutOfBoundsError(
                f"{axis} slice {part.start}:{part.stop} falls outside the raster's "
                f"{extent} {axis}s."
            )
        return offset, stop - offset
