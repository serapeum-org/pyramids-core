"""Band-axis layout of an array, and band selection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def reshape_as_image(arr: np.ndarray) -> np.ndarray:
    """Reshape a band-first ``(bands, rows, cols)`` array to band-last ``(rows, cols, bands)``.

    pyramids and GDAL use the band-first layout (``Dataset.read_array`` returns
    ``(bands, rows, cols)``), while matplotlib / PIL and most image tooling expect
    the band-last ``(rows, cols, bands)`` layout. This is the inverse of
    :func:`reshape_as_raster`. Masked arrays are preserved.

    Returns a view with permuted strides (no copy); wrap it in
    ``np.ascontiguousarray(...)`` if you need C-contiguous memory.

    Args:
        arr: A 3-D ``(bands, rows, cols)`` array.

    Returns:
        np.ndarray: The same data viewed as ``(rows, cols, bands)``.

    Raises:
        ValueError: If ``arr`` is not 3-D (a single-band ``(rows, cols)`` array must
            gain a band axis first, e.g. ``arr[None]``).

    Examples:
        - Move the band axis last for display:
            ```python
            >>> import numpy as np
            >>> from pyramids.base._band_layout import reshape_as_image
            >>> reshape_as_image(np.zeros((3, 4, 5))).shape
            (4, 5, 3)

            ```
    """
    if arr.ndim != 3:
        raise ValueError(
            f"expected a 3-D (bands, rows, cols) array, got ndim={arr.ndim}"
        )
    return np.moveaxis(arr, 0, -1)


def reshape_as_raster(arr: np.ndarray) -> np.ndarray:
    """Reshape a band-last ``(rows, cols, bands)`` array to band-first ``(bands, rows, cols)``.

    The inverse of :func:`reshape_as_image`: converts image-style ``(rows, cols,
    bands)`` arrays back to the band-first ``(bands, rows, cols)`` layout GDAL and
    pyramids use. Masked arrays are preserved.

    Returns a view with permuted strides (no copy); wrap it in
    ``np.ascontiguousarray(...)`` if you need C-contiguous memory.

    Args:
        arr: A 3-D ``(rows, cols, bands)`` array.

    Returns:
        np.ndarray: The same data viewed as ``(bands, rows, cols)``.

    Raises:
        ValueError: If ``arr`` is not 3-D.

    Examples:
        - Move the band axis first for writing:
            ```python
            >>> import numpy as np
            >>> from pyramids.base._band_layout import reshape_as_raster
            >>> reshape_as_raster(np.zeros((4, 5, 3))).shape
            (3, 4, 5)

            ```
    """
    if arr.ndim != 3:
        raise ValueError(
            f"expected a 3-D (rows, cols, bands) array, got ndim={arr.ndim}"
        )
    return np.moveaxis(arr, -1, 0)


def normalize_band_selection(
    bands: int | Sequence[int] | None,
    band_count: int,
    *,
    caller: str,
) -> list[int]:
    """Normalise a ``bands=`` argument to a validated list of 0-based band indices.

    The raster->table exporters (:meth:`pyramids.dataset.engines.io._IO.to_dataframe`, :meth:`pyramids.dataset.engines.io._IO.to_xyz`,
    :meth:`pyramids.dataset.engines.vectorize._Vector.to_geodataframe`) share this so a band subset is selected the same way
    everywhere: ``None`` means every band, an ``int`` one band, and any other sequence the
    listed bands -- all **0-based**. The returned list is always explicit (``None`` expands
    to ``range(band_count)``), so callers never special-case ``None`` again.

    Args:
        bands: The selection -- ``None`` (every band), an ``int`` (one band), or a sequence
            of ``int`` indices. All indices are 0-based.
        band_count: The raster's band count, used to expand ``None`` and to bound-check.
        caller: The public method name (e.g. ``"Dataset.to_xyz"``) woven into the error
            messages so a bad call names the method the user actually invoked.

    Returns:
        list[int]: The explicit, validated 0-based band indices, in the order given.

    Raises:
        TypeError: ``bands`` is a ``bool`` or a ``str``. A ``bool`` subclasses ``int`` and a
            ``str`` is iterable, so both would otherwise silently select band 1/0 or iterate
            characters -- almost always a caller mistake, so they are rejected up front.
        ValueError: the selection is empty, any index is outside ``0..band_count - 1``, or an
            index is repeated (duplicates would yield duplicate-label columns).

    Examples:
        ```python
        >>> from pyramids.base._band_layout import normalize_band_selection
        >>> normalize_band_selection(None, 3, caller="Dataset.to_xyz")
        [0, 1, 2]
        >>> normalize_band_selection(2, 3, caller="Dataset.to_xyz")
        [2]
        >>> normalize_band_selection([0, 2], 3, caller="Dataset.to_xyz")
        [0, 2]

        ```
    """
    if bands is None:
        selected = list(range(band_count))
    else:
        # bool subclasses int, so guard it before the int branch or True/False would silently
        # select band 1/0; a str is a Sequence, so guard it before the sequence branch or it
        # would iterate characters -- both are almost certainly a caller mistake.
        if isinstance(bands, bool):
            raise TypeError(
                f"{caller}() got a boolean bands={bands!r}; pass a band index, a "
                "sequence of indices, or None for every band."
            )
        if isinstance(bands, str):
            raise TypeError(
                f"{caller}() got a string bands={bands!r}; pass a band index, a "
                "sequence of indices, or None for every band."
            )
        if isinstance(bands, (int, np.integer)):
            selected = [int(bands)]
        else:
            selected = [int(b) for b in bands]
        if not selected:
            raise ValueError(
                f"{caller}() was given an empty bands= selection; pass bands=None "
                f"for every band, or indices in 0..{band_count - 1}."
            )
        out_of_range = [b for b in selected if not 0 <= b < band_count]
        if out_of_range:
            raise ValueError(
                f"{caller}() got band index/indices {out_of_range} out of range for "
                f"a {band_count}-band raster (valid 0..{band_count - 1})."
            )
        duplicates = sorted({b for b in selected if selected.count(b) > 1})
        if duplicates:
            raise ValueError(
                f"{caller}() got duplicate band index/indices {duplicates}; each band may be "
                "selected at most once (duplicates would yield duplicate-label columns)."
            )
    return selected
