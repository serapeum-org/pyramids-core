"""Conversion between GDAL, OGR and NumPy data types."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from osgeo import gdalconst, ogr  # gdal_array,
from osgeo.gdal import Dataset
from pandas import DataFrame


def _half_precision_columns(
    constants: Any,
) -> tuple[list[str], list[type], list[int], list[int | None]]:
    """The dtype-catalogue rows for GDAL's half-precision types, empty when GDAL has none.

    GDAL 3.11 added ``GDT_Float16`` and ``GDT_CFloat16`` (RFC 100) and the bundled
    build writes rasters in them, so the catalogue has to carry them. Every
    supported build is newer than that -- the conda pin is ``gdal >=3.13.3`` and the
    oldest vendored wheel carries 3.12.4 -- but an sdist install against a system
    GDAL can still predate it, and importing pyramids must keep working there.

    The rows are therefore *omitted* on such a build rather than filled with a
    placeholder code. :func:`_first_wins` keeps every pair whose halves are both
    non-``None``, so a placeholder like ``-1`` would become the value
    ``numpy_to_gdal_dtype(np.dtype("float16"))`` hands back -- and GDAL rejects it
    as a band type downstream -- where dropping the row restores the "data type is
    not supported" :class:`ValueError` that build used to raise. The placeholder
    would equally become a *key* of the GDAL->numpy and GDAL->OGR tables, answering
    for a code no GDAL can produce.

    Args:
        constants: The :mod:`osgeo.gdalconst` module, or any stand-in that carries
            (or lacks) its ``GDT_Float16`` / ``GDT_CFloat16`` attributes.

    Returns:
        tuple[list[str], list[type], list[int], list[int | None]]: The
        ``(names, numpy, gdal, ogr)`` column tails, all four empty when `constants`
        does not define both half-precision codes.

    Examples:
        - The running GDAL defines them, so both rows are contributed:
            ```python
            >>> from osgeo import gdalconst
            >>> from pyramids.base._dtypes import _half_precision_columns
            >>> _half_precision_columns(gdalconst)[0]
            ['float16', 'complex-float16']

            ```
        - A GDAL that predates RFC 100 contributes no row at all, rather than a
          placeholder code:
            ```python
            >>> from types import SimpleNamespace
            >>> from pyramids.base._dtypes import _half_precision_columns
            >>> _half_precision_columns(SimpleNamespace())
            ([], [], [], [])

            ```
    """
    columns: tuple[list[str], list[type], list[int], list[int | None]]
    if hasattr(constants, "GDT_Float16") and hasattr(constants, "GDT_CFloat16"):
        columns = (
            ["float16", "complex-float16"],
            [np.float16, np.complex64],
            [constants.GDT_Float16, constants.GDT_CFloat16],
            [ogr.OFTReal, None],
        )
    else:
        columns = ([], [], [], [])
    return columns


_HALF_NAMES, _HALF_NUMPY, _HALF_GDAL, _HALF_OGR = _half_precision_columns(gdalconst)

DTYPE_NAMES = [
    None,
    "byte",
    "uint16",
    "int16",
    "uint32",
    "int32",
    "float32",
    "float64",
    "complex-int16",
    "complex-int32",
    "complex-float32",
    "complex-float64",
    "uint64",
    "int64",
    "int8",
    "count",
] + _HALF_NAMES

GDAL_DTYPE = [
    gdalconst.GDT_Unknown,
    gdalconst.GDT_Byte,
    gdalconst.GDT_UInt16,
    gdalconst.GDT_Int16,
    gdalconst.GDT_UInt32,
    gdalconst.GDT_Int32,
    gdalconst.GDT_Float32,
    gdalconst.GDT_Float64,
    gdalconst.GDT_CInt16,
    gdalconst.GDT_CInt32,
    gdalconst.GDT_CFloat32,
    gdalconst.GDT_CFloat64,
    gdalconst.GDT_UInt64,
    gdalconst.GDT_Int64,
    gdalconst.GDT_Int8,
    gdalconst.GDT_TypeCount,
] + _HALF_GDAL

# Row ids, derived from the catalogue rather than listed, so a build without the
# half-precision rows cannot end up with more ids than rows.
GDAL_DTYPE_CODE = list(range(len(DTYPE_NAMES)))

OGR_DTYPE = [
    None,
    ogr.OFTInteger,
    ogr.OFTInteger,
    ogr.OFTInteger,
    ogr.OFTInteger64,
    ogr.OFTInteger64,
    ogr.OFTReal,
    ogr.OFTReal,
    None,
    None,
    None,
    None,
    ogr.OFTInteger64,
    ogr.OFTInteger64,
    ogr.OFTInteger,
    None,
] + _HALF_OGR

NUMPY_DTYPE = [
    None,
    np.uint8,
    np.uint16,
    np.int16,
    np.uint32,
    np.int32,
    np.float32,
    np.float64,
    np.complex64,
    np.complex64,
    np.complex64,
    np.complex128,
    np.uint64,
    np.int64,
    np.int8,
    None,
] + _HALF_NUMPY

DTYPE_CONVERSION_DF = DataFrame(
    columns=["id", "name", "numpy", "gdal", "ogr"],
    data=list(zip(GDAL_DTYPE_CODE, DTYPE_NAMES, NUMPY_DTYPE, GDAL_DTYPE, OGR_DTYPE)),
)


def _first_wins(keys: Sequence[Any], values: Sequence[Any]) -> dict[Any, Any]:
    """Zip `keys` onto `values`, keeping the first pair for a duplicated key.

    Mirrors the ``.values[0]`` semantics of the DataFrame masks these lookup
    tables replace: ``NUMPY_DTYPE`` maps ``np.complex64`` onto three different
    GDAL codes, and the earliest row wins. Pairs with a ``None`` on either side
    are dropped so the "unsupported dtype" guards still raise instead of
    returning a bogus ``None``.

    Args:
        keys (Sequence[Any]): Lookup keys, in table order.
        values (Sequence[Any]): Values positionally paired with `keys`.

    Returns:
        dict[Any, Any]: The first-wins mapping, with ``None``-bearing pairs
        removed.
    """
    mapping: dict[Any, Any] = {}
    for key, value in zip(keys, values):
        if key is None or value is None:
            continue
        if key not in mapping:
            mapping[key] = value
    return mapping


# Precomputed dtype lookups. The conversion helpers below used to run a
# full-column pandas boolean mask over `DTYPE_CONVERSION_DF` on every call --
# roughly 250 us for what is a fixed 16-row table lookup, paid per band and per
# timestep. These dicts are built once at import; `DTYPE_CONVERSION_DF` is kept
# because it is part of the module's public surface and still supplies the
# "available types" listings in the error messages.
_NUMPY_TO_GDAL: dict[Any, Any] = _first_wins(
    [None if dtype is None else np.dtype(dtype) for dtype in NUMPY_DTYPE], GDAL_DTYPE
)
_GDAL_TO_NUMPY: dict[Any, Any] = _first_wins(GDAL_DTYPE, NUMPY_DTYPE)
_GDAL_TO_OGR: dict[Any, Any] = _first_wins(GDAL_DTYPE, OGR_DTYPE)
# No OGR->numpy table: `OGR_DTYPE` holds only OFTInteger (0), OFTReal (2) and
# OFTInteger64 (12), and `ogr_to_numpy_dtype` answers all three directly, so
# such a dict could never be read.

# The historical pyramids default resampling method. Shared as the default
# argument value across the reproject / warp / align / overview APIs and reused
# as the canonical alias key below, so the literal is defined exactly once
# (S1192).


def numpy_to_gdal_dtype(arr: np.ndarray | np.dtype | str) -> int:
    """Map function between numpy and GDAL data types.

    Args:
        arr (np.ndarray | np.dtype | str): Numpy array or numpy data type.

    Returns:
        int: GDAL data type code.

    Raises:
        ValueError: If the input is not array/dtype/str-like, or if the numpy
            dtype has no GDAL counterpart.
    """
    if isinstance(arr, np.ndarray):
        np_dtype = arr.dtype
    elif isinstance(arr, np.dtype):
        np_dtype = arr
    elif isinstance(arr, str):
        np_dtype = np.dtype(arr)
    else:
        raise ValueError(
            "The given input is not a numpy array or a numpy data type, please provide a valid input"
        )
    # integer as gdal does not accept the dtype if it is int64
    matched = _NUMPY_TO_GDAL.get(np_dtype)
    if matched is None:
        raise ValueError(
            f"The given numpy data type is not supported: {np_dtype}, available types are: "
            f"{DTYPE_CONVERSION_DF['numpy'].dropna().tolist()}"
        )
    return int(matched)


def ogr_to_numpy_dtype(dtype_code: int):
    """Convert OGR dtype into numpy dtype.

    Args:
        dtype_code (int): OGR data type code
            - ogr.OFTInteger: 0
            - ogr.OFTIntegerList: 1
            - ogr.OFTReal: 2
            - ogr.OFTRealList: 3
            - ogr.OFTString: 4
            - ogr.OFTStringList: 5
            - ogr.OFTWideString: 6
            - ogr.OFTWideStringList: 7
            - ogr.OFTBinary: 8
            - ogr.OFTDate: 9
            - ogr.OFTTime: 10
            - ogr.OFTDateTime: 11
            - ogr.OFTInteger64: 12
            - ogr.OFTInteger64List: 13

    Returns:
        numpy.dtype: Numpy data type corresponding to the OGR code.

    Raises:
        ValueError: If `dtype_code` is not one of the three OGR types the
            conversion table covers.
    """
    # since there are more than one numpy dtype for the ogr.OFTInteger (0), and the ogr.OFTInteger64 (12),
    # we will return int32 for 0 and int64 for 12.
    result_dtype: type
    if dtype_code == 0:
        result_dtype = np.int32
    elif dtype_code == 12:
        result_dtype = np.int64
    elif dtype_code == 2:
        result_dtype = np.float64
    else:
        # `OGR_DTYPE` contains only these three codes, so anything else is
        # unsupported by definition -- there is no table left to consult.
        raise ValueError(
            f"The given OGR data type is not supported: {dtype_code}, available types are: "
            f"{DTYPE_CONVERSION_DF['ogr'].unique().tolist()}"
        )

    return result_dtype


def _ambiguous_numpy_names() -> frozenset[str]:
    """The numpy dtype names that more than one GDAL type maps onto.

    Derived from the catalog rather than listed, so adding a row cannot make a
    name ambiguous without this noticing. Today the only one is `complex64`:
    `CInt16`, `CInt32`, `CFloat16` and `CFloat32` all share it, because numpy
    has no complex type whose components are integers or half-floats.

    Returns:
        frozenset[str]: Names that cannot identify a GDAL type on their own.
    """
    counts: dict[str, int] = {}
    for numpy_type in DTYPE_CONVERSION_DF["numpy"]:
        name = getattr(numpy_type, "__name__", None)
        if name is not None:
            counts[name] = counts.get(name, 0) + 1
    return frozenset(name for name, count in counts.items() if count > 1)


# Names that do not identify a GDAL type on their own, so `gdal_dtype_name`
# reports the catalog's spelling instead. Computed once, from the table.
_AMBIGUOUS_NUMPY_NAMES = _ambiguous_numpy_names()


def gdal_dtype_name(code: int) -> str:
    """The reportable name of a GDAL band type, numpy's where numpy has one.

    `Dataset.dtype` used to read the catalog's `name` column, which spells the
    types GDAL's own way (`byte`, `complex-int16`). Moving it to
    :func:`gdal_to_numpy_dtype` fixed a real problem -- `byte` is not a numpy
    name, and `uint8` is what STAC's `raster:bands[].data_type` wants -- but it
    flattened a divergence the `name` column existed to hold.

    numpy has no complex type whose components are integers or half-floats, so
    `CInt16`, `CInt32`, `CFloat16` and `CFloat32` all map onto `complex64`.
    Reporting that name loses which of them the band actually is: `Dataset.dtype` could no
    longer tell a `CInt16` raster from a `CFloat32` one, the STAC field it
    feeds could not either, and feeding the answer back through
    :func:`numpy_to_gdal_dtype` -- which accepts a string -- returned `CInt16`
    for a `CFloat32` raster where it used to raise.

    So numpy's name is used exactly where it is faithful, and the catalog's
    where it is not.

    Args:
        code: A GDAL band type constant, as `Dataset.gdal_dtype` reports.

    Returns:
        str: The numpy dtype name for a type numpy can express, else the
            catalog's own name for it.

    Raises:
        ValueError: `code` is not in the catalog.

    Examples:
        - An ordinary type reports its numpy name, which is the change this
          branch made deliberately:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._dtypes import gdal_dtype_name
            >>> gdal_dtype_name(gdal.GDT_Byte)
            'uint8'

            ```
        - A complex type numpy can express reports numpy's name too:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._dtypes import gdal_dtype_name
            >>> gdal_dtype_name(gdal.GDT_CFloat64)
            'complex128'

            ```
        - The four GDAL types sharing numpy's `complex64` keep the names
          that tell them apart:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._dtypes import gdal_dtype_name
            >>> gdal_dtype_name(gdal.GDT_CInt16), gdal_dtype_name(gdal.GDT_CFloat32)
            ('complex-int16', 'complex-float32')

            ```
    """
    row = DTYPE_CONVERSION_DF.loc[DTYPE_CONVERSION_DF["gdal"] == code]
    if row.empty:
        # The same exception `gdal_to_numpy_dtype` raises for an unknown code,
        # so a caller that already handles one handles both.
        raise ValueError(f"GDAL data type {code} is not in the conversion catalog.")
    numpy_name = gdal_to_numpy_dtype(code)
    # An ambiguous numpy name does not say which GDAL type the band is, and
    # feeding it back through `numpy_to_gdal_dtype` resolves to whichever row
    # comes first -- `CInt16` for every one of the four sharing `complex64`.
    # The catalog's own name is the only spelling that survives the round trip.
    return (
        str(row["name"].iloc[0]) if numpy_name in _AMBIGUOUS_NUMPY_NAMES else numpy_name
    )


def gdal_to_numpy_dtype(dtype: int) -> str:
    """Convert GDAL dtype into numpy dtype.

    Args:
        dtype (int): GDAL data type code.

    Returns:
        str: Name of the corresponding numpy dtype.

    Raises:
        ValueError: If `dtype` has no numpy counterpart — including the
            placeholder codes ``GDT_Unknown`` and ``GDT_TypeCount``, whose table
            rows carry no numpy type.
    """
    matched = _GDAL_TO_NUMPY.get(dtype)
    if matched is None:
        raise ValueError(
            f"The given GDAL data type is not supported: {dtype}, available types are: "
            f"{DTYPE_CONVERSION_DF['gdal'].unique().tolist()}"
        )
    result_name = str(matched.__name__)
    return result_name


def gdal_to_numpy_type(dtype: int) -> type:
    """Convert a GDAL dtype code into the numpy *type*.

    The sibling of :func:`gdal_to_numpy_dtype`, which returns the type's name.
    Both read `_GDAL_TO_NUMPY`, so the two cannot drift.

    Args:
        dtype (int): GDAL data type code.

    Returns:
        type: The corresponding numpy scalar type.

    Raises:
        ValueError: If `dtype` has no numpy counterpart -- including the
            placeholder codes ``GDT_Unknown`` and ``GDT_TypeCount``.

    Examples:
        - The returned type allocates an array of that dtype:
            ```python
            >>> import numpy as np
            >>> from osgeo import gdal
            >>> from pyramids.base._dtypes import gdal_to_numpy_type
            >>> np.zeros(3, dtype=gdal_to_numpy_type(gdal.GDT_Float32)).dtype.name
            'float32'

            ```
        - GDAL's ``Byte`` is numpy's ``uint8``, not a signed one:
            ```python
            >>> import numpy as np
            >>> from osgeo import gdal
            >>> from pyramids.base._dtypes import gdal_to_numpy_type
            >>> np.dtype(gdal_to_numpy_type(gdal.GDT_Byte)).name
            'uint8'

            ```
        - A placeholder code has no counterpart, and the error names it:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._dtypes import gdal_to_numpy_type
            >>> try:
            ...     gdal_to_numpy_type(gdal.GDT_Unknown)
            ... except ValueError as exc:
            ...     str(exc).startswith("unsupported GDAL data type: 0")
            True

            ```

    See Also:
        gdal_to_numpy_dtype: The same lookup returning the dtype's *name*.
    """
    matched = _GDAL_TO_NUMPY.get(dtype)
    if matched is None:
        raise ValueError(
            f"unsupported GDAL data type: {dtype}. Supported types are: "
            f"{DTYPE_CONVERSION_DF['gdal'].unique().tolist()}"
        )
    return cast("type", matched)


def gdal_to_ogr_dtype(src: Dataset, band: int = 1):
    """Get the corresponding OGR data type for a given GDAL band.

    Args:
        src (gdal.Dataset): GDAL dataset.
        band (int): Band index (1-based). Default is 1.

    Returns:
        int: OGR data type code corresponding to the band GDAL dtype.

    Raises:
        ValueError: If the band's GDAL dtype has no OGR counterpart (the
            complex types and the ``GDT_Unknown`` / ``GDT_TypeCount``
            placeholders).
    """
    raster_band = src.GetRasterBand(band)
    gdal_dtype = raster_band.DataType
    matched = _GDAL_TO_OGR.get(gdal_dtype)
    if matched is None:
        raise ValueError(
            f"The given GDAL data type has no OGR equivalent: {gdal_dtype}, available types are: "
            f"{DTYPE_CONVERSION_DF['gdal'].unique().tolist()}"
        )
    return int(matched)
