"""Utility module."""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from osgeo import gdal, gdalconst, ogr  # gdal_array,
from osgeo.gdal import Dataset
from pandas import DataFrame

from pyramids.base._errors import OptionalPackageDoesNotExist

logger = logging.getLogger(__name__)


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
            >>> from pyramids.base._utils import _half_precision_columns
            >>> _half_precision_columns(gdalconst)[0]
            ['float16', 'complex-float16']

            ```
        - A GDAL that predates RFC 100 contributes no row at all, rather than a
          placeholder code:
            ```python
            >>> from types import SimpleNamespace
            >>> from pyramids.base._utils import _half_precision_columns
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
            >>> from pyramids.base._utils import gdal_dtype_name
            >>> gdal_dtype_name(gdal.GDT_Byte)
            'uint8'

            ```
        - A complex type numpy can express reports numpy's name too:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._utils import gdal_dtype_name
            >>> gdal_dtype_name(gdal.GDT_CFloat64)
            'complex128'

            ```
        - The four GDAL types sharing numpy's `complex64` keep the names
          that tell them apart:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._utils import gdal_dtype_name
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
            >>> from pyramids.base._utils import gdal_to_numpy_type
            >>> np.zeros(3, dtype=gdal_to_numpy_type(gdal.GDT_Float32)).dtype.name
            'float32'

            ```
        - GDAL's ``Byte`` is numpy's ``uint8``, not a signed one:
            ```python
            >>> import numpy as np
            >>> from osgeo import gdal
            >>> from pyramids.base._utils import gdal_to_numpy_type
            >>> np.dtype(gdal_to_numpy_type(gdal.GDT_Byte)).name
            'uint8'

            ```
        - A placeholder code has no counterpart, and the error names it:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._utils import gdal_to_numpy_type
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


_DEFAULT_CLEOPATRA_MSG = (
    "The current operation uses the cleopatra package. Install with one of:\n"
    "  - PyPI:        pip install 'pyramids-core[viz]'\n"
    "  - conda-forge: conda install -c conda-forge pyramids-viz\n"
    "  - or directly: https://github.com/serapeum-org/cleopatra"
)


def require_optional(module_name: str, message: str, *, return_module: bool = False):
    """Import an optional dependency, or raise the extra's install hint.

    One implementation behind every `import_<package>` guard in this module.
    Each of those had its own copy of the same `try: import X except
    ImportError: raise OptionalPackageDoesNotExist(message)` body; they are now
    one-line delegations to this helper, keeping their names so call sites (and
    the tests that monkeypatch them per module) are unaffected.

    The import goes through the builtin `__import__` rather than
    `importlib.import_module`, so it stays interceptable by call sites and tests
    that patch `builtins.__import__` — which several guard tests do to simulate
    a missing package.

    One nuance for dotted names: `import_basemap` previously spelled
    `from cleopatra import tiles`, which calls
    `__import__("cleopatra", ..., fromlist=("tiles",))`. Here it becomes
    `__import__("cleopatra.basemap.tiles")`, so the parent package resolves internally
    rather than through `builtins.__import__`. A patch keyed on
    `name == "cleopatra"` no longer intercepts it; key on the dotted name
    instead. No in-tree test depends on this.

    Args:
        module_name: Dotted module path to import, e.g. ``"zarr"`` or
            ``"cleopatra.basemap.tiles"``.
        message: The install hint raised when the import fails. Compose it with
            :func:`lazy_backend_hint` for the lazy backend.
        return_module: When `True` the imported module object is returned so the
            caller can use it without a bare inline import of its own. The
            guard-only callers leave it `False` and get `None`.

    Returns:
        The imported module when `return_module` is `True`, otherwise `None`.

    Raises:
        OptionalPackageDoesNotExist: When the module cannot be imported.

    Examples:
        - An installed dependency resolves, and the guard-only form returns
          nothing:
            ```python
            >>> from pyramids.base._utils import require_optional
            >>> require_optional("numpy", "install the [x] extra") is None
            True

            ```
        - Ask for the module object back when the caller needs to use it. A
          dotted name resolves to the submodule itself, not its top-level
          package:
            ```python
            >>> from pyramids.base._utils import require_optional
            >>> mod = require_optional(
            ...     "numpy.linalg", "install the [x] extra", return_module=True
            ... )
            >>> mod.__name__
            'numpy.linalg'

            ```
        - A missing package raises the supplied hint verbatim:
            ```python
            >>> from pyramids.base._utils import require_optional
            >>> from pyramids.base._errors import OptionalPackageDoesNotExist
            >>> try:
            ...     require_optional("not_a_real_package", "install the [x] extra")
            ... except OptionalPackageDoesNotExist as exc:
            ...     print(exc)
            install the [x] extra

            ```
    """
    try:
        __import__(module_name)
    except ImportError as exc:
        raise OptionalPackageDoesNotExist(message) from exc
    module = None
    if return_module:
        # `__import__` returns the top-level package for a dotted name, so read the
        # requested module back out of sys.modules instead of using its return value.
        # A module that removed itself from sys.modules during import would give a
        # bare KeyError here; surface the branded error instead.
        try:
            module = sys.modules[module_name]
        except KeyError as exc:
            raise OptionalPackageDoesNotExist(message) from exc
    return module


def import_cleopatra(message: str):
    """Import cleopatra."""
    return require_optional("cleopatra", message)


def require_cleopatra(msg: str | None = None) -> None:
    """Single guard for the optional cleopatra dependency.

    Consolidates the scattered `import_cleopatra(<bespoke message>)`
    calls that used to live next to every plot / colour helper. The
    default error message points at the `[viz]` install extra; callers
    that want a domain-specific hint pass `msg` and override it. The
    helper returns `None` when cleopatra is importable and raises
    :class:`OptionalPackageDoesNotExist` otherwise — no side effects
    beyond the import check.

    Args:
        msg: Override for the default error message. `None` uses the
            shared default that points at the `[viz]`` install extra.

    Raises:
        OptionalPackageDoesNotExist: When cleopatra is not importable.

    Examples:
        - When cleopatra is installed the call returns silently and
          the rest of the plotting facade proceeds. The doctest
          monkeypatches the import to a stub so the example works
          even on environments without the ``[viz]`` extra:

            ```python
            >>> import sys, types
            >>> from pyramids.base._utils import require_cleopatra
            >>> _saved = sys.modules.get("cleopatra")
            >>> sys.modules["cleopatra"] = types.ModuleType("cleopatra")  # pretend installed
            >>> require_cleopatra() is None
            True
            >>> if _saved is None:  # restore sys.modules so later doctests still see the real cleopatra
            ...     del sys.modules["cleopatra"]
            ... else:
            ...     sys.modules["cleopatra"] = _saved

            ```

        - When cleopatra is missing the helper raises
          :class:`OptionalPackageDoesNotExist`. The doctest hides the
          existing import then forces the failure path with a custom
          message and restores the cached module afterwards:

            ```python
            >>> import sys
            >>> from pyramids.base._utils import require_cleopatra
            >>> from pyramids.base._errors import OptionalPackageDoesNotExist
            >>> saved = sys.modules.pop("cleopatra", None)
            >>> sys.modules["cleopatra"] = None  # block the import
            >>> try:
            ...     require_cleopatra("custom hint")
            ... except OptionalPackageDoesNotExist as exc:
            ...     print(str(exc))
            ... finally:
            ...     sys.modules.pop("cleopatra", None)
            ...     if saved is not None:
            ...         sys.modules["cleopatra"] = saved
            custom hint

            ```
    """
    effective = msg if msg is not None else _DEFAULT_CLEOPATRA_MSG
    import_cleopatra(effective)


def lazy_backend_hint(lead: str) -> str:
    """Compose an install hint for the lazy backend, which ships as `pyramids-lazy`.

    `extra_hint` composes hints for *core's own* extras. The lazy backend is not one: it is a
    separate distribution discovered through the `pyramids.compute_backend` entry point, exactly
    like `pyramids-eo` or `pyramids-mesh`. So the remedy names the package, not an extra.

    No conda-forge line is offered on purpose. The backend is PyPI-only -- conda-forge's
    `pyramids-lazy` output is core's *old* lazy extra (the raw dask/zarr/kerchunk/h5py libraries
    with no backend in them), so naming it would send the user somewhere that cannot fix the error.

    Args:
        lead: The domain-specific lead sentence, ending in a period. Placed verbatim at the start.

    Returns:
        str: `lead`, then the single install command that resolves it.

    Examples:
        - The lead is preserved and the package is named:
            ```python
            >>> from pyramids.base._utils import lazy_backend_hint
            >>> hint = lazy_backend_hint("Lazy reads need the compute backend.")
            >>> hint.splitlines()[0]
            'Lazy reads need the compute backend. Install it with:'
            >>> "pip install pyramids-lazy" in hint
            True

            ```
        - It never names a core extra, which cannot satisfy it:
            ```python
            >>> from pyramids.base._utils import lazy_backend_hint
            >>> "pyramids-core[" in lazy_backend_hint("X needs Y.")
            False

            ```

    See Also:
        extra_hint: The two-line composer for one of core's own extras.
    """
    return f"{lead} Install it with:\n  - PyPI:        pip install pyramids-lazy"


def lazy_vector_extra_hint(lead: str) -> str:
    """Compose an install hint for the lazy-vector path, which ships in `pyramids-lazy[parquet]`.

    `extra_hint` composes hints for *core's* own extras, so it names
    `pyramids-core[<extra>]`. The lazy vector path (dask-geopandas) is not in any
    core extra -- it lives in the `pyramids-lazy` distribution's `[parquet]` extra --
    so pointing a user at `pyramids-core[parquet]` would not clear the error. This
    composer names the command that does, matching the wording the plugin's own
    guards use.

    Args:
        lead: The domain-specific lead sentence, ending in a period. Placed
            verbatim at the start.

    Returns:
        str: `lead`, then "Install with one of:", then the PyPI and conda-forge
            commands for the lazy-vector dependencies.

    Examples:
        - The lead is preserved and the plugin's extra is named:
            ```python
            >>> from pyramids.base._utils import lazy_vector_extra_hint
            >>> hint = lazy_vector_extra_hint("LazyFC needs 'dask-geopandas'.")
            >>> hint.splitlines()[0]
            "LazyFC needs 'dask-geopandas'. Install with one of:"
            >>> "pip install 'pyramids-lazy[parquet]'" in hint
            True

            ```
        - It never names a core extra, which could not satisfy it:
            ```python
            >>> from pyramids.base._utils import lazy_vector_extra_hint
            >>> "pyramids-core" in lazy_vector_extra_hint("X needs Y.")
            False

            ```
    """
    return (
        f"{lead} Install with one of:\n"
        "  - PyPI:        pip install 'pyramids-lazy[parquet]'\n"
        # pyramids-lazy is not on conda-forge yet, so name the two conda packages its [parquet]
        # extra pulls rather than a `conda install pyramids-lazy` that would not resolve.
        "  - conda-forge: conda install -c conda-forge dask-geopandas pyarrow"
    )


def ogr_plugin_hint(lead: str, driver: str, conda_package: str) -> str:
    """Compose a remedy for a missing GDAL **driver plugin** (not a Python package).

    The other `*_hint` composers all name a pip/conda install of a Python distribution. This one
    is for the different failure where the Python side is fine but the active libgdal carries no
    driver for the format -- `ogr.GetDriverByName(...)` returns `None`, or the plugin is present
    but cannot load its own native dependencies. No pip install of a core extra can fix that, so
    naming one would send the user somewhere that cannot clear the error.

    Two routes are offered instead: the conda-forge package that supplies the driver for a conda
    GDAL, and `GDAL_DRIVER_PATH` for a plugin directory the user already has. The pyramids wheels
    deliberately do not bundle every optional driver (see issue #457 for the Arrow/Parquet case
    and its measured cost), so for a pip install the conda route or a self-built plugin is the
    honest answer.

    Args:
        lead: The domain-specific lead sentence, ending in a period. Placed verbatim at the start.
        driver: The OGR driver's short name as GDAL spells it, e.g. `"Parquet"`.
        conda_package: The conda-forge package that supplies the driver, e.g.
            `"libgdal-arrow-parquet"`.

    Returns:
        str: `lead`, the driver that is missing, and the two routes that can supply it.

    Examples:
        - The lead is preserved and both routes are named:
            ```python
            >>> from pyramids.base._utils import ogr_plugin_hint
            >>> hint = ogr_plugin_hint("Streaming a Parquet needs OGR.", "Parquet",
            ...                        "libgdal-arrow-parquet")
            >>> hint.splitlines()[0]
            'Streaming a Parquet needs OGR. The active GDAL has no OGR "Parquet" driver.'
            >>> "libgdal-arrow-parquet" in hint
            True
            >>> "GDAL_DRIVER_PATH" in hint
            True

            ```
        - It never names a core extra, which could not supply a native driver:
            ```python
            >>> from pyramids.base._utils import ogr_plugin_hint
            >>> "pyramids-core[" in ogr_plugin_hint("X.", "Parquet", "libgdal-arrow-parquet")
            False

            ```
    """
    return (
        f'{lead} The active GDAL has no OGR "{driver}" driver.\n'
        f"  - conda-forge: conda install -c conda-forge {conda_package}\n"
        f"  - or point GDAL_DRIVER_PATH at a directory holding a matching plugin, or register it\n"
        f"    through the 'pyramids.gdal_plugin_path' entry point"
    )


def extra_hint(lead: str, extra: str) -> str:
    """Compose an install hint for one of the package's optional extras.

    Every optional-dependency guard raises the same two-line install block with
    only the extra's name changing, and each had written it out. The lead
    sentence stays the caller's, because that is the part that says which
    operation needed the dependency.

    Args:
        lead: The domain-specific lead sentence, ending in a period. Placed
            verbatim at the start.
        extra: The extra's name, e.g. `"lazy"`, `"stac"`, `"parquet"`.

    Returns:
        str: `lead`, then "Install with one of:", then the PyPI and
            conda-forge install commands for `extra`.

    Examples:
        - The lead is preserved and the extra names both commands:
            ```python
            >>> from pyramids.base._utils import extra_hint
            >>> hint = extra_hint("GeoParquet needs the 'pyarrow' dependency.", "parquet")
            >>> hint.splitlines()[0]
            "GeoParquet needs the 'pyarrow' dependency. Install with one of:"
            >>> "pyramids-core[parquet]" in hint
            True

            ```
        - A different extra changes both commands:
            ```python
            >>> from pyramids.base._utils import extra_hint
            >>> "pyramids-stac" in extra_hint("Needs pystac.", "stac")
            True

            ```

    See Also:
        lazy_backend_hint: The hint for the lazy backend, which is a plugin rather
            than one of core's extras, so it names `pyramids-lazy` instead.
    """
    return (
        f"{lead} Install with one of:\n"
        f"  - PyPI:        pip install 'pyramids-core[{extra}]'\n"
        f"  - conda-forge: conda install -c conda-forge pyramids-{extra}"
    )


def import_zarr(message: str):
    """Import zarr."""
    return require_optional("zarr", message)


def import_dask_geopandas(message: str):
    """Import dask_geopandas."""
    return require_optional("dask_geopandas", message)


def import_pyarrow(message: str):
    """Import pyarrow."""
    return require_optional("pyarrow", message)


def import_pystac_client(message: str):
    """Import pystac_client."""
    return require_optional("pystac_client", message)


def import_stac_asset(message: str):
    """Import stac_asset (ships via the optional [stac] extra)."""
    return require_optional("stac_asset", message)


def import_dask(message: str):
    """Import and return the ``dask`` module, or raise the backend install hint.

    Returned so callers can use ``dask`` without a bare inline ``import`` of
    their own (dask is optional, so it cannot be a top-level import). Callers
    that only need the guard may ignore the return value.
    """
    return require_optional("dask", message, return_module=True)


def import_xarray(message: str):
    """Import and return :mod:`xarray`.

    Returned because both call sites need the live module -- one to build a
    `Dataset`, the other to type-check the argument it was handed.

    Args:
        message: The install hint raised when xarray is missing. Passed through
            untouched, so it keeps naming the operation that needed xarray.

    Returns:
        The imported `xarray` module.

    Raises:
        OptionalPackageDoesNotExist: xarray is not installed. The error carries
            `message` verbatim.

    Examples:
        - The module comes back ready to use:
            ```python
            >>> from pyramids.base._utils import import_xarray
            >>> xr = import_xarray("to_xarray() needs xarray.")
            >>> xr.DataArray([1, 2, 3], dims="x").sizes["x"]
            3

            ```
        - Repeated guards resolve to the one cached module, so a value built by
          one call is recognised by another:
            ```python
            >>> from pyramids.base._utils import import_xarray
            >>> import_xarray("first") is import_xarray("second")
            True

            ```

    See Also:
        require_optional: The one guard behind every `import_<package>` helper
            here; this is its xarray case.
    """
    return require_optional("xarray", message, return_module=True)


def import_h5py(message: str):
    """Import and return :mod:`h5py`.

    Unlike the guard-only helpers above, this returns the imported module because
    callers need the live ``h5py`` handle to walk an HDF5 container.

    Args:
        message: The install hint raised when h5py is missing (compose it with
            :func:`lazy_backend_hint`).

    Returns:
        The imported ``h5py`` module.

    Raises:
        OptionalPackageDoesNotExist: When h5py is not installed.
    """
    return require_optional("h5py", message, return_module=True)


def import_basemap(message: str):
    """Import the web-tile basemap backend (``cleopatra.basemap.tiles``, the ``[tiles]`` extra)."""
    return require_optional("cleopatra.basemap.tiles", message)


def ogr_ds_to_gdal_dataset(ogr_ds: ogr.DataSource) -> gdal.Dataset:
    """Convert ogr.DataSource object to a gdal.Dataset.

    Args:
        ogr_ds (ogr.DataSource): OGR data source object.

    Returns:
        gdal.Dataset: An in-memory GDAL dataset converted from the OGR source.
    """
    gdal_ds = gdal.GetDriverByName("MEM").Create("", 0, 0, 0, gdal.GDT_Unknown)

    for i in range(ogr_ds.GetLayerCount()):
        layer = ogr_ds.GetLayerByIndex(i)
        gdal_layer = gdal_ds.CreateLayer(
            layer.GetName(), layer.GetSpatialRef(), layer.GetLayerDefn().GetGeomType()
        )
        for field in layer.schema:
            gdal_layer.CreateField(ogr.FieldDefn(field.name, field.type))
        for feature in layer:
            gdal_feature = ogr.Feature(feature.GetDefnRef())
            gdal_feature.SetGeometry(feature.GetGeometryRef())
            for field in layer.schema:
                field_value = feature.GetField(field.name)
                gdal_feature.SetField(field.name, field_value)
            gdal_layer.CreateFeature(gdal_feature)

    return gdal_ds
