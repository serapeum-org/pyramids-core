"""Resampling methods, and the COG settings that depend on the data type."""

from __future__ import annotations

from typing import cast

from osgeo import gdal, gdalconst  # gdal_array,

from pyramids.base._gdal_caps import VERSION_GATED_RESAMPLING

DEFAULT_RESAMPLING = "nearest neighbor"

# Resampling-method name -> GDAL warp/translate constant. Covers every
# ``gdal.GRA_*`` algorithm of the supported GDAL floor; the snake_case names
# match the common ``Resampling`` enum names so migrating users can
# keep their method strings. ``"nearest neighbor"`` is the historical pyramids
# name and stays as an alias of ``"nearest"``. Constants introduced by newer
# GDAL versions are guarded with ``hasattr`` so importing pyramids never fails
# on an older GDAL.
INTERPOLATION_METHODS = {
    DEFAULT_RESAMPLING: gdal.GRA_NearestNeighbour,
    "nearest": gdal.GRA_NearestNeighbour,
    "bilinear": gdal.GRA_Bilinear,
    "cubic": gdal.GRA_Cubic,
    "cubic_spline": gdal.GRA_CubicSpline,
    "lanczos": gdal.GRA_Lanczos,
    "average": gdal.GRA_Average,
    "mode": gdal.GRA_Mode,
    "max": gdal.GRA_Max,
    "min": gdal.GRA_Min,
    "med": gdal.GRA_Med,
    "q1": gdal.GRA_Q1,
    "q3": gdal.GRA_Q3,
    **({"sum": gdal.GRA_Sum} if hasattr(gdal, "GRA_Sum") else {}),
    **({"rms": gdal.GRA_RMS} if hasattr(gdal, "GRA_RMS") else {}),
}

# Methods that exist only on newer GDAL; used to give a version-aware error when
# they are requested on a build that lacks them, instead of a generic "does not
# exist" that lists a method set differing from the documented one. The catalogue
# itself lives in the bundled-GDAL capability layer so every GDAL-version fact has
# a single home (see pyramids.base._gdal_caps).


def resolve_resampling(method: str) -> int:
    """Resolve a resampling-method name to its GDAL ``GRA_*`` constant.

    Normalises case and surrounding whitespace, so ``"Lanczos"`` and
    ``" average "`` are accepted. The valid names are the keys of
    :data:`INTERPOLATION_METHODS` (snake_case plus the
    historical ``"nearest neighbor"`` alias).

    Args:
        method: Resampling method name, case-insensitive (e.g. ``"nearest"``,
            ``"bilinear"``, ``"cubic"``, ``"average"``, ``"lanczos"``).

    Returns:
        int: The matching ``gdal.GRA_*`` constant.

    Raises:
        TypeError: ``method`` is not a string.
        ValueError: ``method`` does not name a supported algorithm; the
            message lists the valid names.

    Examples:
        - Names are case- and whitespace-insensitive:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._resampling import resolve_resampling
            >>> resolve_resampling(" Bilinear ") == gdal.GRA_Bilinear
            True

            ```
        - The historical pyramids name still resolves:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._resampling import resolve_resampling
            >>> resolve_resampling("nearest neighbor") == gdal.GRA_NearestNeighbour
            True

            ```
        - Unknown names are rejected with the valid set in the message:
            ```python
            >>> from pyramids.base._resampling import resolve_resampling
            >>> try:
            ...     resolve_resampling("sinc")
            ... except ValueError as exc:
            ...     print("does not exist" in str(exc))
            True

            ```
    """
    if not isinstance(method, str):
        raise TypeError(
            f"resampling method must be a string, got {type(method).__name__}."
        )
    key = method.lower().strip()
    if key not in INTERPOLATION_METHODS:
        if key in VERSION_GATED_RESAMPLING:
            attr, min_ver = VERSION_GATED_RESAMPLING[key]
            raise ValueError(
                f"resampling method {method!r} requires GDAL >= {min_ver} "
                f"(gdal.{attr} is unavailable in the installed GDAL "
                f"{gdal.__version__})."
            )
        raise ValueError(
            f"The given interpolation method: {method!r} does not exist, "
            f"existing methods are {sorted(INTERPOLATION_METHODS)}"
        )
    return cast(int, INTERPOLATION_METHODS[key])


INTEGER_GDAL_DTYPES: frozenset[int] = frozenset(
    {
        gdalconst.GDT_Byte,
        gdalconst.GDT_Int8,
        gdalconst.GDT_UInt16,
        gdalconst.GDT_Int16,
        gdalconst.GDT_UInt32,
        gdalconst.GDT_Int32,
        gdalconst.GDT_UInt64,
        gdalconst.GDT_Int64,
    }
)
"""GDAL data-type codes treated as integer (categorical-capable).

Single source of truth for "is this raster integer?" decisions across the COG
write path — predictor selection (:func:`resolve_cog_predictor`), the default
overview-resampling policy (:func:`default_cog_overview_resampling`), and the
categorical-resampling guardrail in :mod:`pyramids.dataset.engines.cog`.
"""


def is_integer_gdal_dtype(gdal_dtype: int) -> bool:
    """Return ``True`` when ``gdal_dtype`` is one of the integer GDAL types.

    Args:
        gdal_dtype (int): A GDAL data-type code (e.g. ``gdal.GDT_Int16``).

    Returns:
        bool: ``True`` for integer types, ``False`` for floating-point/complex.
    """
    return gdal_dtype in INTEGER_GDAL_DTYPES


def resolve_cog_predictor(gdal_dtype: int, nbits: int | None = None) -> int:
    """Pick the DEFLATE/ZSTD predictor that suits a GDAL data type and bit width.

    Mirrors GDAL/libtiff semantics: ``PREDICTOR=2`` (horizontal differencing)
    for integer rasters, ``PREDICTOR=3`` (floating-point predictor) for float
    rasters. The numeric form is verified to be accepted by the GDAL COG driver
    and round-trips to the same ``IMAGE_STRUCTURE`` PREDICTOR token across the
    supported GDAL matrix (ARC-8), so no int→string normalisation is needed;
    the string aliases ``STANDARD`` / ``FLOATING_POINT`` are equally accepted
    when a caller passes them explicitly.

    ``PREDICTOR=2`` is only accepted by libtiff for 8/16/32/64-bit samples. A
    band carrying a sub-byte-aligned ``NBITS`` (e.g. ``12`` from a Sentinel-2
    JP2 source) would make the COG driver reject the write, so a non-standard
    ``nbits`` falls back to ``1`` (no predictor). Pass the *effective* output
    width — after any promotion to the next supported width — so a promoted
    ``12 -> 16`` still benefits from the predictor. ``None`` (the default) means
    "the natural width of the dtype", which is always a supported width.

    Args:
        gdal_dtype (int): A GDAL data-type code (e.g. ``gdal.GDT_Float32``).
        nbits (int | None): The effective sample width in bits, or ``None`` for
            the dtype's natural width. ``PREDICTOR=2`` is only chosen for
            integer rasters whose width is ``None`` or one of 8/16/32/64.

    Returns:
        int: ``3`` for floating-point types; for integer types, ``2`` when the
        width is predictor-safe (``None``/8/16/32/64) else ``1`` (no predictor).

    Examples:
        - An integer raster at its natural width uses the horizontal predictor:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._resampling import resolve_cog_predictor
            >>> resolve_cog_predictor(gdal.GDT_UInt16)
            2

            ```
        - A float raster uses the floating-point predictor:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._resampling import resolve_cog_predictor
            >>> resolve_cog_predictor(gdal.GDT_Float32)
            3

            ```
        - A sub-byte-aligned integer width falls back to no predictor:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.base._resampling import resolve_cog_predictor
            >>> resolve_cog_predictor(gdal.GDT_UInt16, nbits=12)
            1
            >>> resolve_cog_predictor(gdal.GDT_UInt16, nbits=16)
            2

            ```
    """
    if gdal_dtype in INTEGER_GDAL_DTYPES:
        return 2 if nbits in (None, 8, 16, 32, 64) else 1
    return 3


def default_cog_overview_resampling(gdal_dtype: int, has_color_table: bool) -> str:
    """Pick a category-safe default overview resampler for a raster.

    Categorical rasters (integer dtype or a colour table) must not be averaged
    when building overviews — averaging invents values that never existed
    (e.g. a land-cover class of ``3.5``). Continuous rasters benefit from
    ``average``.

    Args:
        gdal_dtype (int): A GDAL data-type code for the first band.
        has_color_table (bool): Whether the first band carries a colour table.

    Returns:
        str: ``"mode"`` for categorical sources, ``"average"`` otherwise.
    """
    categorical = has_color_table or gdal_dtype in INTEGER_GDAL_DTYPES
    return "mode" if categorical else "average"
