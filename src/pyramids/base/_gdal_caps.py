"""Capabilities of the GDAL bundled in this pyramids wheel.

pyramids vendors its own GDAL stack, so which GDAL version -- and therefore which
GDAL features -- a user has is fixed by the installed wheel, not chosen by the
user. The version even differs across pyramids' own wheels: the conda/pixi build
and most binary wheels carry ``gdal >= 3.13.3`` while the ``win_arm64`` wheel
bundles 3.12.4 (vcpkg publishes no 3.13 port). A feature that depends on a GDAL
version must therefore be gated on what the *bundled* GDAL can actually do, not on
an assumed version.

This module is the single source of truth for those facts: the bundled GDAL
version as a comparable integer, a generic version comparison, named capability
predicates, and the catalogue of version-gated resampling methods. Code and tests
ask here instead of hard-coding a GDAL version each.
"""

from __future__ import annotations

from osgeo import gdal

#: Minimum ``VERSION_NUM`` at which GDAL's Zarr driver reads Zarr v3 string arrays
#: (OSGeo/gdal#13782, fixed in GDAL 3.13.0). Below it the array is unreadable.
_ZARR_V3_STRING_MIN = 3_130_000

#: Resampling methods whose ``gdal.GRA_*`` constant exists only from a given GDAL
#: version onward, as ``name -> (attribute, minimum "major.minor")``. The one
#: place that records which GDAL version each gated method needs; consumed by
#: :func:`pyramids.base._resampling.resolve_resampling` to explain why a method the
#: bundled GDAL floor lacks is unavailable.
VERSION_GATED_RESAMPLING: dict[str, tuple[str, str]] = {
    "sum": ("GRA_Sum", "3.1"),
    "rms": ("GRA_RMS", "3.3"),
}


def gdal_version_num() -> int:
    """Return the bundled GDAL version as its integer ``VERSION_NUM``.

    GDAL encodes its version as ``major * 1_000_000 + minor * 10_000 + rev * 100 +
    build`` -- e.g. ``3130300`` for 3.13.3 -- which orders correctly under a plain
    integer comparison, unlike the dotted ``gdal.__version__`` string (where
    ``"3.9" > "3.13"`` lexically).

    Returns:
        int: ``gdal.VersionInfo("VERSION_NUM")`` as an ``int``.

    Examples:
        >>> from pyramids.base._gdal_caps import gdal_version_num
        >>> gdal_version_num() > 0
        True
    """
    return int(gdal.VersionInfo("VERSION_NUM"))


def at_least(version_num: int) -> bool:
    """Return whether the bundled GDAL is at least ``version_num``.

    Args:
        version_num: A GDAL ``VERSION_NUM`` integer, e.g. ``3_130_000`` for 3.13.0.

    Returns:
        bool: ``True`` iff :func:`gdal_version_num` is ``>= version_num``.

    Examples:
        >>> from pyramids.base._gdal_caps import at_least
        >>> at_least(3_000_000)  # pyramids requires GDAL 3
        True
    """
    return gdal_version_num() >= version_num


def supports_zarr_v3_strings() -> bool:
    """Return whether the bundled GDAL can read Zarr v3 string arrays.

    GDAL's Zarr driver gained Zarr v3 string-array support in 3.13
    (OSGeo/gdal#13782). On an older bundled GDAL -- notably the ``win_arm64``
    wheel's 3.12.4 -- such an array is unreadable and
    :class:`pyramids.netcdf.LabeledDataset` drops it with a ``UserWarning``, so a
    feature or test that needs the string coordinate should gate on this.

    Returns:
        bool: ``True`` iff the bundled GDAL is ``>= 3.13.0``.

    Examples:
        >>> from pyramids.base._gdal_caps import supports_zarr_v3_strings
        >>> isinstance(supports_zarr_v3_strings(), bool)
        True
    """
    return at_least(_ZARR_V3_STRING_MIN)
