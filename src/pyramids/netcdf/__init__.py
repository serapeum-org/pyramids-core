"""NetCDF subpackage for pyramids."""

from __future__ import annotations

import warnings

from pyramids.base._module_dir import lazy_dir
from pyramids.netcdf.array_options import (
    CFAttributes,
    Encoding,
    ExtraDimensions,
    GeoReference,
)
from pyramids.netcdf.engines.selection import CumulativeAccessor
from pyramids.netcdf.labeled import LabeledArray, LabeledDataset
from pyramids.netcdf.metadata import from_json, get_metadata, to_dict, to_json
from pyramids.netcdf.models import (
    CFInfo,
    DimensionInfo,
    GroupInfo,
    NetCDFMetadata,
    StructuralInfo,
    VariableInfo,
)
from pyramids.netcdf.netcdf import NetCDF, NetCDFBase, Variable
from pyramids.netcdf.plot_options import (
    CoordinateSpec,
    FacetSpec,
    Selectors,
)
from pyramids.netcdf.ugrid import MeshDataset

__all__ = [
    "CFAttributes",
    "CFInfo",
    "NetCDF",
    "CoordinateSpec",
    "CumulativeAccessor",
    "DimensionInfo",
    "Encoding",
    "ExtraDimensions",
    "FacetSpec",
    "from_json",
    "GeoReference",
    "get_metadata",
    "GroupInfo",
    "LabeledArray",
    "LabeledDataset",
    "NetCDFBase",
    "NetCDFMetadata",
    "Selectors",
    "StructuralInfo",
    "to_dict",
    "to_json",
    "MeshDataset",
    "Variable",
    "VariableInfo",
]


def __getattr__(name: str):
    """Resolve lazily-exposed `pyramids.netcdf` names (`LazyNetCDF`, legacy `UgridDataset`).

    `LazyNetCDF` is resolved here rather than imported at module top so `import pyramids.netcdf`
    does not eagerly pull the lazy backend; it is provided by `pyramids-lazy` and forwarded
    through the compute-backend seam.

    `UgridDataset` was renamed to :class:`~pyramids.netcdf.ugrid.MeshDataset`; this top-level
    re-export kept the old name importable for one release so `from pyramids.netcdf import
    UgridDataset` does not break.

    Args:
        name: The attribute requested from this package.

    Returns:
        :class:`~pyramids.netcdf.ugrid.MeshDataset` for the old ``"UgridDataset"`` name.

    Raises:
        AttributeError: Any other unknown name.
    """

    if name == "LazyNetCDF":
        # The lazy cube lives in the compute backend. Forward the public name to whichever backend
        # is installed -- resolved through the seam rather than by importing pyramids_lazy, so a
        # conforming third-party backend is honoured instead of failing on a distribution the user
        # never installed. Raises the branded OptionalPackageDoesNotExist on a bare core.
        from pyramids.base._compute_backend import backend_lazy_type

        return backend_lazy_type("lazy_netcdf_type", "pyramids.netcdf.LazyNetCDF")
    if name == "UgridDataset":
        warnings.warn(
            "UgridDataset is renamed to MeshDataset; import MeshDataset instead. "
            "UgridDataset will be removed in a future release (see the migration guide).",
            DeprecationWarning,
            stacklevel=2,
        )
        return MeshDataset
    if name == "Container":
        warnings.warn(
            "Container is renamed to NetCDF: the whole-file type is now `NetCDF` and the "
            "abstract base is `NetCDFBase`. Import NetCDF instead. Container is kept as a "
            "deprecated alias of NetCDF and will be removed in a future release (#1759).",
            DeprecationWarning,
            stacklevel=2,
        )
        return NetCDF
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the module's names including the PEP-562 lazily-forwarded ones (`LazyNetCDF`).

    `__getattr__`-provided names are invisible to the default `dir()`, so autocomplete and
    `dir(pyramids.netcdf)` would omit `LazyNetCDF` (and the deprecated `UgridDataset` alias).
    """
    return lazy_dir(globals(), {"LazyNetCDF", "UgridDataset", "Container"})
