"""NetCDF subpackage for pyramids."""

from __future__ import annotations

from typing import Any

from pyramids.base._deprecation import renamed_module_attributes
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


def _lazy_attribute(name: str) -> Any:
    """Resolve `LazyNetCDF` from the installed compute backend.

    It is resolved on use so that `import pyramids.netcdf` does not load the lazy backend, and
    through the backend seam so that a third-party backend can provide it.

    Args:
        name: The attribute requested from this package.

    Returns:
        The backend's lazy NetCDF class.

    Raises:
        AttributeError: `name` is not `LazyNetCDF`.
        OptionalPackageDoesNotExist: No compute backend is installed, or the installed one is too old
            or does not provide the class.
    """
    if name != "LazyNetCDF":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from pyramids.base._compute_backend import backend_lazy_type

    return backend_lazy_type("lazy_netcdf_type", "pyramids.netcdf.LazyNetCDF")


__getattr__ = renamed_module_attributes(
    __name__,
    "0.100.0",
    _lazy_attribute,
    UgridDataset="MeshDataset",
    Container="NetCDF",
)


def __dir__() -> list[str]:
    """List the module's names including the PEP-562 lazily-forwarded ones (`LazyNetCDF`).

    `__getattr__`-provided names are invisible to the default `dir()`, so autocomplete and
    `dir(pyramids.netcdf)` would omit `LazyNetCDF` (and the deprecated `UgridDataset` alias).
    """
    return lazy_dir(globals(), {"LazyNetCDF", "UgridDataset", "Container"})
