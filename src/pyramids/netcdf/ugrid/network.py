"""Deprecated shim: the 1D mesh topology moved to `pyramids.netcdf.ugrid.mesh1d`.

`Network1d` was renamed to :class:`~pyramids.netcdf.ugrid.mesh1d.Mesh1d` -- it is the 1D
unstructured mesh topology (nodes + edges), peer to :class:`~pyramids.netcdf.ugrid.mesh.Mesh2d`,
not a hydrodynamic-specific type. Import from `mesh1d` instead; this module re-exports the
new name under the old one for one release and warns on use.
"""

from __future__ import annotations

from pyramids.base._deprecation import renamed_module_attributes
from pyramids.netcdf.ugrid.mesh1d import Mesh1d

__all__ = ["Mesh1d"]


__getattr__ = renamed_module_attributes(
    __name__, "0.100.0", Network1d="pyramids.netcdf.ugrid.mesh1d.Mesh1d"
)
