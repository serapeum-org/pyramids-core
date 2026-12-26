"""UGRID (Unstructured Grid) NetCDFBase support for pyramids.

This subpackage provides classes for reading, writing, and operating
on UGRID-compliant NetCDF files containing unstructured mesh data.

Beyond the core data model (:class:`MeshDataset`, :class:`Mesh2d`, :class:`Mesh1d`) it
carries the mesh operation modules: :mod:`~pyramids.netcdf.ugrid.graph` (topology and graph
operations), :mod:`~pyramids.netcdf.ugrid.fill` (spatial gap filling),
:mod:`~pyramids.netcdf.ugrid.vector_ops` (mesh↔vector), :mod:`~pyramids.netcdf.ugrid.regrid`
(sampling and regridding), :mod:`~pyramids.netcdf.ugrid.construct` (building a mesh from a
raster or polygons), :mod:`~pyramids.netcdf.ugrid.interop_xarray` (xarray / zarr hand-off),
:mod:`~pyramids.netcdf.ugrid.analysis` (point extraction, random sampling, contouring) and
:mod:`~pyramids.netcdf.ugrid.mesh1d` (1-D networks).
Each is reachable through a :class:`MeshDataset` facade; the modules are exported too for
callers holding a bare :class:`Mesh2d`.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any

from pyramids.base._deprecation import renamed_module_attributes
from pyramids.netcdf.ugrid import (
    analysis,
    construct,
    fill,
    graph,
    interop_xarray,
    mesh1d,
    regrid,
    vector_ops,
)
from pyramids.netcdf.ugrid._drivers import (
    CAPABILITIES,
    ENTRY_POINT_GROUP,
    MESH_DRIVER_API_VERSION,
    NETCDF_SUFFIXES,
    RESERVED_NAMES,
    MeshDriver,
    NoMeshTopologyError,
    UnsupportedMeshFormatError,
    mesh_drivers,
)
from pyramids.netcdf.ugrid.branches import Network
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.linear_referencing import place_nodes_on_network
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.mesh1d import Mesh1d
from pyramids.netcdf.ugrid.mesh1d2d import Mesh1d2d
from pyramids.netcdf.ugrid.mesh3d import Mesh3d
from pyramids.netcdf.ugrid.models import (
    BoundaryNodeString,
    LayerCoordinate,
    MeshGroup,
    MeshMetadata,
    MeshTopologyInfo,
    MeshVariable,
    VolumeTopology,
)
from pyramids.netcdf.ugrid.regrid import Regridder
from pyramids.netcdf.ugrid.spatial import MeshSpatialIndex

__all__ = [
    "CAPABILITIES",
    "ENTRY_POINT_GROUP",
    "MESH_DRIVER_API_VERSION",
    "NETCDF_SUFFIXES",
    "RESERVED_NAMES",
    "BoundaryNodeString",
    "Connectivity",
    "LayerCoordinate",
    "MeshDriver",
    "Mesh2d",
    "MeshSpatialIndex",
    "MeshGroup",
    "MeshTopologyInfo",
    "MeshVariable",
    "Mesh1d",
    "Mesh1d2d",
    "Mesh3d",
    "Network",
    "NoMeshTopologyError",
    "Regridder",
    "MeshDataset",
    "MeshMetadata",
    "UnsupportedMeshFormatError",
    "VolumeTopology",
    "analysis",
    "construct",
    "fill",
    "graph",
    "interop_xarray",
    "mesh_drivers",
    "mesh1d",
    "place_nodes_on_network",
    "regrid",
    "vector_ops",
]


def _network_module(name: str) -> Any:
    """Resolve the old `network` submodule, warning; raise `AttributeError` for any other name.

    Returns the real `network.py` shim rather than `mesh1d`, because the shim is what still resolves
    `ugrid.network.Network1d`.
    """
    if name != "network":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(
        "pyramids.netcdf.ugrid.network is renamed to pyramids.netcdf.ugrid.mesh1d; import from "
        "mesh1d instead. network will be removed in 0.100.0 (see the migration guide).",
        DeprecationWarning,
        stacklevel=3,
    )
    return importlib.import_module("pyramids.netcdf.ugrid.network")


# These names dropped the UGRID and hydrodynamic wording: the convention is a file format, not what
# the object is.
__getattr__ = renamed_module_attributes(
    __name__,
    "0.100.0",
    _network_module,
    Network1d="Mesh1d",
    UgridDataset="MeshDataset",
    UgridMetadata="MeshMetadata",
)
