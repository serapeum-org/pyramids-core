"""What every mesh topology provides, whatever its dimension.

:class:`~pyramids.netcdf.ugrid.mesh1d.Mesh1d`, :class:`~pyramids.netcdf.ugrid.mesh.Mesh2d` and
:class:`~pyramids.netcdf.ugrid.mesh3d.Mesh3d` differ in what their elements are: edges, faces or
cells. They share the nodes those are built on and the coordinate system the nodes are in.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any

import numpy as np
import shapely
from osgeo import gdal
from pyproj import CRS
from shapely.geometry import LineString

from pyramids.netcdf._mdim import open_mdarray, read_unpacked
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.models import MeshTopologyInfo


class MeshBase:
    """The nodes of a mesh and their coordinate system.

    A mesh topology derives from this class, so it cannot leave one of these members out. That
    is what happened twice when each class wrote its own: `Mesh1d` and then `Mesh3d` had a `crs`
    that could not be set.

    The CRS is part of the contract in both its forms, the object (`crs`) and the text
    (`crs_wkt`, `set_crs_wkt`), as neither depends on the dimension of the mesh.

    Attributes:
        _node_x: Node x-coordinates `(n_node,)`, float64.
        _node_y: Node y-coordinates `(n_node,)`, float64.
        _crs: The CRS of the node coordinates (a `pyproj.CRS`), or `None`.
    """

    def __init__(self, node_x: np.ndarray, node_y: np.ndarray, crs: Any = None):
        """Hold the nodes and their CRS.

        Args:
            node_x: Node x-coordinates, shape `(n_node,)`.
            node_y: Node y-coordinates, shape `(n_node,)`.
            crs: Coordinate reference system (a `pyproj.CRS`) or `None`. Not validated here,
                unlike the :attr:`crs` setter, which refuses anything else.
        """
        self._node_x = np.asarray(node_x, dtype=np.float64)
        self._node_y = np.asarray(node_y, dtype=np.float64)
        self._crs = crs

    @property
    def node_x(self) -> np.typing.NDArray:
        """Node x-coordinates, shape `(n_node,)`."""
        return self._node_x

    @property
    def node_y(self) -> np.typing.NDArray:
        """Node y-coordinates, shape `(n_node,)`."""
        return self._node_y

    @property
    def n_node(self) -> int:
        """Number of nodes in the mesh."""
        return len(self._node_x)

    @property
    def crs(self) -> Any:
        """The mesh's coordinate reference system, or `None`.

        Assigning one labels the coordinates and moves nothing. Only a `pyproj.CRS` or `None` is
        accepted; :meth:`set_crs_wkt` takes the text form.
        """
        return self._crs

    @crs.setter
    def crs(self, value: CRS | None) -> None:
        if value is not None and not isinstance(value, CRS):
            raise TypeError(
                f"crs must be a pyproj.CRS or None, got {type(value).__name__}"
            )
        self._crs = value

    @property
    def crs_wkt(self) -> str | None:
        """This mesh's CRS as WKT, or `None` when it has none or cannot export."""
        result = None
        if self._crs is not None:
            with suppress(Exception):
                result = str(self._crs.to_wkt())
        return result

    def set_crs_wkt(self, wkt: str | None) -> None:
        """Adopt a CRS from a WKT string, ignoring one that cannot be parsed.

        Mirrors the lenient parse of the readers: a malformed WKT, or `None`, leaves :attr:`crs`
        as it is rather than raising. Assignment goes through the validating :attr:`crs` setter,
        so the mesh is the single owner of its coordinate system.

        Args:
            wkt: The CRS as WKT.
        """
        parsed = None
        if wkt is not None:
            with suppress(Exception):
                parsed = CRS.from_wkt(wkt)
        if parsed is not None:
            self.crs = parsed

    @classmethod
    def _read_nodes(
        cls, rg: gdal.Group, topo_info: MeshTopologyInfo
    ) -> tuple[np.typing.NDArray, np.typing.NDArray, CRS | None]:
        """Read the nodes a file declares for a mesh, and their CRS.

        Args:
            rg: GDAL root group of the file.
            topo_info: The parsed topology, which names the coordinate variables.

        Returns:
            tuple: The x and the y of every node, and the CRS. The CRS is `None` when the file
            declares none, or one that cannot be parsed.

        Raises:
            ValueError: A coordinate variable cannot be read.
        """
        node_x = cls._read_coord_array(rg, topo_info.node_x_var)
        node_y = cls._read_coord_array(rg, topo_info.node_y_var)
        if node_x is None or node_y is None:
            raise ValueError(
                f"Cannot read node coordinate arrays: "
                f"{topo_info.node_x_var}, {topo_info.node_y_var}"
            )
        crs = None
        if topo_info.crs_wkt:
            with suppress(Exception):
                crs = CRS.from_wkt(topo_info.crs_wkt)
        return node_x, node_y, crs

    @staticmethod
    def _read_connectivity(
        rg: gdal.Group,
        var_name: str | None,
        role: str,
        element_dimension: str | None = None,
    ) -> Connectivity | None:
        """Read an optional UGRID connectivity array from a GDAL group.

        Returns `None` when the variable name is empty or the array cannot be
        opened, otherwise a :class:`Connectivity` tagged with `role`. UGRID lets a file store
        a table with its elements second; `element_dimension` names them, and the table is turned.
        """
        table = None
        arr = open_mdarray(rg, var_name) if var_name else None
        if arr is not None:
            names = [dim.GetName() for dim in arr.GetDimensions()]
            if len(names) == 2 and names[1] == element_dimension != names[0]:
                arr = arr.Transpose([1, 0])
            table = Connectivity._from_gdal_array(arr, role)
        return table

    @staticmethod
    def _read_coord_array(rg: gdal.Group, var_name: str | None) -> np.ndarray | None:
        """Read a coordinate array from a GDAL group, as `float64` in physical units.

        Returns `None` when the variable name is empty or the array cannot be
        opened or read.
        """
        arr = open_mdarray(rg, var_name) if var_name else None
        values = None if arr is None else read_unpacked(arr)
        return None if values is None else values.astype(np.float64)

    def _node_points(self) -> list:
        """One Point per node.

        Vectorized: meshes routinely have 1e5-1e7 nodes, so a per-node Python `Point(...)` loop
        is a hot spot.
        """
        return list(shapely.points(self._node_x, self._node_y))

    def _edge_linestrings(self, edges: Connectivity) -> list:
        """One LineString per declared edge, through this mesh's nodes.

        Args:
            edges: The edge-node table of this mesh.

        Returns:
            list: One line per row of `edges`, in its order. A row with fewer than two real
            nodes describes no edge and gives an empty line, so that the lines stay aligned with
            the rows of an edge-located variable.
        """
        nodes = np.asarray(edges.data)
        # A `None` fill means no sentinels are present, so no elementwise compare against it,
        # which NumPy deprecates.
        no_fill = edges.fill_value is None or bool(np.all(nodes != edges.fill_value))
        if nodes.ndim == 2 and nodes.shape[1] == 2 and no_fill:
            corners = np.stack([self._node_x[nodes], self._node_y[nodes]], axis=-1)
            lines = list(shapely.linestrings(corners))
        else:
            # Rare ragged or filled table: one edge at a time. GEOS refuses a one-point
            # LineString outright, so such a row would escape as a raw GEOSException.
            rows = [edges.get_element(i) for i in range(edges.n_elements)]
            lines = [
                LineString([(self._node_x[n], self._node_y[n]) for n in row])
                if len(row) >= 2
                else LineString()
                for row in rows
            ]
        return lines
