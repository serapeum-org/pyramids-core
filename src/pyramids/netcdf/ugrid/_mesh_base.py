"""What every mesh topology provides, whatever its dimension.

:class:`~pyramids.netcdf.ugrid.mesh1d.Mesh1d`, :class:`~pyramids.netcdf.ugrid.mesh.Mesh2d` and
:class:`~pyramids.netcdf.ugrid.mesh3d.Mesh3d` differ in what their elements are: edges, faces or
cells. They share the nodes those are built on and the coordinate system the nodes are in.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any

import numpy as np
from pyproj import CRS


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
