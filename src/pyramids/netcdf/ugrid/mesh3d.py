"""A general 3-D unstructured cell (volume) topology for ``pyramids.netcdf.ugrid`` (#1742).

:class:`Mesh3d` represents a genuinely 3-D *unstructured* mesh -- arbitrary polyhedral cells
(tetrahedra, prisms, pyramids, hexahedra, mixed) with a cell->node connectivity and node
``x/y/z`` coordinates, where the cells do **not** form a layered 2-D footprint. It is the
volume analogue of :class:`~pyramids.netcdf.ugrid.mesh.Mesh2d`'s ``face_node_connectivity``,
and is distinct from :class:`~pyramids.netcdf.ugrid.models.VolumeTopology`, which is the
vertical *layering* of a 2-D footprint (a different, non-blocked path).

Reading a 3-D mesh goes through a registered ``pyramids.mesh_drivers`` plugin (FEFLOW ``.fem``
v7, GMSH volume, VTU/Exodus tet/hex, ...): pyramids' built-in UGRID reader builds a
:class:`Mesh2d` whatever ``topology_dimension`` a file declares, so a volume mesh always comes
from a driver. Writing is built in: :meth:`to_file` serialises the cells to UGRID NetCDF
(``topology_dimension: 3`` with ``volume_node_connectivity``) through
:func:`~pyramids.netcdf.ugrid.io.write_ugrid_3d_topology`, so a driver re-serialising one does
not hand-roll the layout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from osgeo import gdal
from pyproj import CRS as PyProjCRS

from pyramids.netcdf.cf import write_global_attributes
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.dataset import _read_object_through_driver
from pyramids.netcdf.ugrid.io import write_ugrid_3d_topology
from pyramids.netcdf.ugrid.models import DEFAULT_MESH3D_NAME, UGRID_CONVENTIONS


class Mesh3d:
    """A 3-D unstructured cell topology: nodes (x/y/z) + a cell->node connectivity.

    The element is the *cell* (volume): an arbitrary polyhedron. Cells are stored as a
    fill-padded ragged ``(n_cell, max_nodes_per_cell)`` connectivity so tet/prism/hex/mixed
    meshes share one table. An optional per-cell element-type tag records each cell's shape.

    This class does NOT inherit from Dataset or :class:`Mesh2d` / :class:`Mesh1d`; it is an
    independent 3-D topology.

    Attributes:
        _node_x: Node x-coordinates ``(n_node,)``, float64.
        _node_y: Node y-coordinates ``(n_node,)``, float64.
        _node_z: Node z-coordinates ``(n_node,)``, float64.
        _cell_node_connectivity: The ``(n_cell, max_nodes_per_cell)`` cell->node
            :class:`Connectivity`, fill-padded.
        _cell_types: Optional per-cell element-type tag ``(n_cell,)``, or ``None``.
        _crs: Optional CRS object (``pyproj.CRS``) for the node coordinates.
    """

    def __init__(
        self,
        node_x: np.ndarray,
        node_y: np.ndarray,
        node_z: np.ndarray,
        cell_node_connectivity: Connectivity,
        cell_types: np.ndarray | None = None,
        crs: Any = None,
    ):
        """Initialise a 3-D cell mesh from node coordinates and a cell->node connectivity.

        Args:
            node_x: Node x-coordinates, shape ``(n_node,)``.
            node_y: Node y-coordinates, shape ``(n_node,)``.
            node_z: Node z-coordinates, shape ``(n_node,)``.
            cell_node_connectivity: The cell->node :class:`Connectivity` (fill-padded ragged).
            cell_types: Optional per-cell element-type tag, shape ``(n_cell,)``. Defaults to
                ``None``.
            crs: Optional coordinate reference system (a ``pyproj.CRS`` or ``None``).

        Raises:
            ValueError: ``node_x`` / ``node_y`` / ``node_z`` differ in length, or ``cell_types``
                does not have one entry per cell.
        """
        self._node_x = np.asarray(node_x, dtype=np.float64)
        self._node_y = np.asarray(node_y, dtype=np.float64)
        self._node_z = np.asarray(node_z, dtype=np.float64)
        self._cell_node_connectivity = cell_node_connectivity
        self._cell_types = None if cell_types is None else np.asarray(cell_types)
        self._crs = crs
        if not (self._node_x.shape == self._node_y.shape == self._node_z.shape):
            raise ValueError(
                "node_x, node_y and node_z must have the same length; got "
                f"{self._node_x.shape}, {self._node_y.shape}, {self._node_z.shape}"
            )
        if (
            self._cell_types is not None
            and self._cell_types.shape[0] != cell_node_connectivity.n_elements
        ):
            raise ValueError(
                "cell_types must have one entry per cell "
                f"({cell_node_connectivity.n_elements}); got {self._cell_types.shape[0]}"
            )

    @classmethod
    def from_arrays(
        cls,
        node_x: np.ndarray,
        node_y: np.ndarray,
        node_z: np.ndarray,
        cell_node_connectivity: np.ndarray,
        cell_types: np.ndarray | None = None,
        epsg: int | None = None,
        crs: Any = None,
    ) -> Mesh3d:
        """Create a Mesh3d programmatically from numpy arrays.

        Args:
            node_x: Node x-coordinates, shape ``(n_node,)``.
            node_y: Node y-coordinates, shape ``(n_node,)``.
            node_z: Node z-coordinates, shape ``(n_node,)``.
            cell_node_connectivity: ``(n_cell, max_nodes_per_cell)`` node indices per cell,
                ``-1``-padded for cells with fewer nodes than the widest.
            cell_types: Optional per-cell element-type tag, shape ``(n_cell,)``.
            epsg: Optional EPSG code to build the CRS from. Ignored when ``crs`` is given.
            crs: Optional CRS object (``pyproj.CRS``). Takes precedence over ``epsg``.

        Returns:
            Mesh3d instance.

        Examples:
            - Two tetrahedra sharing a face:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid.mesh3d import Mesh3d
                >>> mesh = Mesh3d.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 0.0, 0.0, 1.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 0.0, 1.0]),
                ...     node_z=np.array([0.0, 0.0, 0.0, 1.0, 1.0]),
                ...     cell_node_connectivity=np.array([[0, 1, 2, 3], [1, 2, 3, 4]]),
                ... )
                >>> mesh.n_node, mesh.n_cell
                (5, 2)

                ```
        """
        data = np.asarray(cell_node_connectivity, dtype=np.intp)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        cnc = Connectivity(
            data=data,
            fill_value=-1,
            cf_role="volume_node_connectivity",
            original_start_index=0,
        )
        resolved_crs = crs
        if resolved_crs is None and epsg is not None:
            resolved_crs = PyProjCRS.from_epsg(epsg)
        return cls(node_x, node_y, node_z, cnc, cell_types=cell_types, crs=resolved_crs)

    @property
    def n_node(self) -> int:
        """Number of nodes."""
        return int(self._node_x.shape[0])

    @property
    def n_cell(self) -> int:
        """Number of volume cells."""
        return int(self._cell_node_connectivity.n_elements)

    @property
    def node_x(self) -> np.typing.NDArray:
        """Node x-coordinates ``(n_node,)``."""
        return self._node_x

    @property
    def node_y(self) -> np.typing.NDArray:
        """Node y-coordinates ``(n_node,)``."""
        return self._node_y

    @property
    def node_z(self) -> np.typing.NDArray:
        """Node z-coordinates ``(n_node,)``."""
        return self._node_z

    @property
    def cell_node_connectivity(self) -> Connectivity:
        """The ``(n_cell, max_nodes_per_cell)`` cell->node connectivity."""
        return self._cell_node_connectivity

    @property
    def cell_types(self) -> np.typing.NDArray | None:
        """Per-cell element-type tag ``(n_cell,)``, or ``None``."""
        return self._cell_types

    @property
    def crs(self) -> Any:
        """The coordinate reference system object, or ``None``."""
        return self._crs

    def to_file(self, path: str | Path, mesh_name: str = DEFAULT_MESH3D_NAME) -> None:
        """Write this 3-D cell mesh to UGRID NetCDF (issue #1742).

        Serialises the nodes (x/y/z), the ``volume_node_connectivity`` cell table, the optional
        per-cell element-type tag and the CRS under a ``topology_dimension: 3`` topology, via
        :func:`~pyramids.netcdf.ugrid.io.write_ugrid_3d_topology`.

        Args:
            path: Output file path.
            mesh_name: Name for the topology variable. Defaults to ``"mesh3d"``.

        Examples:
            - Write two tetrahedra and confirm the file exists:
                ```python
                >>> import numpy as np, tempfile, os
                >>> from pyramids.netcdf.ugrid.mesh3d import Mesh3d
                >>> mesh = Mesh3d.from_arrays(
                ...     np.array([0.0, 1.0, 0.0, 0.0, 1.0]),
                ...     np.array([0.0, 0.0, 1.0, 0.0, 1.0]),
                ...     np.array([0.0, 0.0, 0.0, 1.0, 1.0]),
                ...     np.array([[0, 1, 2, 3], [1, 2, 3, 4]]),
                ...     epsg=4326,
                ... )
                >>> out = os.path.join(tempfile.mkdtemp(), "tets.nc")
                >>> mesh.to_file(out)
                >>> os.path.exists(out)
                True

                ```
        """
        crs_wkt = self._crs.to_wkt() if self._crs is not None else None
        drv = gdal.GetDriverByName("netCDF")
        ds = drv.CreateMultiDimensional(str(path))
        rg = ds.GetRootGroup()
        write_ugrid_3d_topology(rg, self, mesh_name, crs_wkt)
        write_global_attributes(rg, {"Conventions": UGRID_CONVENTIONS})
        ds = None

    @classmethod
    def read_file(
        cls,
        path: str | Path,
        mesh_name: str | None = None,
        driver: str | None = None,
        lazy: bool = True,
        **options: Any,
    ) -> Mesh3d:
        """Read a 3-D unstructured volume mesh from a file, through a mesh driver (#1742).

        The 3-D counterpart of :meth:`Mesh1d.read_file`. A volume mesh always comes from a
        registered ``pyramids.mesh_drivers`` plugin, because pyramids' built-in UGRID reader
        builds a :class:`Mesh2d` whatever topology dimension a file declares.

        Args:
            path: Path to the file.
            mesh_name: Which topology to read, for a file declaring more than one. ``None``
                (the default) takes the driver's default.
            driver: Name of a registered mesh driver to use, bypassing detection. ``None``
                detects from the suffix. A reserved name (the built-in reader) is refused.
            lazy: Forwarded to the driver verbatim.
            **options: Format-specific read settings, passed to the driver uninterpreted --
                the read counterpart of the write path's ``**options`` (issue #1749).

        Returns:
            Mesh3d: The 3-D mesh the driver read.

        Raises:
            FileNotFoundError: The file does not exist.
            IsADirectoryError: ``path`` is a directory no installed driver claims.
            UnsupportedMeshFormatError: No installed driver reads the file; the named driver is
                the built-in reader; or the driver returned a different mesh type.
        """
        return _read_object_through_driver(
            path,
            driver,
            mesh_name,
            lazy,
            cls=cls,
            type_label="a 3-D unstructured volume mesh",
            **options,
        )
