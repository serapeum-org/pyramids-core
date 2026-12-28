"""The 1D branch network -- the polylines above a :class:`Mesh1d` discretisation.

A D-Flow FM / D-HYDRO 1D model stores two tiers. The **network** is the set of branches
(polylines) -- a river's channels, a sewer's pipes -- each a digitised line with a declared
length. The **mesh1d** discretisation is the computational node-and-edge graph laid on top,
whose nodes are not stored as coordinates but as a ``branch index + along-branch offset``
(a chainage) that :func:`~pyramids.netcdf.ugrid.linear_referencing.place_nodes_on_network`
resolves to x/y.

Until now the network existed only implicitly: ``place_nodes_on_network`` *consumed* branch
geometry to place nodes and then discarded it. :class:`Network` represents and returns it --
the branches as first-class LineStrings, their lengths, their CRS -- and couples back to the
discretisation through :meth:`Network.place_nodes` (the raw x/y) and
:meth:`Network.to_mesh1d` (a built :class:`Mesh1d`).

Like :class:`Mesh1d`, this type holds pure geometry and numpy arrays with no file I/O:
reading or writing a ``network1d`` NetCDF group is a driver's job, not this class's.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from osgeo import gdal
from pyproj import CRS as PyProjCRS
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry

from pyramids.netcdf.cf import write_global_attributes
from pyramids.netcdf.ugrid._drivers import _read_object_through_driver
from pyramids.netcdf.ugrid.io import write_ugrid_network1d
from pyramids.netcdf.ugrid.linear_referencing import place_nodes_on_network
from pyramids.netcdf.ugrid.mesh1d import Mesh1d
from pyramids.netcdf.ugrid.models import UGRID_CONVENTIONS

#: The conventional name for a UGRID 1D branch-network topology variable (Deltares network1d).
DEFAULT_NETWORK_NAME = "network1d"

__all__ = ["Network"]


def _resolve_network_crs(crs: Any) -> PyProjCRS | None:
    """Normalise a CRS declaration to a ``pyproj.CRS`` (or ``None``).

    Accepts the same forms as :class:`Mesh1d` does through
    :func:`~pyramids.netcdf.ugrid.spatial.resolve_crs`: an EPSG code, a WKT string, a PROJ
    string, or an existing ``pyproj.CRS``. ``None`` means "no CRS declared".

    Args:
        crs: The CRS declaration, or ``None``.

    Returns:
        pyproj.CRS | None: The resolved CRS, or ``None`` when none was given.
    """
    if crs is None:
        resolved: PyProjCRS | None = None
    elif isinstance(crs, PyProjCRS):
        resolved = crs
    else:
        resolved = PyProjCRS.from_user_input(crs)
    return resolved


class Network:
    """A 1D branch network -- the polylines above a :class:`Mesh1d` discretisation.

    Holds the branches as a flat, concatenated vertex list sliced by a per-branch vertex
    count (the same storage :func:`place_nodes_on_network` consumes), plus the branch
    identifiers, their optional declared lengths, and an optional CRS. It owns no file I/O
    and no GDAL objects -- pure geometry.

    The network couples to the computational mesh through two methods:
    :meth:`place_nodes` returns the x/y a ``branch index + offset`` pair resolves to, and
    :meth:`to_mesh1d` wraps those node coordinates and a given edge table into a
    :class:`Mesh1d`.

    Attributes:
        _branch_ids: Branch identifiers (n_branch,), defining branch order.
        _geom_x: Flat branch-vertex x coordinates (n_vertex,), branches concatenated in
            ``branch_ids`` order.
        _geom_y: Flat branch-vertex y coordinates (n_vertex,).
        _vertices_per_branch: Vertex count of each branch (n_branch,), summing to n_vertex.
        _edge_length: Optional per-branch declared length (n_branch,).
        _crs: Optional ``pyproj.CRS`` for the vertex coordinates.

    Examples:
        - Build a two-branch network and read its geometry back:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid.branches import Network
            >>> net = Network(
            ...     branch_ids=["A", "B"],
            ...     geom_x=np.array([0.0, 1.0, 2.0, 0.0, 0.0]),
            ...     geom_y=np.array([0.0, 0.0, 0.0, 1.0, 3.0]),
            ...     vertices_per_branch=np.array([3, 2]),
            ... )
            >>> net.n_branch, net.n_vertex
            (2, 5)
            >>> list(net.branch_geometry(1).coords)
            [(0.0, 1.0), (0.0, 3.0)]

            ```
    """

    def __init__(
        self,
        branch_ids: Sequence[str | int] | np.ndarray,
        geom_x: np.ndarray,
        geom_y: np.ndarray,
        vertices_per_branch: np.ndarray,
        edge_length: np.ndarray | None = None,
        crs: Any = None,
    ):
        """Initialise a 1D branch network from flat, concatenated branch geometry.

        Args:
            branch_ids: Branch identifiers, shape ``(n_branch,)`` (``str`` or ``int``),
                defining branch order.
            geom_x: Flat branch-vertex x coordinates, shape ``(n_vertex,)`` -- every branch's
                vertices concatenated in ``branch_ids`` order.
            geom_y: Flat branch-vertex y coordinates, shape ``(n_vertex,)``.
            vertices_per_branch: Vertex count of each branch, shape ``(n_branch,)``; must sum
                to ``n_vertex``.
            edge_length: Optional per-branch declared length, shape ``(n_branch,)``, used to
                interpret a node's chainage. Defaults to None (chord length is used).
            crs: Optional CRS declaration -- an EPSG code, WKT string, PROJ string, or
                ``pyproj.CRS`` -- resolved like :class:`Mesh1d`'s. Defaults to None.

        Raises:
            ValueError: ``branch_ids``, ``vertices_per_branch`` or (when given)
                ``edge_length`` differ in length; ``geom_x`` and ``geom_y`` differ in length;
                ``vertices_per_branch`` does not sum to ``n_vertex``; or any branch has fewer
                than one vertex.
        """
        self._branch_ids = np.asarray(branch_ids)
        self._geom_x = np.asarray(geom_x, dtype=np.float64)
        self._geom_y = np.asarray(geom_y, dtype=np.float64)
        self._vertices_per_branch = np.asarray(vertices_per_branch)
        self._edge_length = (
            None if edge_length is None else np.asarray(edge_length, dtype=np.float64)
        )
        self._validate()
        self._crs = _resolve_network_crs(crs)
        self._starts = np.concatenate(
            ([0], np.cumsum(self._vertices_per_branch))
        ).astype(np.intp)

    def _validate(self) -> None:
        """Check the branch and vertex arrays agree in length and tile the vertex list.

        Raises:
            ValueError: ``branch_ids`` and ``vertices_per_branch`` differ in length;
                ``edge_length`` is given with a different length; ``geom_x`` and ``geom_y``
                differ in length; ``vertices_per_branch`` does not sum to ``n_vertex``; or any
                branch has fewer than one vertex.
        """
        n_branch = self._branch_ids.shape[0]
        if self._vertices_per_branch.shape[0] != n_branch:
            raise ValueError(
                f"branch_ids and vertices_per_branch must have the same length; got "
                f"{n_branch} and {self._vertices_per_branch.shape[0]}"
            )
        if self._edge_length is not None and self._edge_length.shape[0] != n_branch:
            raise ValueError(
                f"edge_length must have one entry per branch ({n_branch}); got "
                f"{self._edge_length.shape[0]}"
            )
        if self._geom_x.shape != self._geom_y.shape:
            raise ValueError(
                f"geom_x and geom_y must have the same shape; got {self._geom_x.shape} "
                f"and {self._geom_y.shape}"
            )
        total = int(self._vertices_per_branch.sum())
        if total != self._geom_x.shape[0]:
            raise ValueError(
                f"vertices_per_branch sums to {total} but the flat vertex list has "
                f"{self._geom_x.shape[0]} vertices; the counts must tile it exactly"
            )
        if n_branch and int(self._vertices_per_branch.min()) < 1:
            raise ValueError(
                "every branch must have at least one vertex; vertices_per_branch has a "
                "zero (or negative) entry"
            )

    @property
    def n_branch(self) -> int:
        """Number of branches in the network."""
        return int(self._branch_ids.shape[0])

    @property
    def n_vertex(self) -> int:
        """Total number of branch vertices (the length of the flat vertex list)."""
        return int(self._geom_x.shape[0])

    @property
    def branch_ids(self) -> np.typing.NDArray:
        """Branch identifiers, in branch order."""
        return self._branch_ids

    @property
    def geom_x(self) -> np.typing.NDArray:
        """Flat branch-vertex x coordinates (n_vertex,)."""
        return self._geom_x

    @property
    def geom_y(self) -> np.typing.NDArray:
        """Flat branch-vertex y coordinates (n_vertex,)."""
        return self._geom_y

    @property
    def vertices_per_branch(self) -> np.typing.NDArray:
        """Vertex count of each branch (n_branch,)."""
        return self._vertices_per_branch

    @property
    def edge_length(self) -> np.typing.NDArray | None:
        """Per-branch declared length (n_branch,), or ``None`` when none was given."""
        return self._edge_length

    @property
    def crs(self) -> PyProjCRS | None:
        """The coordinate reference system object, or ``None``."""
        return self._crs

    def _branch_slice(self, index: int) -> tuple[np.typing.NDArray, np.typing.NDArray]:
        """Return the vertex x/y of one branch, sliced from the flat list.

        Args:
            index: The branch's position in ``branch_ids`` order.

        Returns:
            tuple: The branch's ``(vertex_x, vertex_y)``.

        Raises:
            IndexError: ``index`` is not in ``[0, n_branch)``.
        """
        if not 0 <= index < self.n_branch:
            raise IndexError(
                f"branch index {index} out of range for a network of {self.n_branch} "
                f"branch(es)"
            )
        begin, end = int(self._starts[index]), int(self._starts[index + 1])
        return self._geom_x[begin:end], self._geom_y[begin:end]

    def branch_geometry(self, index: int) -> BaseGeometry:
        """Return the geometry of one branch.

        A branch with two or more vertices is a :class:`shapely.geometry.LineString`; a
        degenerate single-vertex branch is a :class:`shapely.geometry.Point`, since a
        one-point line is invalid geometry.

        Args:
            index: The branch's position in ``branch_ids`` order.

        Returns:
            shapely.geometry.base.BaseGeometry: A ``LineString`` (>= 2 vertices) or a
            ``Point`` (1 vertex).

        Raises:
            IndexError: ``index`` is not in ``[0, n_branch)``.
        """
        vertex_x, vertex_y = self._branch_slice(index)
        if vertex_x.size == 1:
            geometry: BaseGeometry = Point(float(vertex_x[0]), float(vertex_y[0]))
        else:
            geometry = LineString(np.column_stack([vertex_x, vertex_y]))
        return geometry

    def branch_geometries(self) -> list[BaseGeometry]:
        """Return one geometry per branch, in branch order.

        Returns:
            list: A ``LineString`` per multi-vertex branch and a ``Point`` per single-vertex
            branch, ordered by ``branch_ids``.
        """
        return [self.branch_geometry(index) for index in range(self.n_branch)]

    def _chord_length(self, index: int) -> float:
        """Return the polyline chord length of one branch.

        Args:
            index: The branch's position in ``branch_ids`` order.

        Returns:
            float: The sum of the branch's segment lengths (``0.0`` for a single vertex).
        """
        vertex_x, vertex_y = self._branch_slice(index)
        segments = np.hypot(np.diff(vertex_x), np.diff(vertex_y))
        return float(segments.sum())

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        """Convert the network to a GeoDataFrame, one row per branch.

        The frame has a ``branch_id`` column (the identifier), a ``length`` column (the
        declared :attr:`edge_length` when given, else the polyline chord length) and a
        ``geometry`` column (the branch :meth:`branch_geometry`). The CRS is stamped from
        :attr:`crs` when the network has one, mirroring :meth:`Mesh1d.to_geodataframe`.

        Returns:
            geopandas.GeoDataFrame: One row per branch, in branch order.
        """
        if self._edge_length is not None:
            lengths = [float(value) for value in self._edge_length]
        else:
            lengths = [self._chord_length(index) for index in range(self.n_branch)]
        gdf = gpd.GeoDataFrame(
            {
                "branch_id": list(self._branch_ids),
                "length": lengths,
                "geometry": self.branch_geometries(),
            }
        )
        if self._crs is not None:
            gdf = gdf.set_crs(self._crs)
        return gdf

    def place_nodes(
        self, branch_index: np.ndarray, offset: np.ndarray
    ) -> tuple[np.typing.NDArray, np.typing.NDArray]:
        """Resolve ``branch index + offset`` node positions to x/y on this network.

        The coupling-to-the-discretisation primitive: delegates to
        :func:`~pyramids.netcdf.ugrid.linear_referencing.place_nodes_on_network` with this
        network's own geometry (:attr:`geom_x`, :attr:`geom_y`, :attr:`vertices_per_branch`
        and :attr:`edge_length`).

        Args:
            branch_index: Per-node branch index, 0-based positional into branch order, shape
                ``(n_node,)``.
            offset: Per-node along-branch offset (chainage), shape ``(n_node,)``.

        Returns:
            tuple[np.ndarray, np.ndarray]: The node ``x`` and ``y`` arrays, each
            ``(n_node,)``.
        """
        return place_nodes_on_network(
            branch_index,
            offset,
            geom_x=self._geom_x,
            geom_y=self._geom_y,
            vertices_per_branch=self._vertices_per_branch,
            edge_length=self._edge_length,
        )

    @classmethod
    def read_file(
        cls,
        path: str | Path,
        mesh_name: str | None = None,
        driver: str | None = None,
        lazy: bool = True,
        **options: Any,
    ) -> Network:
        """Read a standalone branch network from a file, through a mesh driver (#1702).

        The branch-layer counterpart of :meth:`Mesh1d.read_file`. pyramids' built-in UGRID
        reader builds a mesh, so a `network1d` layer on its own comes from a plugin driver that
        returns a :class:`Network`. The layer a 1D mesh lies along needs none:
        :meth:`MeshDataset.read_file` attaches it as
        :attr:`~pyramids.netcdf.ugrid.dataset.MeshDataset.network`.

        Args:
            path: Path to the file.
            mesh_name: Which topology to read, for a file declaring more than one. `None`
                (the default) takes the driver's default -- a file carrying both a network and
                its discretisation names them separately.
            driver: Name of a registered mesh driver to use, bypassing detection. `None`
                (the default) detects from the suffix. A reserved name (the built-in reader)
                is refused -- it cannot build a network.
            lazy: Forwarded to the driver verbatim.
            **options: Format-specific read settings, passed to the driver uninterpreted --
                the read counterpart of the write path's `**options` (issue #1749).

        Returns:
            Network: The branch network the driver read.

        Raises:
            FileNotFoundError: The file does not exist.
            IsADirectoryError: `path` is a directory no installed driver claims.
            UnsupportedMeshFormatError: No installed driver reads the file; the named driver
                is the built-in reader; or the driver returned a different mesh type.

        Examples:
            - Read a Deltares `network1d` branch layer, letting detection find the driver:
                ```python
                >>> from pyramids.netcdf.ugrid.branches import Network
                >>> net = Network.read_file("FlowFM_net.nc")      # doctest: +SKIP
                >>> net.n_branch                                   # doctest: +SKIP
                7

                ```
        """
        return _read_object_through_driver(
            path,
            driver,
            mesh_name,
            lazy,
            cls=cls,
            type_label="a standalone Network (a network1d branch layer)",
            **options,
        )

    def to_file(self, path: str | Path, mesh_name: str = DEFAULT_NETWORK_NAME) -> None:
        """Write this branch network to UGRID NetCDF (issue #1702).

        Serialises the branch layer -- the flat branch-vertex geometry, the per-branch vertex
        counts, the branch identifiers, the optional per-branch declared lengths, and the CRS
        -- under a ``topology_dimension: 1`` ``network1d`` topology with a line
        ``edge_geometry`` container (see :func:`~pyramids.netcdf.ugrid.io.write_ugrid_network1d`
        for the exact layout and what is out of scope). Reading one back is a driver's
        concern, mirroring :meth:`read_file`.

        Args:
            path: Output file path.
            mesh_name: Name for the network topology variable. Defaults to ``"network1d"``.

        Examples:
            - Write a two-branch network and confirm the file exists:
                ```python
                >>> import numpy as np, tempfile, os
                >>> from pyramids.netcdf.ugrid.branches import Network
                >>> net = Network(
                ...     branch_ids=["A", "B"],
                ...     geom_x=np.array([0.0, 1.0, 2.0, 0.0, 0.0]),
                ...     geom_y=np.array([0.0, 0.0, 0.0, 1.0, 3.0]),
                ...     vertices_per_branch=np.array([3, 2]),
                ...     crs=4326,
                ... )
                >>> out = os.path.join(tempfile.mkdtemp(), "net.nc")
                >>> net.to_file(out)
                >>> os.path.exists(out)
                True

                ```
        """
        crs_wkt = self._crs.to_wkt() if self._crs is not None else None
        drv = gdal.GetDriverByName("netCDF")
        ds = drv.CreateMultiDimensional(str(path))
        rg = ds.GetRootGroup()
        write_ugrid_network1d(rg, self, mesh_name, crs_wkt)
        write_global_attributes(rg, {"Conventions": UGRID_CONVENTIONS})
        ds = None

    def to_mesh1d(
        self,
        branch_index: np.ndarray,
        offset: np.ndarray,
        edge_node_connectivity: np.ndarray,
        directed: bool = False,
    ) -> Mesh1d:
        """Return the network coupled to a :class:`Mesh1d` discretisation.

        Places the nodes with :meth:`place_nodes`, then builds a :class:`Mesh1d` on those
        node coordinates and the given edge table, carrying this network's :attr:`crs`.

        Args:
            branch_index: Per-node branch index, 0-based positional into branch order, shape
                ``(n_node,)``.
            offset: Per-node along-branch offset (chainage), shape ``(n_node,)``.
            edge_node_connectivity: ``(n_edge, 2)`` array of node indices per edge, indexing
                the placed nodes.
            directed: Whether each edge's node order encodes flow direction. Defaults to
                False.

        Returns:
            Mesh1d: The discretisation placed on this network's branches.
        """
        node_x, node_y = self.place_nodes(branch_index, offset)
        return Mesh1d.from_arrays(
            node_x,
            node_y,
            edge_node_connectivity,
            directed=directed,
            crs=self._crs,
        )

    @classmethod
    def from_branches(
        cls,
        branches: Sequence[LineString | np.ndarray],
        branch_ids: Sequence[str | int] | np.ndarray | None = None,
        edge_length: np.ndarray | None = None,
        crs: Any = None,
    ) -> Network:
        """Build a network from per-branch vertex arrays or LineStrings.

        Convenience builder that concatenates each branch's vertices into the flat
        ``geom_x`` / ``geom_y`` form the constructor expects, deriving
        ``vertices_per_branch`` from each branch's vertex count.

        Args:
            branches: One entry per branch -- an ``(n_i, 2)`` vertex array or a
                :class:`shapely.geometry.LineString`.
            branch_ids: Branch identifiers; defaults to ``range(len(branches))``.
            edge_length: Optional per-branch declared length. Defaults to None.
            crs: Optional CRS declaration, resolved like the constructor's. Defaults to None.

        Returns:
            Network: The assembled network.
        """
        coords = [
            np.asarray(branch.coords, dtype=np.float64)
            if isinstance(branch, LineString)
            else np.asarray(branch, dtype=np.float64).reshape(-1, 2)
            for branch in branches
        ]
        vertices_per_branch = np.array([len(block) for block in coords], dtype=np.intp)
        if coords:
            stacked = np.concatenate(coords, axis=0)
            geom_x, geom_y = stacked[:, 0], stacked[:, 1]
        else:
            geom_x = np.empty(0, dtype=np.float64)
            geom_y = np.empty(0, dtype=np.float64)
        if branch_ids is None:
            branch_ids = np.arange(len(branches))
        return cls(
            branch_ids=branch_ids,
            geom_x=geom_x,
            geom_y=geom_y,
            vertices_per_branch=vertices_per_branch,
            edge_length=edge_length,
            crs=crs,
        )
