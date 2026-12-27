"""2D unstructured mesh topology class.

Provides the Mesh2d class that holds node coordinates, face/edge
connectivity arrays, and derived geometric properties (centroids,
areas, triangulation) for UGRID 2D meshes.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from osgeo import gdal
from pyproj import CRS as PyProjCRS

from pyramids.base._bbox import Bbox
from pyramids.netcdf._mdim import read_unpacked
from pyramids.netcdf.ugrid.connectivity import (
    Connectivity,
    _normalised_connectivity,
)
from pyramids.netcdf.ugrid.models import MeshTopologyInfo


class Mesh2d:
    """2D unstructured mesh topology.

    Holds node coordinates, connectivity arrays, and optional face/edge
    center coordinates. Provides lazy-computed geometric properties
    (centroids, areas, triangulation) and element access methods.

    This class does NOT inherit from Dataset or RasterBase.
    It holds pure numpy arrays and Connectivity wrappers, with no
    reference to GDAL objects.
    """

    def __init__(
        self,
        node_x: np.ndarray,
        node_y: np.ndarray,
        face_node_connectivity: Connectivity,
        edge_node_connectivity: Connectivity | None = None,
        face_edge_connectivity: Connectivity | None = None,
        face_face_connectivity: Connectivity | None = None,
        edge_face_connectivity: Connectivity | None = None,
        face_x: np.ndarray | None = None,
        face_y: np.ndarray | None = None,
        edge_x: np.ndarray | None = None,
        edge_y: np.ndarray | None = None,
        crs: Any = None,
    ):
        """Initialise a 2D mesh from node coordinates and connectivity tables.

        Args:
            node_x: Node x-coordinates, shape (n_node,).
            node_y: Node y-coordinates, shape (n_node,).
            face_node_connectivity: Face-to-node connectivity; its row count is
                :attr:`n_face`.
            edge_node_connectivity: Edge-to-node connectivity; its row count is
                :attr:`n_edge`. Optional in UGRID. Defaults to ``None``.
            face_edge_connectivity: Face-to-edge connectivity. Defaults to ``None``.
            face_face_connectivity: Face-to-face adjacency. Defaults to ``None``.
            edge_face_connectivity: Edge-to-face adjacency. Defaults to ``None``.
            face_x: Face-centre x-coordinates, if the file supplies them. Defaults to
                ``None``.
            face_y: Face-centre y-coordinates. Defaults to ``None``.
            edge_x: Edge-centre x-coordinates. Defaults to ``None``.
            edge_y: Edge-centre y-coordinates. Defaults to ``None``.
            crs: Coordinate reference system (a ``pyproj.CRS``) or ``None``. Not validated
                here, unlike the :attr:`crs` setter, which refuses anything else -- so a
                string accepted at construction is a string the geo-properties cannot use.

        Raises:
            TypeError: A connectivity table's ``fill_value`` is neither an integer nor
                ``None``.
            ValueError: A table's ``fill_value`` is also a valid index for that table
                **and** occurs in it, so a padded row cannot be told from a real element.

        Note:
            Every connectivity table is normalised on the way in: any fill value other than
            ``-1`` is rewritten to it (and so is any other negative), so the attributes may
            not hand back the objects you passed -- a bare index array is wrapped into a
            :class:`Connectivity` too. Only a fill that is *also a valid index for that
            table and occurs in it* is refused instead. A signed table whose fill is already
            ``-1`` is returned untouched, which is what the built-in readers produce.

            Each table is checked against **its own** range: ``face_node`` and ``edge_node``
            against the node count, ``face_edge`` against the edge count, ``face_face`` and
            ``edge_face`` against the face count. Those counts are row counts
            (:attr:`Connectivity.n_elements`), so a 1-D table is read as one element per
            entry rather than one element in total.
        """
        self._node_x = np.asarray(node_x, dtype=np.float64)
        self._node_y = np.asarray(node_y, dtype=np.float64)
        # Each table is normalised against the range *it* indexes, not blindly against the
        # node count: a face_edge table indexes edges and a face_face table indexes faces.
        # The order matters because n_face and n_edge are the row counts of the first two.
        node_count = self._node_x.size
        self._face_node_connectivity = _normalised_connectivity(
            face_node_connectivity, node_count, "face_node_connectivity", "node"
        )
        self._edge_node_connectivity = (
            None
            if edge_node_connectivity is None
            else _normalised_connectivity(
                edge_node_connectivity, node_count, "edge_node_connectivity", "node"
            )
        )
        face_count = self._face_node_connectivity.n_elements
        edge_count = (
            0
            if self._edge_node_connectivity is None
            else self._edge_node_connectivity.n_elements
        )
        self._face_edge_connectivity = (
            None
            if face_edge_connectivity is None
            else _normalised_connectivity(
                face_edge_connectivity, edge_count, "face_edge_connectivity", "edge"
            )
        )
        self._face_face_connectivity = (
            None
            if face_face_connectivity is None
            else _normalised_connectivity(
                face_face_connectivity, face_count, "face_face_connectivity", "face"
            )
        )
        self._edge_face_connectivity = (
            None
            if edge_face_connectivity is None
            else _normalised_connectivity(
                edge_face_connectivity, face_count, "edge_face_connectivity", "face"
            )
        )
        self._face_x = face_x
        self._face_y = face_y
        self._edge_x = edge_x
        self._edge_y = edge_y
        self._crs = crs
        self._cached_face_centroids: tuple[np.ndarray, np.ndarray] | None = None
        self._cached_face_areas: np.ndarray | None = None
        self._cached_fan_triangles: np.ndarray | None = None

    @property
    def node_x(self) -> np.typing.NDArray:
        """Node x-coordinates array (n_node,)."""
        return self._node_x

    @property
    def node_y(self) -> np.typing.NDArray:
        """Node y-coordinates array (n_node,)."""
        return self._node_y

    @property
    def face_node_connectivity(self) -> Connectivity:
        """Face-to-node connectivity array."""
        return self._face_node_connectivity

    @property
    def crs(self) -> Any:
        """The mesh's coordinate reference system, or ``None``.

        Public counterpart of :attr:`pyramids.netcdf.ugrid.mesh1d.Mesh1d.crs`, so callers
        (and the xarray bridge) no longer have to reach for the private attribute.
        """
        return self._crs

    @crs.setter
    def crs(self, value: PyProjCRS | None) -> None:
        if value is not None and not isinstance(value, PyProjCRS):
            raise TypeError(
                f"crs must be a pyproj.CRS or None, got {type(value).__name__}"
            )
        self._crs = value

    @property
    def crs_wkt(self) -> str | None:
        """This mesh's CRS as WKT, or ``None`` when it has none or cannot export."""
        if self._crs is None:
            return None
        try:
            return str(self._crs.to_wkt())
        except Exception:  # nosec B110 - best-effort export; None when it cannot
            return None

    def set_crs_wkt(self, wkt: str | None) -> None:
        """Adopt a CRS from a WKT string, tolerating an unparseable one as ``None``.

        Mirrors the lenient parse the readers already do inline (``_from_gdal_group``,
        :attr:`MeshDataset.crs`): a malformed WKT leaves :attr:`crs` unchanged rather
        than raising. Assignment goes through the validating :attr:`crs` setter, so the
        mesh is the single owner of its coordinate system.
        """
        if wkt is None:
            return
        try:
            parsed = PyProjCRS.from_wkt(wkt)
        except Exception:  # nosec B110 - lenient parse; a bad WKT is left as-is
            return
        self.crs = parsed

    @property
    def edge_node_connectivity(self) -> Connectivity | None:
        """Edge-to-node connectivity array, or None if not available."""
        return self._edge_node_connectivity

    @property
    def face_edge_connectivity(self) -> Connectivity | None:
        """Face-to-edge connectivity array, or None."""
        return self._face_edge_connectivity

    @property
    def face_face_connectivity(self) -> Connectivity | None:
        """Face-to-face (neighbor) connectivity array, or None."""
        return self._face_face_connectivity

    @property
    def edge_face_connectivity(self) -> Connectivity | None:
        """Edge-to-face connectivity array, or None."""
        return self._edge_face_connectivity

    @property
    def face_x(self) -> np.typing.NDArray | None:
        """Face x-coordinates (n_face,) when provided at construction, else None."""
        return self._face_x

    @property
    def face_y(self) -> np.typing.NDArray | None:
        """Face y-coordinates (n_face,) when provided at construction, else None."""
        return self._face_y

    @property
    def edge_x(self) -> np.typing.NDArray | None:
        """Edge x-coordinates (n_edge,) when provided at construction, else None."""
        return self._edge_x

    @property
    def edge_y(self) -> np.typing.NDArray | None:
        """Edge y-coordinates (n_edge,) when provided at construction, else None."""
        return self._edge_y

    @property
    def has_face_coords(self) -> bool:
        """True when both face x and y coordinate arrays are available."""
        return self._face_x is not None and self._face_y is not None

    @property
    def has_edge_coords(self) -> bool:
        """True when both edge x and y coordinate arrays are available."""
        return self._edge_x is not None and self._edge_y is not None

    @property
    def n_node(self) -> int:
        """Number of nodes in the mesh."""
        return len(self._node_x)

    @property
    def n_face(self) -> int:
        """Number of faces in the mesh."""
        return self._face_node_connectivity.n_elements

    @property
    def n_edge(self) -> int:
        """Number of edges in the mesh. Returns 0 if edge connectivity is not available."""
        result = (
            self._edge_node_connectivity.n_elements
            if self._edge_node_connectivity is not None
            else 0
        )
        return result

    @property
    def bounds(self) -> Bbox:
        """Mesh bounding box as (xmin, ymin, xmax, ymax)."""
        result = (
            float(self._node_x.min()),
            float(self._node_y.min()),
            float(self._node_x.max()),
            float(self._node_y.max()),
        )
        return result

    @property
    def face_centroids(self) -> tuple[np.typing.NDArray, np.typing.NDArray]:
        """Face centroid coordinates (cx, cy).

        If face center coordinates were provided at construction, those are returned. Otherwise
        the latitude is the plain mean of each face's node latitudes, and the longitude is the
        mean too -- except that on a global mesh a face straddling the +/-pi (or +/-180) seam
        gets the circular mean of its node longitudes, so its centroid lands at the seam rather
        than at longitude 0 (see :meth:`_longitude_centroids`, #1591).
        """
        if self._cached_face_centroids is None:
            if self._face_x is not None and self._face_y is not None:
                self._cached_face_centroids = (self._face_x, self._face_y)
            else:
                fnc = self._face_node_connectivity
                masked = fnc.as_masked()
                valid_counts = fnc.nodes_per_element().astype(np.float64)

                padded_idx = np.where(masked.mask, 0, masked.data)
                all_x = self._node_x[padded_idx]
                all_y = self._node_y[padded_idx]
                safe_y = np.where(masked.mask, 0.0, all_y)

                # Latitude never wraps, so y is always the plain per-face mean. Longitude (x)
                # on a global geographic mesh wraps the antimeridian: a face whose nodes
                # straddle the +/-pi (or +/-180) seam must not have its centroid placed at 0 by
                # a naive mean -- that mis-sorts a dateline cell as a prime-meridian cell and
                # breaks crop / regrid / fill / interp / sample (#1591). See `_longitude_centroids`.
                cy = safe_y.sum(axis=1) / valid_counts
                cx = self._longitude_centroids(all_x, masked.mask, valid_counts)
                self._cached_face_centroids = (cx, cy)

        return self._cached_face_centroids

    def _longitude_centroids(
        self,
        all_x: np.typing.NDArray,
        mask: Any,
        valid_counts: np.typing.NDArray,
    ) -> np.typing.NDArray:
        """Per-face longitude centroid, antimeridian-aware for a global geographic mesh.

        A normal face gets the plain per-face mean of its node longitudes. A face whose node
        longitudes span more than half the coordinate period -- i.e. one straddling the
        +/-pi (radians) or +/-180 (degrees) seam -- gets the circular mean instead, so its
        centroid lands at the seam rather than at longitude 0.

        The period is inferred from the coordinate range with no CRS/units metadata (the
        reported mesh carries none): only a *global* mesh wraps, so the total node-longitude
        range must span nearly a whole period -- ``~2*pi`` (radians) or ``~360`` (degrees). A
        local or projected mesh (range well under a period, or far wider) keeps the plain mean.
        The per-face span test is the second guard -- a normal cell never spans half the period,
        so only the seam-straddling cells of a global mesh are wrapped (#1591).

        Args:
            all_x: ``(n_face, max_nodes)`` node longitudes gathered per face (padded entries
                hold a real node's value; ``mask`` marks them).
            mask: Boolean ``(n_face, max_nodes)`` padding mask (True where a slot is padding).
            valid_counts: ``(n_face,)`` count of real nodes per face.

        Returns:
            ``(n_face,)`` longitude centroids.
        """
        safe_x = np.where(mask, 0.0, all_x)
        plain = safe_x.sum(axis=1) / valid_counts

        node_x = self._node_x
        rng = float(node_x.max() - node_x.min()) if node_x.size else 0.0
        two_pi = 2.0 * np.pi
        # Only a *global* longitude mesh wraps: its node range spans nearly a whole period
        # (~2*pi radians or ~360 degrees). A local or projected mesh whose range merely falls
        # under 2*pi (e.g. a 0..4 unit mesh) is NOT wrapped -- that is the false positive the
        # per-face span test alone would hit. The 0.9 floor demands a near-full span.
        period = None
        for candidate in (two_pi, 360.0):
            if 0.9 * candidate <= rng <= candidate + 1e-6:
                period = candidate
                break

        result = plain  # projected / local mesh (or a global one with no seam cell)
        if period is not None:
            lon = np.ma.array(all_x, mask=mask)
            span = np.ma.filled(lon.max(axis=1) - lon.min(axis=1), 0.0)
            wrapping = np.asarray(span) > period / 2.0
            if wrapping.any():
                scale = two_pi / period
                ang = all_x * scale
                cos_sum = np.where(mask, 0.0, np.cos(ang)).sum(axis=1)
                sin_sum = np.where(mask, 0.0, np.sin(ang)).sum(axis=1)
                circular = np.arctan2(sin_sum, cos_sum) / scale
                result = np.where(wrapping, circular, plain)
        return cast("np.typing.NDArray", result)

    @property
    def face_areas(self) -> np.typing.NDArray:
        """Face areas computed using the shoelace formula.

        Returns a 1D array of length n_face with the area of each face.
        """
        if self._cached_face_areas is None:
            fnc = self._face_node_connectivity
            masked = fnc.as_masked()
            padded_idx = np.where(masked.mask, 0, masked.data)

            x = self._node_x[padded_idx]
            y = self._node_y[padded_idx]
            x[masked.mask] = 0.0
            y[masked.mask] = 0.0

            x_next = np.roll(x, -1, axis=1)
            y_next = np.roll(y, -1, axis=1)

            cross = x * y_next - x_next * y
            cross[masked.mask] = 0.0

            last_valid = fnc.nodes_per_element() - 1
            needs_fix = last_valid < fnc.max_nodes_per_element - 1
            fix_rows = np.nonzero(needs_fix)[0]
            fix_cols = last_valid[fix_rows]
            cross[fix_rows, fix_cols] = (
                x[fix_rows, fix_cols] * y[fix_rows, 0]
                - x[fix_rows, 0] * y[fix_rows, fix_cols]
            )

            self._cached_face_areas = np.abs(cross.sum(axis=1)) * 0.5

        return self._cached_face_areas

    @property
    def fan_triangles(self) -> np.typing.NDArray:
        """Fan triangulation as a pure numpy array (no matplotlib).

        Decomposes each mesh face into triangles using fan
        triangulation from the first vertex. A face with N valid
        nodes produces (N-2) triangles. Faces with fewer than 3
        valid nodes are silently skipped.

        The result is cached after the first access.

        Returns:
            np.ndarray: Integer array of shape `(n_triangles, 3)`
                where each row contains the three node indices of
                one triangle.

        Raises:
            ValueError: If no faces in the mesh have 3 or more
                valid nodes (i.e., no triangles can be formed).

        Examples:
            - Triangulate a simple 2-triangle mesh:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import Mesh2d, Connectivity
                >>> mesh = Mesh2d(
                ...     node_x=np.array([0.0, 1.0, 0.5, 1.5]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=Connectivity(
                ...         data=np.array([[0, 1, 2], [1, 3, 2]]),
                ...         fill_value=-1,
                ...         cf_role="face_node_connectivity",
                ...         original_start_index=0,
                ...     ),
                ... )
                >>> mesh.fan_triangles.shape
                (2, 3)
                >>> mesh.fan_triangles[0].tolist()
                [0, 1, 2]

                ```
            - A quad face produces 2 triangles via fan decomposition:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import Mesh2d, Connectivity
                >>> mesh = Mesh2d(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=Connectivity(
                ...         data=np.array([[0, 1, 2, 3]]),
                ...         fill_value=-1,
                ...         cf_role="face_node_connectivity",
                ...         original_start_index=0,
                ...     ),
                ... )
                >>> mesh.fan_triangles.shape
                (2, 3)

                ```

        See Also:
            Mesh2d.face_node_connectivity: The raw connectivity array
                that this property decomposes.
        """
        if self._cached_fan_triangles is None:
            self._cached_fan_triangles = self._compute_fan_triangles(
                self._face_node_connectivity
            )

        return self._cached_fan_triangles

    @staticmethod
    def _compute_fan_triangles(fnc: Connectivity) -> np.typing.NDArray:
        """Fan-triangulate every face: triangles ``[n0, nj, nj+1]`` for ``j`` in ``1..count-2``.

        Vectorized when all faces share a node count (the common all-triangle / all-quad case), laid
        out face-major to match the per-face fan; ragged meshes fall back to the per-face loop
        (ARC-59).
        """
        data = fnc.data
        if data.ndim == 2 and data.shape[1] >= 3:
            width = int(data.shape[1])
            if bool(np.all(fnc.nodes_per_element() == width)):
                # count == width means no fill columns, so every row fans cleanly.
                per_j = [data[:, [0, j, j + 1]] for j in range(1, width - 1)]
                stacked = np.stack(per_j, axis=1)  # (n_face, width - 2, 3)
                return stacked.reshape(-1, 3).astype(np.intp)
        triangles: list[list[int]] = []
        for i in range(fnc.n_elements):
            nodes = fnc.get_element(i)
            n = len(nodes)
            if n < 3:
                continue
            for j in range(1, n - 1):
                triangles.append([int(nodes[0]), int(nodes[j]), int(nodes[j + 1])])
        if not triangles:
            raise ValueError(
                "Cannot create triangulation: no faces with 3 or more nodes."
            )
        return np.array(triangles, dtype=np.intp)

    def get_face_nodes(self, face_idx: int) -> np.typing.NDArray:
        """Return valid node indices for a single face.

        Args:
            face_idx: Face index.

        Returns:
            1D array of node indices (excluding fill values).
        """
        result = self._face_node_connectivity.get_element(face_idx)
        return result

    def get_face_polygon(self, face_idx: int) -> np.typing.NDArray:
        """Return the coordinate array for a face's boundary.

        Args:
            face_idx: Face index.

        Returns:
            (N, 2) array of (x, y) coordinates for the face vertices.
        """
        nodes = self.get_face_nodes(face_idx)
        coords = np.column_stack([self._node_x[nodes], self._node_y[nodes]])
        return coords

    def get_edge_coords(
        self, edge_idx: int
    ) -> tuple[np.typing.NDArray, np.typing.NDArray]:
        """Return start and end coordinates for an edge.

        Args:
            edge_idx: Edge index.

        Returns:
            Tuple of (start_xy, end_xy) where each is a (2,) array.

        Raises:
            ValueError: If edge connectivity is not available.
        """
        if self._edge_node_connectivity is None:
            raise ValueError("Edge connectivity is not available.")
        nodes = self._edge_node_connectivity.get_element(edge_idx)
        start = np.array([self._node_x[nodes[0]], self._node_y[nodes[0]]])
        end = np.array([self._node_x[nodes[1]], self._node_y[nodes[1]]])
        return start, end

    @staticmethod
    def _uniform_face_edges(
        fnc: Connectivity,
    ) -> tuple[np.typing.NDArray, np.typing.NDArray, np.typing.NDArray] | None:
        """Return the undirected `(lo, hi, face_idx)` edge arrays for a uniform mesh, else `None`.

        When every face has the same node count (no fill columns) the cyclic edges of all faces are
        built vectorized in face-major, per-face-edge order (`np.roll` for the next node); a ragged /
        mixed-element mesh returns `None` so callers fall back to the per-face loop (ARC-59). `lo`/`hi`
        are the sorted node pair of each edge and `face_idx` is the (ascending) owning face.
        """
        data = fnc.data
        if data.ndim != 2 or data.shape[1] < 2:
            return None
        width = int(data.shape[1])
        if not bool(np.all(fnc.nodes_per_element() == width)):
            return None
        nxt = np.roll(data, -1, axis=1)
        lo = np.minimum(data, nxt).reshape(-1).astype(np.intp)
        hi = np.maximum(data, nxt).reshape(-1).astype(np.intp)
        face_idx = np.repeat(np.arange(data.shape[0], dtype=np.intp), width)
        return lo, hi, face_idx

    def build_edge_connectivity(self) -> None:
        """Derive edge_node_connectivity from face_node_connectivity.

        Deduplicates all face edges by sorted node pair (keeping first-seen order) and builds the
        edge-to-node connectivity array. Uniform meshes take a vectorized `np.unique` path; ragged
        meshes fall back to the per-face loop (ARC-59). Updates the internal
        edge_node_connectivity attribute.
        """
        fnc = self._face_node_connectivity
        uniform = self._uniform_face_edges(fnc)
        if uniform is not None:
            lo, hi, _ = uniform
            keys = np.stack([lo, hi], axis=1)
            unique_edges, first_seen = np.unique(keys, axis=0, return_index=True)
            edge_data = unique_edges[np.argsort(first_seen)].astype(np.intp)
        else:
            seen_edges: dict[tuple[int, int], int] = {}
            edges: list[tuple[int, int]] = []
            for i in range(self.n_face):
                nodes = fnc.get_element(i)
                n = len(nodes)
                for j in range(n):
                    n1 = int(nodes[j])
                    n2 = int(nodes[(j + 1) % n])
                    edge_key = (min(n1, n2), max(n1, n2))
                    if edge_key not in seen_edges:
                        seen_edges[edge_key] = len(edges)
                        edges.append(edge_key)
            edge_data = np.array(edges, dtype=np.intp)

        self._edge_node_connectivity = Connectivity(
            data=edge_data,
            fill_value=-1,
            cf_role="edge_node_connectivity",
            original_start_index=0,
        )

    def build_face_face_connectivity(self) -> None:
        """Derive face neighbors from shared edges.

        Two faces are neighbors if they share an edge (two nodes).
        Builds the face_face_connectivity array where each row
        contains the indices of neighboring faces, padded with -1.
        """
        edge_to_faces = self._build_edge_to_faces()
        neighbors = self._neighbours_from_edges(edge_to_faces)

        max_neighbors = max((len(n) for n in neighbors), default=0)
        if max_neighbors == 0:
            max_neighbors = 1

        ff_data = np.full((self.n_face, max_neighbors), -1, dtype=np.intp)
        for i, neigh in enumerate(neighbors):
            for j, f_idx in enumerate(neigh):
                ff_data[i, j] = f_idx

        self._face_face_connectivity = Connectivity(
            data=ff_data,
            fill_value=-1,
            cf_role="face_face_connectivity",
            original_start_index=0,
        )

    def neighbour_lists(self) -> list[list[int]]:
        """The per-node 1-ring: every node joined to each node by an edge.

        The same adjacency :func:`pyramids.netcdf.ugrid.graph.node_node_connectivity` returns,
        in the list-of-lists shape a per-node loop wants; it is this method's single source, so
        `ds.topology` and `ds.mesh` cannot answer one question two ways. That means the mesh's
        **own** edge table is honoured when the file declares one, including an edge no face
        implies -- its endpoints are neighbours here, as they are there. Otherwise edges are
        derived from the faces, where a polygon's diagonal is not an edge.

        Returns:
            list[list[int]]: One ascending list of neighbour node indices per node, length
            `n_node`. A node belonging to no face gets an empty list, and no node appears in
            its own ring.

        Examples:
            - The two-triangle quad: node 0 spans the shared diagonal, node 1 does not.

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ... ).mesh
                >>> mesh.neighbour_lists()[0]
                [1, 2, 3]
                >>> mesh.neighbour_lists()[1]
                [0, 2]

                ```
        """
        # Imported in-function to break the mesh <-> graph cycle: `graph` imports `Mesh2d`
        # from this module, so a module-level import back would not resolve.
        from pyramids.netcdf.ugrid import graph as _graph

        adjacency = _graph.node_node_connectivity(self)
        return [
            sorted(int(node) for node in adjacency.get_element(index))
            for index in range(self.n_node)
        ]

    def boundary_vertex_mask(self) -> np.ndarray:
        """Which nodes lie on the mesh boundary.

        A node is on the boundary when it is an endpoint of an edge
        :func:`pyramids.netcdf.ugrid.graph.exterior_edges` reports -- one with a face on only
        one side. That function is this method's single source, so the boundary reads the same
        through `ds.topology` and `ds.mesh`; in particular a **dangling** edge, one the file
        declares that no face implies, bounds no face and so puts its endpoints on the
        boundary here too. :meth:`laplacian_smooth` uses the mask to pin the outline while the
        interior relaxes.

        Returns:
            np.ndarray: Boolean array of shape `(n_node,)`, `True` where the node is on the
            boundary.

        Examples:
            - Every node of a two-triangle quad is on its boundary; fanning a square from a
              centre node leaves that centre interior.

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> fan = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 2.0, 2.0, 0.0, 1.0]),
                ...     node_y=np.array([0.0, 0.0, 2.0, 2.0, 1.0]),
                ...     face_node_connectivity=np.array(
                ...         [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
                ...     ),
                ... ).mesh
                >>> fan.boundary_vertex_mask().tolist()
                [True, True, True, True, False]

                ```
        """
        # Imported in-function to break the mesh <-> graph cycle (see `neighbour_lists`).
        from pyramids.netcdf.ugrid import graph as _graph

        # ONE `_edge_tables` build. Calling `exterior_edges` as well derived the same tables a
        # second time, and `laplacian_smooth` then paid for both on every call -- measured at
        # 0.49 s vs 0.22 s on a 20 000-face mesh with `hold_boundary` on versus off. The two
        # lines below are `exterior_edges`' own rule, and
        # `test_the_boundary_matches_exterior_edges_on_a_dangling_edge` asserts the two still
        # agree, so this cannot drift from it unnoticed.
        edge_node, edge_face, _ = _graph._edge_tables(self)
        exterior = np.any(edge_face == -1, axis=1) & _graph._real_edges(edge_node)
        mask = np.zeros(self.n_node, dtype=bool)
        endpoints = edge_node[exterior].reshape(-1)
        mask[endpoints[endpoints >= 0]] = True
        return mask

    def aspect_ratios(self) -> np.ndarray:
        """Per-face triangle quality, `circumradius / (2 * inradius)`.

        An equilateral triangle scores `1.0`, the optimum; a worse-shaped triangle scores
        above it, and a degenerate one (three collinear nodes, so no enclosed area) scores
        `inf` rather than raising.

        The measure is defined for triangles only, so a mesh carrying a face with any other
        node count is refused by name rather than scored by a formula that does not apply to
        it. :attr:`fan_triangles` gives such a mesh's fan decomposition as an
        `(n_triangles, 3)` index array -- it is a property, and it returns indices rather than
        a mesh, so build a `Mesh2d` from it and the same nodes, then score that.

        Returns:
            np.ndarray: Float64 array of shape `(n_face,)`.

        Raises:
            ValueError: If any face does not have exactly three nodes.

        Examples:
            - The 3-4-5 right triangle has circumradius 2.5 and inradius 1.0.

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 3.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 4.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2]]),
                ... ).mesh
                >>> float(mesh.aspect_ratios()[0])
                1.25

                ```
        """
        node_x = np.asarray(self.node_x, dtype="float64")
        node_y = np.asarray(self.node_y, dtype="float64")
        ratios = np.empty(self.n_face, dtype="float64")
        for face in range(self.n_face):
            nodes = self._face_node_connectivity.get_element(face)
            if len(nodes) != 3:
                raise ValueError(
                    f"aspect_ratios: face {face} has {len(nodes)} nodes, but the measure "
                    f"`circumradius / (2 * inradius)` is defined for triangles only. Build a "
                    f"triangular mesh from this one's fan decomposition first -- "
                    f"`Mesh2d(node_x=m.node_x, node_y=m.node_y, "
                    f"face_node_connectivity=m.fan_triangles)` -- and score that."
                )
            first, second, third = (int(n) for n in nodes)
            ax, ay = node_x[first], node_y[first]
            bx, by = node_x[second], node_y[second]
            cx, cy = node_x[third], node_y[third]
            side_a = float(np.hypot(bx - cx, by - cy))
            side_b = float(np.hypot(ax - cx, ay - cy))
            side_c = float(np.hypot(ax - bx, ay - by))
            semiperimeter = (side_a + side_b + side_c) / 2.0
            # Twice the signed area via the cross product. A coordinate is known to about one
            # part in 1e16, so an area below that share of the longest side is rounding alone:
            # in projected coordinates three nodes on a line rarely give exactly 0.
            area = abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) / 2.0
            reach = max(abs(float(value)) for value in (ax, ay, bx, by, cx, cy))
            rounding = 4.0 * np.finfo("float64").eps * reach
            if area <= rounding * max(side_a, side_b, side_c):
                ratios[face] = np.inf
                continue
            inradius = area / semiperimeter
            circumradius = (side_a * side_b * side_c) / (4.0 * area)
            ratios[face] = circumradius / (2.0 * inradius)
        return ratios

    def laplacian_smooth(
        self,
        n_iterations: int = 10,
        relaxation: float = 0.5,
        hold_boundary: bool = True,
    ) -> Mesh2d:
        """Relax node positions toward their 1-ring centroids (Persson & Strang 2004).

        Each pass moves every node a `relaxation` fraction of the way to the mean position
        of its :meth:`neighbour_lists` ring::

            node_new = node + relaxation * (centroid(ring) - node)

        On a global geographic mesh the longitude centroid is taken circularly, through the
        same reducer :attr:`face_centroids` uses, so a ring straddling the +/-180 seam relaxes
        along the seam instead of being dragged toward longitude 0 (#1591).

        Only the `x`/`y` positions move. `Mesh2d` holds no vertical coordinate, so there is
        no elevation here to flatten -- which is the hazard the reference implementation this
        ports from warns about, since it smooths every coordinate column it is given. No node,
        edge or face is added, removed or renumbered: this improves element shape, it does not
        remesh.

        Args:
            n_iterations: How many relaxation passes to run.
            relaxation: Step size in `[0, 1]`. `1.0` snaps each node onto its ring centroid
                every pass; smaller values approach it gradually and avoid oscillation.
            hold_boundary: Keep the boundary nodes (:meth:`boundary_vertex_mask`) fixed, so
                the outline is preserved. Set `False` only on a closed mesh, or the outline
                will contract.

        Returns:
            Mesh2d: A new mesh with relaxed node positions and the same faces. The receiver is
            not modified, and the result shares no array with it.

            Every connectivity table is carried over as a detached copy: smoothing renumbers
            nothing, so `face_edge`, `face_face` and `edge_face` still index what they did.
            Stored **edge** centres are recomputed as the midpoints of their moved nodes --
            the definition the readers write -- because nothing in this package rebuilds them,
            so dropping them would make `fill` and `interpolation` raise "Edge coordinates are
            not available on the mesh.". Stored **face** centres are dropped instead, since
            :attr:`face_centroids` recomputes those from the moved nodes on demand.

        Raises:
            ValueError: If `relaxation` is outside `[0, 1]`.

        Examples:
            - A centre node displaced to `x=1.5` relaxes half-way toward its corners' mean
              of `x=1.0`, while the corners stay pinned.

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 2.0, 2.0, 0.0, 1.5]),
                ...     node_y=np.array([0.0, 0.0, 2.0, 2.0, 1.0]),
                ...     face_node_connectivity=np.array(
                ...         [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
                ...     ),
                ... ).mesh
                >>> float(mesh.laplacian_smooth(n_iterations=1).node_x[4])
                1.25

                ```
        """
        # Imported in-function to break the mesh <-> graph cycle (see `neighbour_lists`).
        from pyramids.netcdf.ugrid import graph as _graph

        if not 0.0 <= relaxation <= 1.0:
            raise ValueError(f"relaxation must be in [0, 1]; got {relaxation}")
        positions = np.stack(
            [
                np.asarray(self.node_x, dtype="float64"),
                np.asarray(self.node_y, dtype="float64"),
            ],
            axis=1,
        )
        # Vectorized over nodes, like this file's other kernels (`face_areas`,
        # `face_centroids`): the 1-ring comes back as a `-1`-padded ragged table, so one gather
        # per pass replaces a per-node Python loop. Measured on a 79k-face mesh, 10 passes went
        # from 5.3 s to well under a second.
        masked_rings = _graph.node_node_connectivity(self).as_masked()
        ring_padding = np.ma.getmaskarray(masked_rings)
        ring_index = np.where(ring_padding, 0, np.ma.getdata(masked_rings))
        ring_sizes = (~ring_padding).sum(axis=1)
        movable = ring_sizes > 0
        if hold_boundary:
            movable &= ~self.boundary_vertex_mask()
        # `ring_sizes` divides the gathered sum, so an empty ring would divide by zero and
        # leave `nan` coordinates; those nodes are excluded from `movable` and their divisor is
        # forced to 1 so the (discarded) quotient stays finite.
        divisor = np.where(ring_sizes > 0, ring_sizes, 1).astype("float64")
        for _ in range(n_iterations):
            gathered = positions[ring_index]
            # The LONGITUDE centroid goes through the same antimeridian-aware reducer the face
            # centroids use (#1591): a plain mean over a ring straddling the +/-180 seam lands
            # at longitude 0, so a seam node was measured relaxing from 180 toward 90. Latitude
            # cannot wrap, so it keeps the plain mean.
            centroid_x = self._longitude_centroids(
                gathered[:, :, 0], ring_padding, divisor
            )
            gathered_y = gathered[:, :, 1].copy()
            gathered_y[ring_padding] = 0.0
            centroid_y = gathered_y.sum(axis=1) / divisor
            centroids = np.stack([centroid_x, centroid_y], axis=1)
            positions = np.where(
                movable[:, None],
                positions + relaxation * (centroids - positions),
                positions,
            )
        # DETACHED copies: handing the receiver's own `Connectivity` objects to the new mesh
        # made the two share one array, so a write through the result reached the input --
        # measured, face 0 going to [99, 1, 4] on the receiver. `graph.permute_faces` copies
        # for the same reason. Face/edge-indexed tables are kept because a node move renumbers
        # neither; face centres are left out because `face_centroids` recomputes them.
        node_x = positions[:, 0]
        node_y = positions[:, 1]
        edge_x: np.ndarray | None = None
        edge_y: np.ndarray | None = None
        if self.has_edge_coords:
            # Recomputed, not carried and not dropped. The stored centres summarised the nodes
            # BEFORE the move so they cannot be reused, and nothing in this package rebuilds
            # them -- `fill._element_coords` and `interpolation` raise "Edge coordinates are
            # not available on the mesh." when they are missing. A midpoint is the definition
            # the readers write, verified against a mesh's own declared centres.
            #
            # Indexed by the table the RESULT carries, which is the declared one when there is
            # one. `_edge_tables` appends every face-implied edge a file left out, so reading
            # it here gave a partial edge list 8 centres for its 4 edges and broke the
            # edge-located `fill` call this recompute exists to keep working.
            if self._edge_node_connectivity is not None:
                edge_node = np.ma.getdata(self._edge_node_connectivity.as_masked())
            else:
                edge_node, _, _ = _graph._edge_tables(self)
            edge_x = node_x[edge_node].mean(axis=1)
            edge_y = node_y[edge_node].mean(axis=1)
        return Mesh2d(
            node_x=node_x,
            node_y=node_y,
            face_node_connectivity=cast(
                "Connectivity",
                _graph._copied_connectivity(self._face_node_connectivity),
            ),
            edge_node_connectivity=_graph._copied_connectivity(
                self._edge_node_connectivity
            ),
            face_edge_connectivity=_graph._copied_connectivity(
                self._face_edge_connectivity
            ),
            face_face_connectivity=_graph._copied_connectivity(
                self._face_face_connectivity
            ),
            edge_face_connectivity=_graph._copied_connectivity(
                self._edge_face_connectivity
            ),
            edge_x=edge_x,
            edge_y=edge_y,
            crs=self.crs,
        )

    def _build_edge_to_faces(self) -> dict[tuple[int, int], list[int]]:
        """Map each undirected edge to the faces incident to it.

        Returns:
            Dict keyed by a sorted `(node_a, node_b)` edge, mapping to the
            list of face indices that contain that edge.
        """
        fnc = self._face_node_connectivity
        uniform = self._uniform_face_edges(fnc)
        if uniform is not None:
            lo, hi, face_idx = uniform
            keys = np.stack([lo, hi], axis=1)
            unique_edges, inverse = np.unique(keys, axis=0, return_inverse=True)
            inverse = inverse.reshape(-1)
            # Group the (ascending) face indices by edge: a stable sort on the edge id keeps each
            # group's faces in ascending order, matching the per-face loop.
            order = np.argsort(inverse, kind="stable")
            grouped_inverse = inverse[order]
            grouped_faces = face_idx[order]
            starts = np.searchsorted(
                grouped_inverse, np.arange(len(unique_edges)), side="left"
            )
            ends = np.searchsorted(
                grouped_inverse, np.arange(len(unique_edges)), side="right"
            )
            return {
                (int(unique_edges[k, 0]), int(unique_edges[k, 1])): grouped_faces[
                    starts[k] : ends[k]
                ].tolist()
                for k in range(len(unique_edges))
            }

        edge_to_faces: dict[tuple[int, int], list[int]] = {}
        for i in range(self.n_face):
            nodes = fnc.get_element(i)
            n = len(nodes)
            for j in range(n):
                n1 = int(nodes[j])
                n2 = int(nodes[(j + 1) % n])
                edge_key = (min(n1, n2), max(n1, n2))
                edge_to_faces.setdefault(edge_key, []).append(i)
        return edge_to_faces

    def _neighbours_from_edges(
        self, edge_to_faces: dict[tuple[int, int], list[int]]
    ) -> list[list[int]]:
        """Build the per-face neighbour adjacency list from shared edges.

        Two faces are neighbours when they share an edge — an edge incident
        to exactly two faces.

        Args:
            edge_to_faces: Edge → incident-face-indices map.

        Returns:
            For each face index, the list of neighbouring face indices.
        """
        neighbors: list[list[int]] = [[] for _ in range(self.n_face)]
        for faces_list in edge_to_faces.values():
            if len(faces_list) == 2:
                f1, f2 = faces_list
                if f2 not in neighbors[f1]:
                    neighbors[f1].append(f2)
                if f1 not in neighbors[f2]:
                    neighbors[f2].append(f1)
        return neighbors

    @classmethod
    def _from_gdal_group(
        cls,
        rg: gdal.Group,
        topo_info: MeshTopologyInfo,
    ) -> Mesh2d:
        """Build Mesh2d from a GDAL root group and parsed topology info.

        Reads node coordinates, connectivity arrays, and optional
        face/edge center coordinates from the GDAL group using the
        variable names specified in the MeshTopologyInfo.

        Args:
            rg: GDAL root group from a multidimensional NetCDF file.
            topo_info: Parsed UGRID topology metadata.

        Returns:
            Mesh2d instance with all available mesh components.

        Raises:
            ValueError: If required node coordinate arrays cannot be read.
        """
        node_x = cls._read_coord_array(rg, topo_info.node_x_var)
        node_y = cls._read_coord_array(rg, topo_info.node_y_var)
        if node_x is None or node_y is None:
            raise ValueError(
                f"Cannot read node coordinate arrays: "
                f"{topo_info.node_x_var}, {topo_info.node_y_var}"
            )

        face_node_conn = cls._read_connectivity(
            rg, topo_info.face_node_var, "face_node_connectivity"
        )
        edge_node_conn = cls._read_connectivity(
            rg, topo_info.edge_node_var, "edge_node_connectivity"
        )
        face_edge_conn = cls._read_connectivity(
            rg, topo_info.face_edge_var, "face_edge_connectivity"
        )
        face_face_conn = cls._read_connectivity(
            rg, topo_info.face_face_var, "face_face_connectivity"
        )
        edge_face_conn = cls._read_connectivity(
            rg, topo_info.edge_face_var, "edge_face_connectivity"
        )

        face_x = cls._read_coord_array(rg, topo_info.face_x_var)
        face_y = cls._read_coord_array(rg, topo_info.face_y_var)
        edge_x = cls._read_coord_array(rg, topo_info.edge_x_var)
        edge_y = cls._read_coord_array(rg, topo_info.edge_y_var)

        crs = None
        if topo_info.crs_wkt:
            try:
                crs = PyProjCRS.from_wkt(topo_info.crs_wkt)
            except Exception:
                crs = None

        if face_node_conn is None:
            raise ValueError(
                f"Cannot read face_node_connectivity for mesh '{topo_info.mesh_name}'."
            )

        result = cls(
            node_x=node_x,
            node_y=node_y,
            face_node_connectivity=face_node_conn,
            edge_node_connectivity=edge_node_conn,
            face_edge_connectivity=face_edge_conn,
            face_face_connectivity=face_face_conn,
            edge_face_connectivity=edge_face_conn,
            face_x=face_x,
            face_y=face_y,
            edge_x=edge_x,
            edge_y=edge_y,
            crs=crs,
        )
        return result

    @staticmethod
    def _read_connectivity(
        rg: gdal.Group, var_name: str | None, role: str
    ) -> Connectivity | None:
        """Read an optional UGRID connectivity array from a GDAL group.

        Returns ``None`` when the variable name is empty or the array cannot be
        opened, otherwise a :class:`Connectivity` tagged with ``role``.
        """
        conn = None
        if var_name:
            arr = rg.OpenMDArray(var_name)
            if arr is not None:
                conn = Connectivity._from_gdal_array(arr, role)
        return conn

    @staticmethod
    def _read_coord_array(rg: gdal.Group, var_name: str | None) -> np.ndarray | None:
        """Read a coordinate array from a GDAL group, as ``float64`` in physical units.

        Returns ``None`` when the variable name is empty or the array cannot be
        opened or read.
        """
        arr = rg.OpenMDArray(var_name) if var_name else None
        values = None if arr is None else read_unpacked(arr)
        return None if values is None else values.astype(np.float64)
