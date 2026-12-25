"""Spatial indexing, point-in-face queries, mesh clipping, and CRS assignment.

Provides MeshSpatialIndex for KD-tree and STRtree based spatial
queries, point-in-face location, mesh clipping by polygon,
bounding box subsetting, and CRS declaration for meshes.

Depends on:
    - mesh.py: Mesh2d
    - connectivity.py: Connectivity
    - models.py: MeshVariable
    - pyramids.base.crs: sr_from_epsg
    - pyproj: CRS
    - scipy.spatial: cKDTree (optional, imported inline)
    - shapely: STRtree, Polygon (already a pyramids dependency)
"""

from __future__ import annotations

import warnings
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import shapely
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.ops import unary_union

from pyramids.base._bbox import transform as transform_bbox
from pyramids.base.crs import sr_from_epsg
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.graph import _face_polygons
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.models import _KEEP_ACTIVE, MeshVariable

if TYPE_CHECKING:
    from pyramids.netcdf.ugrid.mesh1d import Mesh1d


#: `(west, south, east, north)`.
Box = tuple[float, float, float, float]


class MeshSpatialIndex:
    """Lazy-built spatial index for mesh elements.

    Uses scipy.spatial.cKDTree for nearest-neighbor queries and
    shapely.STRtree for point-in-polygon queries. Both indexes
    are built on demand and cached.

    Attributes:
        _mesh: Reference to the Mesh2d topology.
        _node_tree: KD-tree on node coordinates (lazy).
        _face_centroid_tree: KD-tree on face centroids (lazy).
        _face_rtree: R-tree on face polygons (lazy).
        _face_polygons: List of Shapely polygons (lazy).
    """

    def __init__(self, mesh: Mesh2d):
        self._mesh = mesh
        self._node_tree: Any = None
        self._face_centroid_tree: Any = None
        self._face_rtree: Any = None
        self._face_polygons: list[Any] | None = None

    @property
    def node_tree(self) -> Any:
        """KD-tree on node coordinates. Lazy-built on first access."""
        if self._node_tree is None:
            self._node_tree = cKDTree(
                np.column_stack([self._mesh.node_x, self._mesh.node_y])
            )
        return self._node_tree

    @property
    def face_centroid_tree(self) -> Any:
        """KD-tree on face centroids. Lazy-built on first access."""
        if self._face_centroid_tree is None:
            cx, cy = self._mesh.face_centroids
            self._face_centroid_tree = cKDTree(np.column_stack([cx, cy]))
        return self._face_centroid_tree

    @property
    def face_rtree(self) -> Any:
        """Shapely STRtree on face polygons. Lazy-built on first access."""
        if self._face_rtree is None:
            self._face_rtree = STRtree(self.face_polygons)
        return self._face_rtree

    @property
    def face_polygons(self) -> list[Any]:
        """List of Shapely Polygon objects for all faces."""
        if self._face_polygons is None:
            self._face_polygons = self._build_face_polygons()
        return self._face_polygons

    @property
    def face_tree(self) -> Any:
        """Deprecated alias for :attr:`face_centroid_tree`.

        Deprecated: Renamed to ``face_centroid_tree`` (it is a KD-tree on face centroids).

        Returns:
            Any: The face-centroid KD-tree.
        """
        warnings.warn(
            "MeshSpatialIndex.face_tree is deprecated; use face_centroid_tree.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.face_centroid_tree

    @property
    def face_strtree(self) -> Any:
        """Deprecated alias for :attr:`face_rtree`.

        Deprecated: Renamed to ``face_rtree`` (it drops shapely's ``STRtree`` type name).

        Returns:
            Any: The face-polygon R-tree.
        """
        warnings.warn(
            "MeshSpatialIndex.face_strtree is deprecated; use face_rtree.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.face_rtree

    def _build_face_polygons(self) -> list[Any]:
        """One shapely polygon per face, in face order."""
        return list(_face_polygons(self._mesh))

    def locate_nearest_node(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
        k: int = 1,
    ) -> np.typing.NDArray:
        """Find k nearest nodes to query point(s).

        Args:
            x: Query x-coordinate(s) (scalar or array).
            y: Query y-coordinate(s) (scalar or array).
            k: Number of nearest neighbors to find.

        Returns:
            Array of node indices. Shape: (k,) for scalar input,
            (n_queries, k) for array input.
        """
        points = np.column_stack([np.atleast_1d(x), np.atleast_1d(y)])
        _, indices = self.node_tree.query(points, k=k)
        result = np.asarray(indices)
        return result

    def locate_nearest_face(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
        k: int = 1,
    ) -> np.typing.NDArray:
        """Find k nearest face centroids to query point(s).

        Args:
            x: Query x-coordinate(s) (scalar or array).
            y: Query y-coordinate(s) (scalar or array).
            k: Number of nearest neighbors to find.

        Returns:
            Array of face indices. Shape: (k,) for scalar input,
            (n_queries, k) for array input.
        """
        points = np.column_stack([np.atleast_1d(x), np.atleast_1d(y)])
        _, indices = self.face_centroid_tree.query(points, k=k)
        result = np.asarray(indices)
        return result

    def locate_nodes_in_bounds(
        self,
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
    ) -> np.typing.NDArray:
        """Find all nodes within a bounding box.

        Args:
            xmin: Minimum x-coordinate.
            ymin: Minimum y-coordinate.
            xmax: Maximum x-coordinate.
            ymax: Maximum y-coordinate.

        Returns:
            Array of node indices within the bounding box.
        """
        mask = (
            (self._mesh.node_x >= xmin)
            & (self._mesh.node_x <= xmax)
            & (self._mesh.node_y >= ymin)
            & (self._mesh.node_y <= ymax)
        )
        result = np.nonzero(mask)[0]
        return result

    def locate_faces_in_bounds(
        self,
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
    ) -> np.typing.NDArray:
        """Find all faces whose centroids fall within a bounding box.

        Args:
            xmin: Minimum x-coordinate.
            ymin: Minimum y-coordinate.
            xmax: Maximum x-coordinate.
            ymax: Maximum y-coordinate.

        Returns:
            Array of face indices within the bounding box.
        """
        cx, cy = self._mesh.face_centroids
        mask = (cx >= xmin) & (cx <= xmax) & (cy >= ymin) & (cy <= ymax)
        result = np.nonzero(mask)[0]
        return result

    def locate_faces(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> np.typing.NDArray:
        """Find which face contains each query point.

        Uses Shapely STRtree for exact containment testing.
        Returns -1 for points outside all faces.

        Args:
            x: Query x-coordinates (array).
            y: Query y-coordinates (array).

        Returns:
            Array of face indices, -1 for points outside mesh.
        """
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        result = np.full(len(x), -1, dtype=np.intp)

        points = shapely.points(x, y)
        strtree = self.face_rtree
        # `intersects`, not `within`: `within` excludes the polygon boundary, so a point sitting
        # exactly on a face edge -- an interior edge shared by two faces, or one of the mesh's own
        # nodes -- matched no face at all and was reported as outside the mesh. A boundary point
        # matches every face that meets there; the lowest index wins so the answer is stable
        # rather than dependent on tree order.
        input_idx, tree_idx = strtree.query(points, predicate="intersects")

        for pt_i, face_i in zip(input_idx, tree_idx):
            if result[pt_i] == -1 or face_i < result[pt_i]:
                result[pt_i] = face_i

        return result


def clip_mesh(
    dataset: Any,
    mask: Any,
    touch: bool = True,
) -> tuple[Mesh2d, dict[str, MeshVariable]]:
    """Clip a UGRID dataset to a polygon mask.

    Selects faces that intersect (touch=True) or are fully contained
    within (touch=False) the mask polygon. Renumbers nodes and edges
    to produce a compact, self-consistent mesh.

    Args:
        dataset: Source MeshDataset.
        mask: Polygon mask (GeoDataFrame, FeatureCollection, or Shapely geometry).
        touch: If True, include faces that touch the mask boundary.
            If False, only include faces fully inside.

    Returns:
        tuple: ``(mesh, data_variables)`` for the clipped faces — wrap with
        ``mesh.spatial.crop(mask)``, the only public entry point since 0.90.0.
    """
    mesh = dataset.mesh

    if hasattr(mask, "_gdf"):
        mask_geom = unary_union(mask._gdf.geometry)
    elif hasattr(mask, "geometry"):
        mask_geom = unary_union(mask.geometry)
    else:
        mask_geom = mask

    spatial_idx = MeshSpatialIndex(mesh)
    # Reuse the index's lazily-built face STRtree instead of constructing a second one
    # over the same polygons.
    tree = spatial_idx.face_rtree

    predicate = "intersects" if touch else "contains"
    candidates = tree.query(mask_geom, predicate=predicate)

    selected_faces = sorted(int(c) for c in candidates)

    result = _subset_mesh_by_face_indices(dataset, selected_faces)
    return result


def subset_by_bounds(
    dataset: Any,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> tuple[Mesh2d, dict[str, MeshVariable]]:
    """Subset mesh to faces whose centroids fall within a bounding box.

    Faster than clip_mesh because it only checks face centroids
    against the box without building Shapely polygons or doing
    intersection tests. Uses vectorized numpy comparisons.

    Args:
        dataset: Source MeshDataset.
        xmin: Minimum x-coordinate.
        ymin: Minimum y-coordinate.
        xmax: Maximum x-coordinate.
        ymax: Maximum y-coordinate.

    Returns:
        tuple: ``(mesh, data_variables)`` for the faces whose centroids fall in the box —
        wrap with ``mesh.spatial.crop(bbox=...)``, the public entry point
        (the ``subset_by_bounds`` accessor was removed in that break).
    """
    boxes = [(xmin, ymin, xmax, ymax)]
    return _subset_mesh_by_face_indices(dataset, _faces_in_boxes(dataset.mesh, boxes))


def crop_to_box(
    dataset: Any, bbox: Box, source: CRS | None = None, densify: int = 21
) -> tuple[Mesh2d, dict[str, MeshVariable]]:
    """Subset a mesh to the faces whose centres are in a box.

    Args:
        dataset: Source MeshDataset.
        bbox: `(west, south, east, north)`, already checked by :func:`checked_box`.
        source: The CRS of `bbox`, or `None` for the mesh's own.
        densify: Points per box edge used when reprojecting.

    Returns:
        tuple: `(mesh, data_variables)` for the faces in the box.

    Raises:
        ValueError: The box crosses the 180 line and the mesh does not reach it, or it has an
            infinite side that cannot be reprojected.
    """
    mesh, native = dataset.mesh, dataset.crs
    globe = native is not None and native.is_geographic
    frame = native if source is None else source
    if bbox[0] > bbox[2] and mesh.n_face:
        _require_the_180_line(mesh, bbox, native, frame)
    if source is None or native is None:
        in_degrees = globe and bool(np.isfinite([bbox[0], bbox[2]]).all())
        boxes = _within_one_turn(bbox) if in_degrees else [bbox]
    else:
        boxes = _moved_box(bbox, source, native, densify)
    return _subset_mesh_by_face_indices(
        dataset, _faces_in_boxes(mesh, boxes, turns=globe)
    )


def _moved_box(bbox: Box, source: CRS, native: CRS, densify: int) -> list[Box]:
    """The boxes in the mesh CRS that cover one given in another.

    In degrees a box is cut at the 180 line on both sides of the move. Before it, as a box across
    the line can come back as the rest of the globe, which happens between some datums. After it,
    as a box in metres, or one that ends at 180 in another datum, can come out across the line.
    """
    west, south, east, north = bbox
    if source.is_geographic:
        south, north = max(south, -90.0), min(north, 90.0)
    if not np.isfinite([west, south, east, north]).all():
        raise ValueError(
            f"bbox {bbox} has an infinite side, which has no place in the mesh CRS. Give it an "
            "edge, or give the box in the mesh CRS."
        )
    box = (west, south, east, north)
    parts = _within_one_turn(box) if source.is_geographic else [box]
    moved = [transform_bbox(part, source, native, densify) for part in parts]
    if native.is_geographic:
        moved = [piece for part in moved for piece in _within_one_turn(part)]
    return moved


def _within_one_turn(bbox: Box) -> list[Box]:
    """A box in degrees as boxes between -180 and 180, cut at the 180 line.

    One wider than half the globe is cut at 0 as well: moved to another datum in one piece, its
    two ends could change places.
    """
    west, south, east, north = bbox
    turns = 360.0 * np.floor((west + 180.0) / 360.0)
    west, east = west - turns, east - turns
    if west > east:
        east += 360.0
    east = min(east, west + 360.0)
    lines = (0.0, 180.0, 360.0) if east - west > 180.0 else (180.0,)
    edges = [west, *(line for line in lines if west < line < east), east]
    return [
        (start - 360.0, south, stop - 360.0, north)
        if start >= 180.0
        else (start, south, stop, north)
        for start, stop in pairwise(edges)
    ]


def _require_the_180_line(
    mesh: Mesh2d, bbox: Box, native: CRS | None, frame: CRS | None
) -> None:
    """Refuse a box across the 180 line on a mesh that ends before it.

    `west > east` on such a mesh is more likely a transposed box, which would otherwise keep all
    but the part it names. A mesh reaches the line when it ends within a face of it, in the CRS
    of the box.
    """
    x = np.asarray(mesh.node_x, dtype=float)
    if frame != native:
        x, _ = Transformer.from_crs(native, frame, always_xy=True).transform(
            x, np.asarray(mesh.node_y, dtype=float)
        )
    corners = mesh.face_node_connectivity.as_masked()
    longitude = np.ma.masked_array(
        x[corners.filled(0)], mask=np.ma.getmaskarray(corners)
    )
    # The median, since a face across the line can look as wide as the globe.
    spans = np.ma.max(longitude, axis=1) - np.ma.min(longitude, axis=1)
    width = float(np.median(np.asarray(spans)))
    first, last = float(x.min()), float(x.max())
    if not any(first - width <= line <= last + width for line in (-180.0, 180.0)):
        raise ValueError(
            f"bbox has west={bbox[0]} > east={bbox[2]}, which crosses the 180 line, but the "
            f"mesh runs from {first:g} to {last:g} and does not reach it. The bbox may be "
            "transposed."
        )


def checked_box(bbox: Any, *, wraps: bool) -> Box:
    """A `(west, south, east, north)` box as four floats, refused when it cannot be one.

    Args:
        bbox: The box as the caller gave it. A side may be infinite, to leave it open.
        wraps: Whether its CRS is geographic, where `west > east` crosses the 180 line.

    Returns:
        tuple: The four edges.

    Raises:
        ValueError: `bbox` does not hold four numbers, holds a `NaN`, or has no width or height.
    """
    if len(bbox) != 4:
        raise ValueError(
            "bbox must be a 4-tuple of (west, south, east, north), "
            f"got {len(bbox)} value(s)"
        )
    west, south, east, north = (float(edge) for edge in bbox)
    if np.isnan([west, south, east, north]).any():
        raise ValueError(f"bbox coordinates must not be NaN; got {tuple(bbox)!r}")
    if west == east or (west > east and not wraps):
        raise ValueError(f"bbox must satisfy west < east; got west={west}, east={east}")
    if south >= north:
        raise ValueError(
            f"bbox must satisfy south < north; got south={south}, north={north}"
        )
    return west, south, east, north


def _faces_in_boxes(
    mesh: Mesh2d, boxes: list[Box], *, turns: bool = False
) -> list[int]:
    """The faces whose centres are in any of the boxes.

    With `turns` the x is a longitude, and a face a whole turn away from a box is in it as well:
    190 and -170 are one place.
    """
    x, y = mesh.face_centroids
    inside = np.zeros(mesh.n_face, dtype=bool)
    for west, south, east, north in boxes:
        whole = turns and np.isfinite(west) and np.isfinite(east)
        in_x = np.zeros(mesh.n_face, dtype=bool)
        for turn in (0.0, 360.0, -360.0) if whole else (0.0,):
            in_x |= (x + turn >= west) & (x + turn <= east)
        inside |= in_x & (y >= south) & (y <= north)
    return np.flatnonzero(inside).tolist()


def subset_mesh_by_faces(
    dataset: Any,
    selected_faces: list[int],
) -> tuple[Mesh2d, dict[str, MeshVariable]]:
    """Public alias of :func:`_subset_mesh_by_face_indices` for index-based face selection.

    ``clip_mesh`` / ``subset_by_bounds`` resolve a *geometry* to face indices and then call the
    private helper. Element-axis ``isel`` / ``sel`` already hold the indices, so they need the
    same renumbering machinery without a geometry step — this is that entry point.

    Args:
        dataset: Source MeshDataset (read-only).
        selected_faces: Face indices to keep, in the order they should appear.

    Returns:
        tuple: ``(mesh, data_variables)`` for the selected faces.
    """
    return _subset_mesh_by_face_indices(dataset, selected_faces)


def _subset_mesh_by_face_indices(
    dataset: Any,
    selected_faces: list[int],
) -> tuple[Mesh2d, dict[str, MeshVariable]]:
    """Subset a mesh to a list of face indices, returning the rebuilt parts.

    Handles node renumbering, edge filtering, coordinate subsetting, and data variable
    slicing. Shared by :func:`clip_mesh` and :func:`subset_by_bounds`. Returns the rebuilt
    ``(mesh, data_variables)`` rather than a ``MeshDataset`` so this module stays
    independent of ``ugrid.dataset`` (STR-3 — breaks the import cycle); the caller
    (``mesh.spatial.crop``) wraps the parts back into a dataset.

    Args:
        dataset: Source MeshDataset (read-only; its mesh / data variables are sliced).
        selected_faces: List of face indices to keep.

    Returns:
        tuple: ``(mesh, data_variables)`` for the selected faces.
    """
    mesh = dataset.mesh

    # A ragged 3-D (volume) mesh cannot be face-subset here: its data lives on a flat volume
    # axis indexed through a VolumeTopology whose CSR offsets would have to be rebuilt for the
    # kept columns, which is out of scope. Refuse clearly rather than return a dataset whose
    # mesh, volume variable and (dropped) topology silently disagree (issue #1330, review M3).
    volume_vars = [
        name
        for name, var in dataset._data_variables.items()
        if var.location == "volume"
    ]
    if volume_vars:
        raise ValueError(
            "spatial subsetting (crop / clip / subset_by_bounds / isel(element=...)) is not "
            "supported for a ragged 3-D (volume) mesh; collapse it to a 2-D field first with "
            f"collapse_layer(k). Volume-located variable(s): {volume_vars}."
        )

    if len(selected_faces) == 0:
        empty_fnc = Connectivity(
            data=np.empty((0, 1), dtype=np.intp),
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        )
        empty_mesh = Mesh2d(
            node_x=np.empty(0),
            node_y=np.empty(0),
            face_node_connectivity=empty_fnc,
        )
        return empty_mesh, {}

    selected_faces_arr = np.array(selected_faces, dtype=np.intp)

    # Renumber nodes with vectorised numpy instead of a Python set + dict + per-cell
    # loop. The kept (old) node ids are the sorted unique non-fill entries of the
    # selected faces; remapping old -> compact-new is a single ``searchsorted`` against
    # that sorted array (fill cells stay -1). UGRID stores fills trailing each row, so
    # preserving column positions matches the old left-packing behaviour.
    old_fnc = mesh.face_node_connectivity
    sel_rows = old_fnc.data[selected_faces_arr]
    sel_fill = sel_rows == old_fnc.fill_value
    kept_node_indices = np.unique(sel_rows[~sel_fill]).astype(np.intp)

    new_fnc_data = np.full(sel_rows.shape, -1, dtype=np.intp)
    new_fnc_data[~sel_fill] = np.searchsorted(kept_node_indices, sel_rows[~sel_fill])

    new_fnc = Connectivity(
        data=new_fnc_data,
        fill_value=-1,
        cf_role="face_node_connectivity",
        original_start_index=old_fnc.original_start_index,
    )

    new_enc = None
    kept_edge_indices = None
    if mesh.edge_node_connectivity is not None:
        enc = mesh.edge_node_connectivity
        enc_fill = enc.data == enc.fill_value
        # Keep an edge iff every valid (non-fill) node it references survived the clip.
        keep_edge = np.all(np.isin(enc.data, kept_node_indices) | enc_fill, axis=1)
        kept_edge_indices = np.flatnonzero(keep_edge).astype(np.intp)

        kept_rows = enc.data[kept_edge_indices]
        kept_fill = kept_rows == enc.fill_value
        new_enc_data = np.full(kept_rows.shape, -1, dtype=np.intp)
        new_enc_data[~kept_fill] = np.searchsorted(
            kept_node_indices, kept_rows[~kept_fill]
        )

        new_enc = Connectivity(
            data=new_enc_data,
            fill_value=-1,
            cf_role="edge_node_connectivity",
            original_start_index=enc.original_start_index,
        )

    new_node_x = mesh.node_x[kept_node_indices]
    new_node_y = mesh.node_y[kept_node_indices]
    new_face_x = mesh.face_x[selected_faces_arr] if mesh.face_x is not None else None
    new_face_y = mesh.face_y[selected_faces_arr] if mesh.face_y is not None else None
    new_edge_x = None
    new_edge_y = None
    if kept_edge_indices is not None:
        if mesh.edge_x is not None:
            new_edge_x = mesh.edge_x[kept_edge_indices]
        if mesh.edge_y is not None:
            new_edge_y = mesh.edge_y[kept_edge_indices]

    new_mesh = Mesh2d(
        node_x=new_node_x,
        node_y=new_node_y,
        face_node_connectivity=new_fnc,
        edge_node_connectivity=new_enc,
        face_x=new_face_x,
        face_y=new_face_y,
        edge_x=new_edge_x,
        edge_y=new_edge_y,
    )

    new_data_vars: dict[str, MeshVariable] = {}
    for name, var in dataset._data_variables.items():
        data = var.data
        # The element index array this variable's location is subset by, so its active
        # (wet/dry) mask — which is element-indexed — is sliced the same way the data is
        # (issue #1331). A non-located variable keeps its mask as-is.
        elements: np.ndarray | None = None
        if var.location == "face":
            elements = selected_faces_arr
            new_data = var._take_elements(selected_faces_arr)
        elif var.location == "node":
            elements = kept_node_indices
            new_data = var._take_elements(kept_node_indices)
        elif var.location == "edge":
            if kept_edge_indices is None:
                # An edge-located variable cannot be subset without edge topology
                # (no edge_node_connectivity to tell which edges survive). Drop it
                # rather than silently carrying a full-length edge array onto the
                # clipped mesh, which would leave the dataset internally inconsistent.
                warnings.warn(
                    f"dropping edge-located variable {name!r} from the subset: the "
                    f"mesh has no edge_node_connectivity, so its edges cannot be "
                    f"subset to match the clipped mesh.",
                    stacklevel=2,
                )
                continue
            elements = kept_edge_indices
            new_data = var._take_elements(kept_edge_indices)
        else:
            # Non-located variables (e.g. scalars or time-only) carry through whole.
            new_data = data

        active = (
            _KEEP_ACTIVE if elements is None else var._element_sliced_active(elements)
        )
        new_data_vars[name] = var.with_data(new_data, active=active)

    return new_mesh, new_data_vars


def _corner_longitudes(mesh: Mesh2d) -> np.ma.MaskedArray:
    """Every face's node longitudes, moved together into the -180/180 frame.

    A face is first unrolled around its own first node, so one stored across the 0/360 seam
    (nodes at 359 and 1) is as narrow as it is on the ground. The whole face then moves by a
    multiple of 360 that puts its centre in the frame, so no face is ever torn apart.

    Args:
        mesh: The mesh to read, in degrees.

    Returns:
        numpy.ma.MaskedArray: One row per face, masked where the face has no such corner.
    """
    corners = mesh.face_node_connectivity.as_masked()
    filled = np.ma.getmaskarray(corners)
    x = np.ma.array(mesh.node_x[np.where(filled, 0, corners.data)], mask=filled)
    first = x[:, :1]
    unrolled = first + (x - first + 180.0) % 360.0 - 180.0
    centre = np.ma.mean(unrolled, axis=1, keepdims=True)
    return np.ma.asarray(unrolled - 360.0 * np.floor((centre + 180.0) / 360.0))


def wrap_mesh_longitude(
    mesh: Mesh2d,
) -> tuple[Mesh2d, np.typing.NDArray, np.typing.NDArray | None]:
    """Move a mesh from the 0/360 longitude frame to -180/180, keeping every face.

    A node that faces on both sides of the 180 line use is needed at both longitudes, so it is
    repeated. The nodes at 0 and at 360 stand at the same place, so they become one.

    Args:
        mesh: The mesh to move, in degrees.

    Returns:
        tuple: The moved mesh, the old index of every new node, and the old index of every new
        edge (`None` when the mesh carries no edges).
    """
    corners = mesh.face_node_connectivity.as_masked()
    used = ~np.ma.getmaskarray(corners)
    longitudes = _corner_longitudes(mesh)
    node = corners.data[used].astype(np.intp)
    # Rounded only to compare: two faces reach one longitude by different sums.
    turn = np.round((longitudes.data[used] - mesh.node_x[node]) / 360.0).astype(np.intp)
    twin = _seam_twins(mesh)
    # A node at 360 is the node at 0, one turn further round.
    turn = np.where(twin[node] != node, turn + 1, turn)
    keys, new_id = np.unique(
        np.column_stack([twin[node], turn]), axis=0, return_inverse=True
    )
    node_source = keys[:, 0].astype(np.intp)
    new_corners = np.full(corners.shape, -1, dtype=np.intp)
    new_corners[used] = np.asarray(new_id).ravel()
    node_x = mesh.node_x[node_source] + 360.0 * keys[:, 1]

    edges, edge_source, edge_x, edge_y = None, None, None, None
    if mesh.edge_node_connectivity is not None:
        edges, edge_source = _rebuilt_edges(mesh, new_corners, twin, node_source)
        if mesh.edge_x is not None and mesh.edge_y is not None:
            edge_x = _beside(node_x[edges].mean(axis=1), mesh.edge_x[edge_source])
            edge_y = mesh.edge_y[edge_source]
    face_x = mesh.face_x
    if face_x is not None:
        # Placed beside the moved corners rather than folded on its own: a stored centre (a
        # circumcentre, say) can lie across the 180 line from the mean of its corners.
        face_x = _beside(np.asarray(np.ma.mean(longitudes, axis=1)), face_x)
    moved = Mesh2d(
        node_x=node_x,
        node_y=mesh.node_y[node_source],
        face_node_connectivity=Connectivity(
            data=new_corners,
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=mesh.face_node_connectivity.original_start_index,
        ),
        edge_node_connectivity=None
        if edges is None
        else Connectivity(
            data=edges,
            fill_value=-1,
            cf_role="edge_node_connectivity",
            original_start_index=0,
        ),
        face_x=face_x,
        face_y=mesh.face_y,
        edge_x=edge_x,
        edge_y=edge_y,
        crs=mesh.crs,
    )
    return moved, node_source, edge_source


def _beside(middle: np.ndarray, longitude: np.ndarray) -> np.typing.NDArray:
    """Each longitude moved by the whole turns that bring it nearest to its element's middle."""
    return np.asarray(middle + (longitude - middle + 180.0) % 360.0 - 180.0)


def _seam_twins(mesh: Mesh2d) -> np.typing.NDArray:
    """For every node, the node it becomes: the one at longitude 0 for a node at 360.

    Only a node at 360 with a counterpart at 0 on the same latitude is matched. Nodes that share
    a place anywhere else (either side of a thin dam, say) are kept apart, as they were.

    Args:
        mesh: The mesh to read, in degrees.

    Returns:
        np.ndarray: One node index per node, its own for every node without a counterpart.
    """
    twin = np.arange(mesh.n_node, dtype=np.intp)
    start = np.flatnonzero(np.isclose(mesh.node_x, 0.0, atol=1e-9))
    end = np.flatnonzero(np.isclose(mesh.node_x, 360.0, atol=1e-9))
    at_start = {round(float(mesh.node_y[i]), 9): i for i in start}
    for index in end:
        twin[index] = at_start.get(round(float(mesh.node_y[index]), 9), index)
    return twin


def _rebuilt_edges(
    mesh: Mesh2d,
    new_corners: np.typing.NDArray,
    twin: np.typing.NDArray,
    node_source: np.typing.NDArray,
) -> tuple[np.typing.NDArray, np.typing.NDArray]:
    """The edges of a mesh whose nodes were renumbered, and the old edge each one came from.

    Args:
        mesh: The mesh before the renumbering, carrying its edges.
        new_corners: The new face-node table, `-1` where a face has no such corner.
        twin: The old node each old node was merged into.
        node_source: The old node each new node came from.

    Returns:
        tuple: The `(n, 2)` new edge-node table and the old edge index of every row, in the old
        edges' order. An edge on no face is left out: nothing says which side it belongs to.
    """
    count = (new_corners >= 0).sum(axis=1)
    rows = np.repeat(np.arange(len(new_corners)), count)
    place = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    here = new_corners[rows, place]
    there = new_corners[rows, (place + 1) % count[rows]]
    pairs = np.unique(np.sort(np.column_stack([here, there]), axis=1), axis=0)

    old = np.asarray(mesh.edge_node_connectivity.data)  # type: ignore[union-attr]
    named = np.sort(twin[old], axis=1)
    lookup = {(int(a), int(b)): i for i, (a, b) in reversed(list(enumerate(named)))}
    wanted = np.sort(node_source[pairs], axis=1)
    source = np.array(
        [lookup.get((int(a), int(b)), -1) for a, b in wanted], dtype=np.intp
    )
    known = source >= 0
    order = np.argsort(source[known], kind="stable")
    return pairs[known][order].astype(np.intp), source[known][order]


def resolve_crs(
    mesh: Mesh2d | Mesh1d,
    crs: str | None = None,
    epsg: int | None = None,
) -> tuple[str, CRS]:
    """Resolve a CRS declaration into a WKT string and a pyproj CRS object.

    Validates the input, converts it to both representations, and assigns
    the CRS to the mesh.  The caller stores the returned ``(wkt, crs_obj)``
    on the dataset. Declaring a CRS is a pure coordinate-system label, so it works on either a
    2D (:class:`Mesh2d`) or a 1D (:class:`~pyramids.netcdf.ugrid.mesh1d.Mesh1d`) mesh (#1652).

    Args:
        mesh: The mesh whose ``crs`` is updated in place.
        crs: WKT string describing the CRS.
        epsg: EPSG code (e.g. ``4326``).

    Returns:
        tuple: ``(wkt, crs_obj)`` — the WKT string and the pyproj CRS.

    Raises:
        ValueError: If neither *crs* nor *epsg* is provided, or both are.

    Examples:
        - Assign a CRS by EPSG code and inspect the result:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid.connectivity import Connectivity
            >>> from pyramids.netcdf.ugrid.mesh import Mesh2d
            >>> from pyramids.netcdf.ugrid.spatial import resolve_crs
            >>> fnc = Connectivity(
            ...     np.array([[0, 1, 2], [1, 3, 2]]),
            ...     -1, "face_node_connectivity", 0,
            ... )
            >>> mesh = Mesh2d(
            ...     node_x=np.array([0.0, 1.0, 0.5, 1.5]),
            ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     face_node_connectivity=fnc,
            ... )
            >>> wkt, crs_obj = resolve_crs(mesh, epsg=4326)
            >>> crs_obj.to_epsg()
            4326
            >>> mesh.crs.to_epsg()
            4326

            ```
        - Omitting both arguments raises an error:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid.connectivity import Connectivity
            >>> from pyramids.netcdf.ugrid.mesh import Mesh2d
            >>> from pyramids.netcdf.ugrid.spatial import resolve_crs
            >>> fnc = Connectivity(
            ...     np.array([[0, 1, 2], [1, 3, 2]]),
            ...     -1, "face_node_connectivity", 0,
            ... )
            >>> mesh = Mesh2d(
            ...     node_x=np.array([0.0, 1.0, 0.5, 1.5]),
            ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     face_node_connectivity=fnc,
            ... )
            >>> resolve_crs(mesh)
            Traceback (most recent call last):
                ...
            ValueError: Exactly one of `crs` or `epsg` must be provided.

            ```

    See Also:
        MeshSpatialIndex: Spatial index for point-in-face and nearest
            queries on the same mesh topology.

    """
    if (crs is None) == (epsg is None):
        raise ValueError("Exactly one of `crs` or `epsg` must be provided.")

    if crs is not None:
        crs_obj = CRS.from_wkt(crs)
        wkt = crs_obj.to_wkt()
    else:
        srs = sr_from_epsg(cast(int, epsg))
        wkt = srs.ExportToWkt()
        crs_obj = CRS.from_epsg(cast(int, epsg))

    mesh.crs = crs_obj
    return wkt, crs_obj
