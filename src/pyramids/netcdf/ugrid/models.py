"""Data models for UGRID unstructured mesh metadata and variables.

This module defines the core data structures used throughout the
UGRID subpackage: topology metadata, mesh variables (data on the
mesh), and dataset-level metadata.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from osgeo import gdal

from pyramids.base._deprecation import renamed_module_attributes

# Re-export: LayerCoordinate and its standard-name tuple were moved to
# pyramids.base.vertical (issue #1758) because a vertical coordinate is not mesh-specific --
# pyramids.feature's sampling model needs it for a 3-D record at a gauge, and `feature` sits
# below `netcdf` at runtime, so it could not import it from here without closing an import
# cycle. The names stay importable from this module because `io.py` and the existing tests use
# that path, and `pyramids.netcdf.ugrid.LayerCoordinate` has always been the public name.
# The noqa is required: without it F401 deletes a re-export, which is how this broke once.
from pyramids.base.vertical import (  # noqa: F401
    LAYER_COORDINATE_STANDARD_NAMES,
    LayerCoordinate,
)
from pyramids.netcdf._mdim import open_mdarray, read_unpacked
from pyramids.netcdf.cf import CF_CONVENTIONS_WRITTEN

#: Default UGRID mesh-topology variable name used when a file/in-memory mesh has no
#: explicit name (the de-facto convention written by Deltares D-Flow FM and others).
DEFAULT_MESH_NAME = "mesh2d"

#: Default mesh-topology variable name for a 1D (network) topology, so a 1D dataset is not
#: mislabelled with the 2D default (issue #1652).
DEFAULT_MESH1D_NAME = "mesh1d"

#: Default mesh-topology variable name for a 3D unstructured cell (volume) topology
#: (issue #1742). Lives here, beside its 1D/2D siblings, so the writer in `io` and
#: `Mesh3d.to_file` share one definition instead of two literals kept in sync by hand.
DEFAULT_MESH3D_NAME = "mesh3d"

#: Attribute keys the decoded CF time coordinate is stored under on each temporal variable,
#: beside the `time_values` stamps themselves. Kept on the variable rather than threaded
#: through the dataset constructor because that is already where `time_values` lives, and a
#: derivation's `with_data` copies the attributes for free (issue #1381).
TIME_UNITS_ATTR = "time_units"
TIME_CALENDAR_ATTR = "calendar"

#: The ``Conventions`` string a pyramids-written UGRID file declares: CF for the
#: coordinate/attribute conventions, UGRID for the mesh topology on top of them. One
#: definition, because the reader, the writer and both bridges have to agree on it.
UGRID_CONVENTIONS = f"{CF_CONVENTIONS_WRITTEN} UGRID-1.0"

#: Attribute marking a companion variable as a variable's per-element active (wet/dry)
#: mask — the on-disk role for :attr:`MeshVariable.active` (issue #1331). The main variable
#: points at the companion through the CF ``ancillary_variables`` attribute; the companion
#: itself carries ``{ACTIVE_MASK_ATTR: ACTIVE_MASK_ROLE}`` so a reader recognises it without
#: guessing from the name. ``True``/non-zero means active/wet, so a consumer never conflates
#: a dry element with a missing (``nodata``/NaN) one.
#: The general-purpose companion-role attribute key. One key carries several role values —
#: an active mask (:data:`ACTIVE_MASK_ROLE`) or a ragged volume-topology array
#: (:data:`VOLUME_ROLE_LAYER_COUNT` and friends) — so readers can tell a companion from an
#: ordinary data variable without matching names.
PYRAMIDS_ROLE_ATTR = "pyramids_role"

#: Alias used where the role key marks an active-mask companion specifically. Same string as
#: :data:`PYRAMIDS_ROLE_ATTR`; kept as a readable name at the active-mask call sites.
ACTIVE_MASK_ATTR = PYRAMIDS_ROLE_ATTR
ACTIVE_MASK_ROLE = "active_mask"

#: Suffix of the companion variable that holds a data variable's active mask on disk
#: (``<var>_active``), and the attribute on that companion naming the variable it masks.
ACTIVE_MASK_SUFFIX = "_active"
ACTIVE_MASK_PARENT_ATTR = "ancillary_for"

#: ``pyramids_role`` values marking the companion arrays that store a ragged
#: :class:`VolumeTopology` on disk (issue #1330). Both readers confirm this role before using
#: an array — the NetCDF reader opens the conventional ``<mesh>_<role>`` names and checks the
#: role, the xarray reader matches the role directly — so a data variable that merely collides
#: with a reserved name is not mistaken for the topology.
VOLUME_ROLE_LAYER_COUNT = "layer_count"
VOLUME_ROLE_VOLUME_OFFSET = "volume_offset"
VOLUME_ROLE_LAYER_Z = "layer_z"
VOLUME_ROLE_INTERFACE_Z = "interface_z"

#: Sentinel distinguishing "keep the source mask" from "set the mask to ``None``" in
#: :meth:`MeshVariable.with_data`, where ``None`` is a valid caller-supplied value (clear the
#: mask) and so cannot double as "unspecified".
_KEEP_ACTIVE: Any = object()


def _consistent_active(
    active: np.ndarray | None,
    data: np.ndarray | None,
    time_axis: int | None = None,
) -> np.ndarray | None:
    """Keep `active` only when it still lines up with `data`, else drop it to `None`.

    The guard behind the *implicit* mask carry (issue #1331): a shape-preserving derivation
    keeps the source mask automatically, but a time-aggregating or reshaping one
    (`reduce`/`diff`/`squeeze`/`concat`/…) would otherwise carry a now wrong-length
    mask. The mask is element-indexed (last axis) with an optional leading time axis, so it is
    consistent with `data` when its last axis matches `data`'s element axis and — for a
    per-step mask — its leading axis matches `data`'s time axis. When it does not, the
    operation changed the shape in a way the carried mask cannot follow, so it is dropped
    rather than left mismatched. An **explicitly** supplied mask is trusted and never passes
    through here.

    Args:
        active: The source mask being carried implicitly, or `None`.
        data: The derivation's new data array, or `None`.
        time_axis: The axis of `data` that runs over time. Only the last one makes a difference: the
            elements are then before it.

    Returns:
        `active` when it still matches `data`, otherwise `None`.
    """
    if active is None or data is None:
        return active
    mask = np.asarray(active)
    step_axis, element_axis = 0, -1
    if time_axis is not None and 0 < time_axis == data.ndim - 1:
        step_axis, element_axis = time_axis, time_axis - 1
    if mask.shape[-1] != data.shape[element_axis]:
        return None
    if mask.ndim > data.ndim:
        # A per-step (2-D) mask cannot apply to data that lost its time axis in a reduction —
        # even when the element count happens to equal the old time length, which would slip
        # past the leading-axis length check below (the square-reduction coincidence).
        return None
    if mask.ndim >= 2 and mask.shape[0] != data.shape[step_axis]:
        return None
    return active


@dataclass(frozen=True)
class MeshTopologyInfo:
    """Parsed UGRID topology metadata from a NetCDF file.

    Represents the structure of a single mesh topology variable,
    including references to coordinate variables, connectivity
    arrays, and data variables defined on the mesh.

    Attributes:
        mesh_name: Name of the topology variable (e.g., "mesh2d").
        topology_dimension: Mesh dimensionality (1=network, 2=surface, 3=volume).
        node_x_var: Name of the node x-coordinate variable. Empty for a 1D mesh whose file
            gives its nodes by branch and offset only.
        node_y_var: Name of the node y-coordinate variable. Empty in the same case.
        face_node_var: Name of the face-node connectivity variable.
        edge_node_var: Name of the edge-node connectivity variable.
        face_edge_var: Name of the face-edge connectivity variable.
        face_face_var: Name of the face-face connectivity variable.
        edge_face_var: Name of the edge-face connectivity variable.
        boundary_node_var: Name of the boundary-node connectivity variable.
        face_x_var: Name of the face center x-coordinate variable.
        face_y_var: Name of the face center y-coordinate variable.
        edge_x_var: Name of the edge center x-coordinate variable.
        edge_y_var: Name of the edge center y-coordinate variable.
        data_variables: Mapping of variable name to mesh location
            (e.g., {"water_level": "face"}).
        crs_wkt: Well-Known Text representation of the CRS, if available.
        coordinate_space: Name of the branch layer a 1D mesh lies along (`"network1d"`), if it
            declares one.
        element_dimensions: The dimension that holds each kind of element, by location
            (e.g., `{"face": "nmesh2d_face"}`), as the file names it.
    """

    mesh_name: str
    topology_dimension: int
    node_x_var: str
    node_y_var: str
    face_node_var: str | None = None
    edge_node_var: str | None = None
    face_edge_var: str | None = None
    face_face_var: str | None = None
    edge_face_var: str | None = None
    boundary_node_var: str | None = None
    face_x_var: str | None = None
    face_y_var: str | None = None
    edge_x_var: str | None = None
    edge_y_var: str | None = None
    data_variables: dict[str, str] = field(default_factory=dict)
    crs_wkt: str | None = None
    coordinate_space: str | None = None
    element_dimensions: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class VolumeTopology:
    """Ragged (per-column) vertical layering for a genuinely 3-D unstructured mesh.

    A uniform 3-D output forces every column to the same layer count, so its data is a dense
    ``(time?, n_layer, n_face)`` block. A real hydrodynamic mesh does not: a deep channel
    column may carry ten layers and a shallow one two. That data is *ragged* — a flat
    ``(time?, n_volume)`` array indexed through CSR-style offsets — and this value object
    carries the map from faces to volumes so a ``location="volume"`` variable can be sliced
    per column without padding absent layers (issue #1330).

    The layout is the compressed-sparse-row one the finite-volume codes use: face ``f`` owns
    the volumes ``volume_offset[f] : volume_offset[f + 1]``, bottom layer first, so
    ``layer_count[f] == volume_offset[f + 1] - volume_offset[f]`` and ``n_volume`` is the last
    offset. When present, ``layer_z`` / ``interface_z`` give the vertical coordinate per volume
    (``n_volume``) and per interface (``n_volume + n_face``) respectively, since those vary by
    column too.

    Attributes:
        layer_count: ``(n_face,)`` int — active layers per column. Non-negative.
        volume_offset: ``(n_face + 1,)`` int — CSR offsets into the flat volume axis. Starts
            at 0, non-decreasing, and ends at ``n_volume``.
        layer_z: Optional ``(n_volume,)`` float — the vertical coordinate of each volume
            (layer centre), or ``None``.
        interface_z: Optional ``(n_volume + n_face,)`` float — the vertical coordinate of each
            layer interface (one more interface than layers per column), or ``None``.

    Examples:
        - Three columns of 3, 1 and 2 layers describe six volumes:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid import VolumeTopology
            >>> vt = VolumeTopology(
            ...     layer_count=np.array([3, 1, 2]),
            ...     volume_offset=np.array([0, 3, 4, 6]),
            ... )
            >>> vt.n_face, vt.n_volume, vt.max_layers
            (3, 6, 3)
            >>> vt.volumes_of_face(2)
            slice(4, 6, None)

            ```
        - The face/layer maps lay the flat volume axis out per column:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid import VolumeTopology
            >>> vt = VolumeTopology(
            ...     layer_count=np.array([3, 1, 2]),
            ...     volume_offset=np.array([0, 3, 4, 6]),
            ... )
            >>> vt.face_of_volume().tolist()
            [0, 0, 0, 1, 2, 2]
            >>> vt.layer_of_volume().tolist()
            [0, 1, 2, 0, 0, 1]

            ```
        - A malformed offset array is refused at construction:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid import VolumeTopology
            >>> VolumeTopology(
            ...     layer_count=np.array([3, 1, 2]),
            ...     volume_offset=np.array([0, 3, 6]),
            ... )
            Traceback (most recent call last):
                ...
            ValueError: VolumeTopology: volume_offset must have n_face + 1 entries (got 3 for 3 face(s)).

            ```
    """

    layer_count: np.ndarray
    volume_offset: np.ndarray
    layer_z: np.ndarray | None = None
    interface_z: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate the CSR invariants so a malformed topology fails at build, not at use."""
        layer_count = np.asarray(self.layer_count)
        volume_offset = np.asarray(self.volume_offset)
        object.__setattr__(self, "layer_count", layer_count)
        object.__setattr__(self, "volume_offset", volume_offset)
        if layer_count.ndim != 1 or volume_offset.ndim != 1:
            raise ValueError(
                "VolumeTopology: layer_count and volume_offset must be 1-D arrays."
            )
        if volume_offset.shape[0] != layer_count.shape[0] + 1:
            raise ValueError(
                "VolumeTopology: volume_offset must have n_face + 1 entries "
                f"(got {volume_offset.shape[0]} for {layer_count.shape[0]} face(s))."
            )
        if layer_count.shape[0] and int(volume_offset[0]) != 0:
            raise ValueError("VolumeTopology: volume_offset must start at 0.")
        if np.any(np.diff(volume_offset) < 0):
            raise ValueError("VolumeTopology: volume_offset must be non-decreasing.")
        if np.any(np.diff(volume_offset) != layer_count):
            raise ValueError(
                "VolumeTopology: layer_count must equal the gaps in volume_offset "
                "(layer_count[f] == volume_offset[f + 1] - volume_offset[f])."
            )
        if self.layer_z is not None:
            object.__setattr__(self, "layer_z", np.asarray(self.layer_z))
        if self.interface_z is not None:
            object.__setattr__(self, "interface_z", np.asarray(self.interface_z))

    @property
    def n_face(self) -> int:
        """Number of columns (faces) the topology describes."""
        return int(self.layer_count.shape[0])

    @property
    def n_volume(self) -> int:
        """Total number of volumes (the flat volume-axis length)."""
        return int(self.volume_offset[-1]) if self.volume_offset.shape[0] else 0

    @property
    def max_layers(self) -> int:
        """The deepest column's layer count — the number of layer slots any column has."""
        return int(self.layer_count.max()) if self.layer_count.shape[0] else 0

    def volumes_of_face(self, face: int) -> slice:
        """The slice of the flat volume axis owned by ``face`` (bottom layer first)."""
        return slice(int(self.volume_offset[face]), int(self.volume_offset[face + 1]))

    def face_of_volume(self) -> np.ndarray:
        """``(n_volume,)`` int — the face each volume belongs to."""
        return np.repeat(np.arange(self.n_face), self.layer_count)

    def layer_of_volume(self) -> np.ndarray:
        """``(n_volume,)`` int — the 0-based layer position of each volume within its column."""
        return np.concatenate(
            [np.arange(int(count)) for count in self.layer_count]
            if self.n_face
            else [np.empty(0, dtype=np.intp)]
        ).astype(np.intp)

    def volume_index(self, face: int, layer: int) -> int | None:
        """The flat volume position of ``(face, layer)``, or ``None`` when that layer is absent.

        Args:
            face: Column index.
            layer: 0-based layer position within the column, bottom first.

        Returns:
            int | None: The flat volume index, or ``None`` when ``layer`` is past the column's
            ``layer_count`` (that column is shallower than ``layer + 1`` layers).

        Examples:
            - A layer that exists maps to its flat volume position; one that does not is ``None``:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import VolumeTopology
                >>> vt = VolumeTopology(
                ...     layer_count=np.array([3, 1, 2]),
                ...     volume_offset=np.array([0, 3, 4, 6]),
                ... )
                >>> vt.volume_index(0, 2)
                2
                >>> vt.volume_index(1, 1) is None
                True

                ```
        """
        if layer < 0 or layer >= int(self.layer_count[face]):
            return None
        return int(self.volume_offset[face]) + layer


def read_mesh_variable(
    path: str,
    var_name: str,
    *,
    window: tuple[int, int | None] | None = None,
    order: tuple[int, ...] | None = None,
    context: str = "variable read",
) -> np.typing.NDArray | None:
    """Re-open `path` and read one mesh MDArray, optionally a leading-axis window.

    The shared body of the two UGRID lazy readers — the whole-variable loader built by
    :func:`pyramids.netcdf.ugrid.dataset._make_variable_loader` and the windowed time-slab
    reader :func:`_read_time_slab`. Both re-open the (already-closed) store on demand and
    read a single MDArray; this is the common open → root group → resolve → read → close.

    `ReadAsArray` returns a fresh, numpy-owned array, so the result stays valid after the
    dataset is closed in `finally`. The deterministic close keeps Windows from holding a
    read handle on the file (review N3).

    Args:
        path: File to re-open (MDIM mode).
        var_name: Name of the MDArray to read.
        window: `(start, count)` along the **leading** (time) axis, or `None` to read
            the whole array. `count` is `None` for a single leading step; the caller
            drops the leading axis itself when it wants a single step squeezed out.
        order: The axes of the file in the order to return them, or `None` for the order they
            are stored in. `window` counts along the first axis of the result.
        context: Short phrase naming the caller, used in the re-open error message.

    Returns:
        The array in physical units (leading axis **not** squeezed), or `None` when the MDArray
        has no readable values. A CF-packed variable is unpacked to `float64` with its gaps as
        `NaN`; any other is returned as stored.

    Raises:
        ValueError: If the file cannot be re-opened, or the variable is no longer present.
    """
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER | gdal.OF_VERBOSE_ERROR)
    if ds is None:
        raise ValueError(f"GDAL cannot re-open {path!r} for a {context}.")
    try:
        rg = ds.GetRootGroup()
        md = open_mdarray(rg, var_name) if rg is not None else None
        if md is None:
            raise ValueError(f"Variable {var_name!r} is no longer present in {path!r}.")
        if order is not None:
            md = md.Transpose(list(order))
        if window is None:
            data = read_unpacked(md)
        else:
            start, count = window
            sizes = [d.GetSize() for d in md.GetDimensions()]
            start_idx = [0] * len(sizes)
            start_idx[0] = start
            counts = list(sizes)
            counts[0] = 1 if count is None else count
            data = read_unpacked(md, array_start_idx=start_idx, count=counts)
    finally:
        ds = None
    return data


def _read_time_slab(
    path: str,
    var_name: str,
    start: int,
    stop: int | None,
    order: tuple[int, ...] | None = None,
) -> np.typing.NDArray | None:
    """Read only a time slab of `var_name` straight from `path`.

    Reads `[start]` (when `stop` is `None`) or `[start:stop]` along the leading axis via a windowed
    MDArray read, so a single-step / short-range selection never materialises the whole
    `(n_time, n_elements)` array (issue #982). The leading axis is dropped for a single step, so the
    result matches `data[index]`. `order` is that of :func:`read_mesh_variable`, and puts time first
    for a file that stores it elsewhere.
    """
    count = None if stop is None else stop - start
    slab = read_mesh_variable(
        path,
        var_name,
        window=(start, count),
        order=order,
        context="windowed variable read",
    )
    if slab is None:
        result = None
    else:
        result = slab[0] if stop is None else slab
    return result


#: ``LayerCoordinate`` and its standard-name tuple moved to :mod:`pyramids.base.vertical`
#: (issue #1758). They are re-exported here because the public name has always been
#: ``pyramids.netcdf.ugrid.LayerCoordinate`` and `io.py` imports the tuple from this module.
#: The move was needed because a vertical coordinate is not mesh-specific: the sampling model
#: in ``pyramids.feature`` needs it for a 3-D record at a gauge, and ``feature`` sits *below*
#: ``netcdf`` at runtime, so it could not import it from here without closing an import cycle.


@dataclass(frozen=True, eq=False)
class BoundaryNodeString:
    """An ordered, named, typed boundary node-string a mesh file declares (issue #1741).

    Unstructured formats carry boundaries as *ordered groups of nodes* with a type -- an
    ADCIRC ``fort.14`` ``NOPE`` open-sea string, an ``NBOU`` land string, a SCHISM ``.gr3``
    boundary segment. That ordering and grouping is what a per-node marker variable cannot
    express, so it is modelled here as a first-class value the mesh model can hold and
    serialise, complementary to the *derived* topology (``exterior_edges`` etc.) which is left
    as-is.

    Attributes:
        nodes: Ordered 0-based node indices forming the string, shape ``(n,)``.
        kind: Boundary type -- at minimum ``"open"`` vs ``"land"``; free-form otherwise.
            Defaults to ``"open"``.
        name: Optional human-readable name / id for the string. Defaults to ``None``.

    Examples:
        - A three-node open-sea boundary:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid.models import BoundaryNodeString
            >>> bnd = BoundaryNodeString(np.array([0, 1, 2]), kind="open", name="sea")
            >>> bnd.n_nodes
            3

            ```
    """

    nodes: np.ndarray
    kind: str = "open"
    name: str | None = None

    @property
    def n_nodes(self) -> int:
        """Number of nodes in the string."""
        return int(np.asarray(self.nodes).shape[0])


@dataclass(frozen=True, eq=False)
class MeshGroup:
    """A named set of mesh entities of one kind -- a zone / group (issue #1740).

    The shared idea behind Kratos ``SubModelPart``s, gmsh physical groups, Exodus node / side
    sets, CGNS BC families and SMS nodestrings: a named list of entities of a single kind that
    gives a mesh its physical structure (an inlet, a wall, a material, a part). Modelled as a
    value object the mesh model can hold keyed by name, so a driver no longer has to drop it.

    Attributes:
        name: The group's name / id (unique within a dataset's groups).
        kind: The entity kind the members index -- ``"node"``, ``"face"`` (element) or
            ``"edge"``.
        members: 0-based indices into that topology, shape ``(m,)``. Overlap between groups is
            allowed.

    Examples:
        - A two-node inlet group:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid.models import MeshGroup
            >>> g = MeshGroup(name="inlet", kind="node", members=np.array([0, 1]))
            >>> g.n_members
            2

            ```
    """

    name: str
    kind: str
    members: np.ndarray

    @property
    def n_members(self) -> int:
        """Number of members in the group."""
        return int(np.asarray(self.members).shape[0])


def _location_dim(mesh_name: str, location: str) -> str:
    """The on-disk element-dimension name for a mesh location.

    Mirrors the ``f"{mesh_name}_n{Location}s"`` dimension names
    :func:`pyramids.netcdf.ugrid.io.write_ugrid_data_variable` writes.

    Args:
        mesh_name: Name of the mesh topology variable.
        location: Mesh location -- ``"node"``, ``"face"`` or ``"edge"``.

    Returns:
        The element dimension name, e.g. ``"mesh2d_nFaces"``.
    """
    return f"{mesh_name}_n{location.capitalize()}s"


def _names_time(dimension: str) -> bool:
    """Whether a dimension name marks a time axis, by the CF/UGRID naming convention.

    Args:
        dimension: The dimension name.

    Returns:
        bool: True for `t`, `time`, `time...`, `..._time` and `..._time_...`.
    """
    lowered = dimension.lower()
    return (
        lowered in ("t", "time")
        or lowered.startswith("time")
        or lowered.endswith("_time")
        or "_time_" in lowered
    )


def _time_axis(dimensions: Sequence[str]) -> int | None:
    """The first axis whose name marks time, or `None` when none does."""
    axes = (axis for axis, name in enumerate(dimensions) if _names_time(name))
    return next(axes, None)


def standard_axis_order(
    rank: int, element_axis: int, time_axis: int | None
) -> tuple[int, ...] | None:
    """The order that lays the axes out as `(time, ..., element)`, or `None` when they are already.

    That is how a mesh variable is held in memory, with the layers in between. A file may store it
    otherwise: D-Flow FM writes `(time, face, layer)`. The axes in between keep the order they have.

    Args:
        rank: The number of axes.
        element_axis: The axis that runs over the nodes, edges or faces.
        time_axis: The axis that runs over the time steps, or `None`.

    Returns:
        tuple[int, ...] | None: For each axis of the result, the axis it is now.

    Examples:
        - A layered result as D-Flow FM stores it, `(time, face, layer)`:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid.models import standard_axis_order
            >>> order = standard_axis_order(3, element_axis=1, time_axis=0)
            >>> order
            (0, 2, 1)
            >>> np.zeros((73, 550, 10)).transpose(order).shape
            (73, 10, 550)

            ```
        - Nothing to do for `(time, layer, face)`:
            ```python
            >>> from pyramids.netcdf.ugrid.models import standard_axis_order
            >>> standard_axis_order(3, element_axis=2, time_axis=0) is None
            True

            ```
    """
    first = () if time_axis in (None, element_axis) else (cast("int", time_axis),)
    others = (axis for axis in range(rank) if axis not in (element_axis, *first))
    order = (*first, *others, element_axis)
    return None if order == tuple(range(rank)) else order


def order_from_names(
    dimensions: Sequence[str], element_dimension: str | None
) -> tuple[int, ...] | None:
    """The order of :func:`standard_axis_order`, for axes that a file names.

    Args:
        dimensions: The name of each axis.
        element_dimension: The name of the axis that runs over the elements, or `None` when the
            file does not say.

    Returns:
        tuple[int, ...] | None: As :func:`standard_axis_order`. `None` as well when no axis has the
            name.
    """
    axes = [axis for axis, name in enumerate(dimensions) if name == element_dimension]
    if not axes:
        return None
    return standard_axis_order(len(dimensions), axes[-1], _time_axis(dimensions))


def _default_dimensions(
    name: str, location: str, mesh_name: str, ndim: int
) -> tuple[str, ...]:
    """Dimension names for a variable built from an array, which declares none.

    They are the names the UGRID writer gives the same axes on disk, so a constructed mesh and
    the file it writes agree. The element axis is last. The first of several axes is time, which
    is how :attr:`MeshVariable.time_axis_index` reads an unnamed variable, so naming the axes
    does not change which one is time.

    Args:
        name: The variable name, used to label an axis that is neither time nor elements.
        location: Mesh location -- `"node"`, `"face"` or `"edge"`.
        mesh_name: Name of the mesh topology variable.
        ndim: The number of axes to name.

    Returns:
        tuple[str, ...]: One name per axis; empty for a 0-d variable.
    """
    middle = tuple(f"{name}_dim{axis}" for axis in range(1, ndim - 1))
    if any(_names_time(dim) for dim in middle):
        # `residence_time_dim1` would read as time, so the name goes last and loses its
        # underscores. It stays in, so two such variables do not share an axis.
        middle = tuple(
            f"dim{axis}_{name.replace('_', '')}" for axis in range(1, ndim - 1)
        )
    leading = ("time", *middle) if ndim > 1 else ()
    return (*leading, _location_dim(mesh_name, location)) if ndim else ()


@dataclass
class MeshVariable:
    """Data variable defined on a mesh location.

    Wraps a numpy array of values associated with mesh elements
    (nodes, faces, or edges). Supports lazy loading via a loader
    callable that defers reading until data is first accessed.

    Attributes:
        name: Variable name in the NetCDF file.
        location: Mesh location ("node", "face", or "edge").
        mesh_name: Name of the associated mesh topology variable.
        shape: Shape of the data array.
        attributes: Dictionary of NetCDF variable attributes.
        nodata: No-data / fill value for masked elements.
        units: Physical units string (e.g., "m", "m/s").
        standard_name: CF standard name (e.g., "sea_surface_height").
        active: Optional boolean active (wet/dry) mask, broadcastable to the variable's
            element axis — either ``(n_element,)`` (static) or ``(n_time, n_element)``
            (per step). ``True`` means active/wet. Kept **separate** from ``nodata``/NaN so a
            dry element is never conflated with a missing one; values are blanked by the mask
            only when a caller opts in (issue #1331). ``None`` when the variable carries no
            such mask.
        _data: Eagerly loaded data array, or None if using lazy loading.
        _loader: Callable that returns the data array on first access.
    """

    name: str
    location: str
    mesh_name: str
    shape: tuple[int, ...]
    attributes: dict[str, Any] = field(default_factory=dict)
    nodata: float | None = None
    units: str | None = None
    standard_name: str | None = None
    dimensions: tuple[str, ...] = field(default_factory=tuple)
    active: np.ndarray | None = None
    _data: np.ndarray | None = field(default=None, repr=False)
    _loader: Callable[[], np.ndarray] | None = field(default=None, repr=False)
    _dtype: np.dtype | None = field(default=None, repr=False)
    # File this variable was read from, threaded so a single-step / short-range time selection can
    # read only that slab from disk instead of the whole `(n_time, n_elements)` array (issue #982).
    _source_path: str | None = field(default=None, repr=False)
    #: The order :func:`standard_axis_order` gives for the axes as the file at `_source_path` stores
    #: them, or `None` when the variable has them in that same order.
    _file_order: tuple[int, ...] | None = field(default=None, repr=False)

    @property
    def data(self) -> np.typing.NDArray | None:
        """The values, read from the file on first access.

        A variable the file packs with `scale_factor` / `add_offset` is in physical units, with
        `NaN` for its gaps. Any other keeps the stored dtype and marks its gaps with
        :attr:`nodata`.
        """
        if self._data is None and self._loader is not None:
            self._data = self._loader()
        return self._data

    @property
    def has_data_source(self) -> bool:
        """True when the variable can produce an array — eager data or a lazy loader.

        Metadata-only, so callers can decide whether to read a variable's values without forcing
        the load a bare ``.data`` access would trigger.
        """
        return self._data is not None or self._loader is not None

    @property
    def n_elements(self) -> int:
        """Number of mesh elements (last dimension of shape)."""
        result = self.shape[-1] if self.shape else 0
        return result

    @property
    def time_axis_index(self) -> int | None:
        """Axis of the real time dimension, or `None` when the variable is not temporal.

        Identifies the time axis by name from `dimensions` (a dimension named `time`/`t`, or
        `time…`/`…_time`/`…_time_…` per the CF/UGRID convention) rather than assuming any extra axis
        is time. The word-boundary match avoids substring false-positives like `runtime` / `lifetime`
        / `daytime`, and a non-temporal multi-dimensional variable such as `(n_layer, n_face)`
        reports `None` (ARC-19). When `dimensions` is unknown — e.g. a driver built the variable
        without naming its axes — it falls back to the historical heuristic (leading axis of a
        >1-D array).

        Returns:
            The 0-based index of the time axis, or `None` if the variable has no time dimension.
        """
        if self.dimensions:
            return _time_axis(self.dimensions)
        return 0 if len(self.shape) > 1 else None

    @property
    def time_index(self) -> int | None:
        """Deprecated alias for :attr:`time_axis_index`.

        Deprecated: Renamed to ``time_axis_index`` -- it returns the time *axis* number, not a time *step*. Use
            :attr:`time_axis_index` instead.

        Returns:
            int | None: The 0-based index of the time axis, or ``None`` when the
            variable has no time dimension.
        """
        warnings.warn(
            "MeshVariable.time_index is deprecated; use time_axis_index (it is the time "
            "axis number, not a step).",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.time_axis_index

    @property
    def has_time(self) -> bool:
        """True when the variable has a real time dimension.

        Unlike a bare `ndim > 1` test, this is driven by `time_axis_index`, so a non-temporal
        `(n_layer, n_face)` variable is not mis-flagged as temporal (ARC-19).
        """
        return self.time_axis_index is not None

    @property
    def n_time_steps(self) -> int:
        """Number of time steps. Returns 0 if the variable has no time dimension."""
        idx = self.time_axis_index
        result = self.shape[idx] if idx is not None and self.shape else 0
        return result

    @property
    def dtype(self) -> np.dtype:
        """Data type of the variable.

        Returns the explicitly set dtype if available, falls back to
        the loaded data's dtype, and defaults to float64.
        """
        if self._dtype is not None:
            result = self._dtype
        elif self._data is not None:
            result = self._data.dtype
        else:
            result = np.dtype("float64")
        return result

    def load_array(self) -> np.typing.NDArray | None:
        """Return the full array **without** memoising it on this variable.

        ``.data`` caches the loaded array on the instance; ``load_array`` reads it for a one-shot
        consumer (e.g. writing every variable to a file) without retaining it, so a bulk operation
        over many variables need not hold them all resident at once (issue #982). Returns an already
        loaded array when present.

        Returns:
            numpy.ndarray | None: The array already held, or the one the loader reads -- which
            is **not** memoised, so a second call reads again. ``None`` when the variable has
            neither data nor a loader, which is a metadata-only variable rather than an error.
        """
        if self._data is not None:
            result = self._data
        elif self._loader is not None:
            result = self._loader()
        else:
            result = None
        return result

    def _can_window_time(self, start: int, stop: int | None) -> bool:
        """True when a time slab can be read straight from disk instead of loading everything.

        Requires an on-disk source, an axis-0 time dimension (what the slab reader indexes), and
        non-negative in-range indices; otherwise the caller falls back to a full load then slice.
        A reversed **or empty** range (``stop <= start``) is excluded so the in-memory slice — which
        yields a consistent empty array — handles it, rather than passing a zero/negative ``count``
        to GDAL, which raises under ``gdal.UseExceptions()`` (reviews L2, R2-M1).
        """
        n_steps = self.n_time_steps
        return (
            self._source_path is not None
            and self.time_axis_index == 0
            and start >= 0
            and start < n_steps
            and (stop is None or (start < stop <= n_steps))
        )

    def _read_time_window(
        self, start: int, stop: int | None
    ) -> np.typing.NDArray | None:
        """Return the ``[start]`` step (``stop is None``) or ``[start:stop]`` range of the time axis.

        Reads only the requested slab from disk when possible (:meth:`_can_window_time`); otherwise
        slices an already loaded array, or falls back to a full load then slice.
        """
        result: np.typing.NDArray | None
        if self._data is not None:
            result = self._cut_time(self._data, start, stop)
        elif self._can_window_time(start, stop):
            result = _read_time_slab(
                cast("str", self._source_path),
                self.name,
                start,
                stop,
                self._file_order,
            )
        else:
            data = self.data
            result = None if data is None else self._cut_time(data, start, stop)
        return result

    def _cut_time(
        self, data: np.typing.NDArray, start: int, stop: int | None
    ) -> np.typing.NDArray:
        """One step of loaded values, or a range of them, along the axis that holds time."""
        steps = start if stop is None else slice(start, stop)
        index = (*(slice(None),) * (self.time_axis_index or 0), steps)
        return cast("np.typing.NDArray", data[index])

    def isel(self, *, time: int | slice) -> MeshVariable:
        """Select along the time axis by **integer position**, returning a `MeshVariable`.

        The variable-level counterpart of :meth:`pyramids.netcdf.ugrid.engines.selection._MeshSelection.isel`, and the one selection verb
        every selection-capable class in the package shares (`NetCDFBase`, `MeshDataset`,
        `LabeledDataset`). Over time:

        - an `int` keeps that one step and **drops** the time dimension (the result is static,
          `has_time == False`);
        - a `slice` keeps the time dimension, trimmed to the chosen steps.

        A leading-time variable reads only the requested slab from disk (#982).

        Args:
            time: An `int` step (negative counts from the end) or a contiguous `slice`.

        Returns:
            MeshVariable: The selected variable.

        Raises:
            ValueError: The variable has no time dimension, has no readable data, or `time` is a
                slice with a step other than 1.
            IndexError: An integer step is out of range.
        """
        if not self.has_time:
            raise ValueError(f"Variable '{self.name}' has no time dimension.")
        if isinstance(time, slice):
            length = self.shape[cast("int", self.time_axis_index)]
            start, stop, step = time.indices(length)
            if step != 1:
                raise ValueError(
                    f"isel(time=slice) on a MeshVariable takes a contiguous slice (step 1), "
                    f"got step {step}."
                )
            slab = self._read_time_window(start, stop)
            if slab is None:
                raise ValueError(f"Variable '{self.name}' has no loaded data.")
            return self.with_data(slab, active=self._time_sliced_active(start, stop))
        return _collapse_variable_to_step(self, int(time))

    def sel_time(self, index: int) -> np.typing.NDArray:
        """Deprecated: use ``isel(time=index).data``.

        This reads one time step as a raw array. It is the odd one out — every other selection
        returns a wrapped object, not bare numbers — so it is deprecated in favour of
        :meth:`isel`, whose `int` form returns a collapsed `MeshVariable` (take `.data` for the
        same array).

        Args:
            index: Time step index.

        Returns:
            1D array of values at the given time step.

        Raises:
            IndexError: If index is out of range.
            ValueError: If the variable has no time dimension, or has no loaded data array.
        """
        warnings.warn(
            "MeshVariable.sel_time is deprecated; use isel(time=index).data instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if not self.has_time:
            raise ValueError(f"Variable '{self.name}' has no time dimension.")
        slab = self._read_time_window(index, None)
        if slab is None:
            raise ValueError(f"Variable '{self.name}' has no loaded data.")
        return cast("np.typing.NDArray", slab)

    def sel_time_range(self, start: int, stop: int) -> MeshVariable:
        """Deprecated: use ``isel(time=slice(start, stop))``.

        `sel_time_range` took integer positions (`stop` exclusive), which is `isel` with a slice.
        It forwards there, returning the same trimmed `MeshVariable`.

        Args:
            start: Start time index (inclusive).
            stop: Stop time index (exclusive).

        Returns:
            New MeshVariable with the selected time range.

        Raises:
            ValueError: If the variable has no time dimension, or has no loaded data array.
        """
        warnings.warn(
            "MeshVariable.sel_time_range is deprecated; use "
            "isel(time=slice(start, stop)) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.isel(time=slice(start, stop))

    @property
    def active_has_time(self) -> bool:
        """True when the active mask carries its own leading time axis (``(n_time, n_element)``).

        A static mask is ``(n_element,)`` and applies to every step; a per-step mask is 2-D with
        time on axis 0. Returns ``False`` when there is no mask.

        Examples:
            - A per-step mask has a time axis; a static one does not:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid.models import MeshVariable
                >>> per_step = MeshVariable(
                ...     name="wl", location="face", mesh_name="mesh2d", shape=(2, 3),
                ...     active=np.array([[True, False, True], [True, True, False]]),
                ... )
                >>> per_step.active_has_time
                True
                >>> static = MeshVariable(
                ...     name="wl", location="face", mesh_name="mesh2d", shape=(3,),
                ...     active=np.array([True, False, True]),
                ... )
                >>> static.active_has_time
                False

                ```
        """
        return self.active is not None and np.asarray(self.active).ndim >= 2

    def _mask_by_step(self) -> np.ndarray:
        """The mask as :attr:`active` documents it: `(n_time, n_element)` when it has steps.

        A variable that was built with its elements before time may have a mask with the same layout
        as its values. That one is turned if its sizes fit no other way.
        """
        mask = np.asarray(self.active)
        time_is_last = len(self.shape) == 2 and self.time_axis_index == 1
        if time_is_last and mask.shape == self.shape != self.shape[::-1]:
            mask = mask.T
        return mask

    def _time_sliced_active(self, start: int, stop: int | None) -> np.ndarray | None:
        """The active mask reduced the same way :meth:`_read_time_window` reduces the data.

        A per-step mask (:attr:`active_has_time`) gives one step for `stop is None`, and the
        `[start, stop)` range otherwise. A static mask has no time axis and is returned unchanged.
        `None` stays `None`.
        """
        if not self.active_has_time:
            return None if self.active is None else np.asarray(self.active)
        mask = self._mask_by_step()
        return np.asarray(mask[start] if stop is None else mask[start:stop])

    def _time_indexed_active(self, indices: np.ndarray) -> np.ndarray | None:
        """The active mask at the time steps of `indices`.

        The counterpart of :meth:`_time_sliced_active` for an arbitrary index sequence rather
        than a contiguous range. A static mask is returned unchanged; `None` stays `None`.
        """
        if not self.active_has_time:
            return None if self.active is None else np.asarray(self.active)
        return self._mask_by_step()[np.asarray(indices, dtype=np.intp)]

    def _take_elements(self, elements: np.ndarray) -> np.ndarray | None:
        """The data of some elements, taken along the element axis, or `None` without data.

        The elements are on the last axis, or before it when time is last. That is so only in a
        variable that was built by hand.
        """
        data = self.data
        if data is None:
            return None
        array = np.asarray(data)
        last = array.ndim - 1
        time_is_last = last > 0 and self.time_axis_index == last
        return np.take(array, elements, axis=last - 1 if time_is_last else last)

    def _element_sliced_active(self, elements: np.ndarray) -> np.ndarray | None:
        """The active mask restricted to `elements` along its (last) element axis.

        Used when a derivation keeps a subset of mesh elements (e.g. a face selection): the mask
        is element-indexed, so it is taken on its last axis in the given order, which matches the
        renumbered element order. `None` stays `None`.
        """
        if self.active is None:
            return None
        return self._mask_by_step()[..., elements]

    def with_data(
        self, data: np.ndarray | None, *, active: np.ndarray | None = _KEEP_ACTIVE
    ) -> MeshVariable:
        """Return a copy of this variable carrying ``data``, keeping all other metadata.

        The new variable is eager (``_data`` set, no loader); its ``shape`` is taken from
        ``data`` when provided, else the original ``shape`` is retained. Used wherever a
        derived dataset (time selection, spatial clip, …) replaces a variable's array while
        preserving its name / location / mesh / attributes. A derivation that *reduces* rank
        (collapsing an axis) must set ``dimensions`` itself — ``with_data`` keeps the source
        tuple, so a time collapse goes through :func:`_static_from` instead.

        Args:
            data: The replacement data array, or ``None`` to keep the original shape with
                no eager data.
            active: The active (wet/dry) mask the copy carries. Left unset, the source's mask
                is carried through unchanged (right for a shape-preserving derivation such as a
                layer selection); pass a sliced mask when the element or time axis changed, or
                ``None`` to drop it.

        Returns:
            MeshVariable: The copy carrying ``data``.
        """
        return MeshVariable(
            name=self.name,
            location=self.location,
            mesh_name=self.mesh_name,
            shape=data.shape if data is not None else self.shape,
            # Copy, not alias: a derived variable owns its own attributes dict, so a later
            # edit to the derivation can never leak back into the source (these derivations
            # are meant to be immutable).
            attributes=dict(self.attributes),
            nodata=self.nodata,
            units=self.units,
            standard_name=self.standard_name,
            dimensions=self.dimensions,
            # Implicit carry is validated against the new shape (dropped if it no longer
            # lines up); an explicitly supplied mask is trusted as given.
            active=self._carried_active(data) if active is _KEEP_ACTIVE else active,
            _data=data,
        )

    def _carried_active(self, data: np.ndarray | None) -> np.ndarray | None:
        """The mask for other values of this variable, or `None` when it does not fit them."""
        if self.active is None or data is None:
            return self.active
        same_axes = np.ndim(data) == len(self.shape)
        mask = self._mask_by_step() if same_axes else np.asarray(self.active)
        time_axis = self.time_axis_index if same_axes else None
        return _consistent_active(mask, data, time_axis)


def _apply_active_mask(
    var: MeshVariable, values: np.typing.NDArray
) -> np.typing.NDArray:
    """Blank `values` to NaN wherever `var`'s active mask is `False`.

    The on-demand application of the wet/dry mask (issue #1331): a dry element becomes NaN
    *in addition to* the `nodata` blanking, so a consumer that opts in sees dry and missing
    alike as NaN while the two stay distinguishable through :attr:`MeshVariable.active`. The
    mask is element-indexed (its last axis), optionally with a leading time axis; it is
    reshaped to broadcast against the data's element axis and, for a per-step mask, the
    variable's time axis — so a layer axis in between is spanned without the mask carrying one.

    The data's element axis is the last axis, except for a trailing-time variable (`time`
    last, e.g. `(n_face, time)`), where it is the axis before time — the layout
    :attr:`MeshVariable.time_axis_index` already describes and the rest of the module keys off, so a
    mask applies correctly whichever way the variable stores time.

    Args:
        var: The variable supplying the mask (`var.active` must not be `None`).
        values: The already float, `nodata`-blanked values to mask.

    Returns:
        np.ndarray: A new array (`np.where` always allocates) with dry elements set to NaN.
    """
    masked = np.asarray(values, dtype="float64")
    mask = var._mask_by_step().astype(bool)
    ndim = masked.ndim
    time_axis = var.time_axis_index
    trailing_time = time_axis is not None and time_axis == ndim - 1 and ndim >= 2
    elem_axis = ndim - 2 if trailing_time else ndim - 1
    target = [1] * ndim
    target[elem_axis] = masked.shape[elem_axis]
    reshaped = mask
    if var.active_has_time and time_axis is not None and ndim >= 2:
        target[time_axis] = masked.shape[time_axis]
        if elem_axis < time_axis:
            # The mask is stored (time, element); this variable puts element before time, so
            # transpose it to (element, time) before reshaping into the broadcast target.
            reshaped = mask.T
    return np.where(reshaped.reshape(target), masked, np.nan)


def _without_time_metadata(attributes: dict) -> dict:
    """`attributes` with the time-coordinate keys removed.

    A time-collapsing operation leaves a result that is no longer indexed by time, so its
    stamps, CF units and calendar describe nothing on the now-static variable and are dropped.

    Args:
        attributes: A variable's attributes.

    Returns:
        dict: A copy without `time_values`, `time_units` or `calendar`.
    """
    return {
        key: value
        for key, value in attributes.items()
        if key not in ("time_values", TIME_UNITS_ATTR, TIME_CALENDAR_ATTR)
    }


def _variable_time_coord(var: MeshVariable) -> list:
    """The time coordinate of one variable, falling back to its own positions.

    The along-time members used to take the coordinate from the dataset, which is the **first**
    temporal variable's. A mesh file may legitimately hold temporal variables of different
    lengths — a per-timestep map variable beside a per-output-interval one — and applying one
    variable's coordinate to another either failed with a raw numpy message naming nothing or,
    where the lengths happened to agree, silently transformed against the wrong stamps.

    A variable whose stored stamps do not match its own step count is treated as unstamped,
    since a mismatched coordinate is no more trustworthy than a missing one.

    Args:
        var: The variable whose coordinate to read.

    Returns:
        list: The variable's own stamps, or `range(n_time_steps)` when it carries none.
    """
    stamps = var.attributes.get("time_values")
    if stamps is not None and len(stamps) == var.n_time_steps:
        result = list(stamps)
    else:
        if stamps is not None:
            # Falling back is not a missing answer but a differently scaled one: a derivative
            # comes out per step instead of per second, which is the same number of orders of
            # magnitude wrong as the interval. Silence would make that undetectable.
            warnings.warn(
                f"{var.name!r} stores {len(stamps)} time stamp(s) for "
                f"{var.n_time_steps} step(s), so they cannot be trusted as the coordinate. "
                f"Falling back to step positions, which means rates come out per step rather "
                f"than per second.",
                UserWarning,
                stacklevel=3,
            )
        result = list(range(var.n_time_steps))
    return result


def _fitted_dimensions(
    var: MeshVariable, ndim: int, axis: int, axis_name: str
) -> tuple[str, ...]:
    """Dimension names for a fit result, with the time axis replaced by `axis_name`.

    Names are synthesised when the source variable carries none, as one built by a driver may
    not. That matters for correctness rather than tidiness: :attr:`MeshVariable.time_axis_index`
    falls back to "the leading axis of a >1-D array" when there are no names, so a
    `(deg + 1, n_face)` fit would otherwise report `has_time == True` and be reduced over
    its coefficient axis as though that were time.

    Args:
        var: The variable being fitted.
        ndim: Dimension count of the fitted array.
        axis: The axis the fit ran along.
        axis_name: Name for the axis that replaces it.

    Returns:
        tuple: One name per axis, none of which matches the time-name patterns.
    """
    if var.dimensions and len(var.dimensions) == ndim:
        names = [
            axis_name if position == axis else dim
            for position, dim in enumerate(var.dimensions)
        ]
    else:
        names = []
        for position in range(ndim):
            if position == axis:
                names.append(axis_name)
            elif position == ndim - 1:
                names.append(var.location)
            else:
                # A middle axis of a layered variable is the layer axis, not an element one -
                # naming it for the location would claim it holds faces. `dim{n}` says only
                # "an axis", which is all that is known here, and matters because none of
                # these names may look like a time axis (see the note above).
                names.append(f"dim{position}")
    return tuple(names)


def _static_from(
    var: MeshVariable,
    data: np.typing.NDArray,
    time_axis: int,
    nodata: float | None = None,
    active: np.ndarray | None = _KEEP_ACTIVE,
) -> MeshVariable:
    """A static (time-collapsed) copy of `var` carrying `data`.

    Drops the time dimension (at `time_axis`) from the variable's `dimensions` so the
    result reports `has_time == False`, and takes its shape from `data`. Used by
    :meth:`pyramids.netcdf.ugrid.engines.selection._MeshSelection.reduce` when a reduction collapses the time axis.

    Args:
        var: The source temporal variable.
        data: The reduced values, with the time axis already gone.
        time_axis: The index of the time dimension in `var.dimensions` that was collapsed.
        nodata: The no-data value the result declares. Defaults to `None`, which keeps the
            source's — a reduction that introduces its own sentinel (`all` / `any` emit
            the `255` flag) passes it so the result does not hide that value as data.
        active: The active (wet/dry) mask the result carries. Left unset, the source's mask is
            carried *implicitly* and validated against the collapsed shape by
            :func:`_consistent_active` — so a static mask survives a time reduction while a
            per-step mask (which no longer aligns once the time axis is gone) is dropped. A
            single-step collapse passes the step's slice of the mask explicitly so it stays
            aligned; pass `None` to force-drop it.

    Returns:
        MeshVariable: The static result.
    """
    new_dims = (
        tuple(d for i, d in enumerate(var.dimensions) if i != time_axis)
        if var.dimensions
        else ()
    )
    # Copy the attributes (never alias — the same invariant MeshVariable.with_data keeps),
    # and drop the whole time coordinate (`time_values`, CF units, calendar): the time axis
    # is gone, so they describe nothing on the now-static variable.
    attributes = _without_time_metadata(var.attributes)
    return MeshVariable(
        name=var.name,
        location=var.location,
        mesh_name=var.mesh_name,
        shape=data.shape,
        attributes=attributes,
        nodata=var.nodata if nodata is None else nodata,
        units=var.units,
        standard_name=var.standard_name,
        dimensions=new_dims,
        # Implicit carry validated against the collapsed shape; an explicit mask trusted.
        active=(
            _consistent_active(var.active, data) if active is _KEEP_ACTIVE else active
        ),
        _data=data,
    )


def _refuse_mask(selector: Any, operation: str) -> None:
    """Refuse a true/false mask where positions are expected.

    `True` and `False` convert to 1 and 0, so a mask would pick those two positions again and again
    instead of the ones it marks.

    Args:
        selector: What the caller passed: a position, a `slice` or a sequence.
        operation: The method, named in the message.

    Raises:
        TypeError: `selector` is a boolean, or holds booleans only.
    """
    if not isinstance(selector, slice) and np.asarray(selector).dtype == np.bool_:
        raise TypeError(
            f"{operation} takes positions, not a true/false mask. Use np.flatnonzero(mask) for the "
            f"positions a mask marks."
        )


def _collapse_variable_to_step(var: MeshVariable, index: int) -> MeshVariable:
    """One time step of a temporal variable, as a static (time-collapsed) variable.

    The shared body of the two single-step collapses — :meth:`MeshDataset.sel_time` and
    :meth:`MeshDataset._collapse_to_step` (reached by `isel(time=index)`) — so they cannot
    drift. A leading-time variable reads only the requested slab from disk (the lazy
    single-step read of #982); a variable whose time axis is not leading is taken with
    :func:`numpy.take` on its own `time_index`. The result drops the time dimension via
    :func:`_static_from`, which also strips the now-meaningless time coordinate.

    Args:
        var: The temporal variable to collapse (caller has checked `var.has_time`).
        index: The time position to take (0-based; a negative index counts from the end).

    Returns:
        MeshVariable: The static variable holding that step.

    Raises:
        ValueError: The variable has neither eager data nor a loader to read from.
        IndexError: `index` is out of range for the time axis.
    """
    if not var.has_data_source:
        raise ValueError(f"Variable {var.name!r} has no loaded data to select.")
    axis = cast("int", var.time_axis_index)
    if axis == 0:
        # Leading time: the windowed read pulls only this slab from disk (#982).
        # `_read_time_window` is the raw-slab primitive `sel_time` wrapped; used directly so
        # `sel_time` has no internal caller and can be retyped/deprecated on its own.
        step = np.asarray(var._read_time_window(index, None))
    else:
        step = np.take(np.asarray(var.data), index, axis=axis)
    return _static_from(var, step, axis, active=var._time_sliced_active(index, None))


def _require_one_time_length(variables: dict[str, MeshVariable]) -> None:
    """Refuse a dataset whose temporal variables disagree about the number of steps.

    The writer registers a single `time` dimension, sized from the first temporal variable,
    so a ragged dataset cannot be written at all. Without this check it failed inside GDAL
    instead — `arrayStartIdx[0] + (count[0]-1) * arrayStep[0] >= 2` — which says nothing
    about which variables disagree or why.

    Such a dataset is easy to produce on purpose: coarsening or interpolating one named
    variable re-bins its axis and leaves the others alone. Reading one is legitimate (a mesh
    file may hold a per-timestep variable beside a per-interval one, which the along-time
    members handle per variable); it is only writing that cannot represent it.

    Args:
        variables: The data variables about to be written.

    Raises:
        ValueError: Two or more temporal variables report different step counts.
    """
    lengths: dict[str, int] = {
        name: var.n_time_steps for name, var in variables.items() if var.has_time
    }
    distinct = sorted(set(lengths.values()))
    if len(distinct) > 1:
        shown = ", ".join(
            f"{name!r}={steps}" for name, steps in sorted(lengths.items())
        )
        raise ValueError(
            f"to_file(): the temporal variables do not share the same number of time steps "
            f"({shown}), and the file format has one time dimension to write them against. "
            f"Apply the same along-time operation to every variable - call it without "
            f"variable_name - or write the variables to separate files."
        )


@dataclass(frozen=True)
class MeshMetadata:
    """Full metadata summary for a UGRID dataset.

    Aggregates topology information, data variable inventory,
    global attributes, and mesh element counts for display
    and inspection purposes.

    Attributes:
        mesh_topologies: List of parsed mesh topologies in the file.
        data_variables: Mapping of variable name to location.
        global_attributes: File-level NetCDF attributes.
        conventions: Conventions string (e.g., "CF-1.8 UGRID-1.0").
        n_nodes: Total number of mesh nodes.
        n_faces: Total number of mesh faces.
        n_edges: Total number of mesh edges.
    """

    mesh_topologies: tuple[MeshTopologyInfo, ...] = ()
    data_variables: dict[str, str] = field(default_factory=dict)
    global_attributes: dict[str, Any] = field(default_factory=dict)
    conventions: str | None = None
    n_nodes: int = 0
    n_faces: int = 0
    n_edges: int = 0


__getattr__ = renamed_module_attributes(
    __name__, "0.100.0", UgridMetadata="MeshMetadata"
)
