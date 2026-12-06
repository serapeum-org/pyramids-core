"""Combine MPI-partitioned meshes into one global mesh (issue #1762).

Unstructured solvers run on N MPI domains and write one output file per domain -- D-Flow FM
``<name>_0000_map.nc``, ``<name>_0001_map.nc``, ...; SCHISM, SELAFIN and ADCIRC have the same
shape. Each file holds that domain's own faces *plus* duplicated **ghost** copies of its
neighbours', so post-processing has to stitch them: drop the ghosts, fuse the seam nodes and
seam edges the partitions share, re-index connectivity onto the combined mesh, and carry each
field's data onto the global elements.

This module owns that algorithm and returns the rebuilt ``(mesh, data_variables)`` rather than a
``MeshDataset``, so it stays independent of :mod:`pyramids.netcdf.ugrid.dataset` -- the same
split :mod:`pyramids.netcdf.ugrid.spatial` uses (STR-3, it breaks the import cycle). The
caller, :meth:`~pyramids.netcdf.ugrid.MeshDataset.combine_partitions`, wraps the parts back into
a dataset.

What the combined mesh carries is exactly what the per-partition face subsets it is built from
carry: node coordinates, face and edge connectivity, and the face/edge centre coordinates.
``face_edge``, ``face_face`` and ``edge_face`` connectivity are already gone before this module
sees a subset.

One consequence is worth knowing: a node referenced by an edge but by **no face** does not
survive a face subset, so its edge does not either -- measured on
``tests/data/netcdf/ugrid/ugrid.nc``, which has exactly one such node (node 3446), giving
8916 -> 8915 nodes and 17270 -> 17269 edges. That is the subsetter's established behaviour for
every crop/clip/isel, not something the stitch introduces.

Per-partition ghost removal is **not** re-implemented here: a partition's owner faces are a face
subset, so :func:`pyramids.netcdf.ugrid.spatial.subset_mesh_by_faces` already does the node
renumbering, edge filtering and data slicing. What this module adds is the cross-partition
union those subsets cannot do.
"""

from __future__ import annotations

import pathlib
import sys
import warnings
from collections.abc import Sequence
from types import FrameType
from typing import Any

import numpy as np

from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.models import MeshVariable
from pyramids.netcdf.ugrid.spatial import subset_mesh_by_faces

# The pyramids source tree, used to find the first frame outside it.
_PYRAMIDS_SRC = str(pathlib.Path(__file__).resolve().parents[2])


def _caller_stacklevel(default: int = 2) -> int:
    """Frames to skip so a warning is attributed to the caller, not to pyramids.

    A fixed ``stacklevel`` cannot serve this module: the dropped-variable warning is reachable
    at two depths -- :func:`combine_partitions` called directly, which this module's own doctest
    demonstrates and CI runs, and one frame deeper through
    :meth:`~pyramids.netcdf.ugrid.MeshDataset.combine_partitions`. A constant measured for the
    facade lands outside the user's stack entirely on a direct call, which also breaks
    de-duplication, since ``__warningregistry__`` keys on the attributed location.

    Mirrors :func:`pyramids.dataset.ops.io._caller_stacklevel`, which solves the same problem
    for a method reachable at four depths.

    Args:
        default: Returned when every frame is inside pyramids -- an internal caller, where there
            is no user frame to blame.

    Returns:
        int: The ``stacklevel`` attributing the warning to the first frame outside the package.
    """
    depth = 1
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        if not frame.f_code.co_filename.startswith(_PYRAMIDS_SRC):
            return depth
        frame = frame.f_back
        depth += 1
    return default


#: Per-face owning-domain variable D-Flow FM writes; a face is a ghost where this is not the
#: partition's own domain. Other codes differ, so the name is a parameter (issue #1762).
DEFAULT_OWNER_VARIABLE = "mesh2d_flowelem_domain"

#: Per-face global cell id D-Flow FM writes. Used only to order the combined faces, so the
#: result is deterministic and matches the single-domain numbering.
DEFAULT_GLOBAL_ID_VARIABLE = "mesh2d_flowelem_globalnr"


def _owner_faces(partition: Any, owner: str, domain: int) -> list[int]:
    """Face indices a partition owns, i.e. the ones that are not ghosts.

    Args:
        partition: One partition dataset.
        owner: Name of the per-face owning-domain variable.
        domain: This partition's own domain id.

    Returns:
        list[int]: Indices of the owned faces, ascending.

    Raises:
        ValueError: If the partition does not carry ``owner``, or it is not face-located.
    """
    if owner not in partition.keys():
        raise ValueError(
            f"partition for domain {domain} does not carry the owning-domain variable "
            f"{owner!r}, so its ghost faces cannot be identified; pass `owner=` naming the "
            f"variable this format uses. Available: {sorted(partition.keys())}."
        )
    var = partition[owner]
    if var.location != "face":
        raise ValueError(
            f"the owning-domain variable {owner!r} must be face-located to mark ghost faces, "
            f"but it is {var.location!r}-located."
        )
    values = np.asarray(var.data)
    if values.ndim != 1:
        raise ValueError(
            f"the owning-domain variable {owner!r} must be one value per face, but its shape "
            f"is {values.shape}; a time-varying owner is not a partition map."
        )
    owned = [int(i) for i in np.flatnonzero(values.astype(np.int64) == domain)]
    if not owned:
        # Almost always a `domains=` mapping mistake -- files numbered `_0001_` onwards read
        # with ids taken from the filename, against an owner variable counting from zero. Left
        # to run, the empty subset reached the face ordering as a bare `KeyError` on the
        # global-id variable, or (with `global_id=None`) silently emptied `shared` so *every*
        # variable was dropped with a misleading "missing from at least one partition" warning.
        # Skipping the partition instead would return a global mesh quietly missing a whole
        # domain's faces, so this refuses and shows the ids that are actually present.
        present = sorted({int(v) for v in values.astype(np.int64)})
        raise ValueError(
            f"the partition mapped to domain {domain} owns no faces: every one of its "
            f"{values.size} faces is a ghost. The owning-domain values present are {present}; "
            f"pass `domains=` matching them (list position is assumed otherwise)."
        )
    return owned


def _node_keys(
    node_x: np.ndarray, node_y: np.ndarray, node_tol: float | None
) -> np.ndarray:
    """Fusing keys for a subset's nodes -- equal keys are the same global node.

    Exact coordinates are the default and are correct for partition files written from one
    global mesh: the solver writes a seam node's coordinates identically into every domain that
    touches it, so the bit patterns match. ``node_tol`` snaps onto a grid of that size instead,
    which fuses nodes that disagree in the last bits -- but two nodes straddling a grid line
    stay separate, so it is a cheap approximation rather than a true radius match.

    It errs in the other, more dangerous direction too: a tolerance of the order of the mesh's
    node spacing can fuse nodes that are genuinely distinct. Which tolerances do is not settled
    by the ratio to that spacing, because grid-snapping stays injective only while the
    coordinates line up with the snapped grid -- so the boundary is alignment, not spacing.
    Measured on the unit-spaced strip: ``node_tol=1.0`` is accepted and gives the right mesh
    while the nodes sit on integers, and refused -- 6 owned nodes collapsing to 4 -- once the
    same mesh is offset by half a cell; and ``1.1``, which is *above* the spacing, is still
    accepted, while ``1.25`` is already refused. A caller need not reason about any of that --
    :func:`combine_partitions` refuses the collapsing case either way rather than returning a
    degenerate mesh, by checking that each partition's own nodes survive the fuse as distinct
    global nodes.

    Args:
        node_x: Node x-coordinates.
        node_y: Node y-coordinates.
        node_tol: Grid size to snap onto, or ``None`` for exact coordinates.

    Returns:
        np.ndarray: One row of ``(x, y)`` per node -- a plain two-column array, which is what
        ``np.unique(..., axis=0)`` fuses on; not a structured dtype.
    """
    if node_tol is None:
        keys = np.stack([node_x, node_y], axis=1)
    else:
        keys = np.stack(
            [np.round(node_x / node_tol), np.round(node_y / node_tol)], axis=1
        )
    return keys


def combine_partitions(
    partitions: Sequence[Any],
    *,
    owner: str = DEFAULT_OWNER_VARIABLE,
    global_id: str | None = DEFAULT_GLOBAL_ID_VARIABLE,
    domains: Sequence[int] | None = None,
    node_tol: float | None = None,
) -> tuple[Mesh2d, dict[str, MeshVariable]]:
    """Stitch partition datasets into one global mesh, dropping ghosts and fusing the seams.

    Seam nodes are fused on their coordinates and seam edges on their fused node pair, so an
    element two partitions both carry appears once rather than twice. The combined faces are
    ordered by ``global_id`` when every partition supplies one value per owned face, and kept
    in partition order otherwise.

    Only the *faces* get that global ordering, because only they have a global id to sort by.
    Nodes and edges come out in the fuse's own order -- deterministic for a given input, but
    not the numbering a single-domain file of the same mesh would use. Compare a combined
    result against such a file per element (nodes by coordinate, edges by their endpoint
    pair), never by array position: on a two-domain split of a 17269-edge mesh, 2168 edge
    positions differed while every edge still carried its own correct value.

    Args:
        partitions: One dataset per MPI domain. Their meshes are *not* the same mesh, which is
            why :meth:`~pyramids.netcdf.ugrid.MeshDataset.merge` and
            :meth:`~pyramids.netcdf.ugrid.MeshDataset.concat` cannot do this.
        owner: Name of the per-face owning-domain variable. Defaults to the D-Flow FM name.
        global_id: Name of the per-face global cell id, used only to order the combined faces.
            ``None``, or a name absent from any partition, keeps partition order instead.
        domains: Each partition's own domain id, in the order the partitions are given.
            ``None`` means the list position is the domain id, which is the FM convention
            (``_0000_``, ``_0001_``, ...).
        node_tol: Grid size for fusing seam nodes whose coordinates disagree in the last bits.
            ``None`` (the default) fuses on exact coordinates.

    Returns:
        tuple: ``(mesh, data_variables)`` of the combined global mesh. The mesh carries node
        coordinates, face and edge connectivity and the face/edge centre coordinates -- each of
        those every partition's subset supplies, the rest ``None``. Every variable shared by all
        the partitions is carried onto the global elements through the map for its own location,
        with its active mask moved the same way; one missing from any partition is dropped with
        a warning.

    Raises:
        ValueError: If ``partitions`` is empty; if ``domains`` has a different length from
            ``partitions`` or repeats an id (two partitions mapped to one domain would write
            that domain's faces twice and drop another's); if a partition's mesh is not a
            :class:`~pyramids.netcdf.ugrid.Mesh2d`; or if a partition's ``owner`` variable is
            missing, not face-located, not one value per face, or marks every one of that
            partition's faces as a ghost -- see :func:`_owner_faces`, which refuses the last
            rather than letting an empty subset reach the face ordering. Also if ``node_tol``
            fuses nodes within a single partition, which would leave degenerate faces, or if a
            partition carries a **volume**-located variable: the face subsetter refuses that,
            with a message naming ``crop`` / ``clip`` / ``isel`` rather than this call, because
            a ragged 3-D mesh is a ``Mesh2d`` carrying a volume topology and so passes the
            2-D check above. Collapse it first with ``collapse_layer(k)``.

    Examples:
        Two domains over the same two quads, each owning one face and carrying the other as a
        ghost. The two seam nodes *and* the seam edge they share are fused, so a two-quad strip
        comes back out -- 6 nodes and 7 edges, not the 8 and 8 a concatenation of the two owner
        subsets would give:

        ```python
        >>> import numpy as np
        >>> from pyramids.netcdf.ugrid import Connectivity, Mesh2d, MeshDataset
        >>> from pyramids.netcdf.ugrid.models import MeshVariable
        >>> def partition():
        ...     mesh = Mesh2d(
        ...         node_x=np.array([0.0, 1.0, 2.0] * 2),
        ...         node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        ...         face_node_connectivity=Connectivity(
        ...             data=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
        ...             fill_value=-1,
        ...             cf_role="face_node_connectivity",
        ...             original_start_index=0,
        ...         ),
        ...         edge_node_connectivity=Connectivity(
        ...             data=np.array(
        ...                 [[0, 1], [0, 3], [1, 2], [1, 4], [2, 5], [3, 4], [4, 5]]
        ...             ),
        ...             fill_value=-1,
        ...             cf_role="edge_node_connectivity",
        ...             original_start_index=0,
        ...         ),
        ...     )
        ...     owner = MeshVariable(
        ...         name="mesh2d_flowelem_domain",
        ...         location="face",
        ...         mesh_name="mesh2d",
        ...         shape=(2,),
        ...         attributes={},
        ...         _data=np.array([0.0, 1.0]),
        ...     )
        ...     return MeshDataset(
        ...         mesh=mesh,
        ...         data_variables={"mesh2d_flowelem_domain": owner},
        ...         global_attributes={},
        ...         crs_wkt=None,
        ...     )
        >>> mesh, variables = combine_partitions([partition(), partition()], global_id=None)
        >>> mesh.n_face, mesh.n_node, mesh.n_edge
        (2, 6, 7)
        >>> sorted(variables)
        ['mesh2d_flowelem_domain']

        ```

        There is nothing to stitch without partitions, so an empty sequence is refused rather
        than returning an empty mesh:

        ```python
        >>> from pyramids.netcdf.ugrid.partitions import combine_partitions
        >>> combine_partitions([])
        Traceback (most recent call last):
            ...
        ValueError: combine_partitions() got an empty list of partitions; there is nothing to combine.

        ```

    See Also:
        pyramids.netcdf.ugrid.MeshDataset.combine_partitions: The facade that wraps the result
            back into a dataset, carrying the first partition's attributes, CRS and layer
            coordinate.
        pyramids.netcdf.ugrid.spatial.subset_mesh_by_faces: The per-partition owner-face
            subset this builds on.
    """
    if len(partitions) == 0:
        raise ValueError(
            "combine_partitions() got an empty list of partitions; there is nothing to "
            "combine."
        )
    if domains is not None and len(domains) != len(partitions):
        raise ValueError(
            f"domains has {len(domains)} entries but {len(partitions)} partitions were given; "
            f"pass one domain id per partition, or omit it to use list position."
        )
    ids = list(range(len(partitions))) if domains is None else [int(d) for d in domains]
    if len(set(ids)) != len(ids):
        # Two partitions mapped to one domain both claim that domain's faces as owned, so the
        # overlap is written twice and the domains nobody claims vanish -- it returned a
        # plausible three-face mesh for a four-face strip, with one global id duplicated and
        # two absent. The length check above catches the other half of the same mistake, and
        # `_owner_faces`' refusal does not fire here because neither partition is empty.
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(
            f"domains has duplicate id(s) {repeated}: each partition must map to a distinct "
            f"domain, or the faces one of them owns are written twice and another domain's are "
            f"dropped. Given: {ids}."
        )

    for index, partition in enumerate(partitions):
        if not isinstance(partition.mesh, Mesh2d):
            raise ValueError(
                f"partition {index} carries a {type(partition.mesh).__name__}; combining "
                f"partitions is defined for 2-D meshes, whose faces the owning-domain variable "
                f"marks as owned or ghost."
            )

    subsets = [
        subset_mesh_by_faces(partition, _owner_faces(partition, owner, domain))
        for partition, domain in zip(partitions, ids)
    ]

    all_keys = [_node_keys(mesh.node_x, mesh.node_y, node_tol) for mesh, _ in subsets]
    # No empty fallbacks here or below: `combine_partitions` refuses an empty `partitions`
    # and `_owner_faces` refuses a partition that owns no faces, so every subset has >= 1 face.
    stacked = np.concatenate(all_keys, axis=0)
    # `unique` over the stacked keys fuses a seam node the partitions both carry: `inverse`
    # maps every partition-local node onto its global index in one pass, which is the
    # cross-partition step the per-partition subsets cannot do.
    _, first_index, inverse = np.unique(
        stacked, axis=0, return_index=True, return_inverse=True
    )
    inverse = np.asarray(inverse).reshape(-1)
    # A partition's own nodes are distinct by construction, so fusing any two of them is always
    # an error -- an exact invariant, which a coordinate tolerance never is. Without this,
    # `node_tol=2.0` on a unit-spaced strip returned a 3-node/4-face mesh whose every face row
    # was degenerate (face 0 was one node four times) with the y extent collapsed, and `Mesh2d`
    # accepts that happily. The caller cannot know the mesh's smallest node spacing up front,
    # which is why this needs a guard rather than a docstring warning.
    offset = 0
    for index, (mesh, _) in enumerate(subsets):
        collapsed = np.unique(inverse[offset : offset + mesh.n_node]).size
        if collapsed != mesh.n_node:
            raise ValueError(
                f"node_tol={node_tol!r} fused nodes within partition {index} itself, which "
                f"would leave degenerate faces: its {mesh.n_node} owned nodes collapsed to "
                f"{collapsed}. Use a tolerance below the mesh's smallest node spacing, or omit "
                f"it to fuse on exact coordinates."
            )
        offset += mesh.n_node
    global_node_x = np.concatenate([mesh.node_x for mesh, _ in subsets])[first_index]
    global_node_y = np.concatenate([mesh.node_y for mesh, _ in subsets])[first_index]

    face_rows: list[np.ndarray] = []
    offset = 0
    width = max(mesh.face_node_connectivity.data.shape[1] for mesh, _ in subsets)
    for mesh, _ in subsets:
        rows = mesh.face_node_connectivity.data
        fill = rows == mesh.face_node_connectivity.fill_value
        mapped = np.full((rows.shape[0], width), -1, dtype=np.intp)
        local = inverse[offset + rows]
        mapped[:, : rows.shape[1]] = np.where(fill, -1, local)
        face_rows.append(mapped)
        offset += mesh.n_node
    global_faces = np.concatenate(face_rows, axis=0)

    order = _face_order(subsets, global_id)
    global_faces = global_faces[order]
    global_edges, edge_inverse = _fuse_edges(subsets, inverse)

    mesh = Mesh2d(
        node_x=global_node_x,
        node_y=global_node_y,
        face_node_connectivity=Connectivity(
            data=global_faces,
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
        edge_node_connectivity=None
        if global_edges is None
        else Connectivity(
            data=global_edges,
            fill_value=-1,
            cf_role="edge_node_connectivity",
            original_start_index=0,
        ),
        face_x=_gather_face_coord(subsets, "face_x", order),
        face_y=_gather_face_coord(subsets, "face_y", order),
        edge_x=_scatter_edge_coord(subsets, "edge_x", edge_inverse, global_edges),
        edge_y=_scatter_edge_coord(subsets, "edge_y", edge_inverse, global_edges),
    )
    variables = _combine_variables(
        subsets, inverse, len(global_node_x), order, edge_inverse, global_edges
    )
    return mesh, variables


def _fuse_edges(
    subsets: list[tuple[Mesh2d, dict[str, MeshVariable]]],
    inverse: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Fuse the partitions' edges by their global node pair.

    An edge has no global id in these formats, but it does not need one: once the nodes are
    fused, an edge *is* its pair of global node indices, so the same ``np.unique`` that fuses
    the seam nodes fuses the seam edges. Sorting each pair first makes the match independent of
    the direction each partition happened to store it in.

    Args:
        subsets: The per-partition owner-face subsets.
        inverse: Partition-local node index -> global node index, concatenated.

    Returns:
        tuple: ``(global_edges, edge_inverse)``, or ``(None, None)`` when any partition's subset
        carries no edge topology -- a global edge set built from only some of the partitions
        would describe edges that do not exist.
    """
    pairs: list[np.ndarray] = []
    offset = 0
    complete = True
    for mesh, _ in subsets:
        enc = mesh.edge_node_connectivity
        if enc is None:
            complete = False
        else:
            pairs.append(np.sort(inverse[offset + enc.data], axis=1))
        offset += mesh.n_node
    result: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
    if complete and pairs:
        stacked = np.concatenate(pairs, axis=0)
        unique_edges, edge_inverse = np.unique(stacked, axis=0, return_inverse=True)
        result = (unique_edges, np.asarray(edge_inverse).reshape(-1))
    return result


def _gather_face_coord(
    subsets: list[tuple[Mesh2d, dict[str, MeshVariable]]],
    attribute: str,
    order: np.ndarray,
) -> np.ndarray | None:
    """Concatenate a per-face coordinate across subsets and put it in global face order.

    Args:
        subsets: The per-partition owner-face subsets.
        attribute: ``"face_x"`` or ``"face_y"``.
        order: Permutation taking concatenated faces to global face order.

    Returns:
        np.ndarray | None: The combined coordinate, or ``None`` when any subset lacks it.
    """
    values = [getattr(mesh, attribute) for mesh, _ in subsets]
    result = None
    if all(v is not None for v in values):
        result = np.concatenate(values)[order]
    return result


def _scatter_edge_coord(
    subsets: list[tuple[Mesh2d, dict[str, MeshVariable]]],
    attribute: str,
    edge_inverse: np.ndarray | None,
    global_edges: np.ndarray | None,
) -> np.ndarray | None:
    """Scatter a per-edge coordinate onto the fused edges.

    A seam edge is written once per partition that carries it, with the same value, so the last
    write wins harmlessly -- the same reasoning the node scatter relies on.

    Args:
        subsets: The per-partition owner-face subsets.
        attribute: ``"edge_x"`` or ``"edge_y"``.
        edge_inverse: Partition-local edge index -> global edge index, or ``None``.
        global_edges: The fused edge table, or ``None``.

    Returns:
        np.ndarray | None: The combined coordinate, or ``None`` when the edges were not fused or
        any subset lacks it.
    """
    values = [getattr(mesh, attribute) for mesh, _ in subsets]
    result = None
    if (
        edge_inverse is not None
        and global_edges is not None
        and all(v is not None for v in values)
    ):
        target = np.empty(len(global_edges), dtype=np.asarray(values[0]).dtype)
        offset = 0
        for value in values:
            count = len(np.asarray(value))
            target[edge_inverse[offset : offset + count]] = np.asarray(value)
            offset += count
        result = target
    return result


def _face_order(
    subsets: list[tuple[Mesh2d, dict[str, MeshVariable]]],
    global_id: str | None,
) -> np.ndarray:
    """Order for the combined faces -- by global cell id when every partition supplies one.

    The concatenation order is kept unless ``global_id`` names a variable present in every
    subset *and* supplying exactly one value per owned face; anything shorter or longer is not
    a per-face id. The sort is stable, so faces sharing an id keep partition order.

    Args:
        subsets: The per-partition owner-face subsets.
        global_id: Name of the global cell id variable, or ``None``.

    Returns:
        np.ndarray: Permutation to apply to the concatenated faces.
    """
    total = sum(mesh.n_face for mesh, _ in subsets)
    result = np.arange(total)
    # Bound to a local so the `is not None` test narrows the type for the indexing below;
    # mypy cannot carry the narrowing across the `all(...)` generator.
    name = global_id
    if name is not None and all(name in variables for _, variables in subsets):
        pieces = [
            np.asarray(variables[name].data).reshape(-1) for _, variables in subsets
        ]
        if sum(piece.size for piece in pieces) == total:
            result = np.argsort(np.concatenate(pieces), kind="stable")
    return result


def _combine_masks(
    subsets: list[tuple[Mesh2d, dict[str, MeshVariable]]],
    name: str,
    location: str,
    inverse: np.ndarray,
    order: np.ndarray,
    edge_inverse: np.ndarray | None,
    n_global_node: int,
    n_global_edge: int | None,
) -> np.ndarray | None:
    """Move a variable's active (wet/dry) mask exactly the way its data moves.

    A mask is per-element, so it has to be permuted and scattered with the values it describes.
    Carried untouched it either fails ``_consistent_active``'s length check and vanishes (N > 1)
    or -- worse -- survives at full length while the data is permuted (N == 1), so a dry element
    reads as wet and a wet one as dry. ``None`` is returned when any partition lacks the mask,
    because a mask covering only some elements is not a mask.

    Args:
        subsets: The per-partition owner-face subsets.
        name: Variable name.
        location: ``"face"``, ``"node"`` or ``"edge"``.
        inverse: Partition-local node index -> global node index.
        order: Permutation taking concatenated faces to global face order.
        edge_inverse: Partition-local edge index -> global edge index, or ``None``.
        n_global_node: Node count of the combined mesh.
        n_global_edge: Edge count of the combined mesh, or ``None``.

    Returns:
        np.ndarray | None: The combined mask, or ``None`` when it cannot be built.
    """
    masks = [variables[name].active for _, variables in subsets]
    result: np.ndarray | None = None
    if all(mask is not None for mask in masks):
        if location == "face":
            result = np.concatenate([np.asarray(m) for m in masks], axis=-1)[..., order]
        elif location == "node":
            head = np.asarray(masks[0])
            target = np.empty(head.shape[:-1] + (n_global_node,), dtype=bool)
            offset = 0
            for (mesh, _), mask in zip(subsets, masks):
                target[..., inverse[offset : offset + mesh.n_node]] = np.asarray(mask)
                offset += mesh.n_node
            result = target
        # The false arm here is unreachable via the facade for the same reason the edge arm of
        # `_combine_variables` is -- see the comment there.
        elif (
            location == "edge"
            and edge_inverse is not None
            and n_global_edge is not None
        ):
            head = np.asarray(masks[0])
            target = np.empty(head.shape[:-1] + (n_global_edge,), dtype=bool)
            offset = 0
            for mask in masks:
                values = np.asarray(mask)
                count = values.shape[-1]
                target[..., edge_inverse[offset : offset + count]] = values
                offset += count
            result = target
    return result


def _scatter_variable(
    subsets: list[tuple[Mesh2d, dict[str, MeshVariable]]],
    name: str,
    index_map: np.ndarray,
    counts: list[int],
    n_global: int,
) -> np.ndarray:
    """Scatter a per-element field onto the global elements through ``index_map``.

    The node and edge paths through :func:`_combine_variables` differ only in which map and
    which per-partition counts they use, so they share this. A seam element two partitions both
    carry is written once per partition with the same value, which is why a plain overwrite is
    safe -- the reasoning the node coordinates already rely on.

    Args:
        subsets: The per-partition owner-face subsets.
        name: Variable name, present in every subset.
        index_map: Partition-local element index -> global element index, concatenated.
        counts: Element count of each partition, in order.
        n_global: Element count of the combined mesh.

    Returns:
        np.ndarray: The combined values, shaped on the global element axis.
    """
    head = np.asarray(subsets[0][1][name].data)
    target = np.empty(head.shape[:-1] + (n_global,), dtype=head.dtype)
    offset = 0
    for (_, variables), count in zip(subsets, counts):
        target[..., index_map[offset : offset + count]] = np.asarray(
            variables[name].data
        )
        offset += count
    return target


def _dropped_names(
    subsets: list[tuple[Mesh2d, dict[str, MeshVariable]]],
) -> tuple[set[str], list[str]]:
    """Split the subsets' variable names into those every one carries and those some lack.

    Args:
        subsets: The per-partition owner-face subsets.

    Returns:
        tuple: ``(shared, dropped)``. ``dropped`` is sorted and lists each name once however
        many partitions carry it -- iterating the subsets instead warned once per partition
        that *had* the variable.
    """
    names = [set(variables) for _, variables in subsets]
    shared = set(names[0])
    for other in names[1:]:
        shared &= other
    present: set[str] = set()
    for other in names:
        present |= other
    return shared, sorted(present - shared)


def _combine_variables(
    subsets: list[tuple[Mesh2d, dict[str, MeshVariable]]],
    inverse: np.ndarray,
    n_global_node: int,
    order: np.ndarray,
    edge_inverse: np.ndarray | None = None,
    global_edges: np.ndarray | None = None,
) -> dict[str, MeshVariable]:
    """Carry each partition's fields onto the global elements.

    A face-located field is the concatenation of the per-partition owner slices, reordered to
    global face order. A node-located field is scattered through the same node map the mesh
    used, and an edge-located one through the fused edge map, so a seam element carried by two
    partitions is written once per partition with the same value. A field at any other location
    is carried through unchanged. Each field's active mask travels the same route as its own
    data -- see :func:`_combine_masks`. A field missing from any partition is dropped with a
    warning rather than left half-length, which would leave the dataset internally
    inconsistent.

    Args:
        subsets: The per-partition owner-face subsets.
        inverse: Partition-local node index -> global node index, concatenated.
        n_global_node: Node count of the combined mesh.
        order: Permutation taking concatenated faces to global face order.
        edge_inverse: Partition-local edge index -> global edge index, or ``None`` when the
            edges were not fused -- an edge-located field is then dropped with a warning.
        global_edges: The fused edge table, or ``None`` when the edges were not fused.

    Returns:
        dict: The combined data variables. A variable with no element location is carried
        through from the first partition verbatim, since there is nothing to recombine.
    """
    shared, dropped = _dropped_names(subsets)
    for name in dropped:
        warnings.warn(
            f"dropping variable {name!r} from the combined mesh: it is missing from at "
            f"least one partition, so it cannot cover every global element.",
            # Computed, not a constant: reachable both through the facade and by a direct call
            # to `combine_partitions`, which differ by one frame, and a fixed value measured
            # for either lands outside the other's caller. See `_caller_stacklevel`.
            stacklevel=_caller_stacklevel(),
        )

    node_counts = [mesh.n_node for mesh, _ in subsets]
    n_global_edge = None if global_edges is None else len(global_edges)
    combined: dict[str, MeshVariable] = {}
    for name in sorted(shared):
        template = subsets[0][1][name]
        location = template.location
        unfused_edge = location == "edge" and (
            edge_inverse is None or global_edges is None
        )
        if unfused_edge:
            # Unreachable through `MeshDataset.combine_partitions` today: the face subsetter
            # already drops an edge-located variable from any partition whose mesh lacks
            # `edge_node_connectivity` (its own warning fires instead, from `spatial.py`), so
            # such a variable never arrives here shared across every subset. Kept as insurance
            # against that upstream behaviour changing, and exercised by a direct call.
            warnings.warn(
                f"dropping edge-located variable {name!r} from the combined mesh: not every "
                f"partition carries edge topology, so its edges cannot be matched across them.",
                stacklevel=_caller_stacklevel(),
            )
            continue
        if location == "face":
            pieces = [np.asarray(v[name].data) for _, v in subsets]
            data = np.concatenate(pieces, axis=-1)[..., order]
        elif location == "edge":
            # Narrowed for mypy, which cannot carry the guard above through a flag computed
            # outside the branch.
            assert edge_inverse is not None and n_global_edge is not None
            counts = [np.asarray(v[name].data).shape[-1] for _, v in subsets]
            data = _scatter_variable(subsets, name, edge_inverse, counts, n_global_edge)
        elif location == "node":
            data = _scatter_variable(subsets, name, inverse, node_counts, n_global_node)
        else:
            # No element axis to recombine -- a scalar or time-only field. Carried from the
            # first partition verbatim.
            combined[name] = template
            continue
        combined[name] = template.with_data(
            data,
            active=_combine_masks(
                subsets,
                name,
                location,
                inverse,
                order,
                edge_inverse,
                n_global_node,
                n_global_edge,
            ),
        )
    return combined
