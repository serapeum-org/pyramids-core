"""Combine MPI-partitioned meshes into one global mesh (issue #1762).

Unstructured solvers run on N MPI domains and write one output file per domain -- D-Flow FM
``<name>_0000_map.nc``, ``<name>_0001_map.nc``, ...; SCHISM, SELAFIN and ADCIRC have the same
shape. Each file holds that domain's own faces *plus* duplicated **ghost** copies of its
neighbours', so post-processing has to stitch them: drop the ghosts, fuse the seam nodes the
partitions share, re-index connectivity onto the combined mesh, and carry each field's data
onto the global elements.

This module owns that algorithm and returns the rebuilt ``(mesh, data_variables)`` rather than a
``MeshDataset``, so it stays independent of :mod:`pyramids.netcdf.ugrid.dataset` -- the same
split :mod:`pyramids.netcdf.ugrid.spatial` uses (STR-3, it breaks the import cycle). The
caller, :meth:`~pyramids.netcdf.ugrid.MeshDataset.combine_partitions`, wraps the parts back into
a dataset.

Per-partition ghost removal is **not** re-implemented here: a partition's owner faces are a face
subset, so :func:`pyramids.netcdf.ugrid.spatial.subset_mesh_by_faces` already does the node
renumbering, edge filtering and data slicing. What this module adds is the cross-partition
union those subsets cannot do.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.models import MeshVariable
from pyramids.netcdf.ugrid.spatial import subset_mesh_by_faces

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

    Args:
        node_x: Node x-coordinates.
        node_y: Node y-coordinates.
        node_tol: Grid size to snap onto, or ``None`` for exact coordinates.

    Returns:
        np.ndarray: One key per node, as a structured pair.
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
    """Stitch partition datasets into one global mesh, dropping ghosts and fusing seam nodes.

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
        tuple: ``(mesh, data_variables)`` of the combined global mesh.

    Raises:
        ValueError: If ``partitions`` is empty, a partition's mesh is not a 2-D mesh, a
            partition lacks ``owner``, ``domains`` has a different length, a variable is
            edge-located (edge identity across partitions needs an edge global id, which the
            formats this targets do not write), or a partition owns no faces -- see
            :func:`_owner_faces`, which refuses that rather than letting an empty subset reach
            the face ordering.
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
        for name in partition.keys():
            if partition[name].location == "edge":
                raise ValueError(
                    f"partition {index} carries the edge-located variable {name!r}; an edge "
                    f"cannot be matched across partitions without a global edge id, so "
                    f"combining would silently mis-assign its values. Drop it first with "
                    f"`drop_variables`."
                )

    subsets = [
        subset_mesh_by_faces(partition, _owner_faces(partition, owner, domain))
        for partition, domain in zip(partitions, ids)
    ]

    all_keys = [_node_keys(mesh.node_x, mesh.node_y, node_tol) for mesh, _ in subsets]
    stacked = np.concatenate(all_keys, axis=0) if all_keys else np.empty((0, 2))
    # `unique` over the stacked keys fuses a seam node the partitions both carry: `inverse`
    # maps every partition-local node onto its global index in one pass, which is the
    # cross-partition step the per-partition subsets cannot do.
    _, first_index, inverse = np.unique(
        stacked, axis=0, return_index=True, return_inverse=True
    )
    inverse = np.asarray(inverse).reshape(-1)
    global_node_x = np.concatenate([mesh.node_x for mesh, _ in subsets])[first_index]
    global_node_y = np.concatenate([mesh.node_y for mesh, _ in subsets])[first_index]

    face_rows: list[np.ndarray] = []
    offset = 0
    width = max(
        (mesh.face_node_connectivity.data.shape[1] for mesh, _ in subsets), default=1
    )
    for mesh, _ in subsets:
        rows = mesh.face_node_connectivity.data
        fill = rows == mesh.face_node_connectivity.fill_value
        mapped = np.full((rows.shape[0], width), -1, dtype=np.intp)
        local = inverse[offset + rows]
        mapped[:, : rows.shape[1]] = np.where(fill, -1, local)
        face_rows.append(mapped)
        offset += mesh.n_node
    global_faces = (
        np.concatenate(face_rows, axis=0)
        if face_rows
        else np.empty((0, width), dtype=np.intp)
    )

    order = _face_order(subsets, partitions, ids, owner, global_id)
    global_faces = global_faces[order]

    mesh = Mesh2d(
        node_x=global_node_x,
        node_y=global_node_y,
        face_node_connectivity=Connectivity(
            data=global_faces,
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )
    variables = _combine_variables(subsets, inverse, len(global_node_x), order)
    return mesh, variables


def _face_order(
    subsets: list[tuple[Mesh2d, dict[str, MeshVariable]]],
    partitions: Sequence[Any],
    ids: Sequence[int],
    owner: str,
    global_id: str | None,
) -> np.ndarray:
    """Order for the combined faces -- by global cell id when every partition supplies one.

    Args:
        subsets: The per-partition owner-face subsets.
        partitions: The source partitions, for their global-id variable.
        ids: Each partition's domain id.
        owner: Name of the owning-domain variable.
        global_id: Name of the global cell id variable, or ``None``.

    Returns:
        np.ndarray: Permutation to apply to the concatenated faces.
    """
    total = sum(mesh.n_face for mesh, _ in subsets)
    result = np.arange(total)
    # Bound to a local so the `is not None` test narrows the type for the indexing below;
    # mypy cannot carry the narrowing across the `all(...)` generator.
    name = global_id
    if name is not None and all(name in partition.keys() for partition in partitions):
        pieces = [
            np.asarray(variables[name].data).reshape(-1) for _, variables in subsets
        ]
        if sum(piece.size for piece in pieces) == total:
            result = np.argsort(np.concatenate(pieces), kind="stable")
    return result


def _combine_variables(
    subsets: list[tuple[Mesh2d, dict[str, MeshVariable]]],
    inverse: np.ndarray,
    n_global_node: int,
    order: np.ndarray,
) -> dict[str, MeshVariable]:
    """Carry each partition's fields onto the global elements.

    A face-located field is the concatenation of the per-partition owner slices, reordered to
    global face order. A node-located field is scattered through the same node map the mesh
    used, so a seam node carried by two partitions is written once per partition with the same
    value. A field missing from any partition is dropped with a warning rather than left
    half-length, which would leave the dataset internally inconsistent.

    Args:
        subsets: The per-partition owner-face subsets.
        inverse: Partition-local node index -> global node index, concatenated.
        n_global_node: Node count of the combined mesh.
        order: Permutation taking concatenated faces to global face order.

    Returns:
        dict: The combined data variables.
    """
    shared = set(subsets[0][1])
    for _, variables in subsets[1:]:
        shared &= set(variables)
    for _, variables in subsets:
        for name in sorted(set(variables) - shared):
            warnings.warn(
                f"dropping variable {name!r} from the combined mesh: it is missing from at "
                f"least one partition, so it cannot cover every global element.",
                stacklevel=3,
            )

    combined: dict[str, MeshVariable] = {}
    for name in sorted(shared):
        template = subsets[0][1][name]
        if template.location == "face":
            pieces = [np.asarray(v[name].data) for _, v in subsets]
            combined[name] = template.with_data(
                np.concatenate(pieces, axis=-1)[..., order]
            )
        elif template.location == "node":
            pieces = [np.asarray(v[name].data) for _, v in subsets]
            head = pieces[0]
            target = np.empty(head.shape[:-1] + (n_global_node,), dtype=head.dtype)
            offset = 0
            for mesh, variables in subsets:
                values = np.asarray(variables[name].data)
                target[..., inverse[offset : offset + mesh.n_node]] = values
                offset += mesh.n_node
            combined[name] = template.with_data(target)
        else:
            combined[name] = template
    return combined
