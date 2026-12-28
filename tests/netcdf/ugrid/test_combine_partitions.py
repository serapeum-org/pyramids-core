"""#1762: combine MPI-partitioned meshes into one global mesh.

Unstructured solvers write one file per MPI domain, each carrying its own faces plus
duplicated *ghost* copies of its neighbours'. Post-processing needs the single global mesh, so
the partitions have to be stitched: ghosts dropped using the owning-domain variable, seam nodes
fused rather than duplicated, connectivity re-indexed onto the combined mesh, and each field's
data carried onto the global faces.

The fixtures here cut a known 4-face strip into two overlapping partitions, so the combined
result can be compared against the single-domain mesh it was cut from -- that equality is the
issue's definition of done.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyramids.netcdf.ugrid import Connectivity, Mesh1d, Mesh2d, MeshDataset
from pyramids.netcdf.ugrid import partitions as partitions_module
from pyramids.netcdf.ugrid.models import LayerCoordinate, MeshVariable
from pyramids.netcdf.ugrid.partitions import (
    _caller_stacklevel,
    _combine_masks,
    _combine_variables,
    _owner_faces,
    _scatter_edge_coord,
    combine_partitions,
)
from pyramids.netcdf.ugrid.spatial import subset_mesh_by_faces

pytestmark = pytest.mark.core

OWNER = "mesh2d_flowelem_domain"


def _strip(
    x_left: float, n_faces: int, *, owners, values, global_ids=None
) -> MeshDataset:
    """A row of unit quads, with the per-face owning-domain variable a partition carries.

    Args:
        x_left: x of the strip's left edge, so two strips can overlap at a seam.
        n_faces: Number of quads in the row.
        owners: Owning domain of each face; a face is a ghost where this is not the
            partition's own domain.
        values: Per-face ``waterlevel`` values, the field carried onto the global mesh.
        global_ids: Optional per-face global cell ids.

    Returns:
        MeshDataset: One partition.
    """
    n_x = n_faces + 1
    node_x = np.array([x_left + i for i in range(n_x)] * 2, dtype=float)
    node_y = np.array([0.0] * n_x + [1.0] * n_x, dtype=float)
    faces = np.array([[i, i + 1, n_x + i + 1, n_x + i] for i in range(n_faces)])
    mesh = Mesh2d(
        node_x=node_x,
        node_y=node_y,
        face_node_connectivity=Connectivity(
            data=faces,
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )
    fields = {OWNER: owners, "waterlevel": values}
    if global_ids is not None:
        fields["mesh2d_flowelem_globalnr"] = global_ids
    variables = {
        name: MeshVariable(
            name=name,
            location="face",
            mesh_name="mesh2d",
            shape=(n_faces,),
            attributes={},
            _data=np.asarray(data, dtype=float),
        )
        for name, data in fields.items()
    }
    return MeshDataset(
        mesh=mesh,
        data_variables=variables,
        global_attributes={},
        crs_wkt=None,
    )


def _single_domain() -> MeshDataset:
    """The un-partitioned 4-face strip the two partitions are cut from."""
    return _strip(0.0, 4, owners=[0, 0, 1, 1], values=[1.0, 2.0, 3.0, 4.0])


def _two_partitions() -> list[MeshDataset]:
    """The same strip as two domains, each carrying one ghost face at the seam.

    Domain 0 owns faces 0-1 and carries face 2 as a ghost; domain 1 owns faces 2-3 and
    carries face 1 as a ghost. Their node sets overlap in the two seam nodes at x=2.
    """
    p0 = _strip(0.0, 3, owners=[0, 0, 1], values=[1.0, 2.0, 3.0], global_ids=[0, 1, 2])
    p1 = _strip(1.0, 3, owners=[0, 1, 1], values=[2.0, 3.0, 4.0], global_ids=[1, 2, 3])
    return [p0, p1]


def _rebuild(partition: MeshDataset, variables: dict[str, MeshVariable]) -> MeshDataset:
    """The same partition, carrying ``variables`` in place of its own.

    Args:
        partition: The partition whose mesh is reused.
        variables: The data variables the rebuilt partition carries.

    Returns:
        MeshDataset: The rebuilt partition.
    """
    return MeshDataset(
        mesh=partition.mesh,
        data_variables=variables,
        global_attributes={},
        crs_wkt=None,
    )


def _face_centroids_x(mesh: Mesh2d) -> list[float]:
    """x of every face centroid, ascending, ignoring the padding a ragged row carries.

    Args:
        mesh: The combined mesh.

    Returns:
        list[float]: One rounded centroid x per face, sorted.
    """
    rows = mesh.face_node_connectivity.data
    return sorted(round(float(mesh.node_x[row[row >= 0]].mean()), 6) for row in rows)


def _with_bed_level(partition: MeshDataset) -> MeshDataset:
    """The partition plus a node-located ``bedlevel`` field derived from its coordinates.

    ``10 * x + y`` is distinct per node *and* identical in every partition that carries that
    node, so the two copies of a seam node agree -- which is exactly what a scatter onto the
    fused nodes has to preserve. Deriving it from both axes (not x alone) also means a swapped
    coordinate would change the expected values.

    Args:
        partition: The partition to extend.

    Returns:
        MeshDataset: The partition carrying ``bedlevel``.
    """
    variables = {name: partition[name] for name in partition.keys()}
    node_x, node_y = partition.mesh.node_x, partition.mesh.node_y
    variables["bedlevel"] = MeshVariable(
        name="bedlevel",
        location="node",
        mesh_name="mesh2d",
        shape=(node_x.size,),
        attributes={},
        _data=10.0 * node_x + node_y,
    )
    return _rebuild(partition, variables)


def _three_partitions() -> list[MeshDataset]:
    """A six-face strip as three domains, each sharing one seam with its neighbour.

    Domain 0 owns the faces spanning x 0-2, domain 1 those spanning x 2-4 and domain 2 those
    spanning x 4-6; every partition also carries its neighbours' faces as ghosts. Two seams
    (x=2 and x=4) rather than one is the point: the node offset the face remap runs across the
    partitions is only ever wrong past the second one.

    Returns:
        list[MeshDataset]: The three partitions, in domain order.
    """
    return [
        _strip(0.0, 3, owners=[0, 0, 1], values=[1.0, 2.0, 3.0], global_ids=[0, 1, 2]),
        _strip(
            1.0,
            4,
            owners=[0, 1, 1, 2],
            values=[2.0, 3.0, 4.0, 5.0],
            global_ids=[1, 2, 3, 4],
        ),
        _strip(3.0, 3, owners=[1, 2, 2], values=[4.0, 5.0, 6.0], global_ids=[3, 4, 5]),
    ]


def _face_dataset(node_x, node_y, faces, *, owners, values, global_ids) -> MeshDataset:
    """A partition built from explicit arrays, for a mesh ``_strip``'s quads cannot describe.

    Args:
        node_x: Node x-coordinates.
        node_y: Node y-coordinates.
        faces: Face-node connectivity rows, all of the same width.
        owners: Owning domain of each face.
        values: Per-face ``waterlevel`` values.
        global_ids: Per-face global cell ids.

    Returns:
        MeshDataset: One partition.
    """
    mesh = Mesh2d(
        node_x=np.asarray(node_x, dtype=float),
        node_y=np.asarray(node_y, dtype=float),
        face_node_connectivity=Connectivity(
            data=np.asarray(faces),
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )
    fields = {
        OWNER: owners,
        "waterlevel": values,
        "mesh2d_flowelem_globalnr": global_ids,
    }
    variables = {
        name: MeshVariable(
            name=name,
            location="face",
            mesh_name="mesh2d",
            shape=(len(owners),),
            attributes={},
            _data=np.asarray(data, dtype=float),
        )
        for name, data in fields.items()
    }
    return MeshDataset(
        mesh=mesh,
        data_variables=variables,
        global_attributes={},
        crs_wkt=None,
    )


def _ragged_partitions() -> list[MeshDataset]:
    """Two triangles (domain 1) and two quads (domain 0), so the row widths disagree.

    Each partition file declares its own maximum face size, so a triangle-only domain writes a
    three-column connectivity table and a quad-only domain a four-column one. The triangles are
    handed over first so the combined width has to be the maximum over *all* partitions rather
    than the first one's. The two meet at the seam nodes (2, 0) and (2, 1).

    Returns:
        list[MeshDataset]: ``[triangles, quads]`` -- deliberately not in domain order.
    """
    triangles = _face_dataset(
        [2.0, 3.0, 4.0, 2.0, 3.0],
        [0.0, 0.0, 0.0, 1.0, 1.0],
        [[0, 1, 3], [1, 2, 4]],
        owners=[1, 1],
        values=[3.0, 4.0],
        global_ids=[2, 3],
    )
    quads = _face_dataset(
        [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        owners=[0, 0],
        values=[1.0, 2.0],
        global_ids=[0, 1],
    )
    return [triangles, quads]


def _mixed_face_partitions() -> list[MeshDataset]:
    """Two domains whose *own* face tables mix a quad and a triangle, so each row is padded.

    Different from :func:`_ragged_partitions`, where each partition is uniform and only the two
    widths disagree. Here every table is four columns wide and the triangle rows carry a fill
    value inside them, which is the only case where the face remap has to put a fill back after
    mapping the row through the node map. The domains meet at the node (2, 0).

    Returns:
        list[MeshDataset]: The two partitions, in domain order.
    """
    left = _face_dataset(
        [0.0, 1.0, 2.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 1.0],
        [[0, 1, 4, 3], [1, 2, 4, -1]],
        owners=[0, 0],
        values=[1.0, 2.0],
        global_ids=[0, 1],
    )
    right = _face_dataset(
        [2.0, 3.0, 4.0, 2.0, 3.0],
        [0.0, 0.0, 0.0, 1.0, 1.0],
        [[0, 1, 4, 3], [1, 2, 4, -1]],
        owners=[1, 1],
        values=[3.0, 4.0],
        global_ids=[2, 3],
    )
    return [left, right]


class TestCombinePartitionsRoundTrip:
    """Combining the partitions reconstructs the mesh they were cut from (#1762)."""

    def test_the_global_face_count_is_the_sum_of_owner_faces(self):
        """Ghost faces are dropped, so no face is counted twice."""
        combined = MeshDataset.combine_partitions(_two_partitions())
        assert combined.mesh.n_face == _single_domain().mesh.n_face == 4

    def test_seam_nodes_are_fused_not_duplicated(self):
        """The two partitions share the seam nodes; the global mesh holds one copy of each.

        Six nodes per owner-subset and two shared at the seam gives ten, not twelve.
        """
        combined = MeshDataset.combine_partitions(_two_partitions())
        assert combined.mesh.n_node == _single_domain().mesh.n_node == 10

    def test_field_values_land_on_the_right_global_faces(self):
        """Each field's data is carried onto the global faces, in global face order."""
        combined = MeshDataset.combine_partitions(_two_partitions())
        np.testing.assert_allclose(
            combined["waterlevel"].data, _single_domain()["waterlevel"].data
        )

    def test_the_combined_connectivity_describes_the_same_geometry(self):
        """Re-indexed faces must reference the fused nodes, not the per-partition ones."""
        combined = MeshDataset.combine_partitions(_two_partitions())
        faces = combined.mesh.face_node_connectivity.data
        assert faces.max() < combined.mesh.n_node, (
            "a face references a node index outside the combined mesh"
        )
        centroids = sorted(
            round(float(combined.mesh.node_x[row].mean()), 6) for row in faces
        )
        assert centroids == [0.5, 1.5, 2.5, 3.5], centroids


class TestCombinePartitionsConfiguration:
    """The owner / global-id names and the domain mapping are parameters (#1762)."""

    def test_a_non_fm_owner_variable_name_is_honoured(self):
        """Other codes name the owning-domain variable differently, so it is a parameter."""
        renamed = []
        for part in _two_partitions():
            variables = {
                ("subdomain" if name == OWNER else name): var
                for name, var in ((n, part[n]) for n in part.keys())
            }
            renamed.append(
                MeshDataset(
                    mesh=part.mesh,
                    data_variables=variables,
                    global_attributes={},
                    crs_wkt=None,
                )
            )
        combined = MeshDataset.combine_partitions(renamed, owner="subdomain")
        assert combined.mesh.n_face == 4

    def test_explicit_domain_ids_override_list_position(self):
        """``domains=`` names each partition's own domain when position does not.

        The partitions are handed over in reverse, so position alone would mark the wrong
        faces as ghosts. Asserting the field in **global** order (not sorted) is deliberate:
        sorting would hide whether the global-id ordering ran at all.
        """
        p1, p0 = _two_partitions()[1], _two_partitions()[0]
        combined = MeshDataset.combine_partitions([p1, p0], domains=[1, 0])
        assert combined.mesh.n_face == 4
        np.testing.assert_allclose(combined["waterlevel"].data, [1.0, 2.0, 3.0, 4.0])

    def test_the_global_id_orders_faces_against_partition_order(self):
        """Faces come back in global-id order even when concatenation order differs.

        Reversed partitions concatenate to global ids [2, 3, 0, 1]; ordering by the global id
        is what turns that back into the single-domain numbering. Without it the field would
        read [3.0, 4.0, 1.0, 2.0].
        """
        p0, p1 = _two_partitions()
        combined = MeshDataset.combine_partitions([p1, p0], domains=[1, 0])
        np.testing.assert_allclose(
            combined["mesh2d_flowelem_globalnr"].data, [0.0, 1.0, 2.0, 3.0]
        )
        np.testing.assert_allclose(combined["waterlevel"].data, [1.0, 2.0, 3.0, 4.0])

    def test_without_a_global_id_partition_order_is_kept(self):
        """``global_id=None`` falls back to partition order rather than failing."""
        combined = MeshDataset.combine_partitions(_two_partitions(), global_id=None)
        assert combined.mesh.n_face == 4
        np.testing.assert_allclose(combined["waterlevel"].data, [1.0, 2.0, 3.0, 4.0])

    def test_a_tolerance_fuses_nodes_that_differ_in_the_last_bits(self):
        """``node_tol`` fuses a seam whose coordinates are not bit-identical."""
        p0, p1 = _two_partitions()
        shifted = Mesh2d(
            node_x=p1.mesh.node_x + 1e-12,
            node_y=p1.mesh.node_y,
            face_node_connectivity=p1.mesh.face_node_connectivity,
        )
        nudged = MeshDataset(
            mesh=shifted,
            data_variables={n: p1[n] for n in p1.keys()},
            global_attributes={},
            crs_wkt=None,
        )
        assert MeshDataset.combine_partitions([p0, nudged]).mesh.n_node == 12, (
            "exact fusing should not merge the nudged seam"
        )
        assert (
            MeshDataset.combine_partitions([p0, nudged], node_tol=1e-6).mesh.n_node
            == 10
        )

    def test_a_global_id_that_is_not_one_value_per_face_falls_back_to_partition_order(
        self,
    ):
        """A ``(n_time, n_face)`` global id is not an order, so partition order is kept.

        ``_face_order`` only sorts when the global ids it gathered total one per combined
        face. A time-varying global cell id reaches that guard with twice as many values, and
        using it anyway would index the faces with a permutation of the wrong length. The
        reversed partitions therefore stay in partition order -- ``[3.0, 4.0, 1.0, 2.0]``, not
        the single-domain ``[1.0, 2.0, 3.0, 4.0]`` the one-per-face id produces.
        """
        parts = []
        for part in _two_partitions():
            variables = {name: part[name] for name in part.keys()}
            ids = np.asarray(part["mesh2d_flowelem_globalnr"].data)
            variables["mesh2d_flowelem_globalnr"] = MeshVariable(
                name="mesh2d_flowelem_globalnr",
                location="face",
                mesh_name="mesh2d",
                shape=(2, ids.size),
                attributes={},
                _data=np.stack([ids, ids]),
            )
            parts.append(_rebuild(part, variables))
        combined = MeshDataset.combine_partitions([parts[1], parts[0]], domains=[1, 0])
        assert combined.mesh.n_face == 4
        np.testing.assert_allclose(combined["waterlevel"].data, [3.0, 4.0, 1.0, 2.0])


class TestCombinePartitionsRefusals:
    """What cannot be combined is refused with a message naming the cause (#1762)."""

    def test_an_empty_list_is_refused(self):
        """There is nothing to combine, so say so rather than return an empty mesh."""
        with pytest.raises(ValueError, match="empty list"):
            MeshDataset.combine_partitions([])

    def test_a_missing_owner_variable_names_itself_and_the_alternatives(self):
        """Without the owning-domain variable, ghosts cannot be identified at all."""
        bare = [
            MeshDataset(
                mesh=part.mesh,
                data_variables={"waterlevel": part["waterlevel"]},
                global_attributes={},
                crs_wkt=None,
            )
            for part in _two_partitions()
        ]
        with pytest.raises(ValueError, match=OWNER):
            MeshDataset.combine_partitions(bare)

    def test_a_mismatched_domains_length_is_refused(self):
        """One domain id per partition, or none at all."""
        partitions = _two_partitions()
        with pytest.raises(ValueError, match="one domain id per partition"):
            MeshDataset.combine_partitions(partitions, domains=[0])

    def test_an_edge_field_without_edge_topology_is_dropped_before_the_combine(self):
        """A partition with an edge field but no edge topology loses it in the face subset.

        The warning this catches comes from ``spatial.py``'s subsetter -- *"dropping
        edge-located variable ... from the subset: the mesh has no edge_node_connectivity"* --
        not from the combine, which therefore never sees the variable. Verified by reading the
        recorded warning's origin; naming it here so the test is not mistaken for evidence of
        the combine's own edge handling, which :class:`TestEdgeTopologyAndFields` covers.

        This replaces a refusal of the whole call, whose stated reason ("an edge cannot be
        matched across partitions without a global edge id") was untrue once the nodes are
        fused, and which rejected the repo's own FM-shaped ``ugrid.nc`` outright.
        """
        parts = _two_partitions()
        first = parts[0]
        variables = {n: first[n] for n in first.keys()}
        variables["edge_flux"] = MeshVariable(
            name="edge_flux",
            location="edge",
            mesh_name="mesh2d",
            shape=(1,),
            attributes={},
            _data=np.array([0.0]),
        )
        parts[0] = MeshDataset(
            mesh=first.mesh,
            data_variables=variables,
            global_attributes={},
            crs_wkt=None,
        )
        with pytest.warns(UserWarning, match="edge_flux"):
            combined = MeshDataset.combine_partitions(parts)
        assert "edge_flux" not in combined.keys()
        assert combined.mesh.n_face == 4, "the rest of the combine still works"

    def test_a_variable_missing_from_one_partition_is_dropped_with_a_warning(self):
        """A half-length field would leave the combined dataset internally inconsistent."""
        parts = _two_partitions()
        extra = {n: parts[0][n] for n in parts[0].keys()}
        extra["only_here"] = parts[0]["waterlevel"]
        parts[0] = MeshDataset(
            mesh=parts[0].mesh,
            data_variables=extra,
            global_attributes={},
            crs_wkt=None,
        )
        with pytest.warns(UserWarning, match="only_here"):
            combined = MeshDataset.combine_partitions(parts)
        assert "only_here" not in combined.keys()

    def test_a_non_face_located_owner_variable_is_refused(self):
        """A node-located owner cannot mark faces as owned or ghost, so it is not a map.

        The refusal is separate from the missing-variable one: the variable is present under
        the expected name, but its values are one per node. Taking it anyway would read node
        indices as face indices.
        """
        parts = []
        for part in _two_partitions():
            variables = {name: part[name] for name in part.keys()}
            variables[OWNER] = MeshVariable(
                name=OWNER,
                location="node",
                mesh_name="mesh2d",
                shape=(part.mesh.n_node,),
                attributes={},
                _data=np.zeros(part.mesh.n_node),
            )
            parts.append(_rebuild(part, variables))
        with pytest.raises(ValueError, match="must be face-located"):
            MeshDataset.combine_partitions(parts)

    def test_a_time_varying_owner_variable_is_refused(self):
        """Ownership is a static partition map, so a ``(n_time, n_face)`` owner is refused.

        ``flatnonzero`` over a 2-D owner yields flat positions, which past the first time step
        exceed the face count -- the faces kept would be nonsense rather than the owned ones.
        """
        parts = []
        for part in _two_partitions():
            variables = {name: part[name] for name in part.keys()}
            owners = np.asarray(part[OWNER].data)
            variables[OWNER] = MeshVariable(
                name=OWNER,
                location="face",
                mesh_name="mesh2d",
                shape=(2, owners.size),
                attributes={},
                _data=np.stack([owners, owners]),
            )
            parts.append(_rebuild(part, variables))
        with pytest.raises(ValueError, match="one value per face"):
            MeshDataset.combine_partitions(parts)

    def test_a_one_dimensional_mesh_partition_is_refused(self):
        """Combining is defined over faces, which a 1-D network does not have.

        The partition carries a well-formed owning-domain variable, so the only thing wrong
        with it is the mesh -- and the message has to name that rather than blame the variable.
        """
        network = Mesh1d.from_arrays(
            np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([[0, 1], [1, 2]]),
        )
        owner = MeshVariable(
            name=OWNER,
            location="face",
            mesh_name="mesh1d",
            shape=(2,),
            attributes={},
            _data=np.zeros(2),
        )
        partition = MeshDataset(
            mesh=network,
            data_variables={OWNER: owner},
            global_attributes={},
            crs_wkt=None,
        )
        with pytest.raises(ValueError, match="Mesh1d"):
            MeshDataset.combine_partitions([partition])


class TestCombinePartitionsVariableLocations:
    """Each location carries onto the global elements its own way (#1762)."""

    def test_a_node_located_field_is_scattered_onto_the_fused_nodes(self):
        """A node field follows the node map the mesh used, not a plain concatenation.

        The two partitions carry twelve node values between them for ten global nodes, so
        concatenating would be both the wrong length and the wrong order. ``bedlevel`` is
        ``10 * x + y``, and the combined nodes come back in lexicographic ``(x, y)`` order, so
        every global node's value is pinned exactly.
        """
        parts = [_with_bed_level(part) for part in _two_partitions()]
        combined = MeshDataset.combine_partitions(parts)
        bed = combined["bedlevel"].data
        assert bed.shape == (10,), f"expected one value per fused node, got {bed.shape}"
        np.testing.assert_allclose(
            bed, [0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0]
        )
        np.testing.assert_allclose(
            bed, 10.0 * combined.mesh.node_x + combined.mesh.node_y
        )

    def test_a_seam_node_keeps_the_value_both_partitions_agree_on(self):
        """The seam node is written once per partition; both writes must agree.

        Both partitions carry the nodes at x=2 and give them the same value, so the fused node
        must hold it -- and there must be exactly one node per seam position to hold it in.
        """
        parts = [_with_bed_level(part) for part in _two_partitions()]
        combined = MeshDataset.combine_partitions(parts)
        seam = np.flatnonzero(combined.mesh.node_x == 2.0)
        assert seam.tolist() == [4, 5], f"expected two fused seam nodes, got {seam}"
        np.testing.assert_allclose(combined["bedlevel"].data[seam], [20.0, 21.0])

    def test_a_variable_with_no_location_is_carried_through_whole(self):
        """A variable on no mesh element has nothing to re-index, so it is passed through.

        A scalar such as a solver time step is neither per-face nor per-node. It must survive
        the combine unchanged rather than be dropped or stretched to the global face count.
        """
        parts = []
        for part in _two_partitions():
            variables = {name: part[name] for name in part.keys()}
            variables["timestep"] = MeshVariable(
                name="timestep",
                location=None,
                mesh_name="mesh2d",
                shape=(1,),
                attributes={"units": "s"},
                _data=np.array([42.0]),
            )
            parts.append(_rebuild(part, variables))
        combined = MeshDataset.combine_partitions(parts)
        assert "timestep" in combined.keys(), "a non-located variable was dropped"
        assert combined["timestep"].location is None
        np.testing.assert_allclose(combined["timestep"].data, [42.0])


class TestCombinePartitionsThreeDomains:
    """Three domains, so the node offset has to stay right past the second seam (#1762)."""

    def test_three_partitions_fuse_every_seam_exactly_once(self):
        """Six faces over fourteen nodes: both seams fused, neither partition's nodes stranded.

        Three owner subsets of six nodes each stack to eighteen; fusing the two shared pairs
        leaves fourteen. The centroids then prove the re-indexed faces still describe the
        original strip -- a node offset that stopped accumulating would place a later
        partition's faces on the first partition's nodes.
        """
        combined = MeshDataset.combine_partitions(_three_partitions())
        assert combined.mesh.n_face == 6, f"got {combined.mesh.n_face} faces"
        assert combined.mesh.n_node == 14, f"got {combined.mesh.n_node} nodes"
        assert combined.mesh.face_node_connectivity.data.max() < combined.mesh.n_node
        assert _face_centroids_x(combined.mesh) == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]

    def test_three_partitions_carry_their_fields_in_global_order(self):
        """Fields land in global-id order even when the partitions arrive shuffled.

        The partitions are handed over as domains 2, 0, 1, which concatenates the global ids to
        ``[4, 5, 0, 1, 2, 3]``. Asserting the unsorted field is deliberate: in domain order the
        concatenation is already sorted, so only a shuffled order can tell the global-id
        ordering apart from doing nothing.
        """
        parts = _three_partitions()
        combined = MeshDataset.combine_partitions(
            [parts[2], parts[0], parts[1]], domains=[2, 0, 1]
        )
        np.testing.assert_allclose(
            combined["waterlevel"].data, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        )
        np.testing.assert_allclose(
            combined["mesh2d_flowelem_globalnr"].data, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        )

    def test_a_node_field_scatters_correctly_across_three_domains(self):
        """The node map's running offset also has to survive past the second partition.

        The face remap and the node-field scatter keep their own offsets, so a scatter offset
        that stops accumulating is invisible with two partitions (its second offset is right by
        coincidence) and only shows from the third on. All fourteen fused nodes must hold
        ``10 * x + y``.
        """
        parts = [_with_bed_level(part) for part in _three_partitions()]
        combined = MeshDataset.combine_partitions(parts)
        bed = combined["bedlevel"].data
        assert bed.shape == (14,), f"expected one value per fused node, got {bed.shape}"
        np.testing.assert_allclose(
            bed, 10.0 * combined.mesh.node_x + combined.mesh.node_y
        )
        np.testing.assert_allclose(bed[:4], [0.0, 1.0, 10.0, 11.0])
        np.testing.assert_allclose(bed[-4:], [50.0, 51.0, 60.0, 61.0])


class TestCombinePartitionsRaggedFaces:
    """Partitions whose face tables have different widths (#1762)."""

    def test_a_narrower_partition_is_padded_to_the_combined_width(self):
        """Triangles and quads combine into one table padded with the fill value.

        The triangle partition writes three columns and the quad partition four, and the
        triangles are passed first, so the combined width must be the maximum over both. Each
        row keeps its own node count -- padding a triangle to four real nodes, or truncating a
        quad to three, would silently change the geometry.
        """
        combined = MeshDataset.combine_partitions(_ragged_partitions(), domains=[1, 0])
        rows = combined.mesh.face_node_connectivity.data
        assert rows.shape == (4, 4), f"expected a 4x4 face table, got {rows.shape}"
        assert combined.mesh.face_node_connectivity.fill_value == -1
        assert [int((row >= 0).sum()) for row in rows] == [4, 4, 3, 3]
        assert combined.mesh.n_node == 9, f"got {combined.mesh.n_node} nodes"
        assert rows.max() < combined.mesh.n_node

    def test_a_partition_whose_own_faces_differ_in_size_keeps_its_padding(self):
        """A fill inside a partition's own row must still be a fill after the remap.

        Every node index is mapped through the node map, fill cells included -- a fill maps to
        whatever node happens to sit at that position, so the remap has to write the fill value
        back over it. Left unrestored, each triangle would gain a fourth, arbitrary corner that
        reads as a real node.
        """
        combined = MeshDataset.combine_partitions(_mixed_face_partitions())
        rows = combined.mesh.face_node_connectivity.data
        assert combined.mesh.n_node == 9, f"got {combined.mesh.n_node} nodes"
        assert [int((row >= 0).sum()) for row in rows] == [4, 3, 4, 3]
        np.testing.assert_array_equal(
            rows,
            [[0, 2, 3, 1], [2, 4, 3, -1], [4, 6, 7, 5], [6, 8, 7, -1]],
        )
        np.testing.assert_allclose(combined["waterlevel"].data, [1.0, 2.0, 3.0, 4.0])

    def test_a_ragged_combine_keeps_each_face_where_it_was(self):
        """The padded rows still describe the triangles and quads they came from.

        A centroid is the cheapest proof that a row's node indices survived the remap: a fill
        column read as a real node would drag the triangle centroids towards node 0, and the
        field values would no longer sit on the faces they belong to.
        """
        combined = MeshDataset.combine_partitions(_ragged_partitions(), domains=[1, 0])
        assert _face_centroids_x(combined.mesh) == [
            0.5,
            1.5,
            2.333333,
            3.333333,
        ]
        np.testing.assert_allclose(combined["waterlevel"].data, [1.0, 2.0, 3.0, 4.0])


class TestAPartitionThatOwnsNothing:
    """A domain id matching no owner value is a mapping mistake, not an empty mesh (#1762)."""

    @staticmethod
    def _mismatched() -> list[MeshDataset]:
        """Two partitions whose owner values are 0/1, so domain 2 owns nothing.

        The realistic way to produce this is files numbered ``_0001_``/``_0002_`` read with
        ``domains`` taken from the filename while the owner variable counts from zero -- the
        second partition then owns nothing.
        """
        return _two_partitions()

    def test_an_owner_set_that_is_empty_is_refused_with_an_actionable_message(self):
        """Refuse, naming the partition, its domain id and the owner values actually present.

        Dropping the partition silently would return a global mesh missing a whole domain's
        faces, and the previous behaviour was a bare ``KeyError`` on the global-id variable
        from deep inside the face ordering.
        """
        partitions = self._mismatched()
        with pytest.raises(ValueError, match="owns no faces"):
            MeshDataset.combine_partitions(partitions, domains=[0, 2])

    def test_the_refusal_names_the_owner_values_that_are_present(self):
        """The message has to show what the ids *are*, or the user cannot fix their mapping."""
        partitions = self._mismatched()
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            MeshDataset.combine_partitions(partitions, domains=[0, 2])

    def test_it_is_refused_with_global_id_none_too(self):
        """Without the global id the old code silently dropped every variable instead."""
        partitions = self._mismatched()
        with pytest.raises(ValueError, match="owns no faces"):
            MeshDataset.combine_partitions(partitions, domains=[0, 2], global_id=None)


class TestDuplicateDomainIds:
    """A repeated id in ``domains`` double-counts one domain and loses another (#1762)."""

    def test_a_duplicate_domain_id_is_refused(self):
        """Two partitions mapped to the same domain cannot both be the owner of their faces.

        Left to run it returned a plausible-looking three-face mesh with global cell 1
        duplicated and cells 2-3 absent -- no exception, no warning, and a caller would go on
        to write or plot it.
        """
        partitions = _two_partitions()
        with pytest.raises(ValueError, match="duplicate"):
            MeshDataset.combine_partitions(partitions, domains=[0, 0])

    def test_the_refusal_names_the_repeated_id(self):
        """The message has to say which id repeats, or the mapping cannot be fixed."""
        partitions = _two_partitions()
        with pytest.raises(ValueError) as excinfo:
            MeshDataset.combine_partitions(partitions, domains=[0, 0])
        assert "[0]" in str(excinfo.value), str(excinfo.value)


class TestTheVerticalCoordinateSurvives:
    """Combining must keep the layer coordinate, or depth selection stops working (#1762)."""

    @staticmethod
    def _layered() -> list[MeshDataset]:
        """Two partitions of the 4-face strip carrying a two-layer sigma coordinate."""
        parts = []
        for part in _two_partitions():
            layered = MeshVariable(
                name="sal",
                location="face",
                mesh_name="mesh2d",
                shape=(2, part.mesh.n_face),
                attributes={},
                dimensions=("nmesh2d_layer", "mesh2d_nFaces"),
                _data=np.tile(part["waterlevel"].data, (2, 1)),
            )
            variables = {name: part[name] for name in part.keys()}
            variables["sal"] = layered
            parts.append(
                MeshDataset(
                    mesh=part.mesh,
                    data_variables=variables,
                    global_attributes={},
                    crs_wkt=None,
                    layer_coordinate=LayerCoordinate(
                        values=np.array([-0.75, -0.25]),
                        standard_name="ocean_sigma_coordinate",
                    ),
                )
            )
        return parts

    def test_the_layer_coordinate_is_carried_onto_the_combined_dataset(self):
        """A spatial stitch renumbers elements but leaves the vertical axis untouched.

        ``_wrap_subset`` carries it for the identical face-subset path with a comment citing
        issue #1743; the combine dropped it, so the combined dataset reported ``None``.
        """
        combined = MeshDataset.combine_partitions(self._layered())
        assert combined.layer_coordinate is not None, (
            "the vertical coordinate was dropped"
        )
        np.testing.assert_allclose(combined.layer_coordinate.values, [-0.75, -0.25])

    def test_depth_selection_still_works_after_combining(self):
        """``sel_layer`` resolves against the layer coordinate, so it must survive the stitch."""
        parts = self._layered()
        combined = MeshDataset.combine_partitions(parts)
        on_partition = parts[0].selection.sel_layer(-0.75)
        on_combined = combined.selection.sel_layer(-0.75)
        assert on_partition["sal"].data is not None
        np.testing.assert_allclose(on_combined["sal"].data, combined["waterlevel"].data)


def _edge_pairs(faces: np.ndarray) -> np.ndarray:
    """Every edge of a face table, as sorted node pairs, ascending and without duplicates.

    Padding cells are dropped before the ring is walked, so a row that mixes a quad and a
    triangle contributes three edges rather than a pair touching the fill value.

    Args:
        faces: Face-node connectivity rows, fill cells negative.

    Returns:
        np.ndarray: One ``(node, node)`` pair per edge.
    """
    pairs = set()
    for row in faces:
        nodes = [int(v) for v in row if v >= 0]
        for position, node in enumerate(nodes):
            pairs.add(tuple(sorted((node, nodes[(position + 1) % len(nodes)]))))
    return np.array(sorted(pairs))


def _with_edges(
    parts: list[MeshDataset],
    *,
    edge_centres: bool = False,
    face_centres: bool = False,
    edge_mask: bool = False,
) -> list[MeshDataset]:
    """The same partitions, each also carrying edge topology and an edge-located field.

    A real FM map file carries both (``mesh2d_edge_type`` is edge-located in the repo's own
    ``ugrid.nc``), so the combine has to handle them rather than discard or refuse them. Every
    per-edge quantity is derived from the edge's own midpoint, so a seam edge gets the same
    value in both partitions that carry it -- which is what the fuse has to preserve, and what
    a per-partition counter such as ``arange`` could not express.

    Args:
        parts: The partitions to extend.
        edge_centres: Also set ``edge_x`` / ``edge_y`` on each mesh.
        face_centres: Also set ``face_x`` / ``face_y`` on each mesh.
        edge_mask: Also give the edge field an active mask, ``edge_x < 2.2``. The threshold is
            deliberately off the seam: it leaves every one of the first partition's edges
            active and all but one of the second's inactive, so a mask written at the wrong
            offset cannot coincide with the right answer.

    Returns:
        list[MeshDataset]: The extended partitions, in the order they were given.
    """
    out = []
    for part in parts:
        node_x, node_y = part.mesh.node_x, part.mesh.node_y
        faces = part.mesh.face_node_connectivity.data
        pairs = _edge_pairs(faces)
        edge_x = node_x[pairs].mean(axis=1)
        edge_y = node_y[pairs].mean(axis=1)
        mesh = Mesh2d(
            node_x=node_x,
            node_y=node_y,
            face_node_connectivity=part.mesh.face_node_connectivity,
            edge_node_connectivity=Connectivity(
                data=pairs,
                fill_value=-1,
                cf_role="edge_node_connectivity",
                original_start_index=0,
            ),
            face_x=(
                np.array([node_x[row[row >= 0]].mean() for row in faces])
                if face_centres
                else None
            ),
            face_y=(
                np.array([node_y[row[row >= 0]].mean() for row in faces])
                if face_centres
                else None
            ),
            edge_x=edge_x if edge_centres else None,
            edge_y=edge_y if edge_centres else None,
        )
        variables = {name: part[name] for name in part.keys()}
        variables["mesh2d_edge_type"] = MeshVariable(
            name="mesh2d_edge_type",
            location="edge",
            mesh_name="mesh2d",
            shape=(len(pairs),),
            attributes={},
            _data=100.0 * edge_x + edge_y,
            active=(edge_x < 2.2) if edge_mask else None,
        )
        out.append(
            MeshDataset(
                mesh=mesh,
                data_variables=variables,
                global_attributes={},
                crs_wkt=None,
            )
        )
    return out


def _edged_partitions() -> list[MeshDataset]:
    """The two partitions of the 4-face strip, each carrying edge topology and an edge field."""
    return _with_edges(_two_partitions())


def _edge_midpoints(mesh: Mesh2d) -> tuple[np.ndarray, np.ndarray]:
    """The combined mesh's own edge midpoints, recomputed from its nodes and edge table.

    Recomputing rather than reading ``edge_x`` is the point: it is the independent expectation
    every per-edge assertion here is checked against.

    Args:
        mesh: The combined mesh.

    Returns:
        tuple: ``(midpoint_x, midpoint_y)``, one value per combined edge.
    """
    rows = mesh.edge_node_connectivity.data
    return mesh.node_x[rows].mean(axis=1), mesh.node_y[rows].mean(axis=1)


class TestEdgeTopologyAndFields:
    """Edges are fused like nodes, so neither topology nor edge fields are lost (#1762)."""

    def test_the_combined_mesh_keeps_its_edge_connectivity(self):
        """Building the global mesh from nodes and faces alone discarded every edge."""
        combined = MeshDataset.combine_partitions(_edged_partitions())
        assert combined.mesh.edge_node_connectivity is not None, (
            "edge_node_connectivity was discarded by the stitch"
        )
        assert combined.mesh.n_edge > 0

    def test_seam_edges_are_fused_not_duplicated(self):
        """The edge the partitions share must appear once, like the seam nodes.

        A 4-face strip has 13 edges; the naive concatenation of the two owner subsets counts
        the shared seam edge twice.
        """
        combined = MeshDataset.combine_partitions(_edged_partitions())
        edges = combined.mesh.edge_node_connectivity.data
        pairs = {tuple(sorted(map(int, row))) for row in edges}
        assert len(pairs) == len(edges), "a duplicate edge survived the fuse"
        assert edges.max() < combined.mesh.n_node

    def test_an_edge_located_field_is_carried_not_refused(self):
        """A real FM file carries edge fields, so refusing them rejected the primary use case.

        The field is ``100 * edge_x + edge_y``, so each value names the edge it belongs to:
        pinning the values (not just the length) is what distinguishes a field scattered
        through the fused edge map from one left in concatenation order.
        """
        combined = MeshDataset.combine_partitions(_edged_partitions())
        assert "mesh2d_edge_type" in combined.keys(), (
            "the edge-located field was dropped or the combine refused"
        )
        assert combined["mesh2d_edge_type"].data.shape == (combined.mesh.n_edge,)
        midpoint_x, midpoint_y = _edge_midpoints(combined.mesh)
        np.testing.assert_allclose(
            combined["mesh2d_edge_type"].data, 100.0 * midpoint_x + midpoint_y
        )

    def test_face_coordinates_are_carried_in_global_face_order(self):
        """``face_x``/``face_y`` are per-face, so they travel with the faces -- reordered.

        The partitions are handed over reversed, so the concatenated centres are
        ``[2.5, 3.5, 0.5, 1.5]`` and only applying the global face order turns them back into
        ``[0.5, 1.5, 2.5, 3.5]``. The earlier version of this test wrapped the result in
        ``sorted(...)`` on a fixture whose order was the identity, so neither the reordering nor
        ``face_y`` was pinned at all: dropping the permutation survived every test in this
        module, and so did returning ``face_x`` for a ``face_y`` request.
        """
        p0, p1 = _with_edges(_two_partitions(), face_centres=True)
        combined = MeshDataset.combine_partitions([p1, p0], domains=[1, 0])
        assert combined.mesh.face_x is not None, "face_x was discarded by the stitch"
        assert combined.mesh.face_y is not None, "face_y was discarded by the stitch"
        np.testing.assert_allclose(combined.mesh.face_x, [0.5, 1.5, 2.5, 3.5])
        np.testing.assert_allclose(combined.mesh.face_y, [0.5, 0.5, 0.5, 0.5])

    def test_face_coordinates_are_dropped_when_a_partition_lacks_them(self):
        """A centre array covering only some faces is worse than none, so it is dropped."""
        p0, p1 = _with_edges(_two_partitions(), face_centres=True)
        bare = _two_partitions()[1]
        combined = MeshDataset.combine_partitions([p0, bare])
        assert combined.mesh.face_x is None
        assert combined.mesh.face_y is None

    def test_face_coordinates_follow_a_three_partition_permutation(self):
        """Three partitions rotated out of global order pin the permutation's *direction*.

        Two partitions handed over reversed give the order ``[2, 3, 0, 1]``, which is its own
        inverse -- so applying ``np.argsort(order)`` instead of ``order`` reproduces the right
        answer there and a wrong-direction gather slips through. Rotating three partitions to
        ``[p1, p2, p0]`` gives ``order == [4, 5, 0, 1, 2, 3]``, whose inverse is
        ``[2, 3, 4, 5, 0, 1]``; the three candidate gathers are then measurably different:
        correct ``[0.5 .. 5.5]`` ascending, no reorder ``[2.5, 3.5, 4.5, 5.5, 0.5, 1.5]``,
        inverse permutation ``[4.5, 5.5, 0.5, 1.5, 2.5, 3.5]``.
        """
        p0, p1, p2 = _with_edges(_three_partitions(), face_centres=True)
        combined = MeshDataset.combine_partitions([p1, p2, p0], domains=[1, 2, 0])
        assert combined.mesh.face_x is not None, "face_x was discarded by the stitch"
        assert combined.mesh.face_y is not None, "face_y was discarded by the stitch"
        np.testing.assert_allclose(combined.mesh.face_x, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
        np.testing.assert_allclose(combined.mesh.face_y, [0.5] * 6)
        np.testing.assert_allclose(
            combined["waterlevel"].data, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        )

    def test_edge_centre_coordinates_are_scattered_onto_the_fused_edges(self):
        """``edge_x``/``edge_y`` are per-edge, so they travel through the fused edge map.

        Each partition's subset carries seven edge centres for the thirteen the combined mesh
        has, so neither a concatenation (fourteen values) nor the first partition's array alone
        would fit. Every centre is checked against the midpoint recomputed from the combined
        mesh's own nodes: a scatter whose running offset stopped accumulating would write the
        second partition's centres over the first's and leave its own uninitialised.
        """
        combined = MeshDataset.combine_partitions(
            _with_edges(_two_partitions(), edge_centres=True)
        )
        assert combined.mesh.edge_x is not None, "edge_x was discarded by the stitch"
        assert combined.mesh.edge_y is not None, "edge_y was discarded by the stitch"
        midpoint_x, midpoint_y = _edge_midpoints(combined.mesh)
        assert combined.mesh.edge_x.shape == (13,), (
            f"expected one centre per fused edge, got {combined.mesh.edge_x.shape}"
        )
        np.testing.assert_allclose(combined.mesh.edge_x, midpoint_x)
        np.testing.assert_allclose(combined.mesh.edge_y, midpoint_y)

    def test_edges_only_some_partitions_carry_are_left_out_entirely(self):
        """A global edge set built from some partitions would describe edges that do not exist.

        Different from the case where *no* partition carries edge topology: here the fuse does
        collect pairs, so the completeness flag is the only thing stopping it from publishing
        an edge table covering the first domain alone -- and the edge field is dropped with a
        warning rather than written onto edges the other domain has no say in.
        """
        edged = _with_edges(_two_partitions(), edge_centres=True)
        plain = _two_partitions()[1]
        with pytest.warns(UserWarning, match="mesh2d_edge_type"):
            combined = MeshDataset.combine_partitions([edged[0], plain])
        assert combined.mesh.edge_node_connectivity is None, (
            "an edge table was published from only the partitions that had one"
        )
        assert combined.mesh.edge_x is None, "edge_x survived without an edge table"
        assert "mesh2d_edge_type" not in combined.keys()
        assert combined.mesh.n_face == 4, "the rest of the combine still works"

    def test_three_partitions_fuse_the_edges_at_both_seams(self):
        """The edge map's running offset also has to survive past the second partition.

        Three subsets of seven edges stack to twenty-one; fusing the two seam edges leaves
        nineteen, which is what the un-partitioned six-face strip has (twelve horizontal plus
        seven vertical). Both the centres and the field are then checked per edge, so an offset
        that stopped accumulating past the second partition cannot pass.
        """
        combined = MeshDataset.combine_partitions(
            _with_edges(_three_partitions(), edge_centres=True)
        )
        rows = combined.mesh.edge_node_connectivity.data
        assert combined.mesh.n_edge == 19, f"got {combined.mesh.n_edge} edges"
        assert len({tuple(sorted(map(int, row))) for row in rows}) == 19, (
            "a duplicate edge survived the fuse"
        )
        assert rows.max() < combined.mesh.n_node
        midpoint_x, midpoint_y = _edge_midpoints(combined.mesh)
        np.testing.assert_allclose(combined.mesh.edge_x, midpoint_x)
        np.testing.assert_allclose(
            combined["mesh2d_edge_type"].data, 100.0 * midpoint_x + midpoint_y
        )

    def test_a_ragged_mesh_with_edges_pads_the_faces_and_still_fuses_the_edges(self):
        """Padded face rows and fused edges have to come out of the same combine.

        The triangle partition writes a three-column face table and the quad partition a
        four-column one, so the faces need padding while the edges -- always node pairs -- do
        not. Two triangles and two quads sharing a seam have twelve distinct edges.
        """
        combined = MeshDataset.combine_partitions(
            _with_edges(_ragged_partitions(), edge_centres=True), domains=[1, 0]
        )
        rows = combined.mesh.face_node_connectivity.data
        assert rows.shape == (4, 4), f"expected a 4x4 face table, got {rows.shape}"
        assert [int((row >= 0).sum()) for row in rows] == [4, 4, 3, 3]
        assert combined.mesh.n_edge == 12, f"got {combined.mesh.n_edge} edges"
        edges = combined.mesh.edge_node_connectivity.data
        assert len({tuple(sorted(map(int, row))) for row in edges}) == 12, (
            "a duplicate edge survived the fuse"
        )
        midpoint_x, midpoint_y = _edge_midpoints(combined.mesh)
        np.testing.assert_allclose(combined.mesh.edge_x, midpoint_x)
        np.testing.assert_allclose(
            combined["mesh2d_edge_type"].data, 100.0 * midpoint_x + midpoint_y
        )
        assert _face_centroids_x(combined.mesh) == [0.5, 1.5, 2.333333, 3.333333]

    def test_a_seam_edge_fuses_however_each_partition_stored_its_direction(self):
        """An edge is an unordered node pair, so the fuse cannot depend on the stored order.

        Nothing requires two partitions to write a shared edge the same way round, and the
        combined node numbering does not preserve the direction either. The second partition's
        edge table is reversed column-wise here -- the same thirteen edges, every pair stored
        back to front. Matched as written, the seam edge would appear as both ``(a, b)`` and
        ``(b, a)`` and the mesh would come back with fourteen edges.
        """
        parts = _with_edges(_two_partitions(), edge_centres=True)
        tail = parts[1]
        reversed_tail = MeshDataset(
            mesh=Mesh2d(
                node_x=tail.mesh.node_x,
                node_y=tail.mesh.node_y,
                face_node_connectivity=tail.mesh.face_node_connectivity,
                edge_node_connectivity=Connectivity(
                    data=tail.mesh.edge_node_connectivity.data[:, ::-1].copy(),
                    fill_value=-1,
                    cf_role="edge_node_connectivity",
                    original_start_index=0,
                ),
                edge_x=tail.mesh.edge_x,
                edge_y=tail.mesh.edge_y,
            ),
            data_variables={name: tail[name] for name in tail.keys()},
            global_attributes={},
            crs_wkt=None,
        )
        combined = MeshDataset.combine_partitions([parts[0], reversed_tail])
        assert combined.mesh.n_edge == 13, (
            f"got {combined.mesh.n_edge} edges, so the seam edge was counted twice"
        )
        midpoint_x, midpoint_y = _edge_midpoints(combined.mesh)
        np.testing.assert_allclose(combined.mesh.edge_x, midpoint_x)
        np.testing.assert_allclose(
            combined["mesh2d_edge_type"].data, 100.0 * midpoint_x + midpoint_y
        )

    def test_an_edge_coordinate_only_one_partition_carries_is_dropped(self):
        """Half an edge coordinate is dropped even though the edges themselves do fuse.

        Distinct from the mixed-topology case: both partitions carry edge topology, so the
        edges fuse and the edge field is carried -- only ``edge_x`` is missing from one of
        them. Scattering what was found would leave the other domain's edges holding
        uninitialised memory.
        """
        parts = [
            _with_edges(_two_partitions(), edge_centres=True)[0],
            _with_edges(_two_partitions())[1],
        ]
        combined = MeshDataset.combine_partitions(parts)
        assert combined.mesh.n_edge == 13, "the edges themselves should still fuse"
        assert combined.mesh.edge_x is None, "a partly filled edge_x was published"
        assert combined.mesh.edge_y is None, "a partly filled edge_y was published"
        assert "mesh2d_edge_type" in combined.keys(), (
            "the edge field was dropped along with the coordinate"
        )

    def test_a_face_coordinate_only_one_partition_carries_is_dropped(self):
        """Half a coordinate is not a coordinate, so it is dropped rather than part-filled.

        Separate from the case where *no* partition carries ``face_x``: here the gather does
        find an array, and concatenating what it found would either fail or leave the faces of
        the other domain holding whatever the dtype's empty value is.
        """
        parts = _two_partitions()
        head = parts[0]
        centred = MeshDataset(
            mesh=Mesh2d(
                node_x=head.mesh.node_x,
                node_y=head.mesh.node_y,
                face_node_connectivity=head.mesh.face_node_connectivity,
                face_x=np.array([0.5, 1.5, 2.5]),
                face_y=np.array([0.5, 0.5, 0.5]),
            ),
            data_variables={name: head[name] for name in head.keys()},
            global_attributes={},
            crs_wkt=None,
        )
        combined = MeshDataset.combine_partitions([centred, parts[1]])
        assert combined.mesh.face_x is None, "a half-length face_x was published"
        assert combined.mesh.face_y is None, "a half-length face_y was published"
        assert combined.mesh.n_face == 4


class TestActiveMasks:
    """A wet/dry mask must travel with the values it masks, or be dropped (#1762, #1331)."""

    @staticmethod
    def _masked(n_partitions: int) -> list[MeshDataset]:
        """Partitions carrying a node field and a node mask, nodes in non-sorted order.

        The node order matters: the fused order is the coordinate-sorted ``np.unique`` key
        order, so a mask carried unpermuted ends up describing different nodes than its values.
        """
        parts = []
        for index in range(n_partitions):
            node_x = np.array([0.0, 1.0, 2.0] * 2)
            node_y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
            mesh = Mesh2d(
                node_x=node_x,
                node_y=node_y,
                face_node_connectivity=Connectivity(
                    data=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                    fill_value=-1,
                    cf_role="face_node_connectivity",
                    original_start_index=0,
                ),
            )
            owner = MeshVariable(
                name=OWNER,
                location="face",
                mesh_name="mesh2d",
                shape=(2,),
                attributes={},
                _data=np.array([0.0, 1.0] if n_partitions > 1 else [index, index]),
            )
            bed = MeshVariable(
                name="bedlevel",
                location="node",
                mesh_name="mesh2d",
                shape=(6,),
                attributes={},
                _data=np.arange(6, dtype=float),
                active=np.array([True, False, True, True, True, True]),
            )
            parts.append(
                MeshDataset(
                    mesh=mesh,
                    data_variables={OWNER: owner, "bedlevel": bed},
                    global_attributes={},
                    crs_wkt=None,
                )
            )
        return parts

    def test_a_single_partition_mask_is_not_left_misaligned(self):
        """Carried unpermuted, the mask described different nodes than its own values.

        Either it is permuted with the data or it is dropped -- a mask that silently points at
        the wrong elements is worse than no mask, because a dry element reads as wet.
        """
        combined = MeshDataset.combine_partitions(self._masked(1))
        variable = combined["bedlevel"]
        # No `pytest.skip` escape hatch: dropping the mask outright is the other acceptable
        # outcome, but using it to skip would let a future change that returns None for the
        # single-partition case turn this regression test into a silent skip with CI green.
        # Measured: with `_combine_masks` stubbed to drop every mask, this test skipped while
        # its siblings failed.
        assert variable.active is not None, (
            "the single-partition mask was dropped; if that becomes the intended behaviour, "
            "assert it here rather than leaving this test able to skip itself"
        )
        node_x = combined.mesh.node_x
        false_at = sorted(float(node_x[i]) for i in np.flatnonzero(~variable.active))
        assert false_at == [1.0], (
            f"the mask marks nodes at x={false_at}, but the inactive node is the one at x=1.0"
        )

    def test_a_multi_partition_mask_is_not_silently_lost(self):
        """With N>1 every mask was dropped by a length check nobody could see."""
        combined = MeshDataset.combine_partitions(self._masked(2))
        variable = combined["bedlevel"]
        assert variable.active is not None, (
            "the wet/dry mask was silently dropped, so a dry node reads as wet"
        )
        assert variable.active.shape == variable.data.shape

    @staticmethod
    def _face_masked(
        parts: list[MeshDataset], inactive, *, time_axis: bool = False
    ) -> list[MeshDataset]:
        """``waterlevel`` given a face mask keyed on the **global** cell id.

        Keying on the global id rather than a local position is what makes the mask move with
        the faces: whichever partition owns a face marks it, so the expected combined mask is
        known independently of the order the partitions are handed over in.

        Args:
            parts: The partitions to extend.
            inactive: One list of inactive global cell ids per time step.
            time_axis: Give ``waterlevel`` a leading time axis, so both its data and its mask
                are ``(n_time, n_face)``.

        Returns:
            list[MeshDataset]: The extended partitions, in the order they were given.
        """
        out = []
        for part in parts:
            ids = np.asarray(part["mesh2d_flowelem_globalnr"].data)
            rows = np.stack([~np.isin(ids, step) for step in inactive])
            values = np.asarray(part["waterlevel"].data)
            data = np.stack([values] * len(inactive)) if time_axis else values
            variables = {name: part[name] for name in part.keys()}
            variables["waterlevel"] = MeshVariable(
                name="waterlevel",
                location="face",
                mesh_name="mesh2d",
                shape=data.shape,
                attributes={},
                _data=data,
                active=rows if time_axis else rows[0],
            )
            out.append(_rebuild(part, variables))
        return out

    def test_a_face_mask_is_permuted_into_global_face_order(self):
        """A face mask is concatenated and reordered exactly as the face data is.

        The partitions are handed over reversed, so the concatenated faces are global ids
        ``[2, 3, 0, 1]`` and the ordering permutation is not the identity. Global cell 0 is the
        inactive one, which sits at concatenated position 2: left unpermuted the mask would
        mark the face holding 3.0 instead of the one holding 1.0, so a dry cell would read as
        wet and a wet one as dry.
        """
        parts = _two_partitions()
        combined = MeshDataset.combine_partitions(
            self._face_masked([parts[1], parts[0]], [[0]]), domains=[1, 0]
        )
        variable = combined["waterlevel"]
        assert variable.active is not None, "the face mask was dropped"
        np.testing.assert_allclose(variable.data, [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(variable.active, [False, True, True, True])

    def test_a_face_mask_with_a_time_axis_permutes_only_the_element_axis(self):
        """A per-step mask is ``(n_time, n_face)``, so only its last axis is permuted.

        Two steps marking *different* cells inactive is the point: a permutation applied to the
        leading axis instead of the element axis cannot produce this result, and a mask
        concatenated along the wrong axis comes out ``(2 * n_time, n_face)``. Step 0 marks
        global cell 0 and step 1 global cell 3 -- the two ends of the strip, which land in
        different partitions and at different concatenated positions.
        """
        parts = _two_partitions()
        combined = MeshDataset.combine_partitions(
            self._face_masked([parts[1], parts[0]], [[0], [3]], time_axis=True),
            domains=[1, 0],
        )
        variable = combined["waterlevel"]
        assert variable.active is not None, "the per-step face mask was dropped"
        assert variable.active.shape == variable.data.shape == (2, 4), (
            f"expected a (2, 4) mask and data, got {variable.active.shape} and "
            f"{variable.data.shape}"
        )
        np.testing.assert_array_equal(
            variable.active,
            [[False, True, True, True], [True, True, True, False]],
        )

    def test_a_mask_only_one_partition_carries_is_dropped(self):
        """A mask covering some of the elements is not a mask, so it is dropped to ``None``.

        Different from the case where no partition carries one: here the combine does find a
        mask, and taking it anyway would describe the first domain's faces while claiming to
        cover the whole global mesh.
        """
        parts = _two_partitions()
        masked = self._face_masked([parts[0]], [[0]])[0]
        combined = MeshDataset.combine_partitions([masked, parts[1]])
        assert combined["waterlevel"].active is None, (
            "a mask covering only one partition's faces was published as the global mask"
        )
        np.testing.assert_allclose(combined["waterlevel"].data, [1.0, 2.0, 3.0, 4.0])

    def test_an_edge_mask_travels_through_the_fused_edge_map(self):
        """An edge mask is scattered through the same fused edge map its data is.

        The mask is ``edge_x < 2.2``, so every one of the first partition's seven edges is
        active and six of the second's seven are not. That asymmetry is deliberate: a mask
        written at the wrong running offset would stamp the second partition's pattern onto the
        first partition's edges, which no accident of symmetry can make look right.
        """
        combined = MeshDataset.combine_partitions(
            _with_edges(_two_partitions(), edge_mask=True)
        )
        variable = combined["mesh2d_edge_type"]
        assert variable.active is not None, "the edge mask was dropped"
        assert variable.active.shape == variable.data.shape == (13,), (
            f"expected a (13,) mask and data, got {variable.active.shape} and "
            f"{variable.data.shape}"
        )
        midpoint_x, _ = _edge_midpoints(combined.mesh)
        expected = midpoint_x < 2.2
        assert expected.sum() == 7, (
            f"the fixture no longer splits the edges unevenly ({expected.sum()} active), "
            "so a misplaced mask could pass"
        )
        assert (~expected).sum() == 6, (
            "the fixture no longer splits the edges unevenly "
            f"({(~expected).sum()} inactive), so a misplaced mask could pass"
        )
        np.testing.assert_array_equal(variable.active, expected)


class TestTheMaskScatter:
    """How node and edge masks land on elements that two partitions share (#2063)."""

    #: Two partitions of three elements over five global ones: both carry global element 2.
    INDEX_MAP = np.array([0, 1, 2, 2, 3, 4])

    def _combined(self, location: str, first, second) -> np.ndarray | None:
        """The masks of the two partitions, combined at `location`."""
        subsets = [
            (SimpleNamespace(n_node=3), {"v": SimpleNamespace(active=mask)})
            for mask in (first, second)
        ]
        node = location == "node"
        return _combine_masks(
            subsets,
            "v",
            location,
            inverse=self.INDEX_MAP if node else np.arange(6),
            order=np.arange(2),
            edge_inverse=None if node else self.INDEX_MAP,
            n_global_node=5 if node else 6,
            n_global_edge=None if node else 5,
        )

    @pytest.mark.parametrize("location", ["node", "edge"])
    def test_a_shared_element_takes_the_last_partition(self, location):
        """The two never disagree in a sound set, so this pins the order for one that does."""
        yes, no = np.ones(3, dtype=bool), np.zeros(3, dtype=bool)
        assert self._combined(location, yes, no).tolist() == [
            True,
            True,
            False,
            False,
            False,
        ]
        assert self._combined(location, no, yes).tolist() == [
            False,
            False,
            True,
            True,
            True,
        ]

    @pytest.mark.parametrize("location", ["node", "edge"])
    def test_a_mask_per_step(self, location):
        first = np.array([[True, False, True], [False, False, False]])
        second = np.array([[True, True, False], [False, True, True]])
        assert self._combined(location, first, second).tolist() == [
            [True, False, True, True, False],
            [False, False, False, True, True],
        ]

    @pytest.mark.parametrize("location", ["node", "edge"])
    def test_any_value_but_zero_is_active(self, location):
        """`active` can be assigned any array, and every reader takes a non-zero as wet.

        The type of the first partition must not decide the others: `0.5` cast to its integers
        would be dry.
        """
        combined = self._combined(
            location, np.array([2, 0, 1]), np.array([0.5, 0.0, 0.5])
        )
        assert combined.dtype == bool
        assert combined.tolist() == [True, False, True, False, True]


class TestTheDroppedVariableWarning:
    """A variable that cannot cover every global element is reported once, to the caller."""

    @staticmethod
    def _missing_from_the_last_partition() -> list[MeshDataset]:
        """Three partitions where only the first two carry ``only_in_two``.

        Two partitions carrying it and one not is the shape that exposed the duplicate
        warning: the warn loop used to run per partition that *had* the variable.

        Returns:
            list[MeshDataset]: The three partitions, in domain order.
        """
        parts = _three_partitions()
        for index in (0, 1):
            variables = {name: parts[index][name] for name in parts[index].keys()}
            variables["only_in_two"] = parts[index]["waterlevel"]
            parts[index] = _rebuild(parts[index], variables)
        return parts

    def test_the_warning_is_attributed_to_the_caller_not_to_pyramids(self):
        """``stacklevel`` has to point past the facade, or no caller can filter the warning.

        ``_combine_variables`` -> ``combine_partitions`` -> ``MeshDataset.combine_partitions``
        -> here, so the fourth frame is this file. Pointing at the facade's own body instead
        means a module-scoped filter in the caller's module can never silence it.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            MeshDataset.combine_partitions(self._missing_from_the_last_partition())
        about_it = [w for w in caught if "only_in_two" in str(w.message)]
        assert about_it, "the dropped variable was not reported at all"
        assert Path(about_it[0].filename) == Path(__file__), (
            f"the warning was attributed to {about_it[0].filename}, not to the caller"
        )


class TestPartitionHelpersWithoutFusedEdges:
    """The helpers' no-fused-edges guards, which the facade itself can no longer reach."""

    @staticmethod
    def _subsets() -> list[tuple[Mesh2d, dict[str, MeshVariable]]]:
        """The two owner-face subsets the combine works on, each carrying an edge field.

        Built by the same subsetter ``combine_partitions`` uses, so the helpers see exactly the
        shape they see in production.

        Returns:
            list: One ``(mesh, variables)`` pair per partition.
        """
        return [
            subset_mesh_by_faces(part, _owner_faces(part, OWNER, domain))
            for domain, part in enumerate(
                _with_edges(_two_partitions(), edge_centres=True, edge_mask=True)
            )
        ]

    def test_an_edge_field_is_dropped_when_the_edges_were_not_fused(self):
        """``_combine_variables`` drops an edge field it has no edge map for.

        Unreachable through ``MeshDataset.combine_partitions`` as the code stands:
        ``subset_mesh_by_faces`` already drops an edge-located variable from any partition
        whose mesh has no edge topology, so such a variable never reaches here shared across
        every subset -- it is dropped one step earlier, by the missing-from-a-partition path.
        The guard is exercised directly so the behaviour is pinned rather than assumed.
        """
        subsets = self._subsets()
        node_count = sum(mesh.n_node for mesh, _ in subsets)
        node_map = np.arange(node_count)
        face_order = np.arange(sum(mesh.n_face for mesh, _ in subsets))
        with pytest.warns(
            UserWarning, match="not every partition carries edge topology"
        ):
            combined = _combine_variables(
                subsets,
                node_map,
                node_count,
                face_order,
                edge_inverse=None,
                global_edges=None,
            )
        assert "mesh2d_edge_type" not in combined, (
            "an edge field was carried onto a mesh with no fused edges"
        )
        assert "waterlevel" in combined, "the face fields were dropped too"

    @pytest.mark.parametrize("half", ["inverse", "edges", "both"])
    def test_an_edge_coordinate_is_dropped_when_the_edges_were_not_fused(self, half):
        """``_scatter_edge_coord`` has nowhere to scatter to without the fused edge map.

        Also unreachable through the facade: a subset with no edge topology has no ``edge_x``
        either, so the all-present check already fails there. Both halves of the edge map are
        checked because ``_fuse_edges`` hands them over as a pair -- half a map is as useless
        as none, and indexing it would read a missing array as if it were an array.

        Args:
            half: Which half of the edge map is supplied -- neither, the inverse alone, or the
                edge table alone.
        """
        subsets = self._subsets()
        assert all(mesh.edge_x is not None for mesh, _ in subsets), (
            "the fixture must supply edge_x, or this asserts nothing"
        )
        edges = np.array([[0, 1], [1, 2]])
        inverse = np.zeros(sum(mesh.n_edge for mesh, _ in subsets), dtype=np.intp)
        supplied = {
            "inverse": (inverse, None),
            "edges": (None, edges),
            "both": (None, None),
        }[half]
        assert _scatter_edge_coord(subsets, "edge_x", *supplied) is None, (
            "an edge coordinate was published without a complete fused edge map"
        )

    def test_an_edge_mask_is_dropped_when_the_edges_were_not_fused(self):
        """``_combine_masks`` returns ``None`` for an edge mask it cannot place.

        Its caller drops the whole edge variable before this point, so the guard is the last
        line of defence rather than a path the facade takes. Checked directly: the masks are
        all present, so only the missing edge map can be what makes it decline.
        """
        subsets = self._subsets()
        assert all(v["mesh2d_edge_type"].active is not None for _, v in subsets), (
            "the fixture must supply an edge mask, or this asserts nothing"
        )
        node_count = sum(mesh.n_node for mesh, _ in subsets)
        result = _combine_masks(
            subsets,
            "mesh2d_edge_type",
            "edge",
            np.arange(node_count),
            np.arange(sum(mesh.n_face for mesh, _ in subsets)),
            None,
            node_count,
            None,
        )
        assert result is None, "an edge mask was built without a fused edge map"


class TestToleranceCannotCollapseAPartition:
    """``node_tol`` must not fuse a partition's *own* nodes (#1762)."""

    def test_a_tolerance_that_collapses_own_nodes_is_refused(self):
        """A partition's own nodes are distinct by construction, so fusing two is always wrong.

        Left unchecked, ``node_tol=2.0`` on the strip returned a 3-node/4-face mesh whose every
        face row was degenerate -- face 0 being one node repeated four times -- with the whole
        y extent collapsed and no warning. ``Mesh2d`` accepts that, so every downstream
        consumer (area, centroid, plotting, ``to_file``) then reads a mesh that is not a mesh.
        """
        partitions = _two_partitions()
        with pytest.raises(ValueError, match="node_tol"):
            MeshDataset.combine_partitions(partitions, node_tol=2.0)

    def test_the_refusal_names_the_partition_and_the_tolerance(self):
        """The caller cannot know the smallest edge length up front, so the message must say."""
        partitions = _two_partitions()
        with pytest.raises(ValueError) as excinfo:
            MeshDataset.combine_partitions(partitions, node_tol=2.0)
        message = str(excinfo.value)
        assert "2.0" in message, message
        assert "partition" in message, message

    @staticmethod
    def _coarse_and_fine() -> list[MeshDataset]:
        """One quad 10 units wide, then one quad 1 unit wide, as two disjoint partitions.

        The spacings differ by an order of magnitude on purpose, so a single tolerance can sit
        below the first partition's spacing and at or above the second's. That is what makes the
        reported partition index observable: a hard-coded ``0``, or a loop that reports the
        partition it happens to be standing on rather than the one that collapsed, names the
        wrong one.

        Returns:
            list[MeshDataset]: The coarse partition first, the fine one second.
        """
        coarse = _face_dataset(
            [0.0, 10.0, 0.0, 10.0],
            [0.0, 0.0, 10.0, 10.0],
            [[0, 1, 3, 2]],
            owners=[0],
            values=[1.0],
            global_ids=[0],
        )
        fine = _face_dataset(
            [20.0, 21.0, 20.0, 21.0],
            [0.0, 0.0, 1.0, 1.0],
            [[0, 1, 3, 2]],
            owners=[1],
            values=[2.0],
            global_ids=[1],
        )
        return [coarse, fine]

    def test_the_refusal_names_the_partition_that_collapsed_not_the_first(self):
        """The loop must report the partition whose nodes fused, not partition 0 by default.

        ``node_tol=2.0`` leaves the 10-unit quad's nodes distinct (``round(x / 2)`` gives 0 and
        5) and fuses all four of the 1-unit quad's into one, so the only correct index is 1.
        Measured: ``its 4 owned nodes collapsed to 1``.
        """
        partitions = self._coarse_and_fine()
        with pytest.raises(ValueError) as excinfo:
            MeshDataset.combine_partitions(partitions, node_tol=2.0)
        message = str(excinfo.value)
        assert "partition 1 itself" in message, message
        assert "partition 0" not in message, message
        assert "4 owned nodes collapsed to 1" in message, message

    def test_a_tolerance_that_spares_the_fine_partition_is_accepted(self):
        """The same pair with a tolerance below *both* spacings must combine normally.

        Without this the test above would pass for a guard that refuses every ``node_tol``.
        """
        combined = MeshDataset.combine_partitions(
            self._coarse_and_fine(), node_tol=0.25
        )
        assert combined.mesh.n_node == 8, combined.mesh.n_node
        assert combined.mesh.n_face == 2, combined.mesh.n_face

    def test_a_tolerance_exactly_at_the_node_spacing_is_accepted(self):
        """At the spacing the snap is still injective, so the boundary is *accept*, not refuse.

        ``_node_keys`` snaps to ``round(coord / node_tol)``, so on the unit-spaced,
        integer-aligned strip ``node_tol=1.0`` maps 0, 1, 2 onto 0, 1, 2 -- distinct -- and the
        guard must not fire. Measured: accepted, 10 nodes and 4 faces, ``waterlevel``
        ``[1, 2, 3, 4]``. ``1.5`` is the smallest tolerance tried here that does collapse
        partition 0 (6 owned nodes to 4), which is the contrast that stops this test from
        passing for a guard that never fires at all.
        """
        combined = MeshDataset.combine_partitions(_two_partitions(), node_tol=1.0)
        assert combined.mesh.n_node == 10, combined.mesh.n_node
        assert combined.mesh.n_face == 4, combined.mesh.n_face
        np.testing.assert_allclose(combined["waterlevel"].data, [1.0, 2.0, 3.0, 4.0])
        coarser = _two_partitions()
        with pytest.raises(ValueError, match="6 owned nodes collapsed to 4"):
            MeshDataset.combine_partitions(coarser, node_tol=1.5)

    def test_partitions_carrying_edge_topology_are_refused_the_same_way(self):
        """Edge topology must not change which error a collapsing tolerance produces.

        ``_fuse_edges`` maps every partition-local edge through the same node map, so on a
        collapsed map it would build edges whose two ends are the same global node. What this
        pins is that edged partitions still fail with the ``node_tol`` refusal rather than with
        whatever a degenerate edge table provokes downstream.

        It does **not** pin the guard's position relative to ``_fuse_edges``: moving the guard
        below that call was measured to leave all eight tests in this class passing, because
        ``np.unique`` over degenerate node pairs raises nothing and the same refusal still
        arrives first at the caller. The ordering is therefore unobservable from the public API
        and is not asserted here.
        """
        partitions = _edged_partitions()
        with pytest.raises(
            ValueError, match=r"node_tol=2\.0 fused nodes within partition 0"
        ):
            MeshDataset.combine_partitions(partitions, node_tol=2.0)

    def test_a_tolerance_below_the_smallest_spacing_still_fuses_the_seam(self):
        """The guard must not block the legitimate use: a seam off by the last bits."""
        p0, p1 = _two_partitions()
        shifted = Mesh2d(
            node_x=p1.mesh.node_x + 1e-12,
            node_y=p1.mesh.node_y,
            face_node_connectivity=p1.mesh.face_node_connectivity,
        )
        nudged = MeshDataset(
            mesh=shifted,
            data_variables={n: p1[n] for n in p1.keys()},
            global_attributes={},
            crs_wkt=None,
        )
        combined = MeshDataset.combine_partitions([p0, nudged], node_tol=1e-6)
        assert combined.mesh.n_node == 10
        assert combined.mesh.n_face == 4


def _wrapped_in_a_pyramids_frame():
    """A one-line forwarder whose frame reports a ``co_filename`` inside the pyramids package.

    ``_caller_stacklevel`` decides whether a frame is pyramids' own purely from
    ``f_code.co_filename``, so compiling the forwarder under a path in the package directory is
    a faithful stand-in for the deeper call chain a future internal caller would create --
    without adding a module to ``src`` that exists only for a test. No file is written; only the
    code object's recorded filename is set.

    Returns:
        Callable: ``forward(fn, parts)``, which calls ``fn(parts)`` and nothing else.
    """
    path = str(Path(partitions_module.__file__).with_name("_stacklevel_probe.py"))
    source = "def forward(fn, parts):\n    return fn(parts)\n"
    namespace: dict = {}
    exec(compile(source, path, "exec"), namespace)  # noqa: S102
    return namespace["forward"]


class TestTheDropWarningIsAttributableFromBothEntryPoints:
    """Both public entry points must attribute the warning to their own caller (#1762)."""

    @staticmethod
    def _uneven() -> list[MeshDataset]:
        """Two partitions where only the first carries an extra variable."""
        parts = _two_partitions()
        extra = {n: parts[0][n] for n in parts[0].keys()}
        extra["only_in_one"] = parts[0]["waterlevel"]
        parts[0] = MeshDataset(
            mesh=parts[0].mesh,
            data_variables=extra,
            global_attributes={},
            crs_wkt=None,
        )
        return parts

    def test_the_facade_attributes_the_warning_to_its_caller(self):
        """Through ``MeshDataset.combine_partitions`` the frame is the calling test."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            MeshDataset.combine_partitions(self._uneven())
        assert len(caught) == 1, [str(w.message) for w in caught]
        assert caught[0].filename == __file__, caught[0].filename

    def test_the_module_function_attributes_the_warning_to_its_caller(self):
        """Direct use of the public module function must be attributable too.

        A fixed ``stacklevel`` tuned for the facade's three-frame chain overshoots here and
        lands on ``<sys>:0``, which no module-scoped filter can target and which collapses
        unrelated call sites into one entry in the once-per-location registry -- defeating the
        purpose of attributing the warning at all. The module's own docstring demonstrates
        importing this function directly, and CI runs that doctest.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            combine_partitions(self._uneven())
        assert len(caught) == 1, [str(w.message) for w in caught]
        assert caught[0].filename == __file__, caught[0].filename

    def test_a_third_depth_still_attributes_the_warning_to_the_outermost_caller(self):
        """A pyramids-internal frame wrapping the facade proves the depth is computed.

        The direct call and the facade sit at two depths, which a constant could hit by luck for
        one of them; a third depth cannot be. ``_wrapped_in_a_pyramids_frame`` compiles a
        one-line forwarder whose ``co_filename`` is a path inside the package, so
        ``_caller_stacklevel`` has to walk one frame further than it does for the facade before
        it reaches this file. There is no production function that calls the facade today, so
        the frame is synthesised rather than borrowed; the walk only ever reads
        ``f_code.co_filename``, which is exactly what is being set.
        """
        forward = _wrapped_in_a_pyramids_frame()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            forward(MeshDataset.combine_partitions, self._uneven())
        assert len(caught) == 1, [str(w.message) for w in caught]
        assert caught[0].filename == __file__, caught[0].filename


class TestCallerStacklevel:
    """``_caller_stacklevel`` itself: the fall-through no real stack can reach (#1762)."""

    def test_an_all_pyramids_stack_falls_back_to_the_default(self, monkeypatch):
        """Every frame inside pyramids leaves no caller to blame, so the default is returned.

        No stack reachable from a test can be entirely inside pyramids -- the outermost frames
        are always pytest's own, which live in ``site-packages`` -- so the branch is expressed
        by pointing the prefix at ``""``, which every ``co_filename`` starts with. That is the
        condition the loop tests, read literally, rather than a different code path. The prefix
        now lives on the consolidated helper's module (``base._stacklevel``, #1961), so it is
        patched there rather than on this module.
        """
        monkeypatch.setattr("pyramids.base._stacklevel._PYRAMIDS_ROOT", "")
        assert _caller_stacklevel() == 2, "the documented default is 2"
        assert _caller_stacklevel(default=7) == 7, (
            "the default must be the one passed in"
        )

    def test_a_caller_outside_pyramids_is_found_at_the_first_frame(self):
        """From this file the very first frame walked is already outside, so the answer is 1.

        This is the other end of the same loop: it pins that ``depth`` starts at 1 rather than
        0 or 2, which no warning-location assertion can distinguish on its own.
        """
        assert _caller_stacklevel() == 1, "this test's own frame is outside pyramids"
