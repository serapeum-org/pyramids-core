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

import numpy as np
import pytest

from pyramids.netcdf.ugrid import Connectivity, Mesh1d, Mesh2d, MeshDataset
from pyramids.netcdf.ugrid.models import LayerCoordinate, MeshVariable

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
        with pytest.raises(ValueError, match="one domain id per partition"):
            MeshDataset.combine_partitions(_two_partitions(), domains=[0])

    def test_an_edge_field_without_edge_topology_is_dropped_with_a_warning(self):
        """Without edge topology an edge field cannot be matched, so it is dropped, not refused.

        This replaces a refusal of the whole call. That refusal claimed an edge "cannot be
        matched across partitions without a global edge id" -- untrue once the nodes are fused,
        since an edge is then its pair of global node indices. It also rejected the repo's own
        FM-shaped ``ugrid.nc``, which carries an edge-located ``mesh2d_edge_type``. Where the
        partitions *do* carry edge topology the field is now carried; see
        :class:`TestEdgeTopologyAndFields`.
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
        """Two partitions whose owner values are 0/1, handed domain ids 1 and 2.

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
        with pytest.raises(ValueError, match="owns no faces"):
            MeshDataset.combine_partitions(self._mismatched(), domains=[0, 2])

    def test_the_refusal_names_the_owner_values_that_are_present(self):
        """The message has to show what the ids *are*, or the user cannot fix their mapping."""
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            MeshDataset.combine_partitions(self._mismatched(), domains=[0, 2])

    def test_it_is_refused_with_global_id_none_too(self):
        """Without the global id the old code silently dropped every variable instead."""
        with pytest.raises(ValueError, match="owns no faces"):
            MeshDataset.combine_partitions(
                self._mismatched(), domains=[0, 2], global_id=None
            )


class TestDuplicateDomainIds:
    """A repeated id in ``domains`` double-counts one domain and loses another (#1762)."""

    def test_a_duplicate_domain_id_is_refused(self):
        """Two partitions mapped to the same domain cannot both be the owner of their faces.

        Left to run it returned a plausible-looking three-face mesh with global cell 1
        duplicated and cells 2-3 absent -- no exception, no warning, and a caller would go on
        to write or plot it.
        """
        with pytest.raises(ValueError, match="duplicate"):
            MeshDataset.combine_partitions(_two_partitions(), domains=[0, 0])

    def test_the_refusal_names_the_repeated_id(self):
        """The message has to say which id repeats, or the mapping cannot be fixed."""
        with pytest.raises(ValueError) as excinfo:
            MeshDataset.combine_partitions(_two_partitions(), domains=[0, 0])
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


def _edged_partitions() -> list[MeshDataset]:
    """The two partitions, each also carrying edge topology and an edge-located field.

    A real FM map file carries both (``mesh2d_edge_type`` is edge-located in the repo's own
    ``ugrid.nc``), so the combine has to handle them rather than discard or refuse them.
    """
    parts = []
    for part in _two_partitions():
        faces = part.mesh.face_node_connectivity.data
        pairs = sorted(
            {
                tuple(sorted((int(r[i]), int(r[(i + 1) % len(r)]))))
                for r in faces
                for i in range(len(r))
            }
        )
        mesh = Mesh2d(
            node_x=part.mesh.node_x,
            node_y=part.mesh.node_y,
            face_node_connectivity=part.mesh.face_node_connectivity,
            edge_node_connectivity=Connectivity(
                data=np.array(pairs),
                fill_value=-1,
                cf_role="edge_node_connectivity",
                original_start_index=0,
            ),
        )
        variables = {name: part[name] for name in part.keys()}
        variables["mesh2d_edge_type"] = MeshVariable(
            name="mesh2d_edge_type",
            location="edge",
            mesh_name="mesh2d",
            shape=(len(pairs),),
            attributes={},
            _data=np.arange(len(pairs), dtype=float),
        )
        parts.append(
            MeshDataset(
                mesh=mesh,
                data_variables=variables,
                global_attributes={},
                crs_wkt=None,
            )
        )
    return parts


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
        """A real FM file carries edge fields, so refusing them rejected the primary use case."""
        combined = MeshDataset.combine_partitions(_edged_partitions())
        assert "mesh2d_edge_type" in combined.keys(), (
            "the edge-located field was dropped or the combine refused"
        )
        assert combined["mesh2d_edge_type"].data.shape == (combined.mesh.n_edge,)

    def test_face_coordinates_are_carried_when_present(self):
        """``face_x``/``face_y`` are per-face, so they travel with the faces."""
        parts = _edged_partitions()
        with_centres = []
        for part in parts:
            faces = part.mesh.face_node_connectivity.data
            mesh = Mesh2d(
                node_x=part.mesh.node_x,
                node_y=part.mesh.node_y,
                face_node_connectivity=part.mesh.face_node_connectivity,
                edge_node_connectivity=part.mesh.edge_node_connectivity,
                face_x=np.array([part.mesh.node_x[r].mean() for r in faces]),
                face_y=np.array([part.mesh.node_y[r].mean() for r in faces]),
            )
            with_centres.append(
                MeshDataset(
                    mesh=mesh,
                    data_variables={n: part[n] for n in part.keys()},
                    global_attributes={},
                    crs_wkt=None,
                )
            )
        combined = MeshDataset.combine_partitions(with_centres)
        assert combined.mesh.face_x is not None, "face_x was discarded by the stitch"
        np.testing.assert_allclose(sorted(combined.mesh.face_x), [0.5, 1.5, 2.5, 3.5])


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
        if variable.active is None:
            pytest.skip(
                "mask dropped explicitly, which is the other acceptable outcome"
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
