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

from pyramids.netcdf.ugrid import Connectivity, Mesh2d, MeshDataset
from pyramids.netcdf.ugrid.models import MeshVariable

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

    def test_an_edge_located_variable_is_refused_not_mis_assigned(self):
        """An edge cannot be matched across partitions without a global edge id."""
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
        with pytest.raises(ValueError, match="edge_flux"):
            MeshDataset.combine_partitions(parts)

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
