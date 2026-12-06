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
