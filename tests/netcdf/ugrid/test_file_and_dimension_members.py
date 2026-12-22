"""The file, size and dimension members `MeshDataset` shares with `NetCDFBase` (#1856)."""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset

pytestmark = pytest.mark.core

#: The committed UGRID fixture: a node and an edge variable, no time axis.
MESH = "tests/data/netcdf/ugrid/ugrid.nc"
#: Two triangles sharing an edge: 4 nodes, 2 faces, 5 edges.
SQUARE = {
    "node_x": np.array([0.0, 1.0, 1.0, 0.0]),
    "node_y": np.array([0.0, 0.0, 1.0, 1.0]),
    "face_node_connectivity": np.array([[0, 1, 2], [0, 2, 3]]),
}


@pytest.fixture
def built() -> MeshDataset:
    """A mesh built in memory with a static, a temporal and a node variable."""
    return MeshDataset.from_arrays(
        **SQUARE,
        data={
            "area": np.array([0.5, 0.5]),
            "depth": np.arange(6, dtype="float32").reshape(3, 2),
            "level": np.arange(4, dtype="int16"),
        },
        data_locations={"level": "node"},
    )


class TestAConstructedMeshNamesItsDimensions:
    """A mesh built from arrays gives its axes the names the writer puts on disk."""

    def test_each_location_and_rank_is_named(self, built):
        """The element axis follows the location and a leading axis is time."""
        assert built["area"].dimensions == ("mesh2d_nFaces",)
        assert built["depth"].dimensions == ("time", "mesh2d_nFaces")
        assert built["level"].dimensions == ("mesh2d_nNodes",)

    def test_the_names_match_the_file_it_writes(self, built, tmp_path):
        """Reading the written file back gives the same names."""
        path = tmp_path / "mesh.nc"
        built.io.to_file(path)
        back = MeshDataset.read_file(path)
        assert {n: v.dimensions for n, v in back.variables.items()} == {
            n: v.dimensions for n, v in built.variables.items()
        }

    def test_an_axis_that_is_neither_time_nor_elements_names_its_variable(self):
        """The time axis stays the first one, as it was for an unnamed variable."""
        mesh = MeshDataset.from_arrays(**SQUARE, data={"salt": np.zeros((3, 4, 2))})
        assert mesh["salt"].dimensions == ("time", "salt_dim1", "mesh2d_nFaces")
        assert mesh["salt"].time_axis_index == 0

    def test_a_scalar_variable_has_no_axis_to_name(self):
        """A 0-d array gets no names rather than an element axis it does not have."""
        mesh = MeshDataset.from_arrays(**SQUARE, data={"total": np.array(3.0)})
        assert mesh["total"].dimensions == ()

    def test_a_1d_network_uses_its_own_mesh_name(self):
        """`from_mesh1d` names its axes for `mesh1d`, not the 2D default."""
        mesh = MeshDataset.from_mesh1d(
            node_x=np.array([0.0, 1.0, 2.0]),
            node_y=np.zeros(3),
            edge_node_connectivity=np.array([[0, 1], [1, 2]]),
            data={"flow": np.zeros((4, 2))},
            data_locations={"flow": "edge"},
        )
        assert mesh["flow"].dimensions == ("time", "mesh1d_nEdges")

    def test_an_added_variable_is_named_too(self, built):
        """`with_variable` follows the same rule, on the receiver's mesh name."""
        added = built.variables.with_variable("wet", np.ones((3, 4)), location="node")
        assert added["wet"].dimensions == ("time", "mesh2d_nNodes")
