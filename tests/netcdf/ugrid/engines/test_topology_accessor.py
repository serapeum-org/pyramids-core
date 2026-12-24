"""The ``mesh.topology`` accessor owns the unstructured-grid ops; the flat facades agree.

Pins the ugrid engine-accessor migration (issue #1650): the mesh-native topology family -- the
operations with no raster analogue -- moves onto a dedicated ``mesh.topology`` engine, and the flat
``mesh.circumcenters`` / ``mesh.exterior_edges`` / ``mesh.exterior_faces`` / ``mesh.bounding_polygon`` /
``mesh.connected_components`` / ``mesh.binary_dilation`` / ``mesh.binary_erosion`` /
``mesh.sparse_adjacency`` / ``mesh.active_mask`` methods become deprecating facades that delegate to
it, so both call forms return identical results.
"""

import warnings

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.engines.topology import _MeshTopology

pytestmark = pytest.mark.core

_NODE_X = np.array([0.0, 1.0, 2.0, 3.0])
_NODE_Y = np.array([0.0, 1.0, 0.0, 1.0])
_FACES = np.array([[0, 1, 2], [1, 2, 3]])


def _mesh() -> MeshDataset:
    """Two adjacent triangles carrying a face-located ``v`` variable."""
    return MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_FACES,
        data={"v": np.array([1.0, 2.0])},
        data_locations={"v": "face"},
    )


def _mask_mesh(values) -> MeshDataset:
    """The two-triangle mesh carrying a boolean face mask ``m``."""
    return _mesh().variables.with_variable("m", np.asarray(values), location="face")


def test_accessor_is_a_topology_engine():
    """``mesh.topology`` is a fresh ``_MeshTopology`` bound to the dataset."""
    mesh = _mesh()
    assert isinstance(mesh.topology, _MeshTopology)


class TestAspectRatios:
    """`mesh.topology.aspect_ratios`, the public way to `Mesh2d.aspect_ratios` (#1924)."""

    @staticmethod
    def _faces(node_x, node_y, faces) -> MeshDataset:
        return MeshDataset.from_arrays(
            node_x=np.array(node_x, dtype="float64"),
            node_y=np.array(node_y, dtype="float64"),
            face_node_connectivity=np.array(faces),
        )

    def test_a_score_per_face(self):
        """An equilateral triangle, a 3-4-5 one, and one with its corners on a line."""
        mesh = self._faces(
            [0.0, 1.0, 0.5, 10.0, 13.0, 10.0, 11.0, 12.0],
            [0.0, 0.0, 3**0.5 / 2, 0.0, 0.0, 4.0, 0.0, 0.0],
            [[0, 1, 2], [3, 4, 5], [3, 6, 7]],
        )
        scores = mesh.topology.aspect_ratios()
        assert scores.tolist() == pytest.approx([1.0, 1.25, np.inf])
        np.testing.assert_array_equal(scores, mesh.mesh.aspect_ratios())

    def test_a_face_with_four_corners_is_refused(self):
        mesh = self._faces([0, 1, 1, 0], [0, 0, 1, 1], [[0, 1, 2, 3]])
        with pytest.raises(ValueError, match="face 0 has 4 nodes"):
            mesh.topology.aspect_ratios()
