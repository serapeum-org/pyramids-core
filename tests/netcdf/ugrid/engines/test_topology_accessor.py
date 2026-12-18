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
