"""The ``mesh.vector`` accessor owns the vector hand-off family; the flat facades agree.

Pins the ugrid engine-accessor migration (issue #1650): the vectorisation family moves onto a
dedicated ``mesh.vector`` engine, mirroring the raster ``Dataset`` vector surface, and the flat
``mesh.to_geodataframe`` / ``mesh.to_feature_collection`` / ``mesh.contour`` / ``mesh.cluster`` /
``mesh.voronoi`` / ``mesh.voronoi_polygons`` / ``mesh.polygonize`` methods become deprecating
facades that delegate to it, so both call forms return identical results.
"""

import warnings

import numpy as np
import pytest
from geopandas.testing import assert_geodataframe_equal

from pyramids.feature import FeatureCollection
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.engines.vector import _MeshVector
from tests._marks import requires_plot

pytestmark = pytest.mark.core

_NODE_X = np.array([0.0, 1.0, 2.0, 3.0])
_NODE_Y = np.array([0.0, 1.0, 0.0, 1.0])
_FACES = np.array([[0, 1, 2], [1, 2, 3]])


def _mesh() -> MeshDataset:
    """A two-triangle mesh carrying a face-located ``v`` variable."""
    return MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_FACES,
        data={"v": np.array([1.0, 2.0])},
        data_locations={"v": "face"},
    )


def test_accessor_is_a_vector_engine():
    """``mesh.vector`` is a fresh ``_MeshVector`` bound to the dataset."""
    mesh = _mesh()
    assert isinstance(mesh.vector, _MeshVector)
