"""The ``mesh.spatial`` accessor owns the spatial-op family; the flat facades agree.

Pins the ugrid engine-accessor migration (issue #1650): the spatial-subset / reprojection /
resampling family moves onto a dedicated ``mesh.spatial`` engine, mirroring the raster
``Dataset.spatial`` surface, and the flat ``mesh.crop`` / ``mesh.subset_by_bounds`` /
``mesh.to_crs`` / ``mesh.set_crs`` / ``mesh.resample`` methods become deprecating facades that
delegate to it, so both call forms return identical results.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.engines.spatial import _MeshSpatial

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


def _crs_mesh() -> MeshDataset:
    """The same mesh, already referenced to EPSG:4326."""
    mesh = _mesh()
    mesh.spatial.set_crs(epsg=4326)
    return mesh


def _dated_mesh() -> MeshDataset:
    """A three-step mesh variable spanning two calendar months."""
    mesh = MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_FACES,
        data={"v": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
        data_locations={"v": "face"},
    )
    mesh["v"].attributes["time_values"] = [
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-01-15"),
        pd.Timestamp("2020-02-01"),
    ]
    return mesh


def test_accessor_is_a_spatial_engine():
    """``mesh.spatial`` is a fresh ``_MeshSpatial`` bound to the dataset."""
    mesh = _mesh()
    assert isinstance(mesh.spatial, _MeshSpatial)
