"""The ``mesh.io`` accessor owns the I/O family; the flat facades agree.

Pins the ugrid engine-accessor migration (issue #1650) for the last and most import-entangled
engine: the serialisation / hand-off family (``to_file`` / ``to_bytes`` / ``to_zarr`` /
``to_dataset`` / ``rasterize_like`` / ``burn``) moves onto a dedicated ``mesh.io`` engine,
mirroring the raster write surface, and the flat ``mesh.to_file`` / ``mesh.burn`` / … methods
become deprecating facades that delegate to it, so both call forms return identical results. Each
flat method is exercised under ``pytest.warns`` here against the engine path; the engine path is
asserted free of the migration's deprecation warning.
"""

import warnings

import numpy as np
import pytest
from shapely.geometry import box

from pyramids.dataset import Dataset
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.engines.io import _MeshIO

pytestmark = pytest.mark.core

_NODE_X = np.array([0.0, 4.0, 4.0, 0.0])
_NODE_Y = np.array([0.0, 0.0, 2.0, 1.0])
_FACES = np.array([[0, 1, 2], [0, 2, 3]])


def _static() -> MeshDataset:
    """Two triangles of unequal area carrying a static per-face ``v``."""
    return MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_FACES,
        data={"v": np.array([10.0, 20.0])},
        data_locations={"v": "face"},
        epsg=4326,
    )


def test_accessor_is_an_io_engine():
    """``mesh.io`` is a fresh ``_MeshIO`` bound to the dataset."""
    assert isinstance(_static().io, _MeshIO)
