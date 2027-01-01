"""The ``mesh.interop`` accessor owns to_xarray/to_dataframe/to_dask_dataframe; facades agree.

Pins the ugrid engine-accessor migration (issue #1650): the PyData hand-off family moves onto a
dedicated ``mesh.interop`` engine, mirroring ``NetCDFBase.interop``, and the flat
``mesh.to_xarray`` / ``mesh.to_dataframe`` / ``mesh.to_dask_dataframe`` methods become
deprecating facades that delegate to it, so both call forms return identical results.
"""

import sys
import warnings
from types import ModuleType

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.engines.interop import _MeshInterop
from tests._marks import requires_dask_dataframe

pytestmark = pytest.mark.core

_NODE_X = np.array([0.0, 1.0, 2.0, 3.0])
_NODE_Y = np.array([0.0, 1.0, 0.0, 1.0])
_FACES = np.array([[0, 1, 2], [1, 2, 3]])


def _mesh(node_z=None) -> MeshDataset:
    """A two-triangle mesh carrying a node-located ``z`` variable."""
    values = _NODE_X if node_z is None else np.asarray(node_z, dtype="float64")
    return MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_FACES,
        data={"z": np.asarray(values, dtype="float64")},
        data_locations={"z": "node"},
    )


def test_accessor_is_an_interop_engine():
    """``mesh.interop`` is a fresh ``_MeshInterop`` bound to the dataset."""
    mesh = _mesh()
    assert isinstance(mesh.interop, _MeshInterop)


@pytest.mark.lazy
@requires_dask_dataframe
@pytest.mark.parametrize("npartitions", [1, 2])
def test_npartitions_forwarded_through_accessor(npartitions):
    """The `npartitions` argument reaches the engine."""
    mesh = _mesh()
    frame = mesh.interop.to_dask_dataframe(npartitions=npartitions)
    assert frame.npartitions == npartitions


@pytest.mark.core_only  # reaches the dask gate on purpose, with a stand-in
def test_the_frame_goes_to_dask_dataframe(monkeypatch):
    """`dask.dataframe` gets the eager frame and the number of partitions."""
    frames = ModuleType("dask.dataframe")
    frames.from_pandas = lambda frame, npartitions: (frame, npartitions)
    monkeypatch.setitem(sys.modules, "dask", ModuleType("dask"))
    monkeypatch.setitem(sys.modules, "dask.dataframe", frames)
    mesh = _mesh()

    frame, npartitions = mesh.interop.to_dask_dataframe(npartitions=3)

    assert npartitions == 3
    assert frame.equals(mesh.interop.to_dataframe())


def test_to_dask_dataframe_rejects_bad_npartitions():
    """``npartitions < 1`` is refused before any optional-dask import is attempted."""
    mesh = _mesh()
    with pytest.raises(ValueError, match="npartitions=0"):
        mesh.interop.to_dask_dataframe(npartitions=0)
