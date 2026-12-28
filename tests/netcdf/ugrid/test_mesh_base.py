"""What every mesh topology provides, whatever its dimension (#2064).

`Mesh1d` once shipped without a `crs` setter, and `Mesh3d` did the same one class later, because
each was written by copying the previous one. The shared members live on `MeshBase` now.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import numpy as np
import pytest
from pyproj import CRS

from pyramids.netcdf import ugrid
from pyramids.netcdf.ugrid import Mesh1d, Mesh2d, Mesh3d
from pyramids.netcdf.ugrid._mesh_base import MeshBase
from pyramids.netcdf.ugrid.connectivity import Connectivity

pytestmark = pytest.mark.core

NODES = (np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0]))


def _mesh1d(crs=None) -> Mesh1d:
    return Mesh1d.from_arrays(*NODES, np.array([[0, 1], [1, 2], [2, 3]]), crs=crs)


def _mesh2d(crs=None) -> Mesh2d:
    faces = Connectivity(np.array([[0, 1, 2]]), -1, "face_node_connectivity", 0)
    return Mesh2d(*NODES, faces, crs=crs)


def _mesh3d(crs=None) -> Mesh3d:
    node_z = np.array([0.0, 0.0, 0.0, 1.0])
    return Mesh3d.from_arrays(*NODES, node_z, np.array([[0, 1, 2, 3]]), crs=crs)


@pytest.fixture(params=[_mesh1d, _mesh2d, _mesh3d], ids=["1d", "2d", "3d"])
def make_mesh(request):
    """Builds one mesh of each dimension on the same four nodes."""
    return request.param


class TestTheSharedMembers:
    """The same call gives the same answer on each of the three."""

    def test_the_nodes(self, make_mesh):
        mesh = make_mesh()
        np.testing.assert_array_equal(mesh.node_x, NODES[0])
        np.testing.assert_array_equal(mesh.node_y, NODES[1])
        assert mesh.n_node == 4

    def test_a_crs_can_be_set_replaced_and_cleared(self, make_mesh):
        mesh = make_mesh()
        assert mesh.crs is None
        for crs in (CRS.from_epsg(4326), CRS.from_epsg(32631), None):
            mesh.crs = crs
            assert mesh.crs == crs

    @pytest.mark.parametrize("value", ["EPSG:4326", 4326])
    def test_only_a_crs_object_is_accepted(self, make_mesh, value):
        mesh = make_mesh(crs=CRS.from_epsg(32631))
        with pytest.raises(TypeError, match="crs must be a pyproj.CRS or None"):
            mesh.crs = value
        assert mesh.crs.to_epsg() == 32631

    def test_the_crs_as_wkt(self, make_mesh):
        mesh = make_mesh()
        assert mesh.crs_wkt is None
        mesh.set_crs_wkt(CRS.from_epsg(32631).to_wkt())
        assert mesh.crs.to_epsg() == 32631
        assert CRS.from_wkt(mesh.crs_wkt).to_epsg() == 32631

    @pytest.mark.parametrize("wkt", ["NOT A WKT", None])
    def test_a_wkt_that_says_nothing_changes_nothing(self, make_mesh, wkt):
        mesh = make_mesh(crs=CRS.from_epsg(32631))
        mesh.set_crs_wkt(wkt)
        assert mesh.crs.to_epsg() == 32631


class TestEveryTopologyKeepsTheContract:
    """A new mesh class cannot leave out a member, or quietly write its own."""

    @staticmethod
    def _topologies() -> list[type]:
        """Every class of the package that has node coordinates."""
        found = set()
        for info in pkgutil.walk_packages(ugrid.__path__, f"{ugrid.__name__}."):
            for item in vars(importlib.import_module(info.name)).values():
                if inspect.isclass(item) and hasattr(item, "node_x"):
                    found.add(item)
        return sorted(found - {MeshBase}, key=lambda item: item.__name__)

    def test_all_of_them_are_found(self):
        assert {Mesh1d, Mesh2d, Mesh3d} <= set(self._topologies())

    def test_each_one_inherits_the_members(self):
        contract = {name for name in vars(MeshBase) if not name.startswith("_")}
        assert {"node_x", "node_y", "n_node", "crs"} <= contract
        for topology in self._topologies():
            assert issubclass(topology, MeshBase), (
                f"{topology.__name__} has node coordinates and does not derive from MeshBase"
            )
            own = contract & set(vars(topology))
            assert not own, f"{topology.__name__} writes its own {sorted(own)}"
