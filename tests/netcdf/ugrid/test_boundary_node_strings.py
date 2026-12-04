"""#1741: first-class declared boundary node-strings on the mesh model.

Unstructured formats (ADCIRC fort.14 NOPE/NBOU, SWAN, SCHISM) declare ordered, named,
typed groups of boundary nodes. The mesh model had only *derived* boundary topology
(exterior_edges / exterior_faces / bounding_polygon) and nowhere to hold a boundary the file
*declares*, so drivers dropped the grouping. ``MeshDataset`` now carries
``boundary_node_strings`` and writes them to UGRID NetCDF (read-back is a driver's concern,
as throughout this subsystem).
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.models import BoundaryNodeString
from tests.netcdf.ugrid.conftest import md_attrs, mdarray_names, read_mdarray

pytestmark = pytest.mark.core


def _surface() -> Mesh2d:
    """A 4-node, 2-face triangle surface mesh."""
    return Mesh2d(
        node_x=np.array([0.0, 1.0, 0.5, 1.5]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=Connectivity(
            data=np.array([[0, 1, 2], [1, 3, 2]]),
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )


def _dataset(strings) -> MeshDataset:
    """A MeshDataset on the surface carrying ``strings`` as its declared boundaries."""
    return MeshDataset(
        mesh=_surface(),
        data_variables={},
        global_attributes={},
        crs_wkt=None,
        boundary_node_strings=strings,
    )


class TestBoundaryNodeStringModel:
    """The in-memory container on ``MeshDataset`` (#1741)."""

    def test_default_is_empty(self):
        """A dataset built without boundaries exposes an empty ``boundary_node_strings``."""
        assert _dataset(None).boundary_node_strings == ()

    def test_structural_derivation_drops_the_strings(self):
        """A structural derivation drops them, the contract the property documents."""
        strings = [BoundaryNodeString(nodes=np.array([0, 1]), kind="open", name="sea")]
        assert _dataset(strings).copy().boundary_node_strings == ()

    def test_strings_are_carried(self):
        """The declared node-strings are held in order with their type and name."""
        strings = [
            BoundaryNodeString(nodes=np.array([0, 1, 2]), kind="open", name="sea"),
            BoundaryNodeString(nodes=np.array([3, 1]), kind="land"),
        ]
        held = _dataset(strings).boundary_node_strings
        assert len(held) == 2
        assert held[0].kind == "open" and held[0].name == "sea"
        np.testing.assert_array_equal(held[0].nodes, np.array([0, 1, 2]))
        assert held[1].kind == "land" and held[1].name is None

    def test_n_nodes_counts_the_members(self):
        """``n_nodes`` returns the number of nodes forming the string."""
        bnd = BoundaryNodeString(nodes=np.array([0, 1, 2]), kind="open")
        assert bnd.n_nodes == 3, bnd.n_nodes


class TestBoundaryNodeStringWrite:
    """UGRID NetCDF serialisation of the declared boundaries."""

    def test_round_trips_nodes_and_type(self, tmp_path):
        """Each node-string writes its ordered 0-based nodes and its boundary type."""
        strings = [
            BoundaryNodeString(nodes=np.array([0, 1, 2]), kind="open", name="sea"),
            BoundaryNodeString(nodes=np.array([3, 1]), kind="land"),
        ]
        out = tmp_path / "bnd.nc"
        _dataset(strings).io.to_file(out)
        np.testing.assert_array_equal(
            read_mdarray(out, "mesh2d_boundary_nodes_0"), np.array([0, 1, 2])
        )
        attrs0 = md_attrs(out, "mesh2d_boundary_nodes_0")
        assert attrs0.get("cf_role") == "boundary_node_string", attrs0
        assert attrs0.get("boundary_type") == "open", attrs0
        assert attrs0.get("long_name") == "sea", attrs0
        np.testing.assert_array_equal(
            read_mdarray(out, "mesh2d_boundary_nodes_1"), np.array([3, 1])
        )
        assert md_attrs(out, "mesh2d_boundary_nodes_1").get("boundary_type") == "land"

    def test_no_boundaries_writes_none(self, tmp_path):
        """A dataset with no declared boundaries writes no boundary variables."""
        out = tmp_path / "plain.nc"
        _dataset(None).io.to_file(out)
        assert not any(
            n.startswith("mesh2d_boundary_nodes_") for n in mdarray_names(out)
        )
