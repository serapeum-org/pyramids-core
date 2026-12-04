"""#1740: named entity sets (groups/zones) on the mesh data model.

Mesh formats carry named sets of entities -- Kratos SubModelParts, gmsh physical groups,
Exodus node/side sets, SMS nodestrings -- that give a mesh its physical structure (inlets,
walls, materials). The model had no concept for them, so drivers dropped them. ``MeshDataset``
now carries named ``groups`` (each a kind + 0-based member indices) and serialises them;
reading back is a driver's concern, as throughout this subsystem.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.models import MeshGroup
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


def _dataset(groups) -> MeshDataset:
    """A MeshDataset on the surface carrying ``groups``."""
    return MeshDataset(
        mesh=_surface(),
        data_variables={},
        global_attributes={},
        crs_wkt=None,
        groups=groups,
    )


class TestMeshGroupModel:
    """The named-group container on ``MeshDataset`` (#1740)."""

    def test_default_is_empty(self):
        """A dataset built without groups exposes an empty ``groups`` mapping."""
        assert _dataset(None).groups == {}

    def test_groups_keyed_by_name(self):
        """Groups are keyed by name and keep their kind + 0-based members."""
        groups = [
            MeshGroup(name="inlet", kind="node", members=np.array([0, 1])),
            MeshGroup(name="walls", kind="face", members=np.array([0])),
        ]
        held = _dataset(groups).groups
        assert set(held) == {"inlet", "walls"}
        assert held["inlet"].kind == "node"
        np.testing.assert_array_equal(held["inlet"].members, np.array([0, 1]))
        assert held["walls"].kind == "face"

    def test_groups_given_as_mapping(self):
        """A name-keyed mapping of groups is accepted and copied as-is."""
        inlet = MeshGroup(name="inlet", kind="node", members=np.array([0, 1]))
        held = _dataset({"inlet": inlet}).groups
        assert set(held) == {"inlet"}
        assert held["inlet"] is inlet

    def test_n_members_counts_the_members(self):
        """``n_members`` returns the number of entities in the group."""
        group = MeshGroup(name="inlet", kind="node", members=np.array([0, 1]))
        assert group.n_members == 2, group.n_members

    def test_structural_derivation_drops_groups(self):
        """A structural derivation drops groups, the contract the property documents."""
        groups = [MeshGroup(name="inlet", kind="node", members=np.array([0, 1]))]
        assert _dataset(groups).copy().groups == {}

    def test_mutating_the_returned_mapping_does_not_reach_the_dataset(self):
        """``groups`` hands back a copy, so mutating it cannot change dataset state."""
        ds = _dataset([MeshGroup(name="inlet", kind="node", members=np.array([0, 1]))])
        held = ds.groups
        held["injected"] = MeshGroup(
            name="injected", kind="node", members=np.array([0])
        )
        assert "injected" not in ds.groups, ds.groups


class TestMeshGroupWrite:
    """UGRID NetCDF serialisation of named groups."""

    def test_round_trips_members_and_kind(self, tmp_path):
        """Each group writes its 0-based members and its entity kind + name."""
        groups = [
            MeshGroup(name="inlet", kind="node", members=np.array([0, 1])),
            MeshGroup(name="walls", kind="face", members=np.array([0])),
        ]
        out = tmp_path / "groups.nc"
        _dataset(groups).io.to_file(out)
        np.testing.assert_array_equal(
            read_mdarray(out, "mesh2d_group_inlet"), np.array([0, 1])
        )
        attrs = md_attrs(out, "mesh2d_group_inlet")
        assert attrs.get("cf_role") == "mesh_entity_set", attrs
        assert attrs.get("entity_kind") == "node", attrs
        assert attrs.get("group_name") == "inlet", attrs
        assert md_attrs(out, "mesh2d_group_walls").get("entity_kind") == "face"

    def test_no_groups_writes_none(self, tmp_path):
        """A dataset with no groups writes no group variables."""
        out = tmp_path / "plain.nc"
        _dataset(None).io.to_file(out)
        assert not any(n.startswith("mesh2d_group_") for n in mdarray_names(out))
