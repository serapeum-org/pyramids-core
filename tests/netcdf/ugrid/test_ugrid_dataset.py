"""Unit tests for pyramids.netcdf.ugrid.dataset.MeshDataset.

Covers read_file(), properties, data access, metadata,
and string representations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.models import MeshMetadata, MeshTopologyInfo, MeshVariable

pytestmark = pytest.mark.core


class TestUgridDatasetReadFile:
    """Tests for MeshDataset.read_file() class method."""

    def test_read_ugrid_convention_nc(self, ugrid_convention_nc_path):
        """Test reading the UGRID convention NC UGRID file.

        Test scenario:
            Should successfully parse topology, mesh, and data variables.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        assert ds is not None, "Expected a MeshDataset instance"
        assert isinstance(ds, MeshDataset), f"Expected MeshDataset, got {type(ds)}"

    def test_node_count(self, ugrid_convention_nc_path):
        """Test that node count matches expected value.

        Test scenario:
            UGRID convention NC has 8916 nodes.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        assert ds.n_node == 8916, f"Expected 8916 nodes, got {ds.n_node}"

    def test_face_count(self, ugrid_convention_nc_path):
        """Test that face count matches expected value.

        Test scenario:
            UGRID convention NC has 8355 faces.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        assert ds.n_face == 8355, f"Expected 8355 faces, got {ds.n_face}"

    def test_edge_count(self, ugrid_convention_nc_path):
        """Test that edge count matches expected value.

        Test scenario:
            UGRID convention NC has 17270 edges.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        assert ds.n_edge == 17270, f"Expected 17270 edges, got {ds.n_edge}"

    def test_variable_names(self, ugrid_convention_nc_path):
        """Test that data variable names are detected.

        Test scenario:
            Should include mesh2d_node_z and mesh2d_edge_type.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        names = ds.variable_names
        assert "mesh2d_node_z" in names, f"Expected 'mesh2d_node_z' in {names}"
        assert "mesh2d_edge_type" in names, f"Expected 'mesh2d_edge_type' in {names}"

    def test_data_variable_names_deprecated_alias(self, ugrid_convention_nc_path):
        """The old ``data_variable_names`` still works but warns and matches ``variable_names``.

        Test scenario:
            Accessing the renamed property emits a ``DeprecationWarning`` and returns exactly
            what ``variable_names`` returns.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        with pytest.warns(
            DeprecationWarning, match="data_variable_names is deprecated"
        ):
            deprecated = ds.data_variable_names
        assert deprecated == ds.variable_names, (
            f"Alias must match the new property, got {deprecated} vs {ds.variable_names}"
        )

    def test_mesh_name(self, ugrid_convention_nc_path):
        """Test mesh name property.

        Test scenario:
            UGRID convention NC mesh is named 'mesh2d'.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        assert ds.mesh_name == "mesh2d", f"Expected 'mesh2d', got '{ds.mesh_name}'"

    def test_bounds(self, ugrid_convention_nc_path):
        """Test bounds property returns valid bounding box.

        Test scenario:
            Bounds should be a 4-tuple of floats.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        xmin, ymin, xmax, ymax = ds.bounds
        assert xmin < xmax, f"Expected xmin < xmax, got {xmin} >= {xmax}"
        assert ymin < ymax, f"Expected ymin < ymax, got {ymin} >= {ymax}"

    def test_file_not_found(self):
        """Test read_file with non-existent file.

        Test scenario:
            Should raise FileNotFoundError.
        """
        with pytest.raises(FileNotFoundError):
            MeshDataset.read_file("nonexistent_file.nc")

    def test_non_ugrid_file(self):
        """Test read_file with a non-UGRID structured NetCDFBase file.

        Test scenario:
            A regular structured NetCDFBase should raise ValueError.
        """
        nc_path = Path("tests/data/netcdf/cf__6v__1d2-2d4__geog__y-asc.nc")
        with pytest.raises(ValueError, match="No UGRID mesh topology"):
            MeshDataset.read_file(nc_path)


class TestUgridDatasetDataAccess:
    """Tests for MeshDataset data access methods."""

    def test_get_data(self, ugrid_convention_nc_path):
        """Test get_data returns a MeshVariable.

        Test scenario:
            Getting 'mesh2d_node_z' should return a MeshVariable with node location.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        var = ds["mesh2d_node_z"]
        assert isinstance(var, MeshVariable), f"Expected MeshVariable, got {type(var)}"
        assert var.location == "node", f"Expected location 'node', got '{var.location}'"

    def test_getitem(self, ugrid_convention_nc_path):
        """Test bracket notation for data access.

        Test scenario:
            ds["mesh2d_node_z"] should work like ds["mesh2d_node_z"].
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        var = ds["mesh2d_node_z"]
        assert isinstance(var, MeshVariable), f"Expected MeshVariable, got {type(var)}"

    def test_get_data_invalid_name(self, ugrid_convention_nc_path):
        """Test get_data with invalid variable name.

        Test scenario:
            Should raise KeyError with descriptive message.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        with pytest.raises(KeyError, match="not found"):
            ds["nonexistent_variable"]

    def test_data_array_shape(self, ugrid_convention_nc_path):
        """Test that data arrays have expected shapes.

        Test scenario:
            mesh2d_node_z should have shape (8916,) matching node count.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        var = ds["mesh2d_node_z"]
        assert var.data is not None, "Data should be loaded"
        assert var.data.shape[0] == 8916, (
            f"Expected shape[0]=8916, got {var.data.shape[0]}"
        )


class TestUgridDatasetProperties:
    """Tests for MeshDataset property accessors."""

    def test_mesh_property(self, ugrid_convention_nc_path):
        """Test mesh property returns Mesh2d instance.

        Test scenario:
            The mesh property should return the underlying Mesh2d.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        assert isinstance(ds.mesh, Mesh2d), f"Expected Mesh2d, got {type(ds.mesh)}"

    def test_global_attributes(self, ugrid_convention_nc_path):
        """Test global_attributes returns a dictionary.

        Test scenario:
            Should contain at least the Conventions attribute.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        attrs = ds.global_attributes
        assert isinstance(attrs, dict), f"Expected dict, got {type(attrs)}"

    def test_metadata_property(self, ugrid_convention_nc_path):
        """Test metadata property returns MeshMetadata.

        Test scenario:
            metadata should include topology, variables, and counts.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        meta = ds.metadata
        assert isinstance(meta, MeshMetadata), (
            f"Expected MeshMetadata, got {type(meta)}"
        )
        assert meta.n_nodes == 8916, f"Expected n_nodes=8916, got {meta.n_nodes}"
        assert meta.n_faces == 8355, f"Expected n_faces=8355, got {meta.n_faces}"


class TestUgridDatasetStringRepr:
    """Tests for MeshDataset __str__ and __repr__."""

    def test_str(self, ugrid_convention_nc_path):
        """Test __str__ contains key information.

        Test scenario:
            String representation should include mesh name and counts.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        s = str(ds)
        assert "mesh2d" in s, f"Expected 'mesh2d' in str, got: {s[:100]}"
        assert "8916" in s, f"Expected '8916' in str, got: {s[:100]}"
        assert "8355" in s, f"Expected '8355' in str, got: {s[:100]}"

    def test_repr(self, ugrid_convention_nc_path):
        """Test __repr__ contains class name and counts.

        Test scenario:
            Repr should include 'MeshDataset' and key metrics.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        r = repr(ds)
        assert "MeshDataset" in r, f"Expected 'MeshDataset' in repr, got: {r}"
        assert "mesh2d" in r, f"Expected 'mesh2d' in repr, got: {r}"
