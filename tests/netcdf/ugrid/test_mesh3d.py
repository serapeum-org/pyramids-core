"""#1742: a general 3-D unstructured cell topology (polyhedral cell->node connectivity).

The model could represent 2-D faces (Mesh2d), 1-D edges (Mesh1d/Network) and a layered 2-D
footprint (VolumeTopology), but not a genuinely 3-D *unstructured* mesh of arbitrary cells
(tet/prism/hex/mixed) with a cell->node connectivity and no 2-D footprint. ``Mesh3d`` adds
that: node x/y/z, a ragged ``cell_node_connectivity`` written as ``topology_dimension: 3``
``volume_node_connectivity``, an optional per-cell element-type tag, and a CRS. Reading a
3-D mesh is a driver's concern (the built-in reader builds a Mesh2d whatever a file declares).
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf.ugrid._drivers import UnsupportedMeshFormatError
from pyramids.netcdf.ugrid.mesh3d import Mesh3d
from tests.netcdf.ugrid.conftest import (
    RecordingMeshDriver,
    md_attrs,
    mdarray_names,
    mesh_topologies,
    read_mdarray,
)

pytestmark = pytest.mark.core

_NODE_X = np.array([0.0, 1.0, 0.0, 0.0, 1.0])
_NODE_Y = np.array([0.0, 0.0, 1.0, 0.0, 1.0])
_NODE_Z = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
_CELLS = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])  # two tetrahedra sharing a face


def _mesh(cell_types=None, epsg=4326) -> Mesh3d:
    """A 5-node, 2-tetrahedron 3-D mesh."""
    return Mesh3d.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        node_z=_NODE_Z,
        cell_node_connectivity=_CELLS,
        cell_types=cell_types,
        epsg=epsg,
    )


class TestMesh3dModel:
    """The in-memory 3-D cell topology (#1742)."""

    def test_counts(self):
        """``n_node`` / ``n_cell`` reflect the arrays."""
        mesh = _mesh()
        assert (mesh.n_node, mesh.n_cell) == (5, 2)

    def test_node_z_is_kept(self):
        """A 3-D mesh keeps the node z-coordinate, unlike a 2-D surface."""
        np.testing.assert_array_equal(_mesh().node_z, _NODE_Z)

    def test_crs_property_from_epsg(self):
        """``from_arrays(epsg=...)`` builds a CRS the ``crs`` property exposes."""
        crs = _mesh(epsg=4326).crs
        assert crs is not None, crs
        assert crs.to_epsg() == 4326, crs

    def test_crs_property_none_without_epsg(self):
        """With neither ``epsg`` nor ``crs`` the ``crs`` property is ``None``."""
        mesh = Mesh3d.from_arrays(_NODE_X, _NODE_Y, _NODE_Z, _CELLS, epsg=None)
        assert mesh.crs is None, mesh.crs

    def test_from_arrays_reshapes_1d_connectivity(self):
        """A 1-D ``cell_node_connectivity`` is reshaped to a single-cell ``(1, n)`` table."""
        mesh = Mesh3d.from_arrays(_NODE_X, _NODE_Y, _NODE_Z, np.array([0, 1, 2, 3]))
        assert mesh.n_cell == 1, mesh.n_cell
        np.testing.assert_array_equal(
            mesh.cell_node_connectivity.data, np.array([[0, 1, 2, 3]])
        )

    def test_init_rejects_mismatched_node_coordinate_lengths(self):
        """Node x/y/z of differing lengths raise ``ValueError`` naming the shapes."""
        with pytest.raises(ValueError, match="same length"):
            Mesh3d.from_arrays(_NODE_X, _NODE_Y, _NODE_Z[:-1], _CELLS)

    def test_init_rejects_wrong_length_cell_types(self):
        """A ``cell_types`` whose length is not ``n_cell`` raises ``ValueError``."""
        with pytest.raises(ValueError, match="one entry per cell"):
            _mesh(cell_types=np.array(["tetra", "tetra", "tetra"]))


class TestMesh3dWrite:
    """UGRID 3-D topology serialisation."""

    def test_topology_dimension_3(self, tmp_path):
        """The topology variable declares ``topology_dimension: 3`` with volume connectivity."""
        out = tmp_path / "tets.nc"
        _mesh().to_file(out)
        assert mesh_topologies(out).get("mesh3d") == 3, mesh_topologies(out)
        attrs = md_attrs(out, "mesh3d")
        assert "volume_node_connectivity" in attrs, attrs
        assert "face_node_connectivity" not in attrs, attrs

    def test_nodes_and_cells_round_trip(self, tmp_path):
        """Node x/y/z and the ragged cell->node table survive the write."""
        out = tmp_path / "tets.nc"
        _mesh().to_file(out)
        np.testing.assert_allclose(read_mdarray(out, "mesh3d_node_z"), _NODE_Z)
        np.testing.assert_array_equal(read_mdarray(out, "mesh3d_volume_nodes"), _CELLS)

    def test_cell_types_written_when_given(self, tmp_path):
        """An optional per-cell element-type tag is written when supplied."""
        out = tmp_path / "tets.nc"
        _mesh(cell_types=np.array(["tetra", "tetra"])).to_file(out)
        assert "mesh3d_volume_types" in mdarray_names(out)

    def test_cell_types_absent_by_default(self, tmp_path):
        """No element-type variable is written when none is supplied."""
        out = tmp_path / "tets.nc"
        _mesh().to_file(out)
        assert "mesh3d_volume_types" not in mdarray_names(out)

    def test_integer_cell_types_round_trip(self, tmp_path):
        """Integer element-type tags are written as an integer array, not strings."""
        out = tmp_path / "tets.nc"
        _mesh(cell_types=np.array([10, 10])).to_file(out)
        values = read_mdarray(out, "mesh3d_volume_types")
        assert np.issubdtype(values.dtype, np.integer), values.dtype
        np.testing.assert_array_equal(values, np.array([10, 10]))

    def test_crs_written(self, tmp_path):
        """A grid-mapping variable is written for the mesh's EPSG."""
        out = tmp_path / "tets.nc"
        _mesh(epsg=4326).to_file(out)
        assert "crs" in mdarray_names(out)

    def test_crs_less_mesh_writes_no_crs(self, tmp_path):
        """A CRS-less 3-D mesh still writes its topology and no ``crs`` variable."""
        out = tmp_path / "tets_nocrs.nc"
        _mesh(epsg=None).to_file(out)
        assert mesh_topologies(out).get("mesh3d") == 3, mesh_topologies(out)
        assert "crs" not in mdarray_names(out)


class _Mesh3dDriver(RecordingMeshDriver):
    """A fake driver returning a 3-D mesh, like a FEFLOW .fem / GMSH volume reader."""

    name = "fem3d"

    def read(self, path: str, mesh_name: str | None = None, lazy: bool = True):
        """Return a fixed 5-node, 2-tet 3-D mesh, recording the call."""
        self.read_calls.append((path, mesh_name))
        return _mesh()


class TestMesh3dReadFile:
    """``Mesh3d.read_file`` driver dispatch (3-D meshes come from a plugin)."""

    def test_read_file_returns_driver_mesh(self, netcdf_path, registered):
        """``read_file`` dispatches to a driver and returns its ``Mesh3d``."""
        registered(_Mesh3dDriver())
        result = Mesh3d.read_file(netcdf_path)
        assert isinstance(result, Mesh3d), type(result).__name__
        assert (result.n_node, result.n_cell) == (5, 2)

    def test_reserved_driver_name_refused(self, netcdf_path, registered):
        """The built-in reader (``ugrid``) cannot build a 3-D mesh and is refused."""
        registered(_Mesh3dDriver())
        with pytest.raises(UnsupportedMeshFormatError):
            Mesh3d.read_file(netcdf_path, driver="ugrid")
