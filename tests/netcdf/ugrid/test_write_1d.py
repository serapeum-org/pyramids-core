"""#1700: write a 1D ``MeshDataset`` / ``Mesh1d`` to UGRID NetCDFBase.

Before this, ``MeshDataset.io.to_file`` routed every write through ``_require_mesh2d`` and
raised ``TypeError`` on a 1D mesh, and ``write_ugrid_topology`` was hardwired to 2D
(``face_node_connectivity``, ``topology_dimension: 2``, a mandatory ``nFaces`` dim). A 1D
dataset built with :meth:`MeshDataset.from_mesh1d` therefore had no write path at all.

The built-in UGRID reader builds a :class:`Mesh2d` whatever dimension a file declares
(``Mesh1d.read_file`` dispatches to a plugin instead), so these assert the written file's
structure directly through GDAL's multidimensional API rather than round-tripping through
``read_file``.
"""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf.ugrid import _drivers
from pyramids.netcdf.ugrid._drivers import MESH_DRIVER_API_VERSION
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.mesh1d import Mesh1d

pytestmark = pytest.mark.core


def _topology_attrs(path, mesh_name: str) -> dict:
    """Return the UGRID topology variable's attributes from a written NetCDFBase file."""
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    rg = ds.GetRootGroup()
    arr = rg.OpenMDArray(mesh_name)
    attrs = {a.GetName(): a.Read() for a in arr.GetAttributes()}
    ds = None
    return attrs


def _read_array(path, name: str) -> np.ndarray:
    """Return a named MDArray's values from a written NetCDFBase file."""
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    rg = ds.GetRootGroup()
    arr = rg.OpenMDArray(name)
    values = np.asarray(arr.ReadAsArray())
    ds = None
    return values


def _dim_names(path) -> set[str]:
    """Return the set of dimension names declared at the root group."""
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    rg = ds.GetRootGroup()
    names = {d.GetName() for d in rg.GetDimensions()}
    ds = None
    return names


def _array_names(path) -> set[str]:
    """Return the set of MDArray names declared at the root group."""
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    names = set(ds.GetRootGroup().GetMDArrayNames() or [])
    ds = None
    return names


class _Mesh1dWriteDriver:
    """A fake driver that writes a mesh, recording what ``to_file(driver=...)`` hands it."""

    name = "fakewrite1d"
    long_name = "1D mesh writer (fake)"
    suffixes = (".nc",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"write_mesh"})

    def __init__(self) -> None:
        """Start with an empty write log."""
        self.write_calls: list[tuple[object, str, dict]] = []

    def write(self, mesh, path: str, **options) -> None:
        """Record the dataset, path and options, writing nothing to disk."""
        self.write_calls.append((mesh, path, options))


@pytest.fixture
def chain_1d() -> MeshDataset:
    """A 3-node, 2-edge 1D chain carrying one node variable and one edge variable."""
    return MeshDataset.from_mesh1d(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.5, 1.0]),
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
        data={"depth": np.array([3.0, 4.0, 5.0]), "q": np.array([7.0, 8.0])},
        data_locations={"depth": "node", "q": "edge"},
    )


class TestWrite1dMeshDataset:
    """Tests for the 1D write path through ``MeshDataset.io.to_file``."""

    def test_to_file_does_not_raise_the_face_typeerror(self, chain_1d, tmp_path):
        """A 1D dataset writes instead of raising the ``_require_mesh2d`` ``TypeError``.

        Test scenario:
            The exact reproduction from #1700 — ``from_mesh1d(...).io.to_file(path)`` used to
            raise ``TypeError: writing a UGRID file is not available on a 1D mesh (Mesh1d)``.
            It must now produce a file on disk.
        """
        out = tmp_path / "chain.nc"
        chain_1d.io.to_file(out)
        assert out.exists(), "the 1D write must produce a file"

    def test_topology_declares_dimension_1_with_edges_not_faces(
        self, chain_1d, tmp_path
    ):
        """The written topology variable is a 1D UGRID mesh, not a 2D one.

        Test scenario:
            ``topology_dimension`` is 1, ``edge_node_connectivity`` and ``node_coordinates``
            are present, and no ``face_node_connectivity`` attribute is written.
        """
        out = tmp_path / "chain.nc"
        chain_1d.io.to_file(out)
        attrs = _topology_attrs(out, chain_1d.mesh_name)
        assert int(attrs["topology_dimension"]) == 1, attrs
        assert "edge_node_connectivity" in attrs, attrs
        assert "node_coordinates" in attrs, attrs
        assert "face_node_connectivity" not in attrs, attrs

    def test_node_dimension_and_coordinates_round_trip(self, chain_1d, tmp_path):
        """Node count, the ``nNodes`` dimension, and node coordinates survive the write.

        Test scenario:
            The file declares a ``{mesh}_nNodes`` dimension and no ``{mesh}_nFaces``; the
            node x/y arrays read back equal to the input coordinates.
        """
        out = tmp_path / "chain.nc"
        chain_1d.io.to_file(out)
        name = chain_1d.mesh_name
        dims = _dim_names(out)
        assert f"{name}_nNodes" in dims, dims
        assert f"{name}_nFaces" not in dims, dims
        np.testing.assert_allclose(
            _read_array(out, f"{name}_node_x"), np.array([0.0, 1.0, 2.0])
        )
        np.testing.assert_allclose(
            _read_array(out, f"{name}_node_y"), np.array([0.0, 0.5, 1.0])
        )

    def test_edge_node_connectivity_round_trips(self, chain_1d, tmp_path):
        """The edge-node table writes as an ``(n_edge, 2)`` array matching the input.

        Test scenario:
            Two edges ``[[0, 1], [1, 2]]`` write to a ``{mesh}_edge_nodes`` array of shape
            ``(2, 2)`` with the same node indices (0-based, start_index 0).
        """
        out = tmp_path / "chain.nc"
        chain_1d.io.to_file(out)
        enc = _read_array(out, f"{chain_1d.mesh_name}_edge_nodes")
        assert enc.shape == (2, 2), enc.shape
        np.testing.assert_array_equal(enc, np.array([[0, 1], [1, 2]]))

    def test_node_and_edge_data_variables_are_written(self, chain_1d, tmp_path):
        """Both a node-located and an edge-located variable survive the write.

        Test scenario:
            ``depth`` (node) reads back ``[3, 4, 5]`` and ``q`` (edge) reads back ``[7, 8]``,
            each tagged with its mesh and location.
        """
        out = tmp_path / "chain.nc"
        chain_1d.io.to_file(out)
        np.testing.assert_allclose(_read_array(out, "depth"), np.array([3.0, 4.0, 5.0]))
        np.testing.assert_allclose(_read_array(out, "q"), np.array([7.0, 8.0]))

    def test_to_bytes_works_on_1d(self, chain_1d):
        """``io.to_bytes`` serialises a 1D mesh in-memory instead of refusing it.

        Test scenario:
            Before #1700 ``io.to_bytes`` shared the face-only ``_require_mesh2d`` gate and
            raised on a 1D mesh; it must now return a non-empty NetCDFBase byte string.
        """
        raw = chain_1d.io.to_bytes()
        assert isinstance(raw, bytes), type(raw)
        assert len(raw) > 0, "to_bytes must return a non-empty NetCDFBase byte string"

    def test_crs_variable_is_written(self, chain_1d, tmp_path):
        """A grid-mapping / CRS variable is written for the dataset's EPSG.

        Test scenario:
            ``from_mesh1d`` defaults to EPSG:4326, so the file carries a ``crs`` variable
            with a ``grid_mapping_name``.
        """
        out = tmp_path / "chain.nc"
        chain_1d.io.to_file(out)
        ds = gdal.OpenEx(str(out), gdal.OF_MULTIDIM_RASTER)
        rg = ds.GetRootGroup()
        crs = rg.OpenMDArray("crs")
        assert crs is not None, "a crs variable must be written"
        attrs = {a.GetName() for a in crs.GetAttributes()}
        ds = None
        assert "grid_mapping_name" in attrs, attrs


class TestMesh1dToFile:
    """Tests for the standalone ``Mesh1d.to_file`` convenience."""

    def test_mesh1d_to_file_writes_a_1d_topology(self, tmp_path):
        """A bare ``Mesh1d`` (topology only) writes a 1D UGRID file.

        Test scenario:
            ``Mesh1d.from_arrays(...).to_file(path)`` produces a file whose topology variable
            declares ``topology_dimension: 1`` and an ``edge_node_connectivity``.
        """
        mesh = Mesh1d.from_arrays(
            node_x=np.array([0.0, 1.0, 2.0]),
            node_y=np.array([0.0, 0.0, 0.0]),
            edge_node_connectivity=np.array([[0, 1], [1, 2]]),
            epsg=4326,
        )
        out = tmp_path / "topology_only.nc"
        mesh.to_file(out)
        assert out.exists(), "Mesh1d.to_file must produce a file"
        attrs = _topology_attrs(out, "mesh1d")
        assert int(attrs["topology_dimension"]) == 1, attrs
        assert "edge_node_connectivity" in attrs, attrs

    def test_mesh1d_to_file_without_crs_omits_the_crs_variable(self, tmp_path):
        """A CRS-less ``Mesh1d`` writes a 1D topology but no ``crs`` grid-mapping variable.

        Test scenario:
            ``Mesh1d.from_arrays`` with no ``epsg`` has ``_crs is None``, so ``crs_wkt`` is
            ``None`` and ``write_ugrid_1d_topology`` must skip the ``crs`` variable while still
            writing a ``topology_dimension: 1`` mesh with an edge-node connectivity.
        """
        mesh = Mesh1d.from_arrays(
            node_x=np.array([0.0, 1.0, 2.0]),
            node_y=np.array([0.0, 0.0, 0.0]),
            edge_node_connectivity=np.array([[0, 1], [1, 2]]),
        )
        out = tmp_path / "no_crs.nc"
        mesh.to_file(out)
        assert out.exists(), "a CRS-less 1D mesh must still write"
        attrs = _topology_attrs(out, "mesh1d")
        assert int(attrs["topology_dimension"]) == 1, attrs
        assert "crs" not in _array_names(out), "no crs variable must be written"

    def test_mesh1d_to_file_through_a_named_write_driver(self, tmp_path, monkeypatch):
        """A named ``driver=`` forwards the mesh to that driver instead of the built-in writer.

        Test scenario:
            A fake ``write_mesh`` driver is injected into the registry; ``to_file(path,
            driver="fakewrite1d", binary=True)`` must hand the driver a ``MeshDataset`` wrapping
            this ``Mesh1d``, the path as a string, and the format option, writing nothing
            through the built-in path.
        """
        driver = _Mesh1dWriteDriver()
        monkeypatch.setattr(_drivers, "_CACHE", {driver.name: driver})
        mesh = Mesh1d.from_arrays(
            node_x=np.array([0.0, 1.0, 2.0]),
            node_y=np.array([0.0, 0.0, 0.0]),
            edge_node_connectivity=np.array([[0, 1], [1, 2]]),
            epsg=4326,
        )
        out = tmp_path / "via_driver.nc"
        mesh.to_file(out, driver="fakewrite1d", binary=True)
        assert len(driver.write_calls) == 1, driver.write_calls
        wrapped, path_arg, options = driver.write_calls[0]
        assert isinstance(wrapped, MeshDataset), type(wrapped).__name__
        assert wrapped.mesh is mesh, "the driver must receive this Mesh1d"
        assert path_arg == str(out), path_arg
        assert options == {"binary": True}, options
        assert not out.exists(), "the built-in writer must not run on the driver path"
