"""Unit tests for pyramids.netcdf.ugrid.interpolation.

Covers mesh_to_grid nearest-neighbor and linear interpolation,
and the to_dataset() bridge method on MeshDataset.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.dataset import Dataset
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.interpolation import mesh_to_grid
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.models import MeshTopologyInfo, MeshVariable
from tests.netcdf.ugrid.conftest import make_square_row

pytestmark = pytest.mark.core


@pytest.fixture
def grid_mesh():
    """4-face unit square mesh with known face values.

    Layout::

        6---7---8
        |   |   |
        3---4---5
        |   |   |
        0---1---2

    Returns:
        Tuple of (Mesh2d, face_data) where face_data=[10, 20, 30, 40].
    """
    node_x = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    node_y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    faces = np.array(
        [
            [0, 1, 4, 3],
            [1, 2, 5, 4],
            [3, 4, 7, 6],
            [4, 5, 8, 7],
        ],
        dtype=np.intp,
    )
    mesh = Mesh2d(
        node_x=node_x,
        node_y=node_y,
        face_node_connectivity=Connectivity(
            data=faces,
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )
    face_data = np.array([10.0, 20.0, 30.0, 40.0])
    return mesh, face_data


class TestMeshToGridNearest:
    """Tests for mesh_to_grid with nearest-neighbor method (UGRID-10)."""

    def test_basic_nearest(self, grid_mesh):
        """Test nearest-neighbor interpolation produces valid grid.

        Test scenario:
            Interpolate 4-face mesh to a grid with cell_size=0.5.
            Should produce a grid with expected dimensions.
        """
        mesh, data = grid_mesh
        grid, _ = mesh_to_grid(mesh, data, "face", cell_size=0.5, method="nearest")
        assert grid.ndim == 2, f"Expected 2D array, got {grid.ndim}D"
        assert grid.shape == (4, 4), f"Expected shape (4, 4), got {grid.shape}"

    def test_geotransform(self, grid_mesh):
        """Test geotransform is correct.

        Test scenario:
            For bounds [0,0,2,2] and cell_size=0.5, geotransform should
            have x_origin=0, y_origin=2, pixel_size=0.5.
        """
        mesh, data = grid_mesh
        _, geo = mesh_to_grid(mesh, data, "face", cell_size=0.5)
        assert geo[0] == pytest.approx(0.0), f"Expected x_origin=0, got {geo[0]}"
        assert geo[1] == pytest.approx(0.5), f"Expected cell_size=0.5, got {geo[1]}"
        assert geo[3] == pytest.approx(2.0), f"Expected y_origin=2, got {geo[3]}"
        assert geo[5] == pytest.approx(-0.5), f"Expected -cell_size=-0.5, got {geo[5]}"

    def test_values_mapped_correctly(self, grid_mesh):
        """Test that grid values correspond to nearest face values.

        Test scenario:
            Cell at center of face 0 (centroid 0.5, 0.5) should get value 10.
        """
        mesh, data = grid_mesh
        grid, _ = mesh_to_grid(mesh, data, "face", cell_size=1.0)
        assert grid[1, 0] == pytest.approx(10.0), (
            f"Expected 10.0 at face 0 region, got {grid[1, 0]}"
        )
        assert grid[1, 1] == pytest.approx(20.0), (
            f"Expected 20.0 at face 1 region, got {grid[1, 1]}"
        )

    def test_nodata_outside_mesh(self, grid_mesh):
        """Test nodata for cells far from mesh.

        Test scenario:
            With tight max_distance, cells outside should be nodata.
        """
        mesh, data = grid_mesh
        grid, _ = mesh_to_grid(
            mesh,
            data,
            "face",
            cell_size=0.5,
            bounds=(-5, -5, 7, 7),
            nodata=-9999.0,
            max_distance=0.1,
        )
        assert np.any(grid == -9999.0), "Should have nodata cells outside mesh"

    def test_custom_bounds(self, grid_mesh):
        """Test interpolation with custom bounds.

        Test scenario:
            Custom bounds [0, 0, 1, 1] should produce a smaller grid.
        """
        mesh, data = grid_mesh
        grid, _ = mesh_to_grid(
            mesh,
            data,
            "face",
            cell_size=0.5,
            bounds=(0.0, 0.0, 1.0, 1.0),
        )
        assert grid.shape == (2, 2), f"Expected shape (2, 2), got {grid.shape}"

    def test_node_location(self, grid_mesh):
        """Test interpolation with node-centered data.

        Test scenario:
            Node data should use node coordinates for interpolation.
        """
        mesh, _ = grid_mesh
        node_data = np.arange(9, dtype=np.float64)
        grid, _ = mesh_to_grid(mesh, node_data, "node", cell_size=1.0)
        assert grid.ndim == 2, f"Expected 2D, got {grid.ndim}D"

    def test_unknown_location_raises(self, grid_mesh):
        """Test that unknown location raises ValueError.

        Test scenario:
            location='volume' should raise ValueError.
        """
        mesh, data = grid_mesh
        with pytest.raises(ValueError, match="Unknown location"):
            mesh_to_grid(mesh, data, "volume", cell_size=0.5)

    def test_unknown_method_raises(self, grid_mesh):
        """Test that unknown method raises ValueError.

        Test scenario:
            method='cubic' should raise ValueError.
        """
        mesh, data = grid_mesh
        with pytest.raises(ValueError, match="Unknown interpolation method"):
            mesh_to_grid(mesh, data, "face", cell_size=0.5, method="cubic")


class TestMeshToGridLinear:
    """Tests for mesh_to_grid with linear method (UGRID-11)."""

    def test_linear_produces_grid(self, grid_mesh):
        """Test linear interpolation produces valid grid.

        Test scenario:
            Should produce a grid without errors.
        """
        mesh, data = grid_mesh
        grid, _ = mesh_to_grid(mesh, data, "face", cell_size=0.5, method="linear")
        assert grid.ndim == 2, f"Expected 2D, got {grid.ndim}D"
        assert grid.shape == (4, 4), f"Expected (4, 4), got {grid.shape}"

    def test_linear_node_data(self, grid_mesh):
        """Test linear interpolation with node-centered data.

        Test scenario:
            Should interpolate smoothly between node values.
        """
        mesh, _ = grid_mesh
        node_data = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.float64)
        grid, _ = mesh_to_grid(mesh, node_data, "node", cell_size=0.5, method="linear")
        assert grid.ndim == 2, f"Expected 2D, got {grid.ndim}D"
        valid = grid[grid != -9999.0]
        assert len(valid) > 0, "Should have some valid interpolated values"


class TestToDataset:
    """Tests for MeshDataset.to_dataset() method (UGRID-12)."""

    def test_to_dataset_basic(self, ugrid_convention_nc_path):
        """Test to_dataset produces a pyramids Dataset.

        Test scenario:
            Should return a Dataset with correct dimensions.
        """

        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        raster = ds.io.to_dataset("mesh2d_node_z", cell_size=500.0)
        assert isinstance(raster, Dataset), f"Expected Dataset, got {type(raster)}"
        assert raster.rows > 0, f"Expected positive rows, got {raster.rows}"
        assert raster.columns > 0, f"Expected positive cols, got {raster.columns}"

    def test_to_dataset_cell_size(self, ugrid_convention_nc_path):
        """Test that cell size is correctly set on the output Dataset.

        Test scenario:
            cell_size=500 should be reflected in the Dataset.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        raster = ds.io.to_dataset("mesh2d_node_z", cell_size=500.0)
        assert abs(raster.cell_size - 500.0) < 1e-6, (
            f"Expected cell_size 500, got {raster.cell_size}"
        )

    def test_to_dataset_linear(self, ugrid_convention_nc_path):
        """Test to_dataset with linear interpolation.

        Test scenario:
            Linear method should produce a smoother result.
        """

        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        raster = ds.io.to_dataset("mesh2d_node_z", cell_size=1000.0, method="linear")
        assert isinstance(raster, Dataset), f"Expected Dataset, got {type(raster)}"

    def test_to_dataset_invalid_variable(self, ugrid_convention_nc_path):
        """Test to_dataset with invalid variable name.

        Test scenario:
            Should raise KeyError.
        """
        ds = MeshDataset.read_file(ugrid_convention_nc_path)
        with pytest.raises(KeyError):
            ds.io.to_dataset("nonexistent", cell_size=500.0)


class TestInterpolationEdgeCases:
    """Tests for edge cases in interpolation."""

    def test_nan_in_data(self, grid_mesh):
        """Test interpolation with NaN values in source data.

        Test scenario:
            NaN values in source should propagate to nearest grid cells.
        """
        mesh, _ = grid_mesh
        data_with_nan = np.array([np.nan, 20.0, 30.0, 40.0])
        grid, _ = mesh_to_grid(mesh, data_with_nan, "face", cell_size=1.0)
        assert np.any(np.isnan(grid)), "NaN should propagate to output"

    def test_edge_location_missing_coords_raises(self, grid_mesh):
        """Test that edge location raises when edge coords unavailable.

        Test scenario:
            Mesh without edge_x/edge_y should raise ValueError.
        """
        mesh, data = grid_mesh
        with pytest.raises(ValueError, match="Edge coordinates not available"):
            mesh_to_grid(mesh, data, "edge", cell_size=0.5)

    def test_cell_size_larger_than_mesh(self, grid_mesh):
        """Test interpolation with cell_size larger than mesh extent.

        Test scenario:
            cell_size=10 on a [0,2]x[0,2] mesh should produce a 1x1 grid.
        """
        mesh, data = grid_mesh
        grid, _ = mesh_to_grid(mesh, data, "face", cell_size=10.0)
        assert grid.shape == (1, 1), f"Expected (1, 1), got {grid.shape}"


class TestToDatasetChecksItsCellSize:
    """`to_dataset(cell_size=)` refuses a size that is not one, and never gives an empty axis (#1976)."""

    @pytest.mark.parametrize(
        "bounds",
        [(0.0, 1.0, 2.0, 0.0), (2.0, 0.0, 0.0, 1.0), (0.0, 0.0, float("nan"), 1.0)],
    )
    def test_bounds_the_wrong_way_round(self, bounds):
        """One cell is the least a grid gets, which must not hide a negative span."""
        mesh = make_square_row([1.0, 2.0])
        with pytest.raises(ValueError, match="bounds must be"):
            mesh.io.to_dataset("depth", 1.0, bounds=bounds)

    @pytest.mark.parametrize("cell_size", [0, 0.0, -1.0, float("nan")])
    def test_a_size_that_is_not_positive(self, cell_size):
        mesh = make_square_row([1.0, 2.0])
        with pytest.raises(ValueError, match="cell_size must be positive"):
            mesh.io.to_dataset("depth", cell_size=cell_size)

    def test_a_mesh_without_height_gets_one_row(self):
        mesh = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 2.0]),
            node_y=np.zeros(3),
            face_node_connectivity=np.array([[0, 1, 2]]),
            data={"depth": np.array([7.0])},
        )
        raster = mesh.io.to_dataset("depth", cell_size=0.5)
        assert raster.shape == (1, 1, 4)

    def test_a_last_partial_cell_is_still_covered(self):
        """The raster reaches past the mesh rather than stopping short of it."""
        raster = make_square_row([1.0, 2.0, 3.0]).io.to_dataset("depth", cell_size=0.9)
        assert raster.shape == (1, 2, 4)


class TestToDatasetNamesTheLayer:
    """A variable with layers is refused with the way out, not with an error of NumPy or SciPy (#2146)."""

    @pytest.fixture
    def layered(self):
        """Builds a mesh of six quads in two rows, whose `t` has two layers along `dimensions`."""

        def build(dimensions):
            xs, ys = np.meshgrid(np.arange(4.0), np.arange(3.0))
            corner = np.array([0, 1, 2, 4, 5, 6])[:, None]
            faces = np.arange(6.0)
            order = ("time", "nLayers", "mesh2d_nFaces")
            values = np.array([[faces, faces + 100.0], [faces + 200.0, faces + 300.0]])
            if "time" not in dimensions:
                order, values = order[1:], values[0]
            mesh = MeshDataset.from_arrays(
                node_x=xs.ravel(),
                node_y=ys.ravel(),
                face_node_connectivity=corner + np.array([0, 1, 5, 4]),
                data={"t": values.transpose([order.index(d) for d in dimensions])},
            )
            mesh["t"].dimensions = dimensions
            return mesh

        return build

    @pytest.mark.parametrize("method", ["nearest", "linear"])
    @pytest.mark.parametrize(
        "dimensions",
        [
            ("nLayers", "mesh2d_nFaces"),
            ("mesh2d_nFaces", "nLayers"),
            ("time", "nLayers", "mesh2d_nFaces"),
            ("time", "mesh2d_nFaces", "nLayers"),
        ],
    )
    def test_the_message_names_a_way_out_that_works(self, layered, dimensions, method):
        """The last order is the one D-Flow FM writes."""
        mesh = layered(dimensions)
        with pytest.raises(ValueError, match=r"Select a layer first.*isel_layer\(0\)"):
            mesh.io.to_dataset("t", 1.0, method=method)

        raster = mesh.selection.isel_layer(0).io.to_dataset("t", 1.0, method=method)
        assert raster.io.read_array().tolist() == [[3.0, 4.0, 5.0], [0.0, 1.0, 2.0]]

    @pytest.mark.parametrize("method", ["nearest", "linear", "idw"])
    @pytest.mark.parametrize(
        "dimensions",
        [
            ("nLayers", "mesh2d_nFaces"),
            ("time", "nLayers", "mesh2d_nFaces"),
            ("time", "mesh2d_nFaces", "nLayers"),
        ],
    )
    def test_the_grid_of_another_raster(self, layered, dimensions, method):
        """`rasterize_like` took the first layer without a word, or failed when there was time too."""
        mesh = layered(dimensions)
        one = mesh.selection.isel_layer(0)
        reference = one.io.to_dataset("t", 1.0)
        with pytest.raises(ValueError, match=r"^rasterize_like.*Select a layer first"):
            mesh.io.rasterize_like(reference, "t", method=method)

        raster = one.io.rasterize_like(reference, "t", method=method)
        expected = [[3.0, 4.0, 5.0], [0.0, 1.0, 2.0]]
        np.testing.assert_allclose(raster.io.read_array(), expected)

    def test_the_first_step_when_time_is_stored_last(self, layered):
        """`rasterize_like` took the first face there."""
        mesh = layered(("nLayers", "mesh2d_nFaces"))
        reference = mesh.selection.isel_layer(0).io.to_dataset("t", 1.0)
        mesh = mesh.variables.with_variable(
            "s", np.arange(12.0).reshape(6, 2), location="face"
        )
        mesh["s"].dimensions = ("mesh2d_nFaces", "time")
        raster = mesh.io.rasterize_like(reference, "s")
        assert raster.io.read_array().tolist() == [[6.0, 8.0, 10.0], [0.0, 2.0, 4.0]]

    def test_an_image_is_refused_the_same_way(self, layered):
        mesh = layered(("nLayers", "mesh2d_nFaces"))
        with pytest.raises(ValueError, match="Select a layer first"):
            mesh.glyph.to_image("t", cell_size=1.0)

    def test_a_1d_mesh_is_not_sent_to_select_a_layer(self):
        """It has no faces to rasterise, whichever layer is taken."""
        mesh = MeshDataset.from_mesh1d(
            node_x=np.array([0.0, 1.0, 2.0]),
            node_y=np.zeros(3),
            edge_node_connectivity=np.array([[0, 1], [1, 2]]),
            data={"t": np.zeros((2, 3))},
        )
        mesh["t"].dimensions = ("nLayers", "network_nNodes")
        with pytest.raises(TypeError, match="not available on a 1D mesh"):
            mesh.io.to_dataset("t", 1.0)
