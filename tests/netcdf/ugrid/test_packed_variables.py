"""CF-packed mesh files are read in physical units (#1887).

A file may store a variable as small integers with `scale_factor` / `add_offset`. The mesh
reader used to hand the stored counts back with no sign that they were counts, and a save then
dropped the packing, so the physical values were gone. GDAL's own unscaled view is the oracle.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base.vertical import LayerCoordinate
from pyramids.netcdf.ugrid import MeshDataset, Network
from pyramids.netcdf.ugrid.io import parse_network1d, parse_ugrid_topology
from pyramids.netcdf.ugrid.mesh import Mesh2d

pytestmark = pytest.mark.core

PHYSICAL = [[10.1, 10.2], [10.3, np.nan]]


def _pack(path: str, name: str, scale: float, offset: float, **attributes: int) -> None:
    """Declare a CF packing on one stored array of an existing file.

    Args:
        path: The NetCDF file, edited in place.
        name: The array to declare it on.
        scale: The `scale_factor`.
        offset: The `add_offset`.
        **attributes: Further `int16` attributes for the array.
    """
    source = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
    array = source.GetRootGroup().OpenMDArray(name)
    array.SetScale(scale)
    array.SetOffset(offset)
    for key, value in attributes.items():
        kind = gdal.ExtendedDataType.Create(gdal.GDT_Int16)
        array.CreateAttribute(key, [], kind).Write(value)


def _through_gdal(path: str, name: str = "depth") -> np.ndarray:
    """The physical values of an array as GDAL unpacks them."""
    source = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
    return source.GetRootGroup().OpenMDArray(name).GetUnscaled().ReadAsArray()


@pytest.fixture
def stored_mesh() -> MeshDataset:
    """Two triangles over two steps, stored as `int16` counts with a `-999` gap."""
    mesh = MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        data={"depth": np.array([[1, 2], [3, -999]], dtype="int16")},
    )
    mesh["depth"].nodata = -999
    return mesh


@pytest.fixture
def packed_file(stored_mesh, tmp_path) -> str:
    """The same mesh in a file that declares `depth = stored * 0.1 + 10`."""
    path = str(tmp_path / "packed.nc")
    stored_mesh.io.to_file(path)
    _pack(path, "depth", 0.1, 10.0)
    return path


class TestAPackedVariableIsReadInPhysicalUnits:
    """The values, their gap and their dtype all describe the unpacked data."""

    def test_the_whole_array_matches_gdal(self, packed_file):
        """`.data` holds what GDAL's unscaled view holds, the gap as `NaN`."""
        depth = MeshDataset.read_file(packed_file)["depth"]

        np.testing.assert_allclose(depth.data, PHYSICAL)
        np.testing.assert_allclose(depth.data, _through_gdal(packed_file))

    def test_the_metadata_describes_the_unpacked_values(self, packed_file):
        """`dtype` and `nodata` are right before the data is ever loaded."""
        depth = MeshDataset.read_file(packed_file)["depth"]

        assert depth.dtype == np.float64
        assert np.isnan(depth.nodata)
        assert depth._data is None, "reading the metadata must not load the values"

    def test_one_time_step_is_unpacked_too(self, packed_file):
        """The windowed read of a single step is a second path to the same array."""
        step = MeshDataset.read_file(packed_file)["depth"].isel(time=0)

        np.testing.assert_allclose(step.data, PHYSICAL[0])

    def test_a_reduction_skips_the_gap(self, packed_file):
        """The gap stays a gap: scaled like a value it would read as a depth of -89.9."""
        mean = MeshDataset.read_file(packed_file).selection.reduce("mean")

        np.testing.assert_allclose(mean["depth"].data, [10.2, 10.2])

    def test_a_save_keeps_the_physical_values(self, packed_file, tmp_path):
        """A read and a write used to leave the raw counts and no packing."""
        rewritten = str(tmp_path / "rewritten.nc")
        MeshDataset.read_file(packed_file).io.to_file(rewritten)

        np.testing.assert_allclose(_through_gdal(rewritten), PHYSICAL)
        np.testing.assert_allclose(
            MeshDataset.read_file(rewritten)["depth"].data, PHYSICAL
        )

    def test_bounds_given_in_stored_counts_are_not_kept(self, stored_mesh, tmp_path):
        """`valid_min` / `valid_max` describe the counts, so they go with them.

        Test scenario:
            A reader that honours them, such as `netCDF4`, would mask every value of the saved
            file: 10.1 is above a `valid_max` of 3.
        """
        path = str(tmp_path / "bounded.nc")
        stored_mesh.io.to_file(path)
        _pack(path, "depth", 0.1, 10.0, valid_min=1, valid_max=3)

        assert not {"valid_min", "valid_max"} & set(
            MeshDataset.read_file(path)["depth"].attributes
        )


class TestTheCoordinatesAreUnpacked:
    """A packed coordinate would otherwise put the whole mesh in the wrong place."""

    def test_packed_node_coordinates(self, stored_mesh, tmp_path):
        """`node_x` stored as 0, 1, 1, 0 with scale 0.5 and offset 100."""
        path = str(tmp_path / "coordinates.nc")
        stored_mesh.io.to_file(path)
        _pack(path, "mesh2d_node_x", 0.5, 100.0)

        mesh = MeshDataset.read_file(path).mesh

        assert mesh.node_x.tolist() == [100.0, 100.5, 100.5, 100.0]
        assert mesh.node_y.tolist() == [0.0, 0.0, 1.0, 1.0], (
            "an unpacked one is untouched"
        )

    def test_a_mesh_without_node_coordinates_is_refused(self, packed_file):
        """The coordinates are the one part a mesh cannot be read without."""
        source = gdal.OpenEx(packed_file, gdal.OF_MULTIDIM_RASTER)
        root = source.GetRootGroup()
        topology = replace(parse_ugrid_topology(root)[0], node_x_var="")

        with pytest.raises(ValueError, match="Cannot read node coordinate arrays"):
            Mesh2d._from_gdal_group(root, topology)

    def test_a_packed_layer_coordinate(self, stored_mesh, tmp_path):
        """Sigma levels are commonly stored as scaled integers."""
        path = str(tmp_path / "layers.nc")
        mesh = stored_mesh.variables.with_variable(
            "salinity", np.ones((2, 3, 2)), location="face"
        )
        mesh._layer_coordinate = LayerCoordinate(
            values=np.array([-9.0, -5.0, -1.0]),
            standard_name="ocean_sigma_coordinate",
            name="mesh2d_layer_sigma",
        )
        mesh.io.to_file(path)
        _pack(path, "mesh2d_layer_sigma", 0.1, 0.0)

        levels = MeshDataset.read_file(path).layer_coordinate

        np.testing.assert_allclose(levels.values, [-0.9, -0.5, -0.1])

    def test_a_packed_branch_layer(self, tmp_path):
        """The branch geometry of a 1D model and its lengths are coordinates too."""
        path = str(tmp_path / "network.nc")
        line = MeshDataset.from_mesh1d(
            node_x=np.array([0.0, 1.0]),
            node_y=np.array([0.0, 0.0]),
            edge_node_connectivity=np.array([[0, 1]]),
        )
        network = Network(
            branch_ids=["A"],
            geom_x=np.array([0.0, 1.0]),
            geom_y=np.array([0.0, 0.0]),
            vertices_per_branch=np.array([2]),
            edge_length=np.array([1.0]),
        )
        line.io.to_file(path, network=network)
        _pack(path, "network1d_geom_x", 0.5, 100.0)
        _pack(path, "network1d_edge_length", 0.5, 0.0)

        source = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        branches = parse_network1d(source.GetRootGroup())

        assert branches.geom_x.tolist() == [100.0, 100.5]
        assert branches.geom_y.tolist() == [0.0, 0.0]
        assert branches.edge_length.tolist() == [0.5]


class TestAnUnpackedVariableIsLeftAlone:
    """Most files declare no packing, and reading one must cost and change nothing."""

    @pytest.mark.parametrize("packing", [None, (1.0, 0.0)])
    def test_integers_stay_integers(self, stored_mesh, tmp_path, packing):
        """An absent or identity packing keeps the stored dtype and sentinel.

        Args:
            stored_mesh: The `int16` mesh.
            tmp_path: pytest temp directory.
            packing: The `(scale, offset)` to declare, or `None` for none.
        """
        path = str(tmp_path / "plain.nc")
        stored_mesh.io.to_file(path)
        if packing is not None:
            _pack(path, "depth", *packing)

        depth = MeshDataset.read_file(path)["depth"]

        assert depth.data.tolist() == [[1, 2], [3, -999]]
        assert depth.data.dtype == np.int16
        assert depth.dtype == np.int16
        assert depth.nodata == -999
