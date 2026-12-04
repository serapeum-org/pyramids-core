"""#1739: write a mesh1d discretisation together with its network1d branch layer.

The 1D writers existed separately (`write_ugrid_1d_topology` #1700, `write_ugrid_network1d`
#1702) but no single call wrote both, so `MeshDataset.io.to_file` on a 1D dataset emitted only
`mesh1d` and dropped the `network1d` branch layer. `io.to_file(path, network=...)` (and the
`write_ugrid_1d_model` primitive) must now write both topologies into one file with the
`coordinate_space` link, so a Deltares `net.nc` round-trips faithfully.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.branches import Network
from tests.netcdf.ugrid.conftest import (
    make_two_triangle_ds,
    md_attrs,
    mdarray_names,
    mesh_topologies,
)

pytestmark = pytest.mark.core


def _dataset() -> MeshDataset:
    """A 3-node 1D discretisation dataset (EPSG:4326)."""
    return MeshDataset.from_mesh1d(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
        epsg=4326,
    )


def _network() -> Network:
    """A two-branch network sharing the dataset's CRS."""
    return Network(
        branch_ids=["A", "B"],
        geom_x=np.array([0.0, 1.0, 2.0, 0.0, 0.0]),
        geom_y=np.array([0.0, 0.0, 0.0, 1.0, 3.0]),
        vertices_per_branch=np.array([3, 2]),
        edge_length=np.array([2.0, 2.0]),
        crs=4326,
    )


class TestCombined1dWrite:
    """``MeshDataset.io.to_file(path, network=...)`` writes both 1D topologies (#1739)."""

    def test_only_mesh1d_without_network(self, tmp_path):
        """Baseline: without a network, only the mesh1d topology is written (the old gap)."""
        out = tmp_path / "disc_only.nc"
        _dataset().io.to_file(out)
        assert mesh_topologies(out) == {"mesh1d": 1}, mesh_topologies(out)

    def test_both_topologies_with_network(self, tmp_path):
        """With ``network=``, both ``mesh1d`` and ``network1d`` land in one file."""
        out = tmp_path / "model.nc"
        _dataset().io.to_file(out, network=_network())
        topos = mesh_topologies(out)
        assert topos.get("mesh1d") == 1, topos
        assert topos.get("network1d") == 1, topos

    def test_mesh1d_links_to_network_via_coordinate_space(self, tmp_path):
        """The ``mesh1d`` topology references the branch layer through ``coordinate_space``."""
        out = tmp_path / "model.nc"
        _dataset().io.to_file(out, network=_network())
        assert md_attrs(out, "mesh1d").get("coordinate_space") == "network1d"

    def test_branch_layer_present(self, tmp_path):
        """The network1d branch geometry + ids survive the combined write."""
        out = tmp_path / "model.nc"
        _dataset().io.to_file(out, network=_network())
        names = mdarray_names(out)
        assert "network1d_geom_x" in names, names
        assert "network1d_branch_id" in names, names

    def test_single_crs_variable(self, tmp_path):
        """One shared ``crs`` variable is written, not one per topology."""
        out = tmp_path / "model.nc"
        _dataset().io.to_file(out, network=_network())
        assert "crs" in mdarray_names(out)

    def test_network_on_2d_dataset_raises(self, tmp_path):
        """Passing ``network=`` for a 2-D dataset is rejected with a ``TypeError``."""
        out = tmp_path / "bad.nc"
        surface_ds, net = make_two_triangle_ds(), _network()
        with pytest.raises(TypeError, match="only valid for a 1D dataset"):
            surface_ds.io.to_file(out, network=net)

    def test_network_on_2d_dataset_leaves_an_existing_file_intact(self, tmp_path):
        """The rejected 2-D ``network=`` write must not truncate a file already at ``path``."""
        out = tmp_path / "existing.nc"
        out.write_bytes(b"original payload")
        surface_ds, net = make_two_triangle_ds(), _network()
        with pytest.raises(TypeError, match="only valid for a 1D dataset"):
            surface_ds.io.to_file(out, network=net)
        assert out.read_bytes() == b"original payload", (
            "rejected write truncated the file"
        )

    def test_network_on_2d_dataset_creates_no_stray_file(self, tmp_path):
        """The rejected 2-D ``network=`` write must not create a file at ``path``."""
        out = tmp_path / "absent.nc"
        surface_ds, net = make_two_triangle_ds(), _network()
        with pytest.raises(TypeError, match="only valid for a 1D dataset"):
            surface_ds.io.to_file(out, network=net)
        assert not out.exists(), "rejected write left a stray file"

    def test_network_with_driver_raises(self, tmp_path):
        """Combining ``network=`` with ``driver=`` is rejected, not silently ignored."""
        out = tmp_path / "bad.nc"
        ds, net = _dataset(), _network()
        with pytest.raises(TypeError, match="without `driver`"):
            ds.io.to_file(out, driver="selafin", network=net)

    def test_primitive_write_ugrid_1d_model(self, tmp_path):
        """The ``io.write_ugrid_1d_model`` primitive writes both topologies directly."""
        from osgeo import gdal

        from pyramids.netcdf.ugrid.io import write_ugrid_1d_model
        from pyramids.netcdf.ugrid.mesh1d import Mesh1d

        mesh1d = Mesh1d.from_arrays(
            np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([[0, 1], [1, 2]]),
        )
        out = tmp_path / "prim.nc"
        drv = gdal.GetDriverByName("netCDF")
        ds = drv.CreateMultiDimensional(str(out))
        write_ugrid_1d_model(ds.GetRootGroup(), mesh1d, _network())
        ds = None
        topos = mesh_topologies(out)
        assert topos.get("mesh1d") == 1, topos
        assert topos.get("network1d") == 1, topos

    def test_standalone_network_writes_its_own_crs(self, tmp_path):
        """A standalone ``write_ugrid_network1d`` with a CRS emits its own ``crs`` variable."""
        from osgeo import gdal
        from pyproj import CRS

        from pyramids.netcdf.ugrid.io import write_ugrid_network1d

        out = tmp_path / "net.nc"
        drv = gdal.GetDriverByName("netCDF")
        ds = drv.CreateMultiDimensional(str(out))
        write_ugrid_network1d(
            ds.GetRootGroup(), _network(), crs_wkt=CRS.from_epsg(4326).to_wkt()
        )
        ds = None
        assert "crs" in mdarray_names(out), mdarray_names(out)
