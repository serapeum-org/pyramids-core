"""A file that declares `topology_dimension = 1` and has faces all the same.

The parser records the dimension as given. The mesh is built from what the file holds: faces make a
`Mesh2d`. A file of dimension 1 without faces is a real 1D mesh, and `test_read_1d.py` covers it.
"""

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.mesh import Mesh2d

pytestmark = pytest.mark.interop


@pytest.fixture
def one_dimensional_file(tmp_path):
    """A UGRID file whose topology variable declares `topology_dimension = 1`."""
    mesh = MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        data={"d": np.array([1.0, 2.0])},
        data_locations={"d": "face"},
    )
    dataset = mesh.interop.to_xarray()
    dataset[mesh.mesh_name].attrs["topology_dimension"] = np.int32(1)
    path = tmp_path / "one_d.nc"
    dataset.to_netcdf(path)
    return path


class TestDeclaredTopologyDimension:
    """A file declaring a dimension other than 2."""

    def test_it_is_read_rather_than_refused(self, one_dimensional_file):
        """The parser accepts it; there is no `topology_dimension == 2` filter.

        Test scenario:
            The topology check is `topo_dim is not None and node_x_var is not None and
            node_y_var is not None` -- the value is cast to int and recorded, never compared
            with 2. So the stated reason a network cannot be read from a file was not the
            operative one.
        """
        read_back = MeshDataset.read_file(str(one_dimensional_file))

        assert read_back.n_node == 4, (
            f"expected the file's 4 nodes, got {read_back.n_node}"
        )

    def test_the_declared_dimension_is_recorded_as_given(self, one_dimensional_file):
        """`topology_dimension` round trips as 1, not normalised to 2."""
        read_back = MeshDataset.read_file(str(one_dimensional_file))
        topologies = read_back.metadata.mesh_topologies

        assert [topo.topology_dimension for topo in topologies] == [1], (
            f"the declared dimension should survive, got "
            f"{[topo.topology_dimension for topo in topologies]}"
        )

    def test_it_still_comes_back_as_a_mesh2d(self, one_dimensional_file):
        """The faces decide, so a file that was read before #2099 is read the same way after it."""
        read_back = MeshDataset.read_file(str(one_dimensional_file))

        assert isinstance(read_back.mesh, Mesh2d), (
            f"a file with faces should give a Mesh2d, got {type(read_back.mesh).__name__}"
        )
