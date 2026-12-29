"""Reading a 1D UGRID file with the built-in reader (issue #2099).

The files come from pyramids' own writers, or from `_dflowfm_file`, which lays one out as D-Flow FM does: the topology
variables are scalars, which GDAL leaves out of its listing, and the nodes are listed by branch and offset as well.
"""

from __future__ import annotations

import gc
import warnings

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf.cf import write_attributes_to_md_array
from pyramids.netcdf.ugrid import (
    Connectivity,
    Mesh1d,
    Mesh1d2d,
    Mesh2d,
    MeshDataset,
    Network,
    NoMeshTopologyError,
)
from pyramids.netcdf.ugrid._drivers import (
    MESH_DRIVER_API_VERSION,
    UnsupportedMeshFormatError,
)
from pyramids.netcdf.ugrid.io import _MeshArrayScan
from pyramids.netcdf.ugrid.models import TIME_UNITS_ATTR

pytestmark = pytest.mark.core

NODE_X, NODE_Y = np.array([0.0, 100.0, 200.0]), np.array([0.0, 10.0, 0.0])
EDGES = np.array([[0, 1], [1, 2]])
DATES = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")


def _river(**options) -> MeshDataset:
    """A 3-node, 2-edge river with a level on the nodes and a flow on the edges."""
    arguments = {
        "node_x": NODE_X,
        "node_y": NODE_Y,
        "edge_node_connectivity": EDGES,
        "data": {"level": np.array([1.0, 2.0, 3.0]), "flow": np.array([5.0, 6.0])},
        "data_locations": {"level": "node", "flow": "edge"},
    }
    return MeshDataset.from_mesh1d(**{**arguments, **options})


def _branches() -> Network:
    """One branch that runs through the nodes of `_river`."""
    return Network(
        branch_ids=["Rhine"],
        geom_x=NODE_X,
        geom_y=NODE_Y,
        vertices_per_branch=np.array([3]),
    )


def _coupled(path) -> str:
    """Write the river and a two-face surface into one file, with a contact between them."""
    surface = Mesh2d(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=Connectivity(
            np.array([[0, 1, 2], [0, 2, 3]]), -1, "face_node_connectivity", 0
        ),
    )
    contacts = np.array([0]), np.array([1])
    Mesh1d2d(_river().mesh, surface, *contacts).to_file(path)
    return str(path)


def _array(rg, name, dims, values=None, **attrs) -> None:
    """Create one variable; one without `dims` is a scalar, which GDAL does not list."""
    kind = gdal.GDT_Int32 if values is None else gdal.GDT_Float64
    if values is not None and np.issubdtype(np.asarray(values).dtype, np.integer):
        kind = gdal.GDT_Int32
    array = rg.CreateMDArray(name, dims, gdal.ExtendedDataType.Create(kind))
    write_attributes_to_md_array(array, attrs)
    if values is not None:
        array.Write(np.ascontiguousarray(values))


def _network_file(path, edges, declared="edges") -> str:
    """Write three nodes and the edge table `edges`; the topology names it as `declared`."""
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    rg = store.GetRootGroup()
    nodes = [rg.CreateDimension("nNodes", None, None, 3)]
    shape = [
        rg.CreateDimension(f"d{axis}", None, None, size)
        for axis, size in enumerate(edges.shape)
    ]
    _array(
        rg,
        "net",
        nodes,
        np.zeros(3),
        cf_role="mesh_topology",
        topology_dimension=1,
        node_coordinates="node_x node_y",
        edge_node_connectivity=declared,
    )
    _array(rg, "node_x", nodes, NODE_X)
    _array(rg, "node_y", nodes, NODE_Y)
    _array(rg, "edges", shape, edges)
    return str(path)


def _many_meshes(path, names) -> str:
    """Write one scalar topology per name, and in the reverse order one variable on each."""
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    rg = store.GetRootGroup()
    nodes = [rg.CreateDimension("nNodes", None, None, 3)]
    for name in names:
        topology = {"cf_role": "mesh_topology", "topology_dimension": 2}
        _array(rg, name, [], **topology, node_coordinates="node_x node_y")
    for name in reversed(names):
        where = {"mesh": name, "location": "node"}
        _array(rg, f"value_{name}", nodes, np.zeros(3), **where)
    return str(path)


def _dflowfm_file(path, *, x_and_y=True, results=True, surface=False, epsg=0) -> str:
    """Write a 1D model the way D-Flow FM does.

    Args:
        path: The file.
        x_and_y: List x and y after the branch and the offset of each node.
        results: Add a variable on the 1D mesh. Without one nothing in the file refers to that mesh.
        surface: Add a two-face `mesh2d` with a variable on its faces.
        epsg: The code of the CRS. D-Flow FM writes 0 for none, and a `grid_mapping_name` that names
            no projection either way.
    """
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    rg = store.GetRootGroup()
    size = {"network_nNodes": 2, "network_nEdges": 1, "network_nGeometryNodes": 3}
    size |= {"mesh1d_nNodes": 3, "mesh1d_nEdges": 2, "Two": 2}
    if surface:
        size |= {"mesh2d_nNodes": 4, "mesh2d_nFaces": 2, "Three": 3}
    dim = {name: rg.CreateDimension(name, None, None, n) for name, n in size.items()}
    x, y = "projection_x_coordinate", "projection_y_coordinate"
    crs = {"epsg": epsg, "grid_mapping_name": "Unknown projected"}
    _array(rg, "projected_coordinate_system", [], **crs)
    topology = {"cf_role": "mesh_topology", "topology_dimension": 1}
    _array(
        rg,
        "network",
        [],
        **topology,
        edge_geometry="network_geometry",
        edge_node_connectivity="network_edge_nodes",
        node_coordinates="network_node_x network_node_y",
    )
    ends = [dim["network_nNodes"]]
    _array(rg, "network_node_x", ends, NODE_X[[0, 2]], standard_name=x)
    _array(rg, "network_node_y", ends, NODE_Y[[0, 2]], standard_name=y)
    table = [dim["network_nEdges"], dim["Two"]]
    _array(rg, "network_edge_nodes", table, np.array([[0, 1]]), mesh="network")
    _array(rg, "network_geom_x", [dim["network_nGeometryNodes"]], NODE_X)
    _array(rg, "network_geom_y", [dim["network_nGeometryNodes"]], NODE_Y)
    counts = [dim["network_nEdges"]]
    _array(rg, "network_geom_node_count", counts, np.array([3], dtype=np.int32))
    fixed_width = gdal.ExtendedDataType.CreateString(40)
    ids = rg.CreateMDArray("network_branch_id", counts, fixed_width)
    ids.Write(["Rhine".ljust(40)])
    listed = "mesh1d_node_branch mesh1d_node_offset"
    if x_and_y:
        listed += " mesh1d_node_x mesh1d_node_y"
    _array(
        rg,
        "mesh1d",
        [],
        **topology,
        coordinate_space="network",
        edge_node_connectivity="mesh1d_edge_nodes",
        node_coordinates=listed,
        edge_coordinates=listed.replace("node", "edge"),
    )
    nodes, edges = [dim["mesh1d_nNodes"]], [dim["mesh1d_nEdges"]]
    _array(rg, "mesh1d_node_branch", nodes, np.zeros(3, dtype=np.int32), start_index=0)
    _array(rg, "mesh1d_node_offset", nodes, np.array([0.0, 100.5, 201.0]))
    _array(rg, "mesh1d_node_x", nodes, NODE_X, standard_name=x)
    _array(rg, "mesh1d_node_y", nodes, NODE_Y, standard_name=y)
    table = [*edges, dim["Two"]]
    _array(rg, "mesh1d_edge_nodes", table, (EDGES + 1).astype("int32"), start_index=1)
    if results:
        level = {"mesh": "mesh1d", "location": "node"}
        _array(rg, "mesh1d_s1", nodes, np.array([1.0, 2.0, 3.0]), **level)
    if surface:
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        _array(
            rg,
            "mesh2d",
            [],
            cf_role="mesh_topology",
            topology_dimension=2,
            node_coordinates="mesh2d_node_x mesh2d_node_y",
            edge_coordinates="mesh2d_edge_x mesh2d_edge_y",
            face_node_connectivity="mesh2d_face_nodes",
        )
        _array(rg, "mesh2d_node_x", [dim["mesh2d_nNodes"]], np.array([0.0, 1, 1, 0]))
        _array(rg, "mesh2d_node_y", [dim["mesh2d_nNodes"]], np.array([0.0, 0, 1, 1]))
        _array(rg, "mesh2d_face_nodes", [dim["mesh2d_nFaces"], dim["Three"]], faces)
        depth = {"mesh": "mesh2d", "location": "face"}
        _array(rg, "depth", [dim["mesh2d_nFaces"]], np.array([7.0, 8.0]), **depth)
    return str(path)


class _Plugin:
    """A `.nc` driver that takes every file and answers a one-edge mesh of its own."""

    name, long_name, suffixes = "plugin1d", "1D plugin (fake)", (".nc",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh", "read_data"})

    def __init__(self, dataset: bool = False):
        self.dataset = dataset
        self.lazy_seen: list[bool] = []
        self.options_seen: list[dict] = []

    def can_open(self, path):
        """Take any file."""
        return True

    def mesh_names(self, path):
        """Name the one mesh it has."""
        return ["mesh1d"]

    def read(self, path, mesh_name=None, lazy=True, **options):
        """Answer the one-edge mesh, bare or in a dataset."""
        self.lazy_seen.append(lazy)
        self.options_seen.append(options)
        one_edge = np.array([0.0, 9.0]), np.array([0.0, 9.0]), np.array([[0, 1]])
        maker = MeshDataset.from_mesh1d if self.dataset else Mesh1d.from_arrays
        return maker(*one_edge)


class TestReadBack:
    """`MeshDataset.read_file` on what `to_file` wrote for a 1D mesh."""

    def test_the_mesh_and_both_variables(self, tmp_path):
        """The example of the issue: a level on the nodes and a flow on the edges."""
        _river().io.to_file(tmp_path / "river.nc")
        back = MeshDataset.read_file(tmp_path / "river.nc")
        assert isinstance(back.mesh, Mesh1d)
        assert (back.n_node, back.n_edge, back.mesh_name) == (3, 2, "mesh1d")
        assert back.mesh.node_x.tolist() == NODE_X.tolist()
        assert back.mesh.node_y.tolist() == NODE_Y.tolist()
        assert back.mesh.edge_node_connectivity.data.tolist() == EDGES.tolist()
        assert (back["level"].location, back["flow"].location) == ("node", "edge")
        assert back["level"].data.tolist() == [1.0, 2.0, 3.0]
        assert back["flow"].data.tolist() == [5.0, 6.0]
        assert back.network is None

    def test_the_crs_the_dates_and_a_gap(self, tmp_path):
        """A CRS and a dated time axis survive, on the dataset and on the mesh."""
        values = np.array([[1.0, 2.0, np.nan], [4.0, 5.0, 6.0]])
        river = _river(data={"level": values}, data_locations=None, epsg=28992)
        axis = {"time_values": list(DATES), TIME_UNITS_ATTR: "days since 2020-01-01"}
        river["level"].attributes.update(axis)
        river.io.to_file(tmp_path / "river.nc")
        back = MeshDataset.read_file(tmp_path / "river.nc")
        assert back.epsg == 28992
        assert back.mesh.crs.to_epsg() == 28992
        assert np.array_equal(np.array(back.time_stamp, "datetime64[ns]"), DATES)
        assert back["level"].dimensions == ("time", "mesh1d_nNodes")
        np.testing.assert_array_equal(back["level"].data, values)
        assert back.selection.isel(time=1)["level"].data.tolist() == [4.0, 5.0, 6.0]

    def test_writing_it_again_changes_nothing(self, tmp_path):
        """The second file reads as the first one."""
        first, second = tmp_path / "first.nc", tmp_path / "second.nc"
        _river(epsg=4326).io.to_file(first)
        once = MeshDataset.read_file(first)
        once.io.to_file(second)
        assert MeshDataset.read_file(second).analysis.identical(once)

    def test_one_based_edges_with_a_gap(self, tmp_path):
        """An edge table that starts at 1 and has an unused row keeps both."""
        table = Connectivity(np.array([[0, 1], [-1, -1], [1, 2]]), -1, "edge", 1)
        Mesh1d(NODE_X, NODE_Y, table).to_file(tmp_path / "river.nc")
        edges = MeshDataset.read_file(tmp_path / "river.nc").mesh.edge_node_connectivity
        assert edges.data.tolist() == [[0, 1], [-1, -1], [1, 2]]
        assert edges.original_start_index == 1

    def test_from_bytes(self):
        """The in-memory route is the same reader."""
        back = MeshDataset.from_bytes(_river().io.to_bytes())
        assert isinstance(back.mesh, Mesh1d)
        assert back["flow"].data.tolist() == [5.0, 6.0]

    def test_a_file_without_edges_says_so(self, tmp_path):
        """A branch layer alone has no edge table, so there is no 1D mesh to build."""
        _branches().to_file(tmp_path / "branches.nc")
        with pytest.raises(ValueError, match="no edge_node_connectivity"):
            MeshDataset.read_file(tmp_path / "branches.nc")

    def test_plain_coordinate_variables(self, tmp_path):
        """Without CF attributes the first name is x and the second is y."""
        back = MeshDataset.read_file(_network_file(tmp_path / "net.nc", EDGES))
        assert back.mesh.node_x.tolist() == NODE_X.tolist()
        assert back.mesh.node_y.tolist() == NODE_Y.tolist()

    def test_an_edge_table_that_is_not_in_the_file(self, tmp_path):
        """A declared edge table with no variable behind it is as good as none."""
        path = _network_file(tmp_path / "net.nc", EDGES, declared="gone")
        with pytest.raises(ValueError, match="'net'.*no edge_node_connectivity"):
            MeshDataset.read_file(path)

    @pytest.mark.parametrize(
        "edges", [EDGES.repeat(2, axis=1).T[:2, [0, 1, 1]], EDGES[0]]
    )
    def test_an_edge_table_of_another_shape(self, tmp_path, edges):
        """A table with the two nodes along the first axis would be read as edges of three nodes."""
        path = _network_file(tmp_path / "net.nc", edges)
        with pytest.raises(ValueError, match="two nodes for each edge"):
            MeshDataset.read_file(path)


class TestBranchLayer:
    """The `network1d` layer that `to_file(network=...)` writes beside the mesh."""

    @pytest.fixture
    def path(self, tmp_path):
        """A file with both: the branch layer comes first in it."""
        _river(epsg=28992).io.to_file(tmp_path / "model.nc", network=_branches())
        assert MeshDataset.mesh_names(tmp_path / "model.nc") == ["network1d", "mesh1d"]
        return tmp_path / "model.nc"

    def test_the_mesh_is_read_and_carries_its_branches(self, path):
        """The branch layer is where the mesh lies, not the first mesh of the file."""
        back = MeshDataset.read_file(path)
        assert (back.mesh_name, back.n_node) == ("mesh1d", 3)
        assert back.network.branch_ids.tolist() == ["Rhine"]
        assert back.network.geom_x.tolist() == NODE_X.tolist()
        assert back.network.crs.to_epsg() == 28992

    def test_reading_and_writing_keeps_the_branches(self, path, tmp_path):
        """Without the layer on the dataset, a read and a write would lose it."""
        MeshDataset.read_file(path).io.to_file(tmp_path / "again.nc")
        again = MeshDataset.read_file(tmp_path / "again.nc")
        assert again.network.branch_ids.tolist() == ["Rhine"]

    def test_a_model_without_a_crs(self, tmp_path):
        """Its coordinates have no `standard_name`, and are told by their `axis` alone."""
        net = Mesh1d.from_arrays(NODE_X, NODE_Y, EDGES)
        net.to_file(tmp_path / "model.nc", network=_branches())
        back = MeshDataset.read_file(tmp_path / "model.nc")
        assert back.mesh.node_x.tolist() == NODE_X.tolist()
        assert back.crs is None
        assert back.network.n_branch == 1

    def test_read_all_answers_the_mesh_alone(self, path):
        """The layer has no edges of its own, and the mesh already carries it, so nothing is lost."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            meshes = MeshDataset.read_all(path)
        assert list(meshes) == ["mesh1d"]
        assert meshes["mesh1d"].network.n_branch == 1

    def test_read_all_lets_go_of_the_file(self, path):
        """The refusal of the layer kept the file open, and Windows then refuses to delete it.

        Test scenario:
            The garbage collector would let go of it at some point, so it is off during the read.
        """
        gc.disable()
        try:
            MeshDataset.read_all(path)
            path.unlink()
        finally:
            gc.enable()
        assert not path.exists()

    def test_naming_the_layer_says_what_it_lacks(self, path):
        """`mesh_names` lists the layer, but it is no mesh."""
        with pytest.raises(ValueError, match="'network1d'.*no edge_node_connectivity"):
            MeshDataset.read_file(path, mesh_name="network1d")


class TestTwoMeshes:
    """A file with a 1D and a 2D mesh."""

    def test_the_first_mesh_is_the_default(self, tmp_path):
        """The 1D mesh comes first in a coupled file; the other one is read by name."""
        path = _coupled(tmp_path / "coupled.nc")
        assert isinstance(MeshDataset.read_file(path).mesh, Mesh1d)
        assert isinstance(MeshDataset.read_file(path, mesh_name="mesh2d").mesh, Mesh2d)

    def test_read_all(self, tmp_path):
        """Each mesh comes back as what it is."""
        meshes = MeshDataset.read_all(_coupled(tmp_path / "coupled.nc"))
        kinds = {name: type(mesh.mesh) for name, mesh in meshes.items()}
        assert kinds == {"mesh1d": Mesh1d, "mesh2d": Mesh2d}


class TestMesh1dReadFile:
    """`Mesh1d.read_file` without a plugin."""

    @pytest.fixture(autouse=True)
    def no_plugins(self, registered):
        """Start without a plugin, whatever the environment has installed."""
        registered()

    @pytest.mark.parametrize("driver", [None, "ugrid", " UGRID "])
    @pytest.mark.parametrize("lazy", [True, False])
    def test_the_topology(self, tmp_path, driver, lazy):
        """The built-in reader answers, by default and by name. A topology has nothing to defer."""
        _river(epsg=28992).io.to_file(tmp_path / "river.nc")
        net = Mesh1d.read_file(tmp_path / "river.nc", driver=driver, lazy=lazy)
        assert type(net) is Mesh1d
        assert net.node_x.tolist() == NODE_X.tolist()
        assert net.edge_node_connectivity.data.tolist() == EDGES.tolist()
        assert net.crs.to_epsg() == 28992

    def test_the_1d_mesh_of_a_coupled_file(self, tmp_path):
        """It is found wherever it stands in the file, by default and by name."""
        path = _coupled(tmp_path / "coupled.nc")
        assert Mesh1d.read_file(path).n_node == 3
        assert Mesh1d.read_file(path, mesh_name="mesh1d").n_node == 3

    def test_a_name_the_file_does_not_have(self, tmp_path):
        """The names it does have are listed."""
        path = _coupled(tmp_path / "coupled.nc")
        with pytest.raises(ValueError, match=r"'x'.*\['mesh1d', 'mesh2d'\]"):
            Mesh1d.read_file(path, mesh_name="x")

    def test_a_surface_mesh_is_refused(self, tmp_path):
        """Naming the 2D mesh of a file points at the class that reads it."""
        path = _coupled(tmp_path / "coupled.nc")
        with pytest.raises(UnsupportedMeshFormatError) as caught:
            Mesh1d.read_file(path, mesh_name="mesh2d")
        assert "no 1D mesh" in str(caught.value)
        assert "MeshDataset.read_file" in str(caught.value)

    def test_format_options_need_a_plugin(self, tmp_path):
        """The built-in reader takes none, as on `MeshDataset.read_file`."""
        _river().io.to_file(tmp_path / "river.nc")
        with pytest.raises(TypeError, match=r"\['crs'\].*need a driver"):
            Mesh1d.read_file(tmp_path / "river.nc", crs=4326)

    def test_a_plugin_comes_first(self, tmp_path, registered):
        """A user with a plugin keeps the reader they had; `driver="ugrid"` asks for this one."""
        registered(_Plugin())
        _river().io.to_file(tmp_path / "river.nc")
        assert Mesh1d.read_file(tmp_path / "river.nc").n_node == 2
        assert Mesh1d.read_file(tmp_path / "river.nc", driver="ugrid").n_node == 3

    def test_a_plugin_that_fails_leaves_a_way_to_the_built_in_reader(
        self, tmp_path, registered
    ):
        """A plugin can take a file of pyramids and not read it. The error names the reader that does."""
        registered(_Plugin(dataset=True))
        _river().io.to_file(tmp_path / "river.nc")
        with pytest.raises(UnsupportedMeshFormatError) as caught:
            Mesh1d.read_file(tmp_path / "river.nc")
        assert "'plugin1d' driver read" in str(caught.value)
        assert "driver='ugrid'" in str(caught.value)
        with pytest.raises(UnsupportedMeshFormatError) as named:
            Mesh1d.read_file(tmp_path / "river.nc", driver="plugin1d")
        assert "driver='ugrid'" not in str(named.value)

    def test_an_unusual_suffix_needs_the_name(self, tmp_path):
        """Only a NetCDF suffix is tried by default, but any file by name."""
        _river().io.to_file(tmp_path / "river.nc")
        renamed = (tmp_path / "river.nc").rename(tmp_path / "river.dat")
        with pytest.raises(UnsupportedMeshFormatError, match="driver='ugrid'"):
            Mesh1d.read_file(renamed)
        assert Mesh1d.read_file(renamed, driver="ugrid").n_node == 3


class TestDFlowFM:
    """A file that lists its nodes by branch and offset, and whose topologies GDAL does not list."""

    def test_x_and_y_are_not_the_branch_and_the_offset(self, tmp_path):
        """The first two of four node coordinates are a branch number and a distance."""
        back = MeshDataset.read_file(_dflowfm_file(tmp_path / "map.nc"))
        assert back.mesh_name == "mesh1d"
        assert back.mesh.node_x.tolist() == NODE_X.tolist()
        assert back.mesh.node_y.tolist() == NODE_Y.tolist()
        assert back.mesh.edge_node_connectivity.data.tolist() == EDGES.tolist()
        assert back["mesh1d_s1"].data.tolist() == [1.0, 2.0, 3.0]
        assert back.network.geom_x.tolist() == NODE_X.tolist()

    def test_the_crs_is_the_code_of_the_file(self, tmp_path):
        """The mesh and its branch layer get it; the 2D mesh of the file is read as it always was."""
        path = _dflowfm_file(tmp_path / "map.nc", surface=True, epsg=28992)
        back = MeshDataset.read_file(path, mesh_name="mesh1d")
        assert (back.epsg, back.network.crs.to_epsg()) == (28992, 28992)
        assert back.spatial.to_crs(4326).epsg == 4326
        assert MeshDataset.read_file(path, mesh_name="mesh2d").epsg is None

    @pytest.mark.parametrize("code", [0, -5])
    def test_a_code_that_is_none(self, tmp_path, code):
        """D-Flow FM writes 0 where no CRS is set."""
        back = MeshDataset.read_file(_dflowfm_file(tmp_path / "map.nc", epsg=code))
        assert back.epsg is None
        assert back.network.crs is None

    def test_the_branch_ids_come_without_their_filling(self, tmp_path):
        """The file pads every id with blanks to one width, and a lookup by name then finds none."""
        back = MeshDataset.read_file(_dflowfm_file(tmp_path / "map.nc"))
        assert back.network.branch_ids.tolist() == ["Rhine"]

    def test_a_mesh_nothing_refers_to_is_found(self, tmp_path, registered):
        """A network file has no results, so only the coarse branch graph used to be found."""
        registered()
        path = _dflowfm_file(tmp_path / "net.nc", results=False)
        assert MeshDataset.mesh_names(path) == ["network", "mesh1d"]
        assert MeshDataset.read_file(path).n_node == 3
        assert Mesh1d.read_file(path).n_node == 3
        assert Mesh1d.read_file(path, mesh_name="network").n_node == 2

    @pytest.mark.parametrize("results", [True, False])
    def test_nodes_without_x_and_y_are_refused(self, tmp_path, registered, results):
        """Neither the branch numbers nor the coarse graph stand in for the mesh."""
        registered()
        path = _dflowfm_file(tmp_path / "net.nc", x_and_y=False, results=results)
        with pytest.raises(NoMeshTopologyError, match="lists no x and y") as caught:
            MeshDataset.read_file(path)
        assert "driver plugin" in str(caught.value)
        with pytest.raises(UnsupportedMeshFormatError, match="no x and y"):
            Mesh1d.read_file(path)

    def test_a_plugin_takes_the_mesh_the_reader_cannot_build(
        self, tmp_path, registered
    ):
        """The reader gives way to a plugin, as it does for a file without a topology."""
        plugin = registered(_Plugin(dataset=True))
        path = _dflowfm_file(tmp_path / "net.nc", x_and_y=False)
        assert MeshDataset.read_file(path).n_node == 2
        assert MeshDataset.read_file(path, lazy=False).n_node == 2
        assert plugin.lazy_seen == [True, False]

    @pytest.mark.parametrize("read", [MeshDataset.read_file, MeshDataset.read_all])
    def test_the_built_in_reader_has_no_eager_mode(self, tmp_path, registered, read):
        """`lazy=False` is refused for a mesh that this reader builds, whatever is installed."""
        registered(_Plugin(dataset=True))
        path = _dflowfm_file(tmp_path / "map.nc")
        with pytest.raises(TypeError, match="lazy=False is not supported"):
            read(path, lazy=False)

    def test_the_surface_of_a_coupled_file_stays_the_default(self, tmp_path):
        """Only variables on the surface refer to a mesh here, so a plain read gave that mesh."""
        options = {"results": False, "surface": True}
        path = _dflowfm_file(tmp_path / "map.nc", **options)
        assert MeshDataset.mesh_names(path) == ["network", "mesh2d", "mesh1d"]
        assert isinstance(MeshDataset.read_file(path).mesh, Mesh2d)

    def test_read_all_asks_a_plugin_for_the_mesh_it_cannot_build(
        self, tmp_path, registered
    ):
        """The reader builds what it can, and a plugin the rest, in the order of the file."""
        registered(_Plugin(dataset=True))
        path = _dflowfm_file(tmp_path / "map.nc", x_and_y=False, surface=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            meshes = MeshDataset.read_all(path)
        assert list(meshes) == MeshDataset.mesh_names(path)
        assert meshes["mesh1d"].mesh.node_x.tolist() == [0.0, 9.0]
        assert meshes["mesh2d"].n_face == 2

    def test_read_all_passes_format_options_to_the_plugin(self, tmp_path, registered):
        """They go where `read_file` sends them, and are refused where no plugin takes part."""
        plugin = registered(_Plugin(dataset=True))
        path = _dflowfm_file(tmp_path / "net.nc", x_and_y=False)
        assert list(MeshDataset.read_all(path, crs=28992)) == ["network", "mesh1d"]
        assert plugin.options_seen == [{"crs": 28992}]
        readable = _dflowfm_file(tmp_path / "map.nc")
        with pytest.raises(TypeError, match=r"read_all.*\['crs'\]"):
            MeshDataset.read_all(readable, crs=28992)

    def test_read_all_says_why_a_plugin_failed(self, tmp_path, registered):
        """A plugin that takes the file and cannot give a dataset costs that one mesh."""
        registered(_Plugin(dataset=False))
        path = _dflowfm_file(tmp_path / "map.nc", x_and_y=False)
        with pytest.warns(UserWarning, match="'mesh1d'.*'plugin1d' driver read"):
            assert list(MeshDataset.read_all(path)) == ["network"]

    def test_read_all_warns_about_the_mesh_it_leaves_out(self, tmp_path, registered):
        """One mesh that needs a plugin does not take the others down with it."""
        registered()
        options = {"x_and_y": False, "surface": True}
        path = _dflowfm_file(tmp_path / "map.nc", **options)
        with pytest.warns(UserWarning, match="'mesh1d'.*no x and y") as caught:
            meshes = MeshDataset.read_all(path)
        assert caught[0].filename == __file__
        assert "with mesh_name" not in str(caught[0].message), "read_all takes none"
        assert list(meshes) == ["network", "mesh2d"]
        assert meshes["mesh2d"]["depth"].data.tolist() == [7.0, 8.0]

    def test_read_all_without_a_readable_mesh(self, tmp_path, registered):
        """Nothing to answer is an error, and a plugin is asked first."""
        _branches().to_file(tmp_path / "branches.nc")
        registered()
        with pytest.raises(ValueError, match="no edge_node_connectivity"):
            MeshDataset.read_all(tmp_path / "branches.nc")
        registered(_Plugin(dataset=True))
        assert list(MeshDataset.read_all(tmp_path / "branches.nc")) == ["mesh1d"]

    def test_a_scalar_named_as_a_dimension_is_left_alone(self, tmp_path):
        """GDAL fails on every later read of an ADCIRC file once such a scalar is opened."""
        store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(
            str(tmp_path / "fort.63.nc")
        )
        rg = store.GetRootGroup()
        rg.CreateDimension("max_nvdll", None, None, 5)
        _array(rg, "max_nvdll", [])
        _array(rg, "neta", [])
        assert "max_nvdll" in rg.GetMDArrayNames(["SHOW_ALL=YES"])
        assert _MeshArrayScan(rg).hidden == ["neta"]

    def test_a_surface_nothing_refers_to_is_left_to_a_plugin(self, tmp_path):
        """Only a 1D mesh is looked up by itself, so a surface file goes where it went before."""
        path = tmp_path / "surface.nc"
        store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
        topology = {"cf_role": "mesh_topology", "topology_dimension": 2}
        rg = store.GetRootGroup()
        _array(rg, "mesh2d", [], **topology, node_coordinates="node_x node_y")
        rg = store = None
        with pytest.raises(NoMeshTopologyError, match="No UGRID mesh topology found"):
            MeshDataset.mesh_names(path)

    def test_the_order_of_the_meshes_is_that_of_the_file(self, tmp_path):
        """The names went through a set, so the default mesh changed from one run to the next."""
        names = [f"mesh_{letter}" for letter in "hdbfagce"]
        assert (
            MeshDataset.mesh_names(_many_meshes(tmp_path / "many.nc", names)) == names
        )
