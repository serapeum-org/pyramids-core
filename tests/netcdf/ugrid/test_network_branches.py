"""Unit tests for pyramids.netcdf.ugrid.branches.Network.

Covers construction and its validation errors, the branch/vertex counts, per-branch
geometry slicing (two branches of differing vertex counts), the GeoDataFrame export
(rows, lengths and CRS), parity of :meth:`Network.place_nodes` against calling
:func:`place_nodes_on_network` directly, and :meth:`Network.to_mesh1d` building a
:class:`Mesh1d` coupled to the network discretisation.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from pyproj import CRS as PyProjCRS
from shapely.geometry import LineString, Point

from pyramids.netcdf.ugrid.branches import Network
from pyramids.netcdf.ugrid.linear_referencing import place_nodes_on_network
from pyramids.netcdf.ugrid.mesh1d import Mesh1d

pytestmark = pytest.mark.core


#: Two branches of different vertex counts, concatenated flat in branch order.
#: Branch "A": three vertices (0,0) -> (1,0) -> (2,0), chord length 2.
#: Branch "B": two vertices (0,1) -> (0,3), chord length 2.
BRANCH_IDS = np.array(["A", "B"])
GEOM_X = np.array([0.0, 1.0, 2.0, 0.0, 0.0])
GEOM_Y = np.array([0.0, 0.0, 0.0, 1.0, 3.0])
VERTICES_PER_BRANCH = np.array([3, 2])


@pytest.fixture
def network() -> Network:
    """A two-branch network with branches of differing vertex counts."""
    return Network(
        branch_ids=BRANCH_IDS,
        geom_x=GEOM_X,
        geom_y=GEOM_Y,
        vertices_per_branch=VERTICES_PER_BRANCH,
    )


def test_construction_counts(network: Network) -> None:
    """n_branch and n_vertex report the branch and flat-vertex counts."""
    assert network.n_branch == 2
    assert network.n_vertex == 5
    assert list(network.branch_ids) == ["A", "B"]
    assert network.edge_length is None
    assert network.crs is None


def test_crs_from_epsg() -> None:
    """An EPSG code is normalised to a pyproj CRS."""
    net = Network(
        branch_ids=[0, 1],
        geom_x=GEOM_X,
        geom_y=GEOM_Y,
        vertices_per_branch=VERTICES_PER_BRANCH,
        crs=4326,
    )
    assert isinstance(net.crs, PyProjCRS)
    assert net.crs.to_epsg() == 4326


def test_crs_from_wkt() -> None:
    """A WKT string is accepted and normalised to a pyproj CRS."""
    wkt = PyProjCRS.from_epsg(28992).to_wkt()
    net = Network(
        branch_ids=[0, 1],
        geom_x=GEOM_X,
        geom_y=GEOM_Y,
        vertices_per_branch=VERTICES_PER_BRANCH,
        crs=wkt,
    )
    assert isinstance(net.crs, PyProjCRS)
    assert net.crs.to_epsg() == 28992


def test_validation_length_mismatch_vertices_per_branch() -> None:
    """branch_ids and vertices_per_branch must share a length."""
    with pytest.raises(ValueError, match="branch_ids"):
        Network(
            branch_ids=["A", "B", "C"],
            geom_x=GEOM_X,
            geom_y=GEOM_Y,
            vertices_per_branch=VERTICES_PER_BRANCH,
        )


def test_validation_length_mismatch_edge_length() -> None:
    """edge_length, when given, must have one entry per branch."""
    with pytest.raises(ValueError, match="edge_length"):
        Network(
            branch_ids=BRANCH_IDS,
            geom_x=GEOM_X,
            geom_y=GEOM_Y,
            vertices_per_branch=VERTICES_PER_BRANCH,
            edge_length=np.array([1.0, 2.0, 3.0]),
        )


def test_validation_vertex_sum_mismatch() -> None:
    """vertices_per_branch must sum to the flat vertex count."""
    with pytest.raises(ValueError, match="sum"):
        Network(
            branch_ids=BRANCH_IDS,
            geom_x=GEOM_X,
            geom_y=GEOM_Y,
            vertices_per_branch=np.array([3, 3]),
        )


def test_validation_geom_xy_length_mismatch() -> None:
    """geom_x and geom_y must share a length."""
    with pytest.raises(ValueError, match="geom_x and geom_y"):
        Network(
            branch_ids=BRANCH_IDS,
            geom_x=GEOM_X,
            geom_y=GEOM_Y[:-1],
            vertices_per_branch=VERTICES_PER_BRANCH,
        )


def test_validation_empty_branch() -> None:
    """Every branch must have at least one vertex."""
    with pytest.raises(ValueError, match="at least one vertex"):
        Network(
            branch_ids=["A", "B"],
            geom_x=np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            geom_y=np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
            vertices_per_branch=np.array([5, 0]),
        )


def test_branch_geometries_slice(network: Network) -> None:
    """Each branch's LineString is sliced from the flat vertex list in branch order."""
    geometries = network.branch_geometries()
    assert len(geometries) == 2
    assert all(isinstance(geometry, LineString) for geometry in geometries)
    assert list(geometries[0].coords) == [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
    assert list(geometries[1].coords) == [(0.0, 1.0), (0.0, 3.0)]
    assert network.branch_geometry(1).equals(geometries[1])


def test_single_vertex_branch_is_point() -> None:
    """A branch with a single vertex is a degenerate Point, not a LineString."""
    net = Network(
        branch_ids=["A", "B"],
        geom_x=np.array([0.0, 1.0, 2.0, 9.0]),
        geom_y=np.array([0.0, 0.0, 0.0, 9.0]),
        vertices_per_branch=np.array([3, 1]),
    )
    geometry = net.branch_geometry(1)
    assert isinstance(geometry, Point)
    assert (geometry.x, geometry.y) == (9.0, 9.0)


def test_to_geodataframe_chord_lengths(network: Network) -> None:
    """Without edge_length, the length column is the polyline chord length."""
    gdf = network.to_geodataframe()
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert len(gdf) == 2
    assert list(gdf["branch_id"]) == ["A", "B"]
    np.testing.assert_allclose(gdf["length"].to_numpy(), [2.0, 2.0])
    assert gdf.crs is None


def test_to_geodataframe_declared_lengths_and_crs() -> None:
    """With edge_length the length column is the declared length, and the CRS is stamped."""
    net = Network(
        branch_ids=["A", "B"],
        geom_x=GEOM_X,
        geom_y=GEOM_Y,
        vertices_per_branch=VERTICES_PER_BRANCH,
        edge_length=np.array([10.0, 20.0]),
        crs=4326,
    )
    gdf = net.to_geodataframe()
    np.testing.assert_allclose(gdf["length"].to_numpy(), [10.0, 20.0])
    assert gdf.crs is not None
    assert gdf.crs.to_epsg() == 4326


def test_place_nodes_parity(network: Network) -> None:
    """place_nodes equals calling place_nodes_on_network directly with this geometry."""
    branch_index = np.array([0, 0, 1])
    offset = np.array([0.5, 1.5, 1.0])
    got_x, got_y = network.place_nodes(branch_index, offset)
    expected_x, expected_y = place_nodes_on_network(
        branch_index,
        offset,
        geom_x=GEOM_X,
        geom_y=GEOM_Y,
        vertices_per_branch=VERTICES_PER_BRANCH,
    )
    np.testing.assert_array_equal(got_x, expected_x)
    np.testing.assert_array_equal(got_y, expected_y)


def test_place_nodes_parity_with_edge_length() -> None:
    """edge_length is forwarded, so a declared length rescales the chainage."""
    net = Network(
        branch_ids=["A", "B"],
        geom_x=GEOM_X,
        geom_y=GEOM_Y,
        vertices_per_branch=VERTICES_PER_BRANCH,
        edge_length=np.array([4.0, 4.0]),
    )
    branch_index = np.array([0, 1])
    offset = np.array([2.0, 2.0])
    got_x, got_y = net.place_nodes(branch_index, offset)
    expected_x, expected_y = place_nodes_on_network(
        branch_index,
        offset,
        geom_x=GEOM_X,
        geom_y=GEOM_Y,
        vertices_per_branch=VERTICES_PER_BRANCH,
        edge_length=np.array([4.0, 4.0]),
    )
    np.testing.assert_array_equal(got_x, expected_x)
    np.testing.assert_array_equal(got_y, expected_y)


def test_to_mesh1d_couples_to_discretisation(network: Network) -> None:
    """to_mesh1d places the nodes and builds a Mesh1d on them + the given edges."""
    branch_index = np.array([0, 0, 1])
    offset = np.array([0.0, 2.0, 2.0])
    edges = np.array([[0, 1], [1, 2]])
    mesh = network.to_mesh1d(branch_index, offset, edges)
    assert isinstance(mesh, Mesh1d)
    node_x, node_y = network.place_nodes(branch_index, offset)
    np.testing.assert_array_equal(mesh.node_x, node_x)
    np.testing.assert_array_equal(mesh.node_y, node_y)
    assert mesh.n_edge == len(edges)
    assert mesh.n_node == len(branch_index)


def test_to_mesh1d_carries_crs() -> None:
    """to_mesh1d carries the network CRS onto the resulting Mesh1d."""
    net = Network(
        branch_ids=["A", "B"],
        geom_x=GEOM_X,
        geom_y=GEOM_Y,
        vertices_per_branch=VERTICES_PER_BRANCH,
        crs=4326,
    )
    mesh = net.to_mesh1d(np.array([0, 1]), np.array([0.0, 0.0]), np.array([[0, 1]]))
    assert mesh.crs is not None
    assert mesh.crs.to_epsg() == 4326


def test_from_branches_roundtrip() -> None:
    """from_branches concatenates per-branch vertex arrays into the flat form."""
    branch_a = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    branch_b = LineString([(0.0, 1.0), (0.0, 3.0)])
    net = Network.from_branches([branch_a, branch_b], branch_ids=["A", "B"])
    assert net.n_branch == 2
    assert net.n_vertex == 5
    np.testing.assert_array_equal(net.geom_x, GEOM_X)
    np.testing.assert_array_equal(net.geom_y, GEOM_Y)
    assert list(net.branch_ids) == ["A", "B"]


class TestNetworkEdgeCases:
    """Close the remaining branches: CRS passthrough, property access, bad index, from_branches defaults."""

    def test_an_already_resolved_crs_is_passed_through(self):
        """A `pyproj.CRS` instance is kept as-is, not re-parsed."""
        crs = PyProjCRS.from_epsg(4326)
        net = Network(
            branch_ids=BRANCH_IDS,
            geom_x=GEOM_X,
            geom_y=GEOM_Y,
            vertices_per_branch=VERTICES_PER_BRANCH,
            crs=crs,
        )
        assert net.crs is crs

    def test_vertices_per_branch_is_exposed(self, network: Network):
        """The flat vertex-count array round-trips as a property."""
        assert network.vertices_per_branch.tolist() == VERTICES_PER_BRANCH.tolist()

    def test_a_branch_index_out_of_range_raises(self, network: Network):
        """`branch_geometry` on a nonexistent branch raises IndexError, not a silent slice."""
        with pytest.raises(IndexError, match="out of range"):
            network.branch_geometry(99)

    def test_from_branches_defaults_branch_ids_to_positions(self):
        """`from_branches` with no ids numbers the branches 0..n-1."""
        net = Network.from_branches(
            [LineString([(0, 0), (1, 0)]), LineString([(0, 1), (0, 2)])]
        )
        assert net.n_branch == 2
        assert net.branch_ids.tolist() == [0, 1]

    def test_from_branches_accepts_an_empty_network(self):
        """An empty branch list yields a valid zero-branch network."""
        net = Network.from_branches([])
        assert net.n_branch == 0
        assert net.n_vertex == 0
