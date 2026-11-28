"""Unit tests for pyramids.netcdf.ugrid.mesh1d2d.Mesh1d2d.

Covers construction and every validation error (swapped mesh types, mismatched contact
lengths, out-of-range 1D node, out-of-range 2D face, conflicting CRS), the contact count,
the per-contact geometry (each a segment from a 1D node to a 2D face centroid), the
GeoDataFrame export (rows, columns and CRS), the CRS reconciliation (explicit, inherited
from mesh1d, and falling back to mesh2d), and the mesh1d delegator.
"""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pytest
from pyproj import CRS as PyProjCRS
from shapely.geometry import LineString

from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.mesh1d import Mesh1d
from pyramids.netcdf.ugrid.mesh1d2d import Mesh1d2d, _warn_on_crs_override

pytestmark = pytest.mark.core


def _chain() -> Mesh1d:
    """A 3-node 1D chain at y=0: nodes (0,0) -> (1,0) -> (2,0)."""
    return Mesh1d.from_arrays(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
    )


@pytest.fixture
def chain() -> Mesh1d:
    """A 3-node 1D chain with no CRS."""
    return _chain()


@pytest.fixture
def coupled(chain: Mesh1d, triangle_mesh: Mesh2d) -> Mesh1d2d:
    """A 1D2D container: the chain, the 2-face triangle mesh, and two contacts.

    ``triangle_mesh`` (from conftest) has face centroids at (0.5, 1/3) and (1.5, 1/3).
    Contact 0 couples 1D node 0 (0, 0) to 2D face 0; contact 1 couples 1D node 2 (2, 0)
    to 2D face 1.
    """
    return Mesh1d2d(
        mesh1d=chain,
        mesh2d=triangle_mesh,
        contact_1d_node=np.array([0, 2]),
        contact_2d_face=np.array([0, 1]),
        contact_ids=np.array(["l0", "l1"]),
    )


def test_construction_counts(
    coupled: Mesh1d2d, chain: Mesh1d, triangle_mesh: Mesh2d
) -> None:
    """The container exposes its meshes, contact count and contact arrays."""
    assert coupled.mesh1d is chain
    assert coupled.mesh2d is triangle_mesh
    assert coupled.n_contact == 2
    assert list(coupled.contact_1d_node) == [0, 2]
    assert list(coupled.contact_2d_face) == [0, 1]
    assert list(coupled.contact_ids) == ["l0", "l1"]
    assert coupled.crs is None


def test_contact_ids_optional(chain: Mesh1d, triangle_mesh: Mesh2d) -> None:
    """contact_ids defaults to None and the frame then uses the positional index."""
    coupled = Mesh1d2d(
        mesh1d=chain,
        mesh2d=triangle_mesh,
        contact_1d_node=np.array([0, 2]),
        contact_2d_face=np.array([0, 1]),
    )
    assert coupled.contact_ids is None
    gdf = coupled.to_geodataframe()
    assert list(gdf["contact_id"]) == [0, 1]


def test_swapped_mesh_types_raise(chain: Mesh1d, triangle_mesh: Mesh2d) -> None:
    """Passing the meshes in the wrong order raises TypeError."""
    with pytest.raises(TypeError, match="mesh1d must be a Mesh1d"):
        Mesh1d2d(
            mesh1d=triangle_mesh,  # type: ignore[arg-type]
            mesh2d=chain,  # type: ignore[arg-type]
            contact_1d_node=np.array([0]),
            contact_2d_face=np.array([0]),
        )


def test_mismatched_contact_lengths_raise(chain: Mesh1d, triangle_mesh: Mesh2d) -> None:
    """contact_1d_node and contact_2d_face of different lengths raise ValueError."""
    with pytest.raises(ValueError, match="same length"):
        Mesh1d2d(
            mesh1d=chain,
            mesh2d=triangle_mesh,
            contact_1d_node=np.array([0, 2]),
            contact_2d_face=np.array([0]),
        )


def test_mismatched_contact_ids_length_raise(
    chain: Mesh1d, triangle_mesh: Mesh2d
) -> None:
    """contact_ids of a different length raises ValueError."""
    with pytest.raises(ValueError, match="contact_ids"):
        Mesh1d2d(
            mesh1d=chain,
            mesh2d=triangle_mesh,
            contact_1d_node=np.array([0, 2]),
            contact_2d_face=np.array([0, 1]),
            contact_ids=np.array(["only-one"]),
        )


def test_out_of_range_1d_node_raises(chain: Mesh1d, triangle_mesh: Mesh2d) -> None:
    """A 1D node index outside [0, n_node) raises ValueError."""
    with pytest.raises(ValueError, match="contact_1d_node"):
        Mesh1d2d(
            mesh1d=chain,
            mesh2d=triangle_mesh,
            contact_1d_node=np.array([0, 3]),
            contact_2d_face=np.array([0, 1]),
        )


def test_out_of_range_2d_face_raises(chain: Mesh1d, triangle_mesh: Mesh2d) -> None:
    """A 2D face index outside [0, n_face) raises ValueError."""
    with pytest.raises(ValueError, match="contact_2d_face"):
        Mesh1d2d(
            mesh1d=chain,
            mesh2d=triangle_mesh,
            contact_1d_node=np.array([0, 2]),
            contact_2d_face=np.array([0, 2]),
        )


def test_conflicting_mesh_crs_raises(triangle_mesh: Mesh2d) -> None:
    """A mesh1d and mesh2d declaring different CRSs raise ValueError."""
    chain_4326 = Mesh1d.from_arrays(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
        crs=PyProjCRS.from_epsg(4326),
    )
    triangle_mesh.crs = PyProjCRS.from_epsg(28992)
    with pytest.raises(ValueError, match="one CRS"):
        Mesh1d2d(
            mesh1d=chain_4326,
            mesh2d=triangle_mesh,
            contact_1d_node=np.array([0]),
            contact_2d_face=np.array([0]),
        )


def test_crs_explicit(chain: Mesh1d, triangle_mesh: Mesh2d) -> None:
    """An explicit CRS is normalised via pyproj.CRS.from_user_input."""
    coupled = Mesh1d2d(
        mesh1d=chain,
        mesh2d=triangle_mesh,
        contact_1d_node=np.array([0]),
        contact_2d_face=np.array([0]),
        crs=4326,
    )
    assert isinstance(coupled.crs, PyProjCRS)
    assert coupled.crs.to_epsg() == 4326


def test_crs_inherited_from_mesh1d(triangle_mesh: Mesh2d) -> None:
    """With no explicit CRS, the container takes mesh1d's CRS."""
    chain_4326 = Mesh1d.from_arrays(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
        crs=PyProjCRS.from_epsg(4326),
    )
    coupled = Mesh1d2d(
        mesh1d=chain_4326,
        mesh2d=triangle_mesh,
        contact_1d_node=np.array([0]),
        contact_2d_face=np.array([0]),
    )
    assert coupled.crs.to_epsg() == 4326


def test_crs_falls_back_to_mesh2d(chain: Mesh1d, triangle_mesh: Mesh2d) -> None:
    """With mesh1d CRS-less, the container falls back to mesh2d's CRS."""
    triangle_mesh.crs = PyProjCRS.from_epsg(28992)
    coupled = Mesh1d2d(
        mesh1d=chain,
        mesh2d=triangle_mesh,
        contact_1d_node=np.array([0]),
        contact_2d_face=np.array([0]),
    )
    assert coupled.crs.to_epsg() == 28992


def test_contact_geometry_endpoints(coupled: Mesh1d2d) -> None:
    """Each contact is a segment from the 1D node to the 2D face centroid."""
    geom = coupled.contact_geometry(0)
    assert isinstance(geom, LineString)
    start, end = list(geom.coords)
    assert start == pytest.approx((0.0, 0.0))
    assert end == pytest.approx((0.5, 1.0 / 3.0))

    geom1 = coupled.contact_geometry(1)
    start1, end1 = list(geom1.coords)
    assert start1 == pytest.approx((2.0, 0.0))
    assert end1 == pytest.approx((1.5, 1.0 / 3.0))


def test_contact_geometries_list(coupled: Mesh1d2d) -> None:
    """contact_geometries returns one LineString per contact, in order."""
    geoms = coupled.contact_geometries()
    assert len(geoms) == 2
    assert all(isinstance(g, LineString) for g in geoms)
    assert list(geoms[0].coords)[0] == pytest.approx((0.0, 0.0))


def test_contact_geometry_out_of_range(coupled: Mesh1d2d) -> None:
    """Asking for a contact index out of range raises IndexError."""
    with pytest.raises(IndexError):
        coupled.contact_geometry(5)


def test_to_geodataframe(coupled: Mesh1d2d) -> None:
    """The frame has one row per contact with the expected columns and geometry."""
    gdf = coupled.to_geodataframe()
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert len(gdf) == 2
    assert list(gdf.columns) == ["contact_id", "node_1d", "face_2d", "geometry"]
    assert list(gdf["contact_id"]) == ["l0", "l1"]
    assert list(gdf["node_1d"]) == [0, 2]
    assert list(gdf["face_2d"]) == [0, 1]
    assert all(isinstance(g, LineString) for g in gdf["geometry"])


def test_to_geodataframe_crs_stamped(chain: Mesh1d, triangle_mesh: Mesh2d) -> None:
    """When the container has a CRS, the frame is stamped with it."""
    coupled = Mesh1d2d(
        mesh1d=chain,
        mesh2d=triangle_mesh,
        contact_1d_node=np.array([0]),
        contact_2d_face=np.array([0]),
        crs=4326,
    )
    gdf = coupled.to_geodataframe()
    assert gdf.crs is not None
    assert gdf.crs.to_epsg() == 4326


def test_mesh1d_geodataframe_delegator(coupled: Mesh1d2d, chain: Mesh1d) -> None:
    """mesh1d_geodataframe delegates to the wrapped Mesh1d."""
    gdf = coupled.mesh1d_geodataframe()
    expected = chain.to_geodataframe()
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert len(gdf) == len(expected)


def test_a_non_mesh2d_as_mesh2d_is_rejected(chain: Mesh1d):
    """Passing a Mesh1d where a Mesh2d is expected raises TypeError naming the swap."""
    with pytest.raises(TypeError, match="mesh2d must be a Mesh2d"):
        Mesh1d2d(
            mesh1d=chain,
            mesh2d=chain,
            contact_1d_node=np.array([0]),
            contact_2d_face=np.array([0]),
        )


def test_explicit_crs_resolves_a_mesh_conflict():
    """An explicit crs wins -- it resolves a disagreement between the two meshes rather than
    raising, and warns that it overrode a declared mesh CRS (review L2)."""
    m1 = Mesh1d.from_arrays(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
        epsg=4326,
    )
    m2 = Mesh2d(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2, 3]]),
        crs=3857,
    )
    with pytest.warns(UserWarning, match="overrides"):
        coupled = Mesh1d2d(
            mesh1d=m1,
            mesh2d=m2,
            contact_1d_node=np.array([0]),
            contact_2d_face=np.array([0]),
            crs=32633,
        )
    assert coupled.crs.to_epsg() == 32633


def test_warn_on_crs_override_is_a_noop_when_no_crs_resolved():
    """The override-warning helper does nothing (no warning) when no CRS resolved -- the
    defensive guard for its mypy-narrowing None case."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _warn_on_crs_override(None, None, None) is None
