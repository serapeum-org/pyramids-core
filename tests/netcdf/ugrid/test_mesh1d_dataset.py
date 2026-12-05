"""A MeshDataset can wrap a 1D topology (Mesh1d) and carry its node/edge data over time.

Pins issue #1652: until now MeshDataset accepted only a Mesh2d (`mesh: Mesh2d`), so a 1D mesh
(Mesh1d: nodes + edges, no faces) had no data container -- a driver reading a 1D results file
could build the geometry but had nowhere to attach the values, which were parsed then dropped.
This widens MeshDataset to accept a Mesh1d and carry node-/edge-located data variables, static
and over a time axis, the same way the 2D path already does.
"""

import io
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest
import shapely.geometry as sg

from pyramids.netcdf.ugrid import Mesh1d, MeshDataset
from tests._marks import requires_plot

pytestmark = pytest.mark.core

_NODE_X = np.array([0.0, 1.0, 2.0])
_NODE_Y = np.array([0.0, 0.0, 0.0])
_EDGES = np.array([[0, 1], [1, 2]])

# A non-collinear chain used where an op would otherwise hit a geometric degeneracy before the
# 1D guard could fire (e.g. the node Voronoi of three collinear points).
_NODE_X4 = np.array([0.0, 1.0, 2.0, 3.0])
_NODE_Y4 = np.array([0.0, 1.0, 0.0, 1.0])
_EDGES4 = np.array([[0, 1], [1, 2], [2, 3]])

_POLY = sg.Polygon([(-1, -1), (4, -1), (4, 2), (-1, 2)])
_LINE = sg.LineString([(0, 0), (3, 1)])


def _ds() -> MeshDataset:
    """A 3-node / 2-edge 1D chain carrying a static node variable ``s1``."""
    return MeshDataset.from_mesh1d(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        edge_node_connectivity=_EDGES,
        data={"s1": np.array([1.0, 2.0, 3.0])},
        data_locations={"s1": "node"},
        epsg=4326,
    )


def _ds_full() -> MeshDataset:
    """A 4-node / 3-edge 1D chain with a static node var, a temporal node var and an edge var."""
    return MeshDataset.from_mesh1d(
        node_x=_NODE_X4,
        node_y=_NODE_Y4,
        edge_node_connectivity=_EDGES4,
        data={
            "s1": np.array([1.0, 2.0, 3.0, 4.0]),
            "t1": np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
            "q1": np.array([10.0, 20.0, 30.0]),
        },
        data_locations={"s1": "node", "t1": "node", "q1": "edge"},
        epsg=4326,
    )


class TestMeshDatasetOnMesh1d:
    """MeshDataset built on a Mesh1d topology carries 1D data."""

    def test_the_topology_is_a_mesh1d(self):
        """``.mesh`` is the Mesh1d it was built from, not a Mesh2d."""
        ds = _ds()
        assert isinstance(ds.mesh, Mesh1d), f"expected Mesh1d, got {type(ds.mesh)}"

    def test_a_node_variable_round_trips(self):
        """A node-located variable keeps its values, name and location."""
        ds = _ds()
        assert ds.variable_names == ["s1"], ds.variable_names
        np.testing.assert_array_equal(np.asarray(ds["s1"].data), [1.0, 2.0, 3.0])
        assert ds["s1"].location == "node", ds["s1"].location

    def test_an_edge_variable_round_trips(self):
        """An edge-located variable (one value per edge) is accepted."""
        ds = MeshDataset.from_mesh1d(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            edge_node_connectivity=_EDGES,
            data={"q1": np.array([10.0, 20.0])},
            data_locations={"q1": "edge"},
            epsg=4326,
        )
        np.testing.assert_array_equal(np.asarray(ds["q1"].data), [10.0, 20.0])
        assert ds["q1"].location == "edge"

    def test_the_1d_topology_counts_are_exposed(self):
        """``n_node`` / ``n_edge`` read off the Mesh1d."""
        ds = _ds()
        assert ds.n_node == 3, ds.n_node
        assert ds.n_edge == 2, ds.n_edge

    def test_a_temporal_node_variable_keeps_its_time_axis(self):
        """A ``(n_time, n_node)`` variable is temporal, as on the 2D path."""
        ds = MeshDataset.from_mesh1d(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            edge_node_connectivity=_EDGES,
            data={"s1": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])},
            data_locations={"s1": "node"},
            epsg=4326,
        )
        assert ds["s1"].data.shape == (2, 3), ds["s1"].data.shape


class TestFaceOnlyOpsRefuseA1dMesh:
    """Operations defined over faces raise a clear error on a 1D mesh, not AttributeError."""

    def test_rasterising_to_a_grid_is_refused(self):
        """``io.to_dataset`` (rasterise) has no 1D meaning -> TypeError naming the reason."""
        ds = _ds()
        with pytest.raises(TypeError, match="not available on a 1D mesh"):
            ds.io.to_dataset("s1", cell_size=0.5)

    def test_n_face_is_zero(self):
        """A 1D mesh has no faces, so n_face reports 0 (not a raise) -- keeps display working."""
        assert _ds().n_face == 0


class TestDisplayAndMetadataOnA1dMesh:
    """repr/str/info/metadata must render a 1D dataset, not crash on the missing face count."""

    def test_repr_renders(self):
        """repr() works on a 1D dataset and reports zero faces."""
        assert "n_face=0" in repr(_ds())

    def test_str_renders(self):
        """str() works on a 1D dataset and reports zero faces."""
        assert "Faces: 0" in str(_ds())

    def test_info_renders(self):
        """info() works on a 1D dataset and prints zero faces (used to raise AttributeError)."""
        buf = io.StringIO()
        _ds().info(buf=buf)
        assert "faces: 0" in buf.getvalue()

    def test_metadata_renders(self):
        """metadata is readable on a 1D dataset and reports zero faces."""
        assert _ds().metadata.n_faces == 0


# Every engine method that is defined over faces (or is deferred geometric subsetting) and so
# must refuse a 1D mesh with the clean ``_require_mesh2d`` TypeError rather than leak an
# ``AttributeError`` from a face-only helper (issue #1652). Audited by calling the whole public
# surface of all ten engines on a 1D dataset; this is the subset that must refuse. ``io.to_file``
# and ``io.to_bytes`` are NOT here: a 1D mesh now writes UGRID NetCDFBase (issue #1700); their 1D
# behaviour is covered positively in ``test_write_1d.py``.
_FACE_ONLY_OPS = [
    ("io.to_dataset", lambda d: d.io.to_dataset("s1", cell_size=0.5)),
    ("io.to_zarr", lambda d: d.io.to_zarr("x.zarr")),
    ("io.rasterize_like", lambda d: d.io.rasterize_like(d, "s1")),
    ("io.burn", lambda d: d.io.burn(_POLY, 1.0)),
    ("interop.to_xarray", lambda d: d.interop.to_xarray()),
    ("spatial.crop", lambda d: d.spatial.crop(_POLY)),
    ("spatial.subset_by_bounds", lambda d: d.spatial.subset_by_bounds(-1, -1, 4, 2)),
    ("spatial.regrid", lambda d: d.spatial.regrid(d, variable_name="s1")),
    ("selection.weighted", lambda d: d.selection.weighted("t1")),
    ("analysis.clip", lambda d: d.analysis.clip(_POLY)),
    (
        "analysis.fill_na_spatial",
        lambda d: d.analysis.fill_na_spatial(variable_name="s1"),
    ),
    (
        "analysis.laplace_interpolate",
        lambda d: d.analysis.laplace_interpolate(variable_name="s1"),
    ),
    ("analysis.focal_mean", lambda d: d.analysis.focal_mean(variable_name="s1")),
    ("analysis.focal_std", lambda d: d.analysis.focal_std(variable_name="s1")),
    (
        "analysis.focal_apply",
        lambda d: d.analysis.focal_apply(np.mean, variable_name="s1"),
    ),
    ("analysis.sieve", lambda d: d.analysis.sieve(1, "s1")),
    ("analysis.proximity", lambda d: d.analysis.proximity(np.array([0]))),
    ("analysis.footprint", lambda d: d.analysis.footprint("s1")),
    (
        "analysis.zonal_stats",
        lambda d: d.analysis.zonal_stats(_POLY, variable_name="s1"),
    ),
    ("analysis.sample", lambda d: d.analysis.sample("s1", 0.5, 0.0)),
    ("analysis.sample_line", lambda d: d.analysis.sample_line(_LINE, "s1")),
    (
        "analysis.sample_random",
        lambda d: d.analysis.sample_random(3, variable_name="s1"),
    ),
    ("analysis.extract", lambda d: d.analysis.extract(0.5, 0.0, "s1")),
    ("analysis.domain_area", lambda d: d.analysis.domain_area()),
    ("analysis.count_domain_cells", lambda d: d.analysis.count_domain_cells("s1")),
    ("analysis.to_location", lambda d: d.analysis.to_location("edge", "s1")),
    ("terrain.slope", lambda d: d.terrain.slope("s1")),
    ("terrain.aspect", lambda d: d.terrain.aspect("s1")),
    ("terrain.hillshade", lambda d: d.terrain.hillshade("s1")),
    ("topology.circumcenters", lambda d: d.topology.circumcenters()),
    ("topology.exterior_edges", lambda d: d.topology.exterior_edges()),
    ("topology.exterior_faces", lambda d: d.topology.exterior_faces()),
    ("topology.bounding_polygon", lambda d: d.topology.bounding_polygon()),
    ("topology.connected_components", lambda d: d.topology.connected_components()),
    ("topology.binary_dilation", lambda d: d.topology.binary_dilation("s1")),
    ("topology.binary_erosion", lambda d: d.topology.binary_erosion("s1")),
    ("topology.sparse_adjacency", lambda d: d.topology.sparse_adjacency()),
    ("vector.to_geodataframe", lambda d: d.vector.to_geodataframe()),
    ("vector.to_feature_collection", lambda d: d.vector.to_feature_collection()),
    ("vector.contour", lambda d: d.vector.contour(variable_name="s1")),
    ("vector.cluster", lambda d: d.vector.cluster(0.0, 10.0, "s1")),
    ("vector.voronoi", lambda d: d.vector.voronoi()),
    ("vector.voronoi_polygons", lambda d: d.vector.voronoi_polygons()),
    ("vector.polygonize", lambda d: d.vector.polygonize("s1")),
    ("glyph.plot", lambda d: d.glyph.plot(variable_name="s1")),
    ("glyph.plot_vector_field", lambda d: d.glyph.plot_vector_field("s1", "s1")),
    ("glyph.plot_outline", lambda d: d.glyph.plot_outline()),
    ("glyph.animate", lambda d: d.glyph.animate(variable_name="t1")),
    ("glyph.to_image", lambda d: d.glyph.to_image(variable_name="s1")),
]


class TestFaceOnlyEngineOpsRefuseA1dMesh:
    """Every face-defined engine op refuses a 1D mesh with the clean ``_require_mesh2d`` error."""

    @pytest.mark.parametrize(
        "call", [c for _, c in _FACE_ONLY_OPS], ids=[i for i, _ in _FACE_ONLY_OPS]
    )
    def test_op_refuses_with_a_clean_type_error(self, call):
        """The op raises ``TypeError`` naming the 1D mesh, not an ``AttributeError`` on a face attr."""
        ds = _ds_full()
        with pytest.raises(TypeError, match="not available on a 1D mesh"):
            call(ds)


class TestCoordinateOnlyOpsWorkOn1d:
    """``set_crs`` / ``to_crs`` are pure coordinate ops and must work on a 1D mesh (#1652)."""

    def test_set_crs_declares_the_crs_in_place(self):
        """``set_crs`` stamps the CRS onto a 1D mesh without touching faces."""
        ds = MeshDataset.from_mesh1d(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            edge_node_connectivity=_EDGES,
            data={"s1": np.array([1.0, 2.0, 3.0])},
        )
        ds.spatial.set_crs(epsg=3857)
        assert ds.epsg == 3857, ds.epsg
        assert ds.crs is not None

    def test_to_crs_reprojects_and_keeps_the_1d_topology(self):
        """``to_crs`` reprojects the node coordinates and returns a dataset still on a Mesh1d."""
        ds = _ds()
        out = ds.spatial.to_crs(3857)
        assert isinstance(out.mesh, Mesh1d), type(out.mesh)
        assert out.epsg == 3857, out.epsg
        assert (out.n_node, out.n_edge) == (ds.n_node, ds.n_edge)
        # EPSG:4326 -> 3857 scales degrees to metres, so the x coordinates must grow.
        assert out.mesh.node_x[-1] > 1.0e5
        # The edge connectivity is carried through unchanged.
        np.testing.assert_array_equal(
            np.asarray(out.mesh.edge_node_connectivity.data),
            np.asarray(ds.mesh.edge_node_connectivity.data),
        )
        # The data values ride along untouched.
        np.testing.assert_array_equal(np.asarray(out["s1"].data), [1.0, 2.0, 3.0])


class TestTopologyAgnosticOpsWorkOn1d:
    """Value / variable / time ops that read the data array (not faces) work on a 1D mesh."""

    def test_value_transforms_round_trip(self):
        """A per-element value transform (round) returns the transformed node values."""
        ds = _ds_full()
        out = ds.analysis.round(0, "s1")
        np.testing.assert_array_equal(np.asarray(out["s1"].data), [1.0, 2.0, 3.0, 4.0])

    def test_clip_values_clamps_node_values(self):
        """``clip_values`` clamps the node field to ``[lower, upper]``."""
        ds = _ds_full()
        out = ds.analysis.clip_values(1.5, 3.0, "s1")
        np.testing.assert_array_equal(np.asarray(out["s1"].data), [1.5, 2.0, 3.0, 3.0])

    def test_where_masks_node_values(self):
        """``where`` keeps the values the condition selects and masks the rest."""
        ds = _ds_full()
        out = ds.analysis.where(ds["s1"].data > 2.0, variable_name="s1")
        kept = np.asarray(out["s1"].data)
        assert np.isnan(kept[0]), kept
        assert kept[-1] == 4.0, kept

    def test_variables_add_rename_drop(self):
        """``variables`` add / rename / drop all operate on the data mapping, not faces."""
        ds = _ds_full()
        added = ds.variables.with_variable(
            "n1", np.array([7.0, 8.0, 9.0, 1.0]), location="node"
        )
        assert "n1" in added.variable_names
        renamed = added.variables.rename_variable("n1", "n2")
        assert "n2" in renamed.variable_names
        assert "n1" not in renamed.variable_names
        dropped = renamed.variables.drop_variables("q1")
        assert "q1" not in dropped.variable_names

    def test_selection_isel_picks_a_time_step(self):
        """``selection.isel`` selects along time, leaving the 1D element axis intact."""
        ds = _ds_full()
        out = ds.selection.isel(time=0)
        np.testing.assert_array_equal(np.asarray(out["t1"].data), [1.0, 2.0, 3.0, 4.0])

    def test_selection_thin_and_head_are_topology_agnostic(self):
        """``thin`` / ``head`` subset the time axis, not the mesh."""
        ds = _ds_full()
        assert isinstance(ds.selection.thin(1), MeshDataset)
        assert isinstance(ds.selection.head(1), MeshDataset)

    def test_temporal_reduction_collapses_the_time_axis(self):
        """A statistical reduction over the temporal variable works on a 1D mesh."""
        ds = _ds_full()
        out = ds.analysis.mean()
        # Mean over the two steps of t1 = (step0 + step1) / 2.
        np.testing.assert_allclose(np.asarray(out["t1"].data), [3.0, 4.0, 5.0, 6.0])

    def test_interp_like_realigns_time_on_a_1d_mesh(self):
        """``selection.interp_like`` lines a 1D dataset up on another's time axis (#1652)."""
        ds = _ds_full()
        out = ds.selection.interp_like(ds)
        assert isinstance(out, MeshDataset)
        np.testing.assert_allclose(
            np.asarray(out["t1"].data), np.asarray(ds["t1"].data)
        )

    def test_equals_and_identical_compare_1d_datasets(self):
        """``equals`` / ``identical`` compare the 1D topology (edges) instead of faces (#1652)."""
        ds = _ds_full()
        assert ds.analysis.equals(_ds_full()) is True
        assert ds.analysis.identical(_ds_full()) is True
        other = ds.analysis.round(0, "s1")  # same topology, same values -> still equal
        assert ds.analysis.equals(other) is True
        changed = ds.variables.with_variable(
            "s1", np.array([9.0, 9.0, 9.0, 9.0]), location="node"
        )
        assert ds.analysis.equals(changed) is False

    def test_equals_is_false_across_topology_kinds(self):
        """A 1D and a 2D dataset are never equal, even with coinciding node coordinates."""
        ds1 = MeshDataset.from_mesh1d(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            edge_node_connectivity=np.array([[0, 1], [1, 2], [2, 3], [3, 0]]),
            data={"v": np.array([1.0, 2.0, 3.0, 4.0])},
        )
        ds2 = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"v": np.array([1.0, 2.0])},
        )
        assert ds1.analysis.equals(ds2) is False

    @requires_plot
    def test_value_only_analysis_and_glyph_still_work(self):
        """``get_histogram`` / ``masked_values`` / ``plot_histogram`` are value-only (#1652).

        Guarded on the [viz] extra because the ``plot_histogram`` assertion reaches cleopatra,
        which is absent in the pure-wheel core env.
        """
        ds = _ds_full()
        counts, edges = ds.analysis.get_histogram(variable_name="s1")
        assert np.asarray(counts).sum() > 0
        assert ds.analysis.masked_values("s1").shape == (4,)
        assert ds.glyph.plot_histogram(variable_name="s1") is not None


def test_isel_element_refuses_a_1d_mesh_cleanly():
    """Element selection is face-based; on a 1D mesh it refuses with the clean TypeError,
    not a raw AttributeError (review M1)."""
    ds = _ds()
    with pytest.raises(TypeError, match="not available on a 1D mesh"):
        ds.selection.isel(element=[0, 1])


def test_to_dataframe_exports_1d_node_data():
    """A 1D node-located variable exports to a tidy frame -- node coords exist, so this is
    no longer refused with a misleading "defined over faces" message (review M2)."""
    df = _ds().interop.to_dataframe(["s1"])
    assert len(df) == 3
    assert (df["variable"] == "s1").all()
    assert df["value"].tolist() == [1.0, 2.0, 3.0]
    assert df["x"].tolist() == [0.0, 1.0, 2.0]


def test_from_mesh1d_rejects_a_face_location():
    """A faceless 1D mesh cannot carry a face-located variable; from_mesh1d says so at build
    time instead of exploding later in a face op (review L1)."""
    with pytest.raises(ValueError, match="has no faces"):
        MeshDataset.from_mesh1d(
            node_x=np.array([0.0, 1.0, 2.0]),
            node_y=np.array([0.0, 0.0, 0.0]),
            edge_node_connectivity=np.array([[0, 1], [1, 2]]),
            data={"bad": np.array([1.0])},
            data_locations={"bad": "face"},
        )


def test_from_mesh1d_rejects_a_wrong_length_array():
    """A node variable whose length does not match n_node is rejected at build time (review L1)."""
    with pytest.raises(ValueError, match="its last axis must be 3"):
        MeshDataset.from_mesh1d(
            node_x=np.array([0.0, 1.0, 2.0]),
            node_y=np.array([0.0, 0.0, 0.0]),
            edge_node_connectivity=np.array([[0, 1], [1, 2]]),
            data={"s1": np.array([1.0, 2.0])},
            data_locations={"s1": "node"},
        )


def test_from_mesh1d_defaults_to_a_1d_topology_name():
    """A 1D dataset is labelled 'mesh1d' by default, not the 2D 'mesh2d' (review L1)."""
    assert _ds().mesh_name == "mesh1d"
    assert "mesh='mesh1d'" in repr(_ds())


def test_from_mesh1d_carries_a_temporal_edge_variable():
    """An edge-located variable with a leading time axis round-trips: last axis = n_edge,
    has_time is True, and it exports with NaN edge coords (1D has no edge centres) (review L2)."""
    ds = MeshDataset.from_mesh1d(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
        data={"e": np.array([[1.0, 2.0], [3.0, 4.0]])},
        data_locations={"e": "edge"},
    )
    assert ds["e"].data.shape == (2, 2)
    assert ds["e"].has_time
    df = ds.interop.to_dataframe(["e"])
    assert (df["variable"] == "e").all()
    assert df["x"].isna().all()
