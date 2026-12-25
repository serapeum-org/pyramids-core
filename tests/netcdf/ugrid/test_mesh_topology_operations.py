"""Topology operations on :class:`Mesh2d`: 1-ring, boundary, quality and smoothing.

The asserted values are ported from `digital-rivers`' `interop.Mesh`, whose
`tests/interop/test_mesh.py` is the behaviour oracle #1829 names: an equilateral triangle
scores 1.0, a right triangle 1.25, a collinear one `inf`, and smoothing moves an interior node
toward its 1-ring centroid while the boundary stays pinned.
"""

import numpy as np
import pytest

from pyramids.netcdf.ugrid import Connectivity, Mesh2d, MeshDataset
from pyramids.netcdf.ugrid import graph as _graph
from pyramids.netcdf.ugrid.fill import _location_coords

QUAD_X = np.array([0.0, 1.0, 1.0, 0.0])
QUAD_Y = np.array([0.0, 0.0, 1.0, 1.0])
QUAD_FACES = np.array([[0, 1, 2], [0, 2, 3]])


def _mesh(node_x, node_y, faces):
    """A `Mesh2d` built from bare coordinate and connectivity arrays."""
    return MeshDataset.from_arrays(
        node_x=np.asarray(node_x, dtype="float64"),
        node_y=np.asarray(node_y, dtype="float64"),
        face_node_connectivity=np.asarray(faces),
    ).mesh


def _quad():
    """The two-triangle unit quad from #1829's own example."""
    return _mesh(QUAD_X, QUAD_Y, QUAD_FACES)


def _fan():
    """A 2x2 square fanned from a centre node: four boundary corners, one interior."""
    return _mesh(
        [0.0, 2.0, 2.0, 0.0, 1.0],
        [0.0, 0.0, 2.0, 2.0, 1.0],
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
    )


class TestNeighbourLists:
    """`Mesh2d.neighbour_lists` — the per-node 1-ring."""

    def test_the_quad_diagonal_shows_in_the_adjacency(self):
        """Node 0 touches all three others; node 1 only the two it shares edges with.

        Test scenario:
            Nodes 0 and 2 span the shared diagonal of the two-triangle quad, so 0 neighbours
            1, 2 and 3, while 1 neighbours only 0 and 2.
        """
        adj = _quad().neighbour_lists()

        assert adj[0] == [1, 2, 3], f"node 0's 1-ring should be [1, 2, 3], got {adj[0]}"
        assert adj[1] == [0, 2], f"node 1's 1-ring should be [0, 2], got {adj[1]}"

    def test_every_entry_is_sorted_and_excludes_the_node_itself(self):
        """Each 1-ring is ascending and never contains its own index."""
        adj = _fan().neighbour_lists()

        for i, ring in enumerate(adj):
            assert ring == sorted(ring), f"node {i}'s ring is not sorted: {ring}"
            assert i not in ring, f"node {i} appears in its own 1-ring"

    def test_the_centre_of_a_fan_neighbours_every_corner(self):
        """The fan's interior node touches all four corners."""
        adj = _fan().neighbour_lists()

        assert adj[4] == [0, 1, 2, 3], (
            f"the centre should touch every corner, got {adj[4]}"
        )

    def test_there_is_one_entry_per_node(self):
        """The result is `n_node` long, so an isolated node still gets an empty ring."""
        mesh = _quad()

        assert len(mesh.neighbour_lists()) == mesh.n_node, "one entry per node"


class TestBoundaryVertexMask:
    """`Mesh2d.boundary_vertex_mask` — a node is on the boundary via a one-face edge."""

    def test_every_node_of_the_quad_is_on_the_boundary(self):
        """The quad has no interior node, so the whole mask is True."""
        mask = _quad().boundary_vertex_mask()

        assert mask.dtype == np.bool_, f"the mask should be boolean, got {mask.dtype}"
        assert bool(mask.all()), (
            f"every quad node is on the boundary, got {mask.tolist()}"
        )

    def test_a_fan_centre_is_interior_and_the_corners_are_not(self):
        """Only the four corners carry a one-face edge.

        Test scenario:
            Every edge incident to the fan's centre is shared by two triangles, so the centre
            is interior; each outer edge belongs to one triangle, so the corners are boundary.
        """
        mask = _fan().boundary_vertex_mask()

        assert mask.tolist() == [True, True, True, True, False], (
            f"expected four boundary corners and an interior centre, got {mask.tolist()}"
        )

    def test_the_mask_is_one_entry_per_node(self):
        """The mask is shaped `(n_node,)`."""
        mesh = _fan()

        assert mesh.boundary_vertex_mask().shape == (mesh.n_node,), "shape is (n_node,)"


class TestAspectRatios:
    """`Mesh2d.aspect_ratios` — per-triangle circumradius / (2 * inradius)."""

    def test_an_equilateral_triangle_scores_one(self):
        """The optimum is 1.0, which is what an equilateral triangle scores."""
        mesh = _mesh([0.0, 1.0, 0.5], [0.0, 0.0, np.sqrt(3.0) / 2.0], [[0, 1, 2]])

        assert mesh.aspect_ratios()[0] == pytest.approx(1.0, abs=1e-12), (
            f"equilateral should score 1.0, got {mesh.aspect_ratios()[0]}"
        )

    def test_a_right_triangle_scores_one_and_a_quarter(self):
        """The 3-4-5 right triangle's ratio is 2.5 / (2 * 1.0) = 1.25.

        Test scenario:
            The oracle's own worked value: circumradius 2.5, inradius 1.0.
        """
        mesh = _mesh([0.0, 3.0, 0.0], [0.0, 0.0, 4.0], [[0, 1, 2]])

        assert float(mesh.aspect_ratios()[0]) == pytest.approx(1.25), (
            f"the 3-4-5 triangle should score 1.25, got {mesh.aspect_ratios()[0]}"
        )

    def test_a_degenerate_triangle_is_infinite(self):
        """Three collinear points enclose no area, so the ratio diverges."""
        mesh = _mesh([0.0, 1.0, 2.0], [0.0, 0.0, 0.0], [[0, 1, 2]])

        assert np.isinf(mesh.aspect_ratios()[0]), "collinear nodes should score inf"

    @pytest.mark.parametrize("step", [(1.1, 0.7), (33.3, 11.1), (1234.5, 678.9)])
    @pytest.mark.parametrize("origin", [(0.0, 0.0), (612345.6, 5723456.7)])
    def test_rounding_does_not_hide_collinear_nodes(self, origin, step):
        """In projected coordinates the area of such a face comes out as a tiny number, not 0."""
        along = np.array([0.0, 1.0, 3.0])
        x, y = origin[0] + along * step[0], origin[1] + along * step[1]
        assert np.isinf(_mesh(x, y, [[0, 1, 2]]).aspect_ratios()[0])

    def test_a_very_thin_face_is_still_scored(self):
        """A kilometre long and a millimetre high, far from the origin."""
        x = 612345.6 + np.array([0.0, 1000.0, 500.0])
        y = 5723456.7 + np.array([0.0, 0.0, 0.001])
        score = _mesh(x, y, [[0, 1, 2]]).aspect_ratios()[0]
        assert score == pytest.approx(1.25e11, rel=0.01)

    def test_there_is_one_ratio_per_face(self):
        """The result is `(n_face,)` of float64."""
        mesh = _quad()
        ratios = mesh.aspect_ratios()

        assert ratios.shape == (mesh.n_face,), f"expected (n_face,), got {ratios.shape}"
        assert ratios.dtype == np.float64, f"expected float64, got {ratios.dtype}"

    def test_a_thin_triangle_scores_worse_than_a_fat_one(self):
        """Quality is monotone: a sliver scores above a near-equilateral triangle."""
        thin = _mesh([0.0, 1.0, 0.5], [0.0, 0.0, 0.01], [[0, 1, 2]])
        fat = _mesh([0.0, 1.0, 0.5], [0.0, 0.0, np.sqrt(3.0) / 2.0], [[0, 1, 2]])

        assert thin.aspect_ratios()[0] > fat.aspect_ratios()[0], (
            "a sliver must score worse than a near-equilateral triangle"
        )


class TestLaplacianSmooth:
    """`Mesh2d.laplacian_smooth` — move each interior node toward its 1-ring centroid."""

    def test_an_interior_node_moves_toward_its_ring_centroid(self):
        """One pass at relaxation 0.5 halves the gap to the centroid.

        Test scenario:
            The fan's centre is displaced to (1.5, 1.0); its four corners average to
            (1.0, 1.0), so a half-relaxation pass lands it at (1.25, 1.0).
        """
        mesh = _mesh(
            [0.0, 2.0, 2.0, 0.0, 1.5],
            [0.0, 0.0, 2.0, 2.0, 1.0],
            [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        )

        out = mesh.laplacian_smooth(n_iterations=1, relaxation=0.5)

        assert float(out.node_x[4]) == pytest.approx(1.25), (
            f"the centre should move half-way to x=1.0, got {out.node_x[4]}"
        )
        assert float(out.node_y[4]) == pytest.approx(1.0), (
            "y already sits on the centroid"
        )

    def test_the_boundary_is_held_fixed_by_default(self):
        """Corner nodes do not move, however many passes run."""
        mesh = _fan()

        out = mesh.laplacian_smooth(n_iterations=25)

        np.testing.assert_allclose(
            np.asarray(out.node_x)[:4], np.asarray(mesh.node_x)[:4]
        )
        np.testing.assert_allclose(
            np.asarray(out.node_y)[:4], np.asarray(mesh.node_y)[:4]
        )

    def test_releasing_the_boundary_lets_the_corners_move(self):
        """`hold_boundary=False` smooths every node, boundary included."""
        mesh = _fan()

        out = mesh.laplacian_smooth(n_iterations=1, hold_boundary=False)

        assert not np.allclose(
            np.asarray(out.node_x)[:4], np.asarray(mesh.node_x)[:4]
        ), "with the boundary released the corners must move"

    def test_the_original_mesh_is_left_untouched(self):
        """Smoothing returns a new mesh rather than mutating the receiver."""
        mesh = _mesh(
            [0.0, 2.0, 2.0, 0.0, 1.5],
            [0.0, 0.0, 2.0, 2.0, 1.0],
            [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        )
        before = np.asarray(mesh.node_x).copy()

        smoothed = mesh.laplacian_smooth(n_iterations=3)

        np.testing.assert_allclose(np.asarray(mesh.node_x), before)
        assert smoothed is not mesh, "a new mesh must be returned"

    def test_the_result_shares_no_connectivity_array_with_the_receiver(self):
        """The rebuilt mesh gets detached copies, so a write cannot reach the input.

        Test scenario:
            Handing the receiver's own `Connectivity` objects to the new mesh made both share
            one array: setting `face_node_connectivity.data[0, 0]` on the result moved the
            receiver's face 0 to `[99, 1, 4]`, contradicting "the receiver is not modified".
        """
        mesh = _fan()
        out = mesh.laplacian_smooth(n_iterations=1)
        before = np.asarray(mesh.face_node_connectivity.data)[0].copy()

        np.asarray(out.face_node_connectivity.data)[0, 0] = 99

        np.testing.assert_array_equal(
            np.asarray(mesh.face_node_connectivity.data)[0],
            before,
            err_msg="a write through the result must not reach the receiver",
        )

    def test_the_connectivity_is_carried_over_unchanged(self):
        """Only positions move; the faces are the same triangles."""
        mesh = _fan()

        out = mesh.laplacian_smooth(n_iterations=2)

        assert out.n_face == mesh.n_face, "face count must not change"
        assert out.n_node == mesh.n_node, "node count must not change"
        np.testing.assert_array_equal(out.get_face_nodes(0), mesh.get_face_nodes(0))

    @pytest.mark.parametrize("relaxation", [-0.1, 1.5, 2.0])
    def test_a_relaxation_outside_the_unit_interval_is_refused(self, relaxation):
        """Only `[0, 1]` is a meaningful step size.

        Args:
            relaxation: an out-of-range step size.
        """
        mesh = _quad()

        with pytest.raises(ValueError, match=r"relaxation must be in \[0, 1\]"):
            mesh.laplacian_smooth(relaxation=relaxation)

    def test_zero_relaxation_is_a_no_op(self):
        """A zero step leaves every node where it was."""
        mesh = _fan()

        out = mesh.laplacian_smooth(n_iterations=5, relaxation=0.0)

        np.testing.assert_allclose(np.asarray(out.node_x), np.asarray(mesh.node_x))


class TestPolygonFaces:
    """How the operations behave on a face that is not a triangle."""

    @staticmethod
    def _quad_face():
        """A single four-node face -- a legal `Mesh2d`, but not a triangle."""
        return _mesh([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0], [[0, 1, 2, 3]])

    def test_aspect_ratios_refuses_a_non_triangular_face_by_name(self):
        """A quad face is refused rather than scored by a triangle-only formula.

        Test scenario:
            `circumradius / (2 * inradius)` is defined for triangles, and `Mesh2d` accepts
            arbitrary polygons, so a quad would otherwise receive a number that means nothing.
            The refusal names the face, its node count, and the way out.
        """
        quad = self._quad_face()

        with pytest.raises(ValueError, match=r"face 0 has 4 nodes") as excinfo:
            quad.aspect_ratios()

        message = str(excinfo.value)
        assert "fan_triangles" in message, (
            f"the refusal should point at the fan decomposition: {message}"
        )
        assert "fan_triangles()" not in message, (
            f"`fan_triangles` is a property, so the remedy must not be spelt as a call: "
            f"{message}"
        )
        assert "Mesh2d(" in message, (
            f"the remedy must name the mesh the caller has to build: {message}"
        )

    def test_the_remedy_the_refusal_names_can_actually_be_followed(self):
        """Pasting the expression from the message scores the mesh.

        Test scenario:
            The message first named `fan_triangles()`, which is a property (so the call form
            raises) returning an index array rather than a mesh -- advice that could not be
            followed as written. This builds the mesh the way the message now says to.
        """
        quad = self._quad_face()

        triangulated = Mesh2d(
            node_x=quad.node_x,
            node_y=quad.node_y,
            face_node_connectivity=quad.fan_triangles,
        )

        ratios = triangulated.aspect_ratios()
        assert ratios.shape == (2,), f"the fan gives two triangles, got {ratios.shape}"
        assert np.all(np.isfinite(ratios)), f"both should score finitely, got {ratios}"

    def test_the_ring_follows_the_polygon_not_its_diagonal(self):
        """On a quad face adjacency follows the edges, so 0 and 2 are not neighbours.

        Test scenario:
            This is the documented difference from the triangle-only reference, which makes
            every pair in a face adjacent. A quad's diagonal is not an edge, so node 0
            neighbours only 1 and 3.
        """
        adj = self._quad_face().neighbour_lists()

        assert adj[0] == [1, 3], f"node 0 should ring the polygon, got {adj[0]}"
        assert 2 not in adj[0], "the quad's diagonal is not an edge"

    def test_a_single_polygon_is_all_boundary(self):
        """Every edge of a lone quad face belongs to one face."""
        assert bool(self._quad_face().boundary_vertex_mask().all()), (
            "a single face has no interior node"
        )

    def test_smoothing_a_single_polygon_is_a_no_op(self):
        """With every node pinned to the boundary, nothing moves."""
        mesh = self._quad_face()

        out = mesh.laplacian_smooth(n_iterations=3)

        np.testing.assert_allclose(np.asarray(out.node_x), np.asarray(mesh.node_x))


class TestAgreementWithTheGraphFamily:
    """`ds.topology.*` and `ds.mesh.*` must answer adjacency and boundary identically.

    Both methods source from `graph.node_node_connectivity` / `graph.exterior_edges` precisely
    so there is one definition. The mesh below is the case that separates a face-derived
    reading from an edge-table-derived one.
    """

    @staticmethod
    def _dangling():
        """One triangle, plus an edge table declaring an edge (2, 3) no face implies."""
        return Mesh2d(
            node_x=np.array([0.0, 1.0, 0.5, 2.0]),
            node_y=np.array([0.0, 0.0, 1.0, 2.0]),
            face_node_connectivity=Connectivity(
                data=np.array([[0, 1, 2]]),
                fill_value=-1,
                cf_role="face_node_connectivity",
                original_start_index=0,
            ),
            edge_node_connectivity=Connectivity(
                data=np.array([[0, 1], [1, 2], [2, 0], [2, 3]]),
                fill_value=-1,
                cf_role="edge_node_connectivity",
                original_start_index=0,
            ),
        )

    def test_the_ring_matches_node_node_connectivity_on_a_dangling_edge(self):
        """A declared edge no face implies still makes its endpoints neighbours.

        Test scenario:
            Deriving edges from faces alone reported node 2 as `[0, 1]` and node 3 as isolated,
            while `graph.node_node_connectivity` -- which honours the file's own edge table --
            reported `[0, 1, 3]` and `[2]`. One object, two answers.
        """
        mesh = self._dangling()
        adjacency = _graph.node_node_connectivity(mesh)

        rings = mesh.neighbour_lists()

        for index in range(mesh.n_node):
            expected = sorted(int(n) for n in adjacency.get_element(index))
            assert rings[index] == expected, (
                f"node {index}: mesh says {rings[index]}, graph says {expected}"
            )

    def test_the_boundary_matches_exterior_edges_on_a_dangling_edge(self):
        """The dangling edge bounds no face, so its far endpoint is on the boundary."""
        mesh = self._dangling()

        assert mesh.boundary_vertex_mask().tolist() == [True, True, True, True], (
            "every node of the dangling-edge mesh is on the boundary, node 3 included"
        )

    def test_the_two_still_agree_when_no_edge_table_is_declared(self):
        """With edges derived from faces, the two readings coincide."""
        mesh = _quad()
        adjacency = _graph.node_node_connectivity(mesh)

        rings = mesh.neighbour_lists()

        for index in range(mesh.n_node):
            assert rings[index] == sorted(int(n) for n in adjacency.get_element(index))


class TestSmoothingCarriesTheMeshForward:
    """What `laplacian_smooth`'s rebuilt mesh keeps, recomputes and drops."""

    def test_a_still_valid_face_table_survives_the_rebuild(self):
        """Smoothing renumbers no face, so `face_face_connectivity` is still correct.

        Test scenario:
            The rebuild passed only the node and edge-node tables, so a mesh that had built
            its face-face table lost it -- silently, while the docstring said connectivity was
            untouched.
        """
        mesh = _fan()
        mesh.build_face_face_connectivity()
        assert mesh.face_face_connectivity is not None, (
            "precondition: the table was built"
        )

        out = mesh.laplacian_smooth(n_iterations=1)

        assert out.face_face_connectivity is not None, (
            "a node move renumbers no face, so the face-face table must carry over"
        )

    def test_edge_centres_are_recomputed_from_the_moved_nodes(self):
        """Stored edge centres follow their nodes instead of being dropped or kept stale.

        Test scenario:
            Nothing in the package rebuilds `edge_x`/`edge_y`, so dropping them made `fill`
            and `interpolation` raise; keeping them would have left centres describing the
            pre-smoothing nodes.
        """
        mesh = Mesh2d(
            node_x=np.array([0.0, 4.0, 0.0]),
            node_y=np.array([0.0, 0.0, 6.0]),
            face_node_connectivity=Connectivity(
                data=np.array([[0, 1, 2]]),
                fill_value=-1,
                cf_role="face_node_connectivity",
                original_start_index=0,
            ),
            edge_node_connectivity=Connectivity(
                data=np.array([[0, 1], [1, 2], [2, 0]]),
                fill_value=-1,
                cf_role="edge_node_connectivity",
                original_start_index=0,
            ),
            edge_x=np.array([2.0, 2.0, 0.0]),
            edge_y=np.array([0.0, 3.0, 3.0]),
        )

        out = mesh.laplacian_smooth(n_iterations=1, hold_boundary=False)

        assert out.has_edge_coords, "the result must still carry edge centres"
        edge_node, _, _ = _graph._edge_tables(out)
        np.testing.assert_allclose(
            np.asarray(out.edge_x), np.asarray(out.node_x)[edge_node].mean(axis=1)
        )
        assert not np.allclose(np.asarray(out.edge_x), np.asarray(mesh.edge_x)), (
            "the centres must follow the moved nodes, not stay at the old midpoints"
        )

    def test_face_centres_are_recomputable_on_the_result(self):
        """Face centres are dropped because `face_centroids` rebuilds them."""
        out = _fan().laplacian_smooth(n_iterations=1)

        assert np.asarray(out.face_centroids).size > 0, (
            "face centroids recompute on demand"
        )


class TestSmoothingAcrossTheAntimeridian:
    """Longitude relaxation on a global geographic mesh (#1591)."""

    @staticmethod
    def _global_with_seam_ring():
        """A mesh spanning the full period, whose node 8 has a ring straddling +/-180."""
        return _mesh(
            [-180.0, -60.0, 60.0, 180.0, 170.0, 175.0, -175.0, -170.0, 178.0],
            [40.0, 40.0, 40.0, 40.0, 0.0, 1.0, 1.0, 0.0, 0.5],
            [[0, 1, 2], [1, 2, 3], [4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]],
        )

    def test_a_seam_ring_relaxes_along_the_seam_not_toward_zero(self):
        """The ring's circular mean is +/-180, so the node stays at the seam.

        Test scenario:
            Node 8's neighbours sit at 170, 175, -175 and -170, whose PLAIN mean is 0.0. A
            plain-mean centroid therefore dragged a node at 178 most of the way across the
            globe; at `relaxation=1.0` it would land exactly on 0.0.
        """
        mesh = self._global_with_seam_ring()
        ring = mesh.neighbour_lists()[8]
        plain = float(np.mean([np.asarray(mesh.node_x)[i] for i in ring]))
        assert plain == pytest.approx(0.0), (
            f"precondition: the plain mean is 0, got {plain}"
        )

        out = mesh.laplacian_smooth(n_iterations=1, relaxation=1.0, hold_boundary=False)

        landed = float(out.node_x[8])
        assert abs(abs(landed) - 180.0) < 1e-6, (
            f"a seam ring's centroid is +/-180, not {landed}"
        )

    def test_a_local_mesh_keeps_the_plain_mean(self):
        """A mesh that does not span a period is not treated as wrapping."""
        mesh = _mesh(
            [0.0, 2.0, 2.0, 0.0, 1.5],
            [0.0, 0.0, 2.0, 2.0, 1.0],
            [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        )

        out = mesh.laplacian_smooth(n_iterations=1, relaxation=0.5)

        assert float(out.node_x[4]) == pytest.approx(1.25), (
            "a local mesh must keep the plain-mean centroid"
        )


class TestIsolatedNodes:
    """A node no face references has an empty 1-ring and must survive smoothing."""

    @staticmethod
    def _with_isolated_node():
        """The two-triangle quad plus a fifth node no face mentions."""
        return _mesh([0.0, 1.0, 1.0, 0.0, 5.0], [0.0, 0.0, 1.0, 1.0, 5.0], QUAD_FACES)

    def test_an_isolated_node_has_an_empty_ring(self):
        """No face references it, so nothing is adjacent to it."""
        assert self._with_isolated_node().neighbour_lists()[4] == [], (
            "a node no face mentions has no neighbours"
        )

    def test_smoothing_leaves_an_isolated_node_finite_and_in_place(self):
        """Its centroid is undefined, so it must not move and must not become `nan`.

        Test scenario:
            The ring sizes divide the gathered sum, so an empty ring is a zero division:
            without excluding those nodes and forcing their divisor to 1, the node's
            coordinates come back as `nan` rather than staying at (5.0, 5.0).
        """
        mesh = self._with_isolated_node()

        out = mesh.laplacian_smooth(n_iterations=5, hold_boundary=False)

        assert np.isfinite(float(out.node_x[4])), f"got {out.node_x[4]}"
        assert np.isfinite(float(out.node_y[4])), f"got {out.node_y[4]}"
        assert float(out.node_x[4]) == pytest.approx(5.0), (
            "an isolated node must not move"
        )
        assert float(out.node_y[4]) == pytest.approx(5.0), (
            "an isolated node must not move"
        )

    def test_no_coordinate_anywhere_becomes_nan(self):
        """The whole array stays finite, not just the isolated node."""
        out = self._with_isolated_node().laplacian_smooth(n_iterations=5)

        assert np.all(np.isfinite(np.asarray(out.node_x))), np.asarray(out.node_x)
        assert np.all(np.isfinite(np.asarray(out.node_y))), np.asarray(out.node_y)


class TestClosedMesh:
    """A mesh whose every edge has two faces has no boundary at all."""

    @staticmethod
    def _tetrahedron_surface():
        """Four triangles sharing every edge -- topologically closed, so no exterior edge."""
        return _mesh(
            [0.0, 1.0, 0.5, 0.5],
            [0.0, 0.0, 1.0, 0.4],
            [[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]],
        )

    def test_a_closed_mesh_has_no_boundary_node(self):
        """`exterior_edges` is empty, so the mask is entirely False.

        Test scenario:
            This is the arm `if len(boundary):` skips. Every other mesh in this module is
            planar and therefore has an outer boundary, so nothing exercised the empty case.
        """
        mesh = self._tetrahedron_surface()
        assert _graph.exterior_edges(mesh).size == 0, "precondition: the mesh is closed"

        assert not self._tetrahedron_surface().boundary_vertex_mask().any(), (
            "a closed mesh has no boundary node"
        )

    def test_holding_the_boundary_of_a_closed_mesh_still_smooths(self):
        """With no boundary to pin, `hold_boundary=True` relaxes every node."""
        mesh = self._tetrahedron_surface()

        out = mesh.laplacian_smooth(n_iterations=1)

        assert not np.allclose(np.asarray(out.node_x), np.asarray(mesh.node_x)), (
            "nothing is pinned, so the nodes must move"
        )


class TestPartialEdgeList:
    """A mesh declaring only some of its edges -- "a common, legal shape" per the repo."""

    @staticmethod
    def _boundary_edges_only():
        """A fan whose edge table lists its four outer edges and none of its spokes."""
        return Mesh2d(
            node_x=np.array([0.0, 2.0, 2.0, 0.0, 1.0]),
            node_y=np.array([0.0, 0.0, 2.0, 2.0, 1.0]),
            face_node_connectivity=Connectivity(
                data=np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]),
                fill_value=-1,
                cf_role="face_node_connectivity",
                original_start_index=0,
            ),
            edge_node_connectivity=Connectivity(
                data=np.array([[0, 1], [1, 2], [2, 3], [3, 0]]),
                fill_value=-1,
                cf_role="edge_node_connectivity",
                original_start_index=0,
            ),
            edge_x=np.array([1.0, 2.0, 1.0, 0.0]),
            edge_y=np.array([0.0, 1.0, 2.0, 1.0]),
        )

    def test_recomputed_edge_centres_match_the_declared_edge_count(self):
        """One centre per DECLARED edge, not per derived one.

        Test scenario:
            The recompute indexed `graph._edge_tables`, which appends every face-implied edge
            the file omitted -- here the four spokes -- while the rebuilt mesh carries only the
            four declared edges. The result came back with 8 centres for 4 edges.
        """
        mesh = self._boundary_edges_only()
        declared = np.asarray(mesh.edge_node_connectivity.data).shape[0]

        out = mesh.laplacian_smooth(n_iterations=1)

        assert len(np.asarray(out.edge_x)) == declared, (
            f"{declared} declared edges must give {declared} centres, got "
            f"{len(np.asarray(out.edge_x))}"
        )
        assert np.asarray(out.edge_node_connectivity.data).shape[0] == declared

    def test_centres_fall_back_to_the_derived_table_when_none_is_declared(self):
        """A mesh with edge centres but no edge table indexes the derived edges.

        Test scenario:
            This is the other arm of the same choice: with no declared table the result carries
            none either, so a consumer derives the same edges the recompute does, and
            `_edge_tables` is then the right source rather than the wrong one.
        """
        mesh = Mesh2d(
            node_x=np.array([0.0, 2.0, 2.0, 0.0, 1.0]),
            node_y=np.array([0.0, 0.0, 2.0, 2.0, 1.0]),
            face_node_connectivity=Connectivity(
                data=np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]),
                fill_value=-1,
                cf_role="face_node_connectivity",
                original_start_index=0,
            ),
            edge_x=np.zeros(8),
            edge_y=np.zeros(8),
        )
        assert mesh.edge_node_connectivity is None, (
            "precondition: no declared edge table"
        )
        derived, _, _ = _graph._edge_tables(mesh)

        out = mesh.laplacian_smooth(n_iterations=1)

        assert len(np.asarray(out.edge_x)) == derived.shape[0], (
            f"with no declared table the centres follow the derived edges "
            f"({derived.shape[0]}), got {len(np.asarray(out.edge_x))}"
        )
        np.testing.assert_allclose(
            np.asarray(out.edge_x), np.asarray(out.node_x)[derived].mean(axis=1)
        )

    def test_an_edge_located_fill_still_works_on_the_smoothed_mesh(self):
        """The coordinates line up with the edge elements, which is the point of the recompute.

        Test scenario:
            With 8 centres for 4 edges, an edge-located fill raised "values last axis (4) does
            not match the number of edge elements".
        """
        mesh = self._boundary_edges_only()
        declared = np.asarray(mesh.edge_node_connectivity.data).shape[0]

        coords = _location_coords(mesh.laplacian_smooth(n_iterations=1), "edge")

        assert coords.shape == (declared, 2), (
            f"edge coordinates must be one row per declared edge, got {coords.shape}"
        )
