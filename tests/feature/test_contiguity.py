"""Tests for `FeatureCollection` polygon contiguity and greedy colouring.

`adjacency` builds the neighbour graph (Queen = shares an edge or a vertex, Rook =
shares an edge) and `greedy_colors` colours it so no two adjacent polygons share a
class (issue #1911). The canonical fixture is a 3x3 grid of unit cells whose
adjacency is obvious: the centre cell has 4 Rook and 8 Queen neighbours.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, box

from pyramids.base._errors import InvalidGeometryError
from pyramids.feature import FeatureCollection


def _grid() -> FeatureCollection:
    """A 3x3 grid of unit cells, row-major, so the centre is positional index 4."""
    cells = [box(i, j, i + 1, j + 1) for j in range(3) for i in range(3)]
    return FeatureCollection(gpd.GeoDataFrame(geometry=cells, crs="EPSG:4326"))


class TestAdjacency:
    """Queen/Rook contiguity of a polygon collection (issue #1911)."""

    def test_rook_centre_has_four_neighbours(self):
        """The centre cell shares an edge with its 4 orthogonal neighbours."""
        adjacency = _grid().adjacency(rule="rook")
        assert sorted(adjacency[4]) == [1, 3, 5, 7]

    def test_queen_centre_has_eight_neighbours(self):
        """Queen adds the 4 diagonal corner-touching cells to the centre's 4 edges."""
        adjacency = _grid().adjacency(rule="queen")
        assert sorted(adjacency[4]) == [0, 1, 2, 3, 5, 6, 7, 8]

    def test_corner_cell_has_two_rook_neighbours(self):
        """A corner cell shares an edge with only two others."""
        adjacency = _grid().adjacency(rule="rook")
        assert sorted(adjacency[0]) == [1, 3]

    def test_corner_cell_has_three_queen_neighbours(self):
        """Queen adds the one diagonal cell to a corner's two edge neighbours."""
        adjacency = _grid().adjacency(rule="queen")
        assert sorted(adjacency[0]) == [1, 3, 4]

    def test_rook_excludes_diagonal_only_touch(self):
        """A corner cell and the centre meet at one vertex: Queen-adjacent, not Rook."""
        adjacency_queen = _grid().adjacency(rule="queen")
        adjacency_rook = _grid().adjacency(rule="rook")
        assert 4 in adjacency_queen[0]
        assert 4 not in adjacency_rook[0]

    def test_relation_is_symmetric(self):
        """If i is a neighbour of j then j is a neighbour of i."""
        adjacency = _grid().adjacency(rule="queen")
        assert all(i in adjacency[j] for i, js in adjacency.items() for j in js)

    def test_default_rule_is_queen(self):
        """The default rule matches an explicit Queen request."""
        grid = _grid()
        assert grid.adjacency() == grid.adjacency(rule="queen")

    def test_every_row_has_an_entry(self):
        """Each positional index appears as a key, even an isolated polygon."""
        adjacency = _grid().adjacency()
        assert sorted(adjacency) == list(range(9))

    def test_disjoint_polygons_have_no_neighbours(self):
        """Polygons that do not touch yield empty neighbour lists."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(
                geometry=[box(0, 0, 1, 1), box(5, 5, 6, 6)], crs="EPSG:4326"
            )
        )
        assert fc.adjacency() == {0: [], 1: []}

    def test_overlap_is_not_contiguity(self):
        """Overlapping polygons share interior, not just a boundary, so are not neighbours."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(
                geometry=[box(0, 0, 2, 2), box(1, 1, 3, 3)], crs="EPSG:4326"
            )
        )
        assert fc.adjacency() == {0: [], 1: []}

    def test_unknown_rule_raises(self):
        """A rule other than queen/rook is refused."""
        grid = _grid()
        with pytest.raises(ValueError, match="rule"):
            grid.adjacency(rule="bishop")

    def test_non_string_rule_raises_value_error(self):
        """A non-string rule is refused as a ValueError, not an AttributeError.

        The `isinstance(rule, str)` guard skips `.strip()` for a non-string so it
        reaches the membership check and raises the documented ValueError.
        """
        grid = _grid()
        with pytest.raises(ValueError, match="rule"):
            grid.adjacency(rule=5)

    def test_non_polygon_raises(self):
        """Points have no contiguity, so a point collection is refused."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:4326")
        )
        with pytest.raises(InvalidGeometryError):
            fc.adjacency()

    def test_null_geometry_raises(self):
        """A missing geometry has no boundary to test, so it is refused."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1), None], crs="EPSG:4326")
        )
        with pytest.raises(InvalidGeometryError):
            fc.adjacency()

    def test_custom_index_keys_are_still_positional(self):
        """Keys are 0-based row positions regardless of the DataFrame index."""
        gdf = gpd.GeoDataFrame(
            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
            crs="EPSG:4326",
            index=["left", "right"],
        )
        assert FeatureCollection(gdf).adjacency(rule="rook") == {0: [1], 1: [0]}


class TestGreedyColors:
    """Greedy topological colouring over the contiguity graph (issue #1911)."""

    def test_no_two_rook_adjacent_cells_share_a_colour(self):
        """The defining property: adjacent polygons get different classes."""
        grid = _grid()
        colors = grid.greedy_colors(rule="rook")
        adjacency = grid.adjacency(rule="rook")
        assert all(colors[i] != colors[j] for i, js in adjacency.items() for j in js)

    def test_checkerboard_is_two_colourable(self):
        """A Rook grid is bipartite, so greedy uses just two classes."""
        colors = _grid().greedy_colors(rule="rook")
        assert len(set(colors.tolist())) == 2

    def test_returns_one_small_integer_per_feature(self):
        """The result is an int array of length n, aligned to row order."""
        colors = _grid().greedy_colors()
        assert isinstance(colors, np.ndarray)
        assert colors.shape == (9,)
        assert colors.min() == 0

    def test_largest_first_is_also_a_valid_colouring(self):
        """The alternative node order still produces a valid Queen colouring."""
        grid = _grid()
        colors = grid.greedy_colors(rule="queen", strategy="largest_first")
        adjacency = grid.adjacency(rule="queen")
        assert all(colors[i] != colors[j] for i, js in adjacency.items() for j in js)

    def test_unknown_strategy_raises(self):
        """A strategy other than balanced/largest_first is refused."""
        grid = _grid()
        with pytest.raises(ValueError, match="strategy"):
            grid.greedy_colors(strategy="rainbow")

    def test_non_string_strategy_raises_value_error(self):
        """A non-string strategy is refused as a ValueError, not an AttributeError.

        The `isinstance(strategy, str)` guard skips `.strip()` for a non-string so
        it reaches the membership check and raises the documented ValueError.
        """
        grid = _grid()
        with pytest.raises(ValueError, match="strategy"):
            grid.greedy_colors(strategy=5)

    def test_unknown_rule_propagates(self):
        """An unknown rule is refused by the adjacency it delegates to."""
        grid = _grid()
        with pytest.raises(ValueError, match="rule"):
            grid.greedy_colors(rule="bishop")


class TestSliverOverlap:
    """`max_overlap` lets areas overlapping by a sliver count as neighbours (issue #2166)."""

    @staticmethod
    def _sliver() -> FeatureCollection:
        """Two unit boxes overlapping by a 0.001-wide sliver (0.1% of each area)."""
        cells = [box(0, 0, 1, 1), box(0.999, 0, 2, 1)]
        return FeatureCollection(gpd.GeoDataFrame(geometry=cells, crs="EPSG:4326"))

    @pytest.mark.parametrize("rule", ["queen", "rook"])
    def test_sliver_counts_as_neighbour_with_max_overlap(self, rule: str):
        """A sliver overlap within the tolerance is a neighbour under both rules."""
        assert self._sliver().adjacency(rule=rule, max_overlap=0.01) == {0: [1], 1: [0]}

    def test_default_still_excludes_any_overlap(self):
        """The default max_overlap=0.0 keeps today's result: an overlap is not a neighbour."""
        assert self._sliver().adjacency() == {0: [], 1: []}

    def test_greedy_colors_splits_the_sliver_pair(self):
        """With the pair joined, the two boxes get distinct classes."""
        assert self._sliver().greedy_colors(max_overlap=0.01).tolist() == [0, 1]

    def test_greedy_colors_default_leaves_them_one_class(self):
        """Without the tolerance the unjoined boxes share a class."""
        assert self._sliver().greedy_colors().tolist() == [0, 0]

    def test_half_overlap_is_not_a_neighbour(self):
        """An overlap larger than the tolerance (half a box) is still excluded."""
        cells = [box(0, 0, 2, 1), box(1, 0, 3, 1)]
        fc = FeatureCollection(gpd.GeoDataFrame(geometry=cells, crs="EPSG:4326"))
        assert fc.adjacency(max_overlap=0.01) == {0: [], 1: []}

    def test_contained_box_is_not_a_neighbour(self):
        """A box wholly inside another overlaps by 100%, far above the tolerance."""
        cells = [box(0, 0, 3, 3), box(1, 1, 2, 2)]
        fc = FeatureCollection(gpd.GeoDataFrame(geometry=cells, crs="EPSG:4326"))
        assert fc.adjacency(max_overlap=0.01) == {0: [], 1: []}

    @pytest.mark.parametrize("rule", ["queen", "rook"])
    def test_grid_neighbours_unchanged_by_max_overlap(self, rule: str):
        """A tolerance does not change a grid whose cells only touch (no overlap)."""
        grid = _grid()
        assert grid.adjacency(rule=rule, max_overlap=0.01) == grid.adjacency(rule=rule)

    @pytest.mark.parametrize("bad", [-0.01, float("nan"), float("inf")])
    def test_negative_or_non_finite_max_overlap_raises(self, bad: float):
        """A negative or non-finite tolerance is refused."""
        areas = self._sliver()
        with pytest.raises(ValueError, match="max_overlap"):
            areas.adjacency(max_overlap=bad)

    def test_greedy_colors_propagates_bad_max_overlap(self):
        """greedy_colors refuses a bad tolerance via the adjacency it delegates to."""
        fc = self._sliver()
        with pytest.raises(ValueError, match="max_overlap"):
            fc.greedy_colors(max_overlap=-1.0)
