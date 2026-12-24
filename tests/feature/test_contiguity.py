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
