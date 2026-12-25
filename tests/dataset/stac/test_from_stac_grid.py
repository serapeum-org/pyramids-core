"""Tests for the grid match: from_stac(grid=Grid(like=.../crs=.../...))."""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset, DatasetCollection, Grid
from pyramids.dataset._stac import _resolve_target_grid
from pyramids.stac import Alignment

pytestmark = pytest.mark.core


@pytest.fixture
def offset_grid_items(tmp_path):
    """Two items on a coarse grid that differs from the target template grid.

    Each is a 2x2 EPSG:4326 raster at cell size 2 (top-left (0, 4)).

    Returns:
        list[dict]: two raw STAC items with a "data" asset.
    """
    items = []
    for i in range(2):
        ds = Dataset.from_array(
            np.full((2, 2), float(i + 1), dtype="float32"),
            no_data_value=-9999.0,
            geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=2.0, epsg=4326),
        )
        p = str(tmp_path / f"g{i}.tif")
        ds.io.to_file(p)
        items.append(
            {
                "id": f"i{i}",
                "bbox": [0.0, 0.0, 4.0, 4.0],
                "assets": {"data": {"href": p}},
            }
        )
    return items


@pytest.fixture
def template(tmp_path):
    """A fine 4x4 EPSG:4326 grid (cell 1, top-left (0, 4)) to match against."""
    return Dataset.from_array(
        np.zeros((4, 4), dtype="float32"),
        no_data_value=-9999.0,
        geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
    )


class TestResolveTargetGrid:
    """Tests for the _resolve_target_grid helper (Grid -> template Dataset)."""

    def test_none_when_nothing_requested(self):
        """None or an empty Grid -> None (no alignment).

        Test scenario:
            No grid, and an empty Grid, both resolve to None.
        """
        assert _resolve_target_grid(None) is None
        assert _resolve_target_grid(Grid()) is None

    def test_like_returned_directly(self, template):
        """A like Dataset is returned as the template.

        Test scenario:
            Grid(like=...) passes the Dataset through unchanged.
        """
        assert _resolve_target_grid(Grid(like=template)) is template

    def test_explicit_builds_snapped_template(self):
        """An explicit grid builds a template snapped to the resolution.

        Test scenario:
            bounds (0.4, 0.4, 3.6, 3.6) at resolution 1 snap to (0,0,4,4) -> 4x4.
        """
        tpl = _resolve_target_grid(
            Grid(crs=4326, resolution=1.0, bounds=(0.4, 0.4, 3.6, 3.6))
        )
        assert tpl.epsg == 4326, f"epsg: {tpl.epsg}"
        assert (tpl.rows, tpl.columns) == (4, 4), f"shape: {(tpl.rows, tpl.columns)}"


class TestFromStacGridMatch:
    """Tests for from_stac grid match via Grid(like=) / explicit Grid."""

    def test_like_matches_grid(self, offset_grid_items, template):
        """grid=Grid(like=) resamples every timestep onto the template's grid.

        Test scenario:
            Coarse 2x2 items -> a 4x4 cube matching the template.
        """
        coll = DatasetCollection.from_stac(
            offset_grid_items,
            asset="data",
            alignment=Alignment(grid=Grid(like=template)),
        )
        assert coll.time_length == 2, f"expected 2 timesteps, got {coll.time_length}"
        first = coll.datasets[0]
        assert (first.rows, first.columns) == (
            4,
            4,
        ), f"not aligned to template: {(first.rows, first.columns)}"
        assert first.epsg == 4326, f"epsg: {first.epsg}"

    def test_explicit_grid_matches(self, offset_grid_items):
        """grid=Grid(crs/resolution/bounds) builds and matches an explicit grid.

        Test scenario:
            A 1-degree grid over (0,0,4,4) yields 4x4 timesteps.
        """
        coll = DatasetCollection.from_stac(
            offset_grid_items,
            asset="data",
            alignment=Alignment(
                grid=Grid(crs=4326, resolution=1.0, bounds=(0.0, 0.0, 4.0, 4.0))
            ),
        )
        first = coll.datasets[0]
        assert (first.rows, first.columns) == (
            4,
            4,
        ), f"shape: {(first.rows, first.columns)}"

    def test_no_grid_match_keeps_native(self, offset_grid_items):
        """Without a grid the cube keeps the native (coarse) grid.

        Test scenario:
            No grid arg -> 2x2 native timesteps.
        """
        coll = DatasetCollection.from_stac(offset_grid_items, asset="data")
        first = coll.datasets[0]
        assert (first.rows, first.columns) == (
            2,
            2,
        ), f"should stay native 2x2: {(first.rows, first.columns)}"


class TestResolveTargetGridMemory:
    """M2: the explicit-grid template is size-guarded against OOM."""

    def test_oversize_grid_raises(self):
        """An absurd grid (degrees/metres mix-up) raises instead of OOM.

        Test scenario:
            A wide lon/lat bounds at a metre-sized resolution would be billions
            of pixels -> clear ValueError pointing at coarser res / like=.
        """
        # ~ (100 deg / 1e-4) ^2 pixels = 1e12, far over the 250M limit. The Grid
        # itself is valid; only _resolve_target_grid's OOM guard should raise.
        grid = Grid(crs=4326, resolution=0.0001, bounds=(0.0, 0.0, 100.0, 100.0))
        with pytest.raises(ValueError, match="exceeding the"):
            _resolve_target_grid(grid)

    def test_just_under_limit_builds(self):
        """A large-but-allowed grid still builds (S2-tile-scale).

        Test scenario:
            A 5000x5000 grid (25M px) is well under the 250M ceiling.
        """
        tpl = _resolve_target_grid(
            Grid(crs=32633, resolution=10.0, bounds=(0.0, 0.0, 50000.0, 50000.0))
        )
        assert (tpl.rows, tpl.columns) == (
            5000,
            5000,
        ), f"shape: {(tpl.rows, tpl.columns)}"


class TestGridRejectsADegenerateResolution:
    """Tests that a resolution which cannot describe a grid is refused."""

    @pytest.mark.parametrize(
        "resolution",
        [-10.0, 0.0, float("nan"), float("inf")],
        ids=["negative", "zero", "nan", "inf"],
    )
    def test_a_non_positive_or_non_finite_resolution_raises(self, resolution):
        """`Grid` refuses a resolution that cannot describe a grid.

        Args:
            resolution: The degenerate resolution to construct with.

        Test scenario:
            Issue #1956. `Grid.__post_init__` validated the mode trio and `anchor` but
            never the resolution itself, so `Grid(resolution=-10)` was accepted and
            `_resolve_target_grid` returned a 1x1 template -- silently aligning a whole
            `from_stac` cube onto one pixel, with no error and no warning. Zero and nan
            reached the floor/ceil snap instead and died there with `ZeroDivisionError`
            and "cannot convert float NaN to integer", which name neither the argument nor
            the value. The check belongs at construction, which is the only placement that
            catches all four.
        """
        with pytest.raises(ValueError, match="resolution") as excinfo:
            Grid(crs=32633, resolution=resolution, bounds=(0.0, 0.0, 1000.0, 1000.0))
        assert "positive" in str(excinfo.value), (
            f"the error must say the resolution has to be positive; got {excinfo.value}"
        )

    def test_a_positive_resolution_is_still_accepted(self):
        """The guard does not disturb an ordinary grid.

        Test scenario:
            Issue #1956's companion assertion: the 1000 m extent at 10 m must still give
            the 100x100 template it always did.
        """
        grid = Grid(crs=32633, resolution=10.0, bounds=(0.0, 0.0, 1000.0, 1000.0))
        assert grid.resolution == 10.0, f"resolution not stored: {grid.resolution}"
