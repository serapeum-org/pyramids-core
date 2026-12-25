"""Tests for the transform ergonomics: GeoTransform, Dataset.xy / rowcol.

Covers `pyramids.dataset.transform.GeoTransform` (algebra, inverse, bounds,
tuple round-trip) and the rasterio-style `xy()` / `rowcol()` aliases on
`RasterBase`. The aliases are computed from the exact affine transform (not
the square-pixel cell engine), so square-grid parity with the engine methods
is asserted as a cross-check only.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from pandas import DataFrame
from shapely.geometry import MultiPoint, Point, Polygon

import pyramids.dataset
from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset, GeoTransform
from pyramids.dataset.transform import GeoTransform
from pyramids.feature import FeatureCollection

pytestmark = pytest.mark.core


@pytest.fixture(scope="function")
def unit_dataset() -> Dataset:
    """A 4x4 dataset on a unit grid with top-left corner (0, 4).

    Returns:
        Dataset: Single-band in-memory dataset.
    """
    return Dataset.from_array(
        np.ones((4, 4), dtype="float32"),
        geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
    )


@pytest.fixture(scope="function")
def rect_dataset() -> Dataset:
    """A dataset with non-square pixels (2.0 x 0.5) via an explicit geotransform.

    Returns:
        Dataset: Single-band dataset, 4 rows x 3 cols.
    """
    return Dataset.from_array(
        np.ones((4, 3), dtype="float32"),
        geo_ref=GeoReference(geo=(10.0, 2.0, 0.0, 8.0, 0.0, -0.5), epsg=4326),
    )


@pytest.fixture(scope="function")
def rotated_dataset() -> Dataset:
    """A dataset with non-zero rotation terms in its geotransform.

    Returns:
        Dataset: Single-band dataset, 4 rows x 4 cols, skewed grid.
    """
    return Dataset.from_array(
        np.ones((4, 4), dtype="float32"),
        geo_ref=GeoReference(geo=(100.0, 1.0, 0.2, 200.0, 0.1, -1.0), epsg=4326),
    )


class TestGeoTransform:
    """Tests for the GeoTransform value object."""

    def test_tuple_round_trip(self, unit_dataset):
        """GeoTransform round-trips losslessly with the GDAL 6-tuple."""
        gt = unit_dataset.transform
        exact = pytest.approx(tuple(unit_dataset.geotransform), rel=0, abs=0)
        assert tuple(gt) == exact, "tuple round-trip broken"
        assert tuple(GeoTransform(*tuple(gt))) == exact, "reconstruction broken"

    def test_mul_maps_pixel_to_map(self):
        """transform * (col, row) applies the affine mapping.

        Test scenario:
            Unit grid with origin (0, 4): pixel (2, 1) maps to (2.0, 3.0).
        """
        gt = GeoTransform(0.0, 1.0, 0.0, 4.0, 0.0, -1.0)
        assert gt * (0, 0) == pytest.approx((0.0, 4.0)), "origin pixel wrong"
        assert gt * (2, 1) == pytest.approx((2.0, 3.0)), "interior pixel wrong"

    def test_mul_rejects_non_pair(self):
        """transform * n (tuple repetition) raises a clear TypeError."""
        gt = GeoTransform(0.0, 1.0, 0.0, 4.0, 0.0, -1.0)
        with pytest.raises(TypeError, match=r"\(col, row\) pair"):
            _ = gt * 2

    def test_mul_rejects_non_numeric_pair(self):
        """A 2-element non-numeric pair raises a clear TypeError (N4)."""
        gt = GeoTransform(0.0, 1.0, 0.0, 4.0, 0.0, -1.0)
        with pytest.raises(TypeError, match=r"\(col, row\) pair"):
            _ = gt * ("a", "b")

    def test_mul_rejects_numeric_string_pair(self):
        """A numeric-string pair is rejected, not coerced via float() (N2)."""
        gt = GeoTransform(0.0, 1.0, 0.0, 4.0, 0.0, -1.0)
        with pytest.raises(TypeError, match=r"\(col, row\) pair"):
            _ = gt * ("2", "1")

    def test_rmul_rejects_tuple_repetition(self):
        """n * transform must not silently build a 12-element tuple."""
        gt = GeoTransform(0.0, 1.0, 0.0, 4.0, 0.0, -1.0)
        with pytest.raises(TypeError, match="unsupported operand"):
            _ = 2 * gt

    @pytest.mark.parametrize(
        "gt",
        [
            GeoTransform(10.0, 2.0, 0.0, 8.0, 0.0, -0.5),
            GeoTransform(100.0, 1.0, 0.2, 200.0, 0.1, -1.0),
        ],
        ids=["rectangular", "rotated"],
    )
    def test_inverse_round_trip(self, gt):
        """inverse * (transform * p) returns p, including rotated transforms.

        Args:
            gt: Transform under test (rectangular and genuinely rotated).
        """
        x, y = gt * (3, 2)
        col, row = gt.inverse * (x, y)
        assert (col, row) == pytest.approx((3.0, 2.0)), (
            f"inverse round-trip: {(col, row)}"
        )

    def test_singular_transform_raises(self):
        """A zero transform cannot be inverted and raises ValueError."""
        with pytest.raises(ValueError, match="not invertible"):
            _ = GeoTransform(0.0, 0.0, 0.0, 0.0, 0.0, 0.0).inverse

    def test_from_bounds(self):
        """from_bounds fits a north-up grid exactly over the bbox.

        Test scenario:
            (0, 0, 4, 4) with a 4x4 grid gives unit pixels anchored at (0, 4).
        """
        gt = GeoTransform.from_bounds((0.0, 0.0, 4.0, 4.0), rows=4, cols=4)
        expected = GeoTransform(0.0, 1.0, 0.0, 4.0, 0.0, -1.0)
        assert tuple(gt) == pytest.approx(tuple(expected)), f"unexpected {gt}"
        assert gt * (4, 4) == pytest.approx((4.0, 0.0)), (
            "bottom-right must close the box"
        )

    @pytest.mark.parametrize(
        "bbox, rows, cols, match",
        [
            ((4.0, 0.0, 0.0, 4.0), 4, 4, "min_x, min_y"),
            ((0.0, 0.0, 4.0, 4.0), 0, 4, "positive"),
            ((0.0, 0.0, 4.0, 4.0), 4, -1, "positive"),
        ],
    )
    def test_from_bounds_invalid(self, bbox, rows, cols, match):
        """Inverted boxes and non-positive shapes are rejected.

        Args:
            bbox: Bounding box under test.
            rows: Grid rows under test.
            cols: Grid cols under test.
            match: Expected error-message fragment.
        """
        with pytest.raises(ValueError, match=match):
            GeoTransform.from_bounds(bbox, rows=rows, cols=cols)

    def test_exported_from_dataset_package(self):
        """GeoTransform is exported from pyramids.dataset directly."""
        assert pyramids.dataset.GeoTransform is GeoTransform, "export missing"
        assert "GeoTransform" in pyramids.dataset.__all__, "__all__ entry missing"


class TestXY:
    """Tests for Dataset.xy."""

    def test_scalar_center_and_corner(self, unit_dataset):
        """Scalar input returns plain-float centre / corner coordinates."""
        assert unit_dataset.cell.xy(0, 0) == pytest.approx((0.5, 3.5)), "centre wrong"
        assert unit_dataset.cell.xy(0, 0, center=False) == pytest.approx((0.0, 4.0)), (
            "corner wrong"
        )

    def test_zero_d_array_input_is_scalar(self, unit_dataset):
        """0-d numpy array input returns scalar coordinates, not lists (M3).

        Test scenario:
            ``np.isscalar(np.array(0))`` is False, so the old detection wrongly
            returned ``([x], [y])`` for 0-d inputs. ``xy(np.array(0), ...)`` must
            return the same scalars as ``xy(0, ...)``.
        """
        x, y = unit_dataset.cell.xy(np.array(0), np.array(0))
        assert (x, y) == pytest.approx((0.5, 3.5)), f"got {(x, y)}"
        assert np.ndim(x) == 0 and np.ndim(y) == 0, "0-d input must yield scalars"

    @pytest.mark.parametrize(
        "rows, cols",
        [([0, 1], [0, 1]), (np.array([0, 1]), np.array([0, 1]))],
        ids=["list", "ndarray"],
    )
    def test_vectorised(self, unit_dataset, rows, cols):
        """Sequence input (list or ndarray) returns coordinate lists.

        Args:
            rows: Row indices under test.
            cols: Column indices under test.
        """
        xs, ys = unit_dataset.cell.xy(rows, cols)
        assert xs == pytest.approx([0.5, 1.5]), f"xs wrong: {xs}"
        assert ys == pytest.approx([3.5, 2.5]), f"ys wrong: {ys}"

    def test_non_square_pixels(self, rect_dataset):
        """xy honours rectangular pixels and negative y-resolution.

        Test scenario:
            2.0-wide, 0.5-tall pixels anchored at (10, 8): cell (1, 2) centre
            is (10 + 2*2 + 1, 8 - 1*0.5 - 0.25) = (15.0, 7.25).
        """
        assert rect_dataset.cell.xy(1, 2) == pytest.approx((15.0, 7.25)), (
            "rect centre wrong"
        )

    def test_rotated_grid(self, rotated_dataset):
        """xy applies the rotation terms of a skewed geotransform.

        Test scenario:
            geo = (100, 1, 0.2, 200, 0.1, -1): cell (row=1, col=2) centre is
            transform * (2.5, 1.5) = (100 + 2.5 + 0.3, 200 + 0.25 - 1.5).
        """
        assert rotated_dataset.cell.xy(1, 2) == pytest.approx((102.8, 198.75)), (
            "rotated centre wrong"
        )


class TestRowCol:
    """Tests for Dataset.rowcol."""

    def test_scalar(self, unit_dataset):
        """Scalar input returns (row, col) ints."""
        assert unit_dataset.cell.rowcol(0.5, 3.5) == (0, 0), "top-left cell wrong"
        assert unit_dataset.cell.rowcol(2.5, 1.5) == (2, 2), "interior cell wrong"

    def test_zero_d_array_input_is_scalar(self, unit_dataset):
        """0-d numpy array input returns scalar (row, col), not arrays (M3)."""
        row, col = unit_dataset.cell.rowcol(np.array(0.5), np.array(3.5))
        assert (row, col) == (0, 0), f"got {(row, col)}"
        assert np.ndim(row) == 0 and np.ndim(col) == 0, "0-d input must yield scalars"

    def test_vectorised(self, unit_dataset):
        """Sequence input returns row/col lists of ints, symmetric with xy (N2)."""
        rows, cols = unit_dataset.cell.rowcol([0.5, 2.5], [3.5, 1.5])
        assert rows == [0, 2], f"rows wrong: {rows}"
        assert cols == [0, 2], f"cols wrong: {cols}"
        assert isinstance(rows, list) and isinstance(cols, list), (
            "rowcol must return lists"
        )
        assert all(isinstance(v, int) for v in rows + cols), (
            "elements must be plain ints"
        )

    def test_round_trip_through_xy(self, unit_dataset):
        """rowcol(xy(r, c)) returns (r, c) through cell centres."""
        assert unit_dataset.cell.rowcol(*unit_dataset.cell.xy(3, 1)) == (
            3,
            1,
        ), "round-trip broken"

    def test_non_square_pixels(self, rect_dataset):
        """rowcol honours rectangular pixels.

        Test scenario:
            The centre computed by xy maps back to the same cell.
        """
        assert rect_dataset.cell.rowcol(*rect_dataset.cell.xy(2, 1)) == (2, 1), (
            "rect round-trip"
        )

    def test_rotated_grid(self, rotated_dataset):
        """rowcol inverts the full affine, including rotation terms.

        Test scenario:
            Every cell centre produced by xy maps back to its own cell.
        """
        for row in range(4):
            for col in range(4):
                back = rotated_dataset.cell.rowcol(*rotated_dataset.cell.xy(row, col))
                assert back == (row, col), f"rotated round-trip broke at {(row, col)}"

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "Irreducible at the boundary: a rotated grid's cell corner is not exactly "
            "representable, so the forward transform's own rounding residue decides which "
            "side of the boundary the floor lands on. invert now solves the 2x2 system and "
            "matches exact Fraction arithmetic bit for bit, and these corners still differ "
            "by one, so no more careful inverse fixes it (#1693, #1736)."
        ),
    )
    def test_corner_round_trip_on_a_rotated_grid(self, rotated_dataset):
        """Each cell's own top-left corner should resolve to that cell's column.

        Test scenario:
            The half-open convention says a boundary belongs to the upper/right cell, so
            every corner from `get_cell_coords(location="corner")` should come back with
            its own column. It holds on axis-aligned grids and not on this one.
        """
        corners = rotated_dataset.cell.get_cell_coords(location="corner")
        columns = [
            rotated_dataset.cell.rowcol(float(x), float(y))[1] for x, y in corners
        ]
        expected = [index % 4 for index in range(len(corners))]
        assert columns == expected, f"columns drifted: {columns} != {expected}"

    def test_matches_the_sample_solve_on_a_rotated_grid(self, rotated_dataset):
        """`rowcol` and `Analysis.sample` resolve the same cell for every point (#1736).

        Test scenario:
            Both now solve the same 2x2 system, where `invert` used to multiply by GDAL's
            precomputed inverse coefficients and drift from `sample` on a sheared grid.
        """
        transform = rotated_dataset.transform
        x0, dx, rxy, y0, ryx, dy = tuple(transform)
        rng = np.random.default_rng(11)
        xs = rng.uniform(x0 + 1e-9, x0 + 4 * abs(dx) - 1e-9, 205)
        ys = rng.uniform(y0 - 4 * abs(dy) + 1e-9, y0 - 1e-9, 205)
        located = np.asarray(rotated_dataset.cell.rowcol(DataFrame({"x": xs, "y": ys})))
        determinant = dx * dy - rxy * ryx
        offset_x, offset_y = xs - x0, ys - y0
        columns = np.floor((dy * offset_x - rxy * offset_y) / determinant).astype(int)
        rows = np.floor((dx * offset_y - ryx * offset_x) / determinant).astype(int)
        assert located[:, 0].tolist() == rows.tolist(), (
            "rows drifted from the sample solve"
        )
        assert located[:, 1].tolist() == columns.tolist(), (
            "cols drifted from the sample solve"
        )

    @pytest.mark.filterwarnings(
        "ignore:.*(nearest_cell|map_to_array_coordinates).*:DeprecationWarning"
    )
    def test_parity_with_engine(self, unit_dataset):
        """rowcol matches nearest_cell on a square north-up grid.

        `nearest_cell` is a deprecated alias of `rowcol(points, clip=True)` now, so this
        pins the alias against the canonical method during the deprecation window.
        """
        engine = unit_dataset.cell.rowcol(
            DataFrame({"x": [2.5], "y": [1.5]}), clip=True
        )
        assert unit_dataset.cell.rowcol(2.5, 1.5) == (
            int(engine[0, 0]),
            int(engine[0, 1]),
        ), "engine parity drift"

    def test_clip_clamps_out_of_bounds(self, unit_dataset):
        """`clip=True` clamps out-of-range indices to the edge cell (#1693)."""
        assert unit_dataset.cell.rowcol(-1.0, 5.0) == (-1, -1), (
            "the default must report honest out-of-range indices"
        )
        assert unit_dataset.cell.rowcol(-1.0, 5.0, clip=True) == (0, 0), (
            "clip must clamp below the grid to the first cell"
        )
        assert unit_dataset.cell.rowcol(9.0, -9.0, clip=True) == (3, 3), (
            "clip must clamp beyond the grid to the last cell"
        )

    def test_clip_leaves_in_bounds_answers_untouched(self, unit_dataset):
        """`clip=True` changes nothing for a point inside the grid."""
        assert unit_dataset.cell.rowcol(
            2.5, 1.5, clip=True
        ) == unit_dataset.cell.rowcol(2.5, 1.5), "clip altered an in-bounds answer"

    def test_clip_is_elementwise_for_sequences(self, unit_dataset):
        """`clip=True` clamps each element of a sequence input."""
        rows, cols = unit_dataset.cell.rowcol(
            [-1.0, 2.5, 9.0], [5.0, 1.5, -9.0], clip=True
        )
        assert rows == [0, 2, 3], f"rows wrong: {rows}"
        assert cols == [0, 2, 3], f"cols wrong: {cols}"


@pytest.mark.filterwarnings("ignore:.*nearest_cell.*:DeprecationWarning")
class TestNearestCellMatchesRowCol:
    """`nearest_cell` must agree with `rowcol` — it is the same question (#1693).

    `nearest_cell` is now a deprecated alias of `rowcol(points, clip=True)`; these keep
    its behavioural coverage (both bugs it used to have) under a warning filter until it
    is removed in 0.90.0.

    On a uniform grid the bisector between adjacent cell centres falls on the cell
    boundary, so "contains this point" and "nearest cell centre" are one function. The
    old per-axis `argmin` search diverged from it in two ways, both bugs.
    """

    def test_corner_coordinates_round_trip(self, unit_dataset):
        """A cell's own top-left corner maps back to that cell, not its neighbour.

        Test scenario:
            `get_cell_coords(location="corner")` lands exactly on cell boundaries. The
            old `argmin` tie-break resolved those downward, returning columns
            ``[0, 0, 1, 2]`` for the first four corners of row 0 instead of
            ``[0, 1, 2, 3]``.
        """
        corners = unit_dataset.cell.get_cell_coords(location="corner")[:4]
        located = unit_dataset.cell.rowcol(
            DataFrame({"x": corners[:, 0], "y": corners[:, 1]})
        )
        assert located[:, 1].tolist() == [0, 1, 2, 3], (
            f"corner columns must round-trip, got {located[:, 1].tolist()}"
        )
        assert located[:, 0].tolist() == [0, 0, 0, 0], (
            f"corner rows must all be row 0, got {located[:, 0].tolist()}"
        )

    def test_rotated_grid_round_trip(self, rotated_dataset):
        """Every cell centre on a rotated grid maps back to its own cell.

        Test scenario:
            The per-axis coordinate-array search cannot represent a sheared lattice and
            got 3 of 16 cells wrong; inverting the affine resolves all 16.
        """
        for row in range(4):
            for col in range(4):
                x, y = rotated_dataset.cell.xy(row, col)
                located = rotated_dataset.cell.rowcol(DataFrame({"x": [x], "y": [y]}))
                assert (int(located[0, 0]), int(located[0, 1])) == (row, col), (
                    f"rotated round-trip broke at {(row, col)}: got {located[0].tolist()}"
                )

    def test_agrees_with_rowcol_clip_on_boundaries_and_out_of_bounds(
        self, unit_dataset
    ):
        """`nearest_cell` is exactly `rowcol(..., clip=True)` over the whole plane."""
        xs = [1.0, 2.0, 0.5, -1.0, 9.0, 2.5]
        ys = [3.5, 2.0, 3.0, 5.0, -9.0, 1.5]
        rows, cols = unit_dataset.cell.rowcol(xs, ys, clip=True)
        located = unit_dataset.cell.rowcol(DataFrame({"x": xs, "y": ys}), clip=True)
        assert located[:, 0].tolist() == rows, (
            f"rows differ: {located[:, 0].tolist()} vs {rows}"
        )
        assert located[:, 1].tolist() == cols, (
            f"cols differ: {located[:, 1].tolist()} vs {cols}"
        )


class TestRowColPointTable:
    """`rowcol` accepts a point table and returns `(N, 2)` indices (#1693).

    This is the superset path: everything `nearest_cell` offered — GeoDataFrame /
    FeatureCollection / DataFrame input and the `(N, 2)` array container — reached
    through the one correct implementation.
    """

    def test_dataframe_returns_n_by_2(self, unit_dataset):
        """A DataFrame with x/y columns yields an `(N, 2)` index array."""
        located = unit_dataset.cell.rowcol(
            DataFrame({"x": [0.5, 2.5], "y": [3.5, 1.5]})
        )
        assert isinstance(located, np.ndarray), f"expected ndarray, got {type(located)}"
        assert located.shape == (2, 2), f"expected (2, 2), got {located.shape}"
        assert located.tolist() == [[0, 0], [2, 2]], (
            f"wrong indices: {located.tolist()}"
        )

    def test_geodataframe_geometry_is_accepted(self, unit_dataset):
        """A GeoDataFrame's POINT geometry is read directly — no x/y columns needed."""
        gdf = gpd.GeoDataFrame(geometry=[Point(0.5, 3.5), Point(2.5, 1.5)], crs=4326)
        assert unit_dataset.cell.rowcol(gdf).tolist() == [[0, 0], [2, 2]]

    def test_feature_collection_is_accepted(self, unit_dataset):
        """A FeatureCollection of points is accepted too."""
        gdf = gpd.GeoDataFrame(geometry=[Point(0.5, 3.5), Point(2.5, 1.5)], crs=4326)
        located = unit_dataset.cell.rowcol(FeatureCollection(gdf))
        assert located.tolist() == [[0, 0], [2, 2]]

    def test_table_honours_clip(self, unit_dataset):
        """The table path honours `clip` exactly as the coordinate path does."""
        table = DataFrame({"x": [-1.0, 9.0], "y": [5.0, -9.0]})
        assert unit_dataset.cell.rowcol(table).tolist() == [[-1, -1], [13, 9]], (
            "the default must stay honest on the table path"
        )
        assert unit_dataset.cell.rowcol(table, clip=True).tolist() == [[0, 0], [3, 3]]

    def test_table_matches_the_coordinate_path(self, unit_dataset):
        """The table path and the coordinate path agree element for element."""
        xs, ys = [1.0, 2.0, 0.5, -1.0, 9.0], [3.5, 2.0, 3.0, 5.0, -9.0]
        rows, cols = unit_dataset.cell.rowcol(xs, ys, clip=True)
        located = unit_dataset.cell.rowcol(DataFrame({"x": xs, "y": ys}), clip=True)
        assert located[:, 0].tolist() == rows, "row mismatch between the two paths"
        assert located[:, 1].tolist() == cols, "col mismatch between the two paths"

    def test_table_with_y_raises(self, unit_dataset):
        """Passing a table and `y` together is rejected rather than silently coerced."""
        table = DataFrame({"x": [0.5], "y": [3.5]})
        with pytest.raises(TypeError, match="only positional argument"):
            unit_dataset.cell.rowcol(table, [3.5])

    def test_missing_y_for_coordinates_raises(self, unit_dataset):
        """Omitting `y` for coordinate input is rejected with a pointed message."""
        with pytest.raises(TypeError, match="pass both"):
            unit_dataset.cell.rowcol(0.5)

    def test_unsupported_first_argument_names_the_accepted_types(self, unit_dataset):
        """An unsupported argument reports the accepted table types and what was given.

        Test scenario:
            A bare int is neither a coordinate pair nor a table; the message must name
            FeatureCollection / GeoDataFrame / DataFrame and the offending type rather
            than only asking for `y` (#1693 L1).
        """
        with pytest.raises(TypeError) as excinfo:
            unit_dataset.cell.rowcol(12345)
        message = str(excinfo.value)
        assert "GeoDataFrame" in message, f"accepted types not named: {message}"
        assert "<class 'int'>" in message, f"offending type not named: {message}"

    def test_empty_table_returns_an_empty_index_array(self):
        """An empty `DataFrame` yields a `(0, 2)` integer array, not a float or a scalar.

        Only the `DataFrame` form is pinned here. An empty `GeoDataFrame` /
        `FeatureCollection` currently raises out of `FeatureCollection.with_coordinates`
        instead, which predates this change (`nearest_cell` went through the same shared
        parser), so it is left to a follow-up rather than asserted as working.
        """
        dataset = Dataset.from_array(
            np.ones((4, 4), dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
        )
        located = dataset.cell.rowcol(DataFrame({"x": [], "y": []}))
        assert located.shape == (0, 2), f"expected (0, 2), got {located.shape}"
        assert located.dtype.kind == "i", (
            f"expected an integer dtype, got {located.dtype}"
        )

    @pytest.mark.parametrize(
        "geometry, name",
        [
            (Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]), "Polygon"),
            (MultiPoint([(0.5, 3.5), (1.5, 2.5)]), "MultiPoint"),
        ],
        ids=["polygon", "multipoint"],
    )
    def test_non_point_geometry_raises_a_clear_error(
        self, unit_dataset, geometry, name
    ):
        """Non-point geometry is rejected by name, not by a broadcast error (#1693 L4).

        Args:
            geometry: The unsupported geometry to pass.
            name: Its geometry-type name, which the message must report.

        Test scenario:
            A vertex sequence reaches the shared points parser as a ragged value and
            died with a bare "setting an array element with a sequence". `extract` grew
            a Point guard for exactly this; `rowcol` is the canonical table entry point
            now, so it carries one too.
        """
        gdf = gpd.GeoDataFrame(geometry=[geometry], crs=4326)
        with pytest.raises(ValueError, match="expects Point geometries"):
            unit_dataset.cell.rowcol(gdf)
        with pytest.raises(ValueError, match=name):
            unit_dataset.cell.rowcol(gdf)

    def test_dataframe_without_x_y_columns_raises(self, unit_dataset):
        """A DataFrame lacking x/y columns raises the shared parser's ValueError."""
        with pytest.raises(ValueError, match="must have 'x' and 'y' columns"):
            unit_dataset.cell.rowcol(DataFrame({"a": [1.0]}))

    def test_non_square_pixels_on_the_table_path(self, rect_dataset):
        """Rectangular pixels resolve identically through the table and coordinate paths."""
        x, y = rect_dataset.cell.xy(2, 1)
        located = rect_dataset.cell.rowcol(DataFrame({"x": [x], "y": [y]}))
        assert located.tolist() == [[2, 1]], f"table path wrong: {located.tolist()}"
        assert rect_dataset.cell.rowcol(x, y) == (2, 1), "coordinate path wrong"


class TestDeterminantAndPixelArea:
    """Tests the signed and unsigned pixel area the value object now exposes."""

    @pytest.mark.parametrize(
        "geotransform, determinant, area",
        [
            ((0.0, 2.0, 0.0, 4.0, 0.0, -3.0), -6.0, 6.0),
            ((0.0, 2.0, 0.0, 0.0, 0.0, 3.0), 6.0, 6.0),
            ((0.0, 1.0, 0.5, 4.0, 0.25, -1.0), -1.125, 1.125),
            ((0.0, 1.0, 1.0, 0.0, 1.0, 1.0), 0.0, 0.0),
        ],
        ids=["north-up", "south-up", "sheared", "singular"],
    )
    def test_the_determinant_is_the_signed_pixel_area(
        self, geotransform, determinant, area
    ):
        """Each grid orientation reports the area and the sign it should.

        Args:
            geotransform: The GDAL six-tuple under test.
            determinant: The signed area expected.
            area: Its magnitude.

        Test scenario:
            Issue #2006. `GeoTransform` exposed `cell_size` and `is_axis_aligned` and
            neither the determinant nor the pixel area, so two sites reached past it into
            the raw six-tuple to compute `gt[1]*gt[5] - gt[2]*gt[4]` themselves. The sign
            distinguishes north-up from south-up, the magnitude is what one pixel covers,
            and zero is the invertibility test -- which `is_axis_aligned` cannot answer: a
            sheared grid is invertible and an axis-aligned one can be singular.
        """
        transform = GeoTransform(*geotransform)
        assert transform.determinant == pytest.approx(determinant), (
            f"{geotransform} must have determinant {determinant}, got "
            f"{transform.determinant}"
        )
        assert transform.pixel_area == pytest.approx(area), (
            f"{geotransform} must cover {area} per pixel, got {transform.pixel_area}"
        )

    def test_a_sheared_cell_covers_more_than_its_edges_suggest(self):
        """`pixel_area` is exact on a sheared grid where `cell_size` is ambiguous.

        Test scenario:
            Issue #2006's reason for preferring the area over `cell_size` squared: on a
            sheared grid `cell_size` describes one edge and does not determine the area,
            while the determinant does.
        """
        sheared = GeoTransform(0.0, 1.0, 0.5, 4.0, 0.25, -1.0)
        assert sheared.pixel_area == pytest.approx(1.125), (
            f"the sheared cell covers 1.125, got {sheared.pixel_area}"
        )
        assert not sheared.is_axis_aligned, "the fixture must actually be sheared"
        assert sheared.determinant != 0.0, "a sheared grid is still invertible"
