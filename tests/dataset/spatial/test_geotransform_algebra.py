"""`GeoTransform` array algebra, and the two `RasterBase` methods built on it.

`RasterBase.xy` and `RasterBase.rowcol` each carried their own copy of the
forward and inverse affine, spelled out term by term against `self.transform`.
The same arithmetic now lives on `GeoTransform` itself as `apply` and `invert`,
so the two methods keep only their scalar detection and container packing.

The rotated cases matter most: a term-by-term copy is exactly where a rotation
term gets dropped, and these assert the two directions round-trip on a skewed
grid.
"""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from osgeo import gdal, osr
from pyproj import Transformer

from pyramids.base._grid import grid_size
from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset.abstract_dataset import RasterBase
from pyramids.dataset.engines.cog import _COG
from pyramids.dataset.merge import _restrict_grid
from pyramids.dataset.ops.rasterize import _snap_extent_to_template
from pyramids.dataset.transform import GeoTransform
from pyramids.dataset.window import Window
from pyramids.feature import FeatureCollection
from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.core

AFFINES = {
    "north_up": (0.0, 1.0, 0.0, 4.0, 0.0, -1.0),
    "south_up": (0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    "non_square": (0.0, 2.0, 0.0, 4.0, 0.0, -0.5),
    "rotated": (0.0, 1.0, 0.5, 4.0, 0.25, -1.0),
}


class TestApplyAndInvert:
    """The two directions agree with the scalar operators and each other."""

    @pytest.mark.parametrize("name", list(AFFINES), ids=list(AFFINES))
    def test_apply_matches_the_scalar_operator(self, name: str):
        """`apply` is the array form of `transform * (col, row)`."""
        transform = GeoTransform(*AFFINES[name])

        xs, ys = transform.apply([2], [3])
        mapped = (float(xs[0]), float(ys[0]))

        assert mapped == transform * (2, 3), (
            f"{name}: apply disagreed with the scalar operator"
        )

    def test_scalar_operator_independent_literals(self):
        """`transform * (col, row)` against hand-computed values (independent of `apply`).

        `__mul__` delegates to `apply`; this pins the rotated affine result directly so the
        delegation + scalarisation cannot drift together unnoticed. For the rotated affine
        (0, 1, 0.5, 4, 0.25, -1): x = 0 + 2*1 + 3*0.5, y = 4 + 2*0.25 + 3*(-1).
        """
        transform = GeoTransform(*AFFINES["rotated"])
        assert transform * (2, 3) == (3.5, 1.5)

    @pytest.mark.parametrize("name", list(AFFINES), ids=list(AFFINES))
    def test_invert_round_trips_apply(self, name: str):
        """Inverting a mapped pixel returns the pixel, rotation included."""
        transform = GeoTransform(*AFFINES[name])
        xs, ys = transform.apply([1, 2, 3], [4, 5, 6])

        cols, rows = transform.invert(xs, ys)

        np.testing.assert_allclose(cols, [1, 2, 3], atol=1e-9)
        np.testing.assert_allclose(rows, [4, 5, 6], atol=1e-9)

    def test_center_offsets_by_half_a_cell(self):
        """`center=True` returns cell centres rather than corners."""
        transform = GeoTransform(0.0, 2.0, 0.0, 4.0, 0.0, -2.0)

        corner = transform.apply([0], [0])
        centre = transform.apply([0], [0], center=True)

        assert float(centre[0][0]) - float(corner[0][0]) == 1.0
        assert float(centre[1][0]) - float(corner[1][0]) == -1.0

    def test_apply_does_not_consume_its_input(self):
        """A generator-friendly caller can pass the same sequence twice."""
        transform = GeoTransform(*AFFINES["rotated"])
        cols = [0, 1, 2]

        first = transform.apply(cols, cols)
        second = transform.apply(cols, cols)

        np.testing.assert_array_equal(first[0], second[0])


class TestIsAxisAligned:
    """The rotation predicate."""

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("north_up", True),
            ("south_up", True),
            ("non_square", True),
            ("rotated", False),
        ],
    )
    def test_detects_rotation(self, name: str, expected: bool):
        """Only a grid with a shear term is not axis-aligned."""
        assert GeoTransform(*AFFINES[name]).is_axis_aligned is expected


class TestRasterBaseCompanions:
    """`xy` and `rowcol` keep their contracts on top of the shared algebra."""

    @pytest.mark.parametrize("name", list(AFFINES), ids=list(AFFINES))
    def test_xy_and_rowcol_round_trip(self, name: str):
        """A pixel mapped out and back returns itself, on every grid shape."""
        dataset = Dataset.from_array(
            np.ones((4, 4), dtype="float32"),
            geo_ref=GeoReference(geo=AFFINES[name], epsg=4326),
        )

        x, y = dataset.cell.xy(2, 1, center=True)
        row, col = dataset.cell.rowcol(x, y)

        assert (row, col) == (2, 1)

    def test_scalar_input_returns_scalars(self):
        """Scalar in, scalar out -- the contract the packing preserves."""
        dataset = Dataset.from_array(
            np.ones((4, 4), dtype="float32"),
            geo_ref=GeoReference(geo=AFFINES["north_up"], epsg=4326),
        )

        x, y = dataset.cell.xy(1, 1)

        assert isinstance(x, float)
        assert isinstance(y, float)

    def test_sequence_input_returns_lists(self):
        """Sequence in, list out -- symmetric with `rowcol`."""
        dataset = Dataset.from_array(
            np.ones((4, 4), dtype="float32"),
            geo_ref=GeoReference(geo=AFFINES["north_up"], epsg=4326),
        )

        xs, ys = dataset.cell.xy([0, 1], [0, 1])

        assert isinstance(xs, list)
        assert len(xs) == 2


class TestCoordinateAxes:
    """`x_axis` / `y_axis` build cell-centre coordinates on the signed step."""

    def test_x_axis_starts_half_a_cell_in(self):
        """Centres, not corners."""
        transform = GeoTransform(0.0, 1.0, 0.0, 4.0, 0.0, -1.0)

        assert transform.x_axis(4).tolist() == [0.5, 1.5, 2.5, 3.5]

    def test_y_axis_descends_on_a_north_up_grid(self):
        """A negative pixel height walks down from the top edge."""
        transform = GeoTransform(0.0, 1.0, 0.0, 4.0, 0.0, -1.0)

        assert transform.y_axis(4).tolist() == [3.5, 2.5, 1.5, 0.5]

    def test_y_axis_ascends_on_a_south_up_grid(self):
        """The sign of the step is honoured, not its magnitude."""
        transform = GeoTransform(0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

        assert transform.y_axis(3).tolist() == [0.5, 1.5, 2.5]

    def test_a_mirrored_x_axis_descends(self):
        """A negative pixel width walks left from the origin."""
        transform = GeoTransform(10.0, -2.0, 0.0, 0.0, 0.0, -1.0)

        assert transform.x_axis(3).tolist() == [9.0, 7.0, 5.0]

    def test_zero_length_axes_are_empty(self):
        """A zero count returns an empty array rather than raising."""
        transform = GeoTransform(0.0, 1.0, 0.0, 4.0, 0.0, -1.0)

        assert transform.x_axis(0).tolist() == []
        assert transform.y_axis(0).tolist() == []


class TestAxisSign:
    """`GeoTransform.x_axis` / `y_axis` honour the sign of the step."""

    def test_x_axis_ascends_for_a_positive_pixel_width(self):
        """A positive pixel width walks east from the origin."""
        result = GeoTransform(0.0, 2.0, 0.0, 0.0, 0.0, 0.0).x_axis(3)

        np.testing.assert_allclose(result, [1.0, 3.0, 5.0])

    def test_y_axis_ascends_for_a_positive_pixel_height(self):
        """A positive pixel height (south-up geotransform[5]) ascends."""
        result = GeoTransform(0.0, 0.0, 0.0, 10.0, 0.0, 2.0).y_axis(3)

        np.testing.assert_allclose(result, [11.0, 13.0, 15.0])

    def test_y_axis_descends_for_a_negative_pixel_height(self):
        """A negative pixel height (north-up geotransform[5]) descends."""
        result = GeoTransform(0.0, 0.0, 0.0, 10.0, 0.0, -2.0).y_axis(3)

        np.testing.assert_allclose(result, [9.0, 7.0, 5.0])

    def test_the_axes_match_the_closed_form(self):
        """Both axes equal the closed form `origin + (i + 0.5) * step`, element for element.

        The reference evaluates that same closed form in a Python loop for a large
        count off a big origin with a fractional step, where float rounding would
        surface; the vectorised `x_axis` / `y_axis` must match it within
        representation noise (`atol`), not a different formula. A positive step
        ascends on both axes.
        """
        pivot, step, count = 1234567.75, 0.125, 97
        expected = np.array([pivot + i * step + step / 2 for i in range(count)])

        np.testing.assert_allclose(
            GeoTransform(pivot, step, 0.0, 0.0, 0.0, 0.0).x_axis(count),
            expected,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            GeoTransform(0.0, 0.0, 0.0, pivot, 0.0, step).y_axis(count),
            expected,
            atol=1e-6,
        )


class TestExtentDerivationHasOneHome:
    """Tests that the raster-level extent agrees with the value object's own."""

    @pytest.mark.parametrize(
        "geotransform",
        [
            (0.0, 1.0, 0.0, 10.0, 0.0, -1.0),
            (0.0, 1.0, 0.3, 10.0, 0.3, -1.0),
            (500000.0, 10.0, 3.0, 4500000.0, 2.0, -10.0),
        ],
        ids=["axis-aligned", "sheared", "sheared-utm"],
    )
    def test_own_extent_agrees_with_the_shared_home(self, geotransform):
        """`Dataset._own_extent` returns what `GeoTransform.extent` returns.

        Args:
            geotransform: The GDAL six-tuple to build the raster on.

        Test scenario:
            Issue #2007. `_own_extent` was a second implementation of a projection
            `GeoTransform.extent` owns, and it had already had to learn the four-corner
            rotation rule separately -- the thing one home exists to prevent. Both are
            exercised here on a sheared grid, where two diagonal corners do not bound the
            other two, so a regression to two-corner arithmetic shows up as an extent
            that is 23% short per axis.
        """
        raster = gdal.GetDriverByName("MEM").Create("", 10, 10, 1, gdal.GDT_Float32)
        raster.SetGeoTransform(geotransform)
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(3857)
        raster.SetProjection(srs.ExportToWkt())
        dataset = Dataset(raster)
        expected = GeoTransform(*geotransform).extent(10, 10)
        assert dataset._own_extent() == pytest.approx(expected), (
            f"the site and the home must agree on {geotransform}: home says {expected}, "
            f"site says {dataset._own_extent()}"
        )

    def test_the_identity_default_still_says_nothing(self):
        """GDAL's identity transform keeps yielding `None`, not pixel indices.

        Test scenario:
            Issue #2007's `None`-semantics hazard. `GeoTransform.extent` has no such
            sentinel, so the identity-default check has to stay at the call site -- and
            `dataset.py` depends on it: `if crs and not within_lonlat_range(
            self._own_extent())` would otherwise veto a perfectly good CRS using pixel
            indices as if they were degrees.
        """
        raster = gdal.GetDriverByName("MEM").Create("", 4, 4, 1, gdal.GDT_Float32)
        assert Dataset(raster)._own_extent() is None, (
            "a raster with GDAL's identity geotransform must report no extent"
        )


class TestGridSizeHasOneHome:
    """Tests that every extent+resolution consumer inherits `grid_size`'s guards."""

    @pytest.mark.parametrize(
        "resolution",
        [-10.0, 0.0, float("nan"), float("inf")],
        ids=["negative", "zero", "nan", "inf"],
    )
    def test_a_degenerate_resolution_is_refused_by_name(self, resolution):
        """`grid_size` refuses each degenerate resolution rather than sizing a grid.

        Args:
            resolution: The degenerate resolution to size with.

        Test scenario:
            Issue #2008. The home owns the rounding policy, the `max_px` ceiling and
            these guards; an inline `int(span / res)` accepts all four and produces a
            plausible, wrong grid. Re-enumerated against HEAD, every genuine
            extent+resolution site already routes here, so this pins the guards the
            adoption buys rather than converting anything.
        """
        with pytest.raises(ValueError, match="resolution"):
            grid_size(1000.0, 1000.0, (resolution, resolution), max_px=None)

    def test_max_px_has_no_default_so_each_caller_states_its_ceiling(self):
        """`grid_size` cannot be called without naming a ceiling.

        Test scenario:
            Issue #2008 asks that callers pass `max_px` explicitly rather than letting it
            default, because the ceiling is a per-site policy -- `base/_coverage.py` and
            `dataset/_wms.py` deliberately disagree about it. The signature already
            enforces that: `max_px` is keyword-only with no default, so a bypass cannot
            be written by forgetting it.
        """
        with pytest.raises(TypeError):
            grid_size(10.0, 10.0, (1.0, 1.0))


class TestSubWindowTransformKeepsTheSkew:
    """Tests the window-to-geotransform derivation on a rotated grid."""

    @pytest.mark.parametrize(
        "geotransform, offsets, expected",
        [
            ((0.0, 1.0, 0.0, 10.0, 0.0, -1.0), (2, 3), (2.0, 1.0, 0.0, 7.0, 0.0, -1.0)),
            ((0.0, 1.0, 0.3, 10.0, 0.3, -1.0), (2, 3), (2.9, 1.0, 0.3, 7.6, 0.3, -1.0)),
            (
                (500000.0, 10.0, 3.0, 4500000.0, 2.0, -10.0),
                (4, 5),
                (500055.0, 10.0, 3.0, 4499958.0, 2.0, -10.0),
            ),
        ],
        ids=["axis-aligned", "sheared", "sheared-utm"],
    )
    def test_only_the_origin_moves(self, geotransform, offsets, expected):
        """A sub-window keeps all four cell terms and re-origins on its own corner.

        Args:
            geotransform: The parent grid's six-tuple.
            offsets: The window's `(col_off, row_off)`.
            expected: The six-tuple the window must carry.

        Test scenario:
            Issue #2009. `merge._restrict_grid` built this by hand and wrote literal
            zeros into gt[2] and gt[4], which converts a rotated grid into an
            axis-aligned one of the same cell size and mis-georeferences every pixel but
            the origin. Both skew terms must survive, and each contributes to the new
            origin on the axis it shears -- which is the part a hand-rolled copy gets
            wrong even when it remembers to carry them.
        """
        moved = GeoTransform(*geotransform).translated(*offsets)
        assert tuple(moved) == pytest.approx(expected), (
            f"{geotransform} windowed at {offsets} must give {expected}, got "
            f"{tuple(moved)}"
        )
        assert moved.row_rotation == geotransform[2], "the row skew must survive"
        assert moved.column_rotation == geotransform[4], "the column skew must survive"

    def test_every_sub_window_site_agrees_on_a_rotated_grid(self):
        """The sites that place a window inside a grid all give the same six numbers.

        Test scenario:
            Issue #2009 asks for the derivation to live in one place. Each caller is run on
            the same rotated grid and the same offset. The netCDF one shifted the origin by
            whole cells only and ignored both rotation terms.
        """
        rotated = (0.0, 1.0, 0.3, 10.0, 0.3, -1.0)
        expected = (2.9, 1.0, 0.3, 7.6, 0.3, -1.0)
        cells = np.zeros((10, 10), dtype="float32")
        cells[3:7, 2:6] = 1.0
        dataset = Dataset.from_array(
            cells, geo_ref=GeoReference(geo=rotated, epsg=3857)
        )
        kept = dataset.analysis.where(cells > 0, drop=True)
        variable = NetCDF.from_array(
            cells, geo_ref=GeoReference(geo=rotated, epsg=3857), variable_name="v"
        ).get_variable("v")
        # A variable's own grid is built from 1-D axes, so the rotation is put on it here.
        variable._geotransform = rotated
        stamped = gdal.GetDriverByName("MEM").Create("", 4, 4, 1, gdal.GDT_Float32)
        variable._stamp_window_georeference(stamped, 2, 3)
        placed = {
            "Window.transform": Window(2, 3, 4, 4).transform(rotated),
            "where(drop=True)": tuple(kept.geotransform),
            "read_part": _COG._output_geotransform(rotated, 2, 3, 4, 4, 4, 4),
            "netCDF window": stamped.GetGeoTransform(),
        }
        for site, geotransform in placed.items():
            assert geotransform == pytest.approx(expected), site

    def test_the_merge_window_is_placed_the_same_way(self):
        """`_restrict_grid` clips a rotated grid through the same derivation (#2009)."""
        rotated = (0.0, 1.0, 0.3, 10.0, 0.3, -1.0)
        clipped, cols, rows = _restrict_grid(
            geotransform=rotated,
            x_size=10,
            y_size=10,
            projection="EPSG:3857",
            bbox=(4.0, 6.0, 6.0, 8.0),
            bbox_crs=None,
        )
        col, row = (
            int(round(v[0]))
            for v in GeoTransform(*rotated).invert(clipped[0], clipped[3])
        )
        assert clipped == Window(col, row, cols, rows).transform(rotated)


class TestOneSnapTolerance:
    """Every place that snaps an edge to a grid line agrees on when it is on the line (#2010)."""

    SIZE = 400

    @staticmethod
    def _columns_and_rows(dataset, box):
        """The size each of the four selects for `box`, by name."""
        west, south, east, north = box
        window = np.squeeze(dataset.io.read_array(bbox=list(box)))
        cropped = dataset.spatial.crop(bbox=box)
        geotransform = tuple(dataset.geotransform)
        merged = _restrict_grid(
            geotransform, dataset.columns, dataset.rows, dataset.crs, box, None
        )
        square = FeatureCollection(
            {"v": [1]},
            geometry=[shapely.box(west, south, east, north)],
            crs=dataset.epsg,
        )
        _, _, rows, columns, _ = _snap_extent_to_template(square, dataset)
        return {
            "read_array": window.shape[::-1],
            "crop": (cropped.columns, cropped.rows),
            "merge": merged[1:],
            "rasterize": (columns, rows),
        }

    def _dataset(self, cell):
        """A UTM raster of `cell` metre cells."""
        return Dataset.from_array(
            np.zeros((self.SIZE, self.SIZE), dtype="uint8"),
            geo_ref=GeoReference(
                geo=(500000.0, cell, 0.0, 5400000.0, 0.0, -cell), epsg=32633
            ),
        )

    @pytest.mark.parametrize("cell", [0.1, 0.5, 1.0, 10.0])
    def test_a_box_on_the_grid_survives_a_round_trip(self, cell):
        """Corners sent to EPSG:4326 and back still select the cells they came from."""
        dataset = self._dataset(cell)
        there = Transformer.from_crs(32633, 4326, always_xy=True)
        back = Transformer.from_crs(4326, 32633, always_xy=True)
        for start in range(3, 370, 30):
            xs = 500000.0 + cell * np.array([start, start + 20])
            ys = 5400000.0 - cell * np.array([start, start + 20])
            (west, east), (north, south) = back.transform(*there.transform(xs, ys))
            sizes = self._columns_and_rows(dataset, (west, south, east, north))
            assert set(sizes.values()) == {(20, 20)}, (start, sizes)

    def test_a_real_overlap_still_selects_the_next_cell(self):
        """A hundred-thousandth of a cell past the line is a real overlap for all four."""
        dataset = self._dataset(1.0)
        box = (500010.0, 5399970.0, 500030.00001, 5399990.0)
        assert set(self._columns_and_rows(dataset, box).values()) == {(21, 20)}
