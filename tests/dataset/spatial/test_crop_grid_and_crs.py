"""The grid and the CRS that a crop gives back.

`crop(touch=False)` keeps the whole cells inside the bounding box of the polygon, whichever row a
file stores first, and refuses a polygon that holds none (#2157, #2158). A raster without a CRS
has none after a crop either (#2156).
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box

from pyramids.dataset import Dataset, DatasetCollection, GeoReference
from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.core

VALUES = np.arange(1.0, 145.0).reshape(12, 12)


def _raster(height=1.0, south_up=False, epsg=4326, values=VALUES):
    """`values`, given north row first, on cells of `1 x height` with a corner at `(0, 0)`."""
    grid = (0.0, 1.0, 0.0, 12 * height, 0.0, -height)
    if south_up:
        grid, values = (0.0, 1.0, 0.0, 0.0, 0.0, height), values[::-1]
    reference = GeoReference(geo=grid, epsg=epsg)
    return Dataset.from_array(values, geo_ref=reference, no_data_value=-9999.0)


def _mask(*shapes, crs=4326):
    """The shapes as a mask."""
    return gpd.GeoDataFrame(geometry=list(shapes), crs=crs)


class TestWholeCells:
    """`crop(touch=False)` on a raster of either direction."""

    @pytest.mark.parametrize("south_up", [False, True], ids=["north-up", "south-up"])
    @pytest.mark.parametrize(
        "height, bounds, shape, grid",
        [
            (1.0, (1.2, 1.2, 6.8, 5.8), (1, 3, 4), (2, 1, 0, 5, 0, -1)),
            (0.5, (1.2, 0.6, 6.8, 3.4), (1, 4, 4), (2, 1, 0, 3, 0, -0.5)),
        ],
        ids=["1 x 1", "1 x 0.5"],
    )
    def test_the_grid_and_the_cells(self, south_up, height, bounds, shape, grid):
        """On a south-up raster the rows were not cut, or the cells came back in another size."""
        raster = _raster(height, south_up)
        crops = [
            raster.spatial.crop(_mask(box(*bounds)), touch=False),
            raster.spatial.crop(bbox=bounds, touch=False),
        ]
        top = round(12 - grid[3] / height)
        for cropped in crops:
            assert cropped.shape == shape
            assert cropped.geotransform == pytest.approx(grid)
            expected = VALUES[top : top + shape[1], 2:6]
            np.testing.assert_array_equal(cropped.io.read_array(), expected)

    def test_random_polygons_keep_the_cells_of_the_north_up_raster(self):
        """Every polygon gives one answer, or one error, for both directions."""
        random = np.random.default_rng(0)
        north, south = _raster(0.5), _raster(0.5, south_up=True)
        found = []
        for _ in range(60):
            points = random.uniform([1, 0.5], [7, 3]) + random.uniform(0, 3, (5, 2))
            mask = _mask(Polygon(points).convex_hull)
            answers = []
            for raster in (north, south):
                try:
                    cropped = raster.spatial.crop(mask, touch=False)
                    cells = cropped.io.read_array().tolist()
                    answers.append((np.round(cropped.geotransform, 9).tolist(), cells))
                except ValueError as error:
                    answers.append(str(error))
            assert answers[0] == answers[1]
            found.append(isinstance(answers[0], str))
        assert 0 < sum(found) < 60

    def test_a_mask_in_another_crs(self):
        """It is brought into the CRS of the raster before the cells are chosen."""
        mask = _mask(box(1.2, 1.2, 6.8, 5.8)).to_crs(3857)
        cropped = _raster(south_up=True).spatial.crop(mask, touch=False)
        assert cropped.geotransform == pytest.approx((2, 1, 0, 5, 0, -1))
        assert cropped.shape == (1, 3, 4)

    def test_a_mask_that_reaches_beyond_the_raster(self):
        """The box of the mask decides, so the part outside is filled, in both directions."""
        mask = _mask(box(-2.5, 8.5, 3.5, 14.5))
        for south_up in (False, True):
            cropped = _raster(south_up=south_up).spatial.crop(mask, touch=False)
            assert cropped.geotransform == pytest.approx((-2, 1, 0, 14, 0, -1))
            cells = cropped.io.read_array(masked=True)
            assert cells.shape == (5, 5)
            np.testing.assert_array_equal(cells.compressed(), VALUES[:3, :3].ravel())

    def test_a_grid_that_runs_from_east_to_west(self):
        """The columns can run the other way as well."""
        reference = GeoReference(geo=(12.0, -1.0, 0.0, 12.0, 0.0, -1.0), epsg=4326)
        raster = Dataset.from_array(VALUES[:, ::-1], geo_ref=reference)
        cropped = raster.spatial.crop(_mask(box(1.2, 1.2, 6.8, 5.8)), touch=False)
        assert cropped.geotransform == pytest.approx((2, 1, 0, 5, 0, -1))
        np.testing.assert_array_equal(cropped.io.read_array(), VALUES[7:10, 2:6])

    def test_a_rotated_grid_is_left_to_gdal(self):
        """Its cells do not run along the box, so GDAL puts the crop on a north-up grid."""
        reference = GeoReference(geo=(0.0, 0.8, 0.6, 12.0, 0.6, -0.8), epsg=4326)
        raster = Dataset.from_array(VALUES, geo_ref=reference, no_data_value=-9999.0)
        area = box(4.2, 8.2, 8.8, 12.8)
        cropped = raster.spatial.crop(_mask(area), touch=False)
        west, south, east, north = cropped.total_bounds
        assert (west, north) == pytest.approx((4.2, 12.8), abs=1.1)
        assert (east, south) == pytest.approx((8.8, 8.2), abs=1.1)
        assert cropped.geotransform[1] > 0 > cropped.geotransform[5]
        assert set(cropped.io.read_array().ravel()) <= set(VALUES.ravel()) | {-9999.0}

    @pytest.mark.parametrize("bounds", [(5.1, 10.1, 5.3, 10.3), (5.1, 8, 5.3, 12)])
    def test_a_rotated_grid_gives_no_broken_cells(self, bounds):
        """GDAL turns the cells round, or makes them empty, when none fits in the box."""
        reference = GeoReference(geo=(0.0, 0.8, 0.6, 12.0, 0.6, -0.8), epsg=4326)
        raster = Dataset.from_array(VALUES, geo_ref=reference, no_data_value=-9999.0)
        mask = _mask(box(*bounds))
        with pytest.raises(ValueError, match="no whole cell"):
            raster.spatial.crop(mask, touch=False)

    @pytest.mark.parametrize("line", [[(2, 1), (2, 5)], [(1, 2), (5, 2)]])
    def test_a_line_is_refused_by_gdal(self, line):
        """It has no area, which is another mistake than a polygon that is too small."""
        raster, mask = _raster(), _mask(LineString(line))
        with pytest.raises(RuntimeError, match="Cutline"):
            raster.spatial.crop(mask, touch=False)

    @pytest.mark.parametrize("slack, columns", [(9e-4, 3), (1.1e-3, 1)])
    def test_an_edge_just_inside_a_grid_line_is_on_it(self, slack, columns):
        """A thousandth of a cell is let pass, as GDAL does."""
        shape = box(1 + slack, 1 + slack, 4 - slack, 4 - slack)
        cropped = _raster().spatial.crop(_mask(shape), touch=False)
        assert cropped.shape == (1, columns, columns)


class TestNoWholeCell:
    """`crop(touch=False)` with a polygon that holds no whole cell."""

    @pytest.mark.parametrize("south_up", [False, True], ids=["north-up", "south-up"])
    @pytest.mark.parametrize(
        "bounds",
        [(2.2, 2.2, 2.8, 2.8), (2.6, 2.6, 3.4, 3.4), (2.2, 1.2, 2.8, 5.8)],
        ids=["inside one cell", "across a corner", "narrow in x"],
    )
    def test_it_is_refused(self, bounds, south_up):
        """The cells came back with a size of zero or below."""
        raster = _raster(south_up=south_up)
        store = NetCDF.from_array(
            VALUES,
            geo_ref=GeoReference(geo=raster.geotransform, epsg=4326),
            variable_name="t",
        )
        for crop in (raster.spatial.crop, store.get_variable("t").crop, store.crop):
            for area in ({"mask": _mask(box(*bounds))}, {"bbox": bounds}):
                with pytest.raises(ValueError, match="no whole cell"):
                    crop(**area, touch=False)

    @pytest.mark.parametrize("bounds", [(179.5, -10, -170, 10), (170, -10, -179.5, 10)])
    def test_one_half_of_a_box_over_the_seam_may_hold_none(self, bounds):
        """The box holds 20 x 10 whole cells, all on one side of the 180 degree meridian."""
        values = np.arange(180 * 360.0).reshape(180, 360)
        reference = GeoReference(geo=(-180.0, 1.0, 0.0, 90.0, 0.0, -1.0), epsg=4326)
        raster = Dataset.from_array(values, geo_ref=reference)
        store = NetCDF.from_array(values, geo_ref=reference, variable_name="t")
        west = -180 if bounds[0] > 179 else 170
        for crop in (raster.spatial.crop, store.get_variable("t").crop):
            cropped = crop(bbox=bounds, touch=False)
            assert cropped.shape == (1, 20, 10)
            assert cropped.total_bounds.tolist() == [west, -10, west + 10, 10]
            with pytest.raises(ValueError, match="no whole cell"):
                crop(bbox=(179.5, -10, -179.5, 10), touch=False)

    def test_one_whole_cell_is_enough(self):
        """The smallest crop that is left."""
        cropped = _raster().spatial.crop(_mask(box(1.8, 1.8, 3.2, 3.2)), touch=False)
        assert cropped.shape == (1, 1, 1)
        assert cropped.geotransform == pytest.approx((2, 1, 0, 3, 0, -1))


class TestMaskWithoutCRS:
    """A mask without a CRS is in the CRS of the raster, as a `bbox` without `epsg` is (#2177)."""

    METRES = (500000.0, 1000.0, 0.0, 4000000.0, 0.0, -1000.0)
    AREA = box(501000, 3996000, 504000, 3999000)

    @staticmethod
    def _utm(grid=METRES):
        """Six by six cells in EPSG:32636."""
        reference = GeoReference(geo=grid, epsg=32636)
        values = np.arange(1.0, 37.0).reshape(6, 6)
        return Dataset.from_array(values, geo_ref=reference, no_data_value=-9999.0)

    @pytest.mark.parametrize("touch", [True, False])
    def test_it_gives_the_cells_of_the_same_mask_with_the_crs(self, touch):
        """GDAL took the metres for degrees, and stopped at an invalid latitude."""
        raster = self._utm()
        expected = raster.spatial.crop(_mask(self.AREA, crs=32636), touch=touch)
        found = raster.spatial.crop(_mask(self.AREA, crs=None), touch=touch)
        assert found.geotransform == expected.geotransform
        np.testing.assert_array_equal(found.io.read_array(), expected.io.read_array())
        assert found.shape == (1, 3, 3)
        assert found.epsg == 32636

    @pytest.mark.parametrize("touch", [True, False])
    def test_coordinates_that_could_be_degrees(self, touch):
        """Small numbers are valid degrees, so the crop looked elsewhere and found nothing."""
        raster = self._utm((0.0, 10.0, 0.0, 60.0, 0.0, -10.0))
        cropped = raster.spatial.crop(_mask(box(10, 10, 40, 40), crs=None), touch=touch)
        assert cropped.io.read_array().tolist() == [
            [14, 15, 16],
            [20, 21, 22],
            [26, 27, 28],
        ]

    @pytest.mark.parametrize("touch", [True, False])
    def test_a_table(self, touch):
        """`to_geodataframe` reads its mask the same way."""
        table = self._utm().vector.to_geodataframe(
            mask=_mask(self.AREA, crs=None), touch=touch
        )
        assert sorted(table.iloc[:, 0]) == [8, 9, 10, 14, 15, 16, 20, 21, 22]

    def test_a_netcdf_variable_and_store(self):
        """Both crop with the same code."""
        reference = GeoReference(geo=self.METRES, epsg=32636)
        values = np.arange(1.0, 37.0).reshape(6, 6)
        store = NetCDF.from_array(values, geo_ref=reference, variable_name="t")
        mask = _mask(self.AREA, crs=None)
        assert store.get_variable("t").crop(mask).shape == (1, 3, 3)
        assert store.crop(mask).get_variable("t").shape == (1, 3, 3)

    @pytest.mark.parametrize("touch", [True, False])
    def test_degrees_without_a_crs_find_no_cell_and_the_error_says_why(self, touch):
        """They worked by GDAL's guess. The error names the CRS that was used."""
        in_degrees = _mask(self.AREA, crs=32636).to_crs(4326)
        assert self._utm().spatial.crop(in_degrees, touch=touch).shape == (1, 3, 3)
        unlabelled = in_degrees.set_crs(None, allow_override=True)
        with pytest.raises(ValueError, match="no valid pixels.*The mask has no CRS"):
            self._utm().spatial.crop(unlabelled, touch=touch)

    def test_a_mask_with_a_crs_gets_no_such_hint(self):
        """The hint is for a CRS that was not given."""
        elsewhere = _mask(box(1, 1, 2, 2), crs=32636)
        with pytest.raises(ValueError) as refusal:
            self._utm().spatial.crop(elsewhere)
        assert "no valid pixels" in str(refusal.value)
        assert "has no CRS" not in str(refusal.value)


class TestWithoutCRS:
    """A crop of data that has no CRS."""

    AREA = (1.2, 1.2, 6.8, 5.8)

    @pytest.mark.parametrize("touch", [True, False])
    @pytest.mark.parametrize(
        "epsg, mask_crs", [(None, None), (None, 32636), (32636, 32636)]
    )
    def test_a_polygon(self, epsg, mask_crs, touch):
        """The result was labelled EPSG:4326, and `touch=False` failed in GDAL."""
        raster = _raster(epsg=epsg)
        cropped = raster.spatial.crop(_mask(box(*self.AREA), crs=mask_crs), touch=touch)
        assert cropped.epsg == epsg
        assert bool(cropped.crs) is (epsg is not None)
        assert cropped.shape == ((1, 5, 6) if touch else (1, 3, 4))

    @pytest.mark.parametrize("epsg", [None, 32636])
    def test_a_box_and_a_raster(self, epsg):
        """The other two kinds of mask."""
        raster = _raster(epsg=epsg)
        for cropped in (
            raster.spatial.crop(bbox=self.AREA, epsg=32636),
            raster.spatial.crop(raster),
        ):
            assert cropped.epsg == epsg
            assert bool(cropped.crs) is (epsg is not None)

    @pytest.mark.parametrize("epsg", [None, 32636])
    def test_a_netcdf_store_and_a_collection(self, epsg):
        """Both crop their variables, or files, one by one."""
        mask = _mask(box(*self.AREA), crs=32636)
        reference = GeoReference(geo=(0.0, 1.0, 0.0, 12.0, 0.0, -1.0), epsg=epsg)
        store = NetCDF.from_array(VALUES, geo_ref=reference, variable_name="t")
        assert store.get_variable("t").crop(mask).epsg == epsg
        assert store.crop(mask).epsg == epsg
        collection = DatasetCollection.from_dataset(_raster(epsg=epsg), 2)
        collection.values = np.stack([VALUES, VALUES])
        assert collection.crop(mask).base.epsg == epsg
