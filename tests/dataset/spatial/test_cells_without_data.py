"""The cells that a crop or a reprojection leaves without data.

They have to hold something, and GDAL writes `0`, which reads as a measurement. `to_crs`, `align`
and `crop` with a polygon write a value that the band does not use, and declare it (#2171). A band
that uses every such value gets a mask instead. A crop of 64-bit whole numbers keeps the no-data
value that it declares (#2174).
"""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pytest
from osgeo import gdal
from shapely.geometry import Polygon, box

from pyramids.dataset import Dataset, DatasetCollection, GeoReference
from pyramids.dataset._mask import give_mask
from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.core

EUROPE = (-20.0, 2.0, 0.0, 70.0, 0.0, -2.0)
LARGER = (-30.0, 2.0, 0.0, 80.0, 0.0, -2.0)
FILLS = {"int16": -9999, "uint8": 255, "int64": -9999, "float32": np.nan}


def _sevens(dtype="int16", no_data=None, bands=1):
    """Twenty by twenty cells of two degrees over Europe that all hold 7."""
    shape = (20, 20) if bands == 1 else (bands, 20, 20)
    reference = GeoReference(geo=EUROPE, epsg=4326)
    return Dataset.from_array(
        np.full(shape, 7, dtype), geo_ref=reference, no_data_value=no_data
    )


def _every_byte(bands=1):
    """A byte raster of 32 by 32 cells that holds each of the 256 values four times."""
    values = np.arange(256, dtype="uint8").reshape(16, 16).repeat(2, 0).repeat(2, 1)
    if bands > 1:
        values = np.stack([values] * bands)
    reference = GeoReference(geo=EUROPE, epsg=4326)
    return Dataset.from_array(values, geo_ref=reference, no_data_value=None)


def _counts(raster):
    """How many cells hold `0`, how many a masked read leaves out, and how many hold 7."""
    values = np.asarray(raster.io.read_array())
    masked = np.ma.getmaskarray(np.ma.asarray(raster.io.read_array(masked=True)))
    return int((values == 0).sum()), int(masked.sum()), int((values == 7).sum())


def _same(found, expected):
    """Whether two no-data values are the same, `NaN` included."""
    return (found == expected) or (found != found and expected != expected)


WARPS = {
    "to_crs": (lambda raster: raster.spatial.to_crs(3035), 546, 155),
    "to_crs, aligned": (
        lambda raster: raster.spatial.to_crs(3035, maintain_alignment=True),
        690,
        110,
    ),
    "align": (
        lambda raster: raster.spatial.align(
            Dataset.from_array(
                np.zeros((30, 30), raster.dtype[0]),
                geo_ref=GeoReference(geo=LARGER, epsg=4326),
                no_data_value=raster.no_data_value[0],
            )
        ),
        900,
        500,
    ),
}


class TestAWarpWithoutANoDataValue:
    """`to_crs` and `align` filled the corners that the raster does not reach with `0`."""

    @pytest.mark.parametrize("warp", WARPS)
    @pytest.mark.parametrize("dtype", FILLS)
    def test_the_empty_cells_hold_a_value_that_is_declared(self, warp, dtype):
        """Nothing is `0`, and a masked read leaves out what a declared value would."""
        call, cells, empty = WARPS[warp]
        warped = call(_sevens(dtype))
        zeros, masked, sevens = _counts(warped)
        assert (zeros, masked, sevens) == (0, empty, cells - empty)
        assert _same(warped.no_data_value[0], FILLS[dtype])

    @pytest.mark.parametrize("warp", WARPS)
    @pytest.mark.parametrize("dtype", ["int16", "float32"])
    def test_a_declared_value_gives_the_same_as_before(self, warp, dtype):
        """Only a raster that declares nothing changes."""
        call, cells, empty = WARPS[warp]
        warped = call(_sevens(dtype, no_data=-9999))
        assert _counts(warped) == (0, empty, cells - empty)
        assert warped.no_data_value[0] == -9999

    def test_the_mean_is_that_of_the_data(self):
        """It was 5.013 for a raster of sevens."""
        warped = _sevens().spatial.to_crs(3035)
        assert float(np.ma.asarray(warped.io.read_array(masked=True)).mean()) == 7.0

    def test_bands_of_one_type_get_one_value(self):
        """A NetCDF variable and a GeoTIFF keep one value for all bands, so it is free in all."""
        values = np.full((2, 20, 20), 7, "int16")
        values[1] = -9999
        values[1, 5:15, 5:15] = 7
        raster = Dataset.from_array(
            values, geo_ref=GeoReference(geo=EUROPE, epsg=4326), no_data_value=None
        )
        warped = raster.spatial.to_crs(3035)
        assert list(warped.no_data_value) == [-32768, -32768]
        assert int((np.asarray(warped.io.read_array()) == 0).sum()) == 0

    @pytest.mark.parametrize("kind", ["store", "variable"])
    def test_a_netcdf_store_and_variable(self, kind):
        """They reproject each variable with the same code."""
        reference = GeoReference(geo=EUROPE, epsg=4326)
        store = NetCDF.from_array(
            np.full((2, 20, 20), 7, "int16"),
            geo_ref=reference,
            variable_name="t",
            no_data_value=None,
        )
        warped = (
            store.to_crs(3035).get_variable("t")
            if kind == "store"
            else store.get_variable("t").to_crs(3035)
        )
        assert _counts(warped) == (0, 310, 2 * 546 - 310)


class TestAWarpOfABandThatUsesEveryValue:
    """No value is free to mark the empty cells of such a band, so a mask marks them."""

    @pytest.mark.parametrize("warp", WARPS)
    @pytest.mark.parametrize("bands", [1, 3])
    def test_a_mask_marks_the_empty_cells(self, warp, bands):
        """The cells still hold `0`, but a masked read leaves them out."""
        call = WARPS[warp][0]
        warped = call(_every_byte(bands))
        values = np.asarray(warped.io.read_array(squeeze=False))
        masked = np.ma.getmaskarray(
            np.ma.asarray(warped.io.read_array(masked=True, squeeze=False))
        )
        assert warped.no_data_value == (None,) * bands
        assert warped.raster.GetRasterBand(1).GetMaskFlags() == gdal.GMF_PER_DATASET
        assert masked.any() and not masked.all()
        assert (values[masked] == 0).all()
        assert masked[0].sum() * bands == masked.sum()

    def test_the_mask_is_where_the_value_would_be(self):
        """A band that lacks one value gets that value in exactly the masked cells."""
        free = _every_byte().io.read_array().copy()
        free[free == 255] = 254
        reference = GeoReference(geo=EUROPE, epsg=4326)
        marked = Dataset.from_array(free, geo_ref=reference, no_data_value=None)
        by_value = np.asarray(marked.spatial.to_crs(3035).io.read_array()) == 255
        by_mask = np.ma.getmaskarray(
            np.ma.asarray(_every_byte().spatial.to_crs(3035).io.read_array(masked=True))
        )
        np.testing.assert_array_equal(by_mask, by_value)

    def test_the_mask_stays_in_a_saved_file(self, tmp_path):
        """A GeoTIFF keeps the mask of its bands."""
        warped = _every_byte().spatial.to_crs(3035)
        warped.io.to_file(str(tmp_path / "warped.tif"))
        saved = Dataset.read_file(tmp_path / "warped.tif")
        np.testing.assert_array_equal(
            np.ma.getmaskarray(np.ma.asarray(saved.io.read_array(masked=True))),
            np.ma.getmaskarray(np.ma.asarray(warped.io.read_array(masked=True))),
        )


class TestACropWithoutANoDataValue:
    """A polygon crop filled the cells outside the polygon with `0` as well."""

    TRIANGLE = Polygon([(-18, 32), (18, 32), (0, 68)])

    @pytest.mark.parametrize("touch", [True, False])
    @pytest.mark.parametrize("dtype", FILLS)
    def test_the_cells_outside_the_polygon_are_declared(self, dtype, touch):
        """The triangle holds the centres of 162 of the 324 cells in its box.

        The northern row of the box holds none of them, and `touch=True` cuts it off.
        """
        mask = gpd.GeoDataFrame(geometry=[self.TRIANGLE], crs=4326)
        cropped = _sevens(dtype).spatial.crop(mask, touch=touch)
        rows = 17 if touch else 18
        assert cropped.shape == (1, rows, 18)
        assert _counts(cropped) == (0, rows * 18 - 162, 162)
        assert _same(cropped.no_data_value[0], FILLS[dtype])

    def test_the_value_is_free_in_the_cells_of_the_crop(self):
        """Only the crop is read to find it, so a value that is used elsewhere can serve."""
        values = np.full((20, 20), 7, "int16")
        values[0, 0] = -9999
        raster = Dataset.from_array(
            values, geo_ref=GeoReference(geo=EUROPE, epsg=4326), no_data_value=None
        )
        mask = gpd.GeoDataFrame(
            geometry=[Polygon([(0, 40), (10, 40), (5, 50)])], crs=4326
        )
        assert raster.spatial.crop(mask).no_data_value[0] == -9999
        whole = gpd.GeoDataFrame(
            geometry=[Polygon([(-20, 30), (20, 30), (-20, 70)])], crs=4326
        )
        assert raster.spatial.crop(whole).no_data_value[0] == -32768

    def test_a_box_on_a_netcdf_variable(self):
        """Its crop keeps a border of one cell, which held `0`."""
        reference = GeoReference(geo=EUROPE, epsg=4326)
        store = NetCDF.from_array(
            np.full((2, 20, 20), 7, "int16"),
            geo_ref=reference,
            variable_name="t",
            no_data_value=None,
        )
        cropped = store.get_variable("t").crop(bbox=(-10, 40, 10, 60), epsg=4326)
        assert cropped.shape == (2, 10, 10)
        assert int((np.asarray(cropped.io.read_array()) == 0).sum()) == 0

    @pytest.mark.parametrize("touch", [True, False])
    def test_a_band_that_uses_every_value_gets_a_mask(self, touch):
        """As after a reprojection. The triangle is the half of the raster south-west of a diagonal."""
        mask = gpd.GeoDataFrame(
            geometry=[Polygon([(-20, 6), (45, 6), (-20, 71)])], crs=4326
        )
        source = _every_byte()
        cropped = source.spatial.crop(mask, touch=touch)
        values = np.asarray(cropped.io.read_array())
        masked = np.ma.getmaskarray(np.ma.asarray(cropped.io.read_array(masked=True)))
        row, column = np.indices((32, 32))
        assert cropped.no_data_value == (None,)
        assert cropped.geotransform == source.geotransform
        np.testing.assert_array_equal(masked, column > row)
        assert (values[masked] == 0).all()
        np.testing.assert_array_equal(
            values[~masked], np.asarray(source.io.read_array())[~masked]
        )

    def test_the_border_of_such_a_crop_is_cut_off(self):
        """The trim goes by the mask, where no value says which cells are empty.

        Test scenario:
            Every block of 16 by 16 cells holds all 256 values, so the crop has none to
            spare. The warp reads one cell more than the box of the triangle on each
            side, and those cells lie outside the triangle.
        """
        values = np.tile(np.arange(256, dtype="uint8").reshape(16, 16), (4, 4))
        reference = GeoReference(geo=(0.0, 1.0, 0.0, 64.0, 0.0, -1.0), epsg=4326)
        source = Dataset.from_array(values, geo_ref=reference, no_data_value=None)
        mask = gpd.GeoDataFrame(
            geometry=[Polygon([(10.2, 10.2), (40.2, 10.2), (10.2, 40.2)])], crs=4326
        )
        cropped = source.spatial.crop(mask)
        cells = np.asarray(cropped.io.read_array())
        masked = np.ma.getmaskarray(np.ma.asarray(cropped.io.read_array(masked=True)))
        row, column = np.indices((30, 30))
        assert cropped.no_data_value == (None,)
        assert cropped.total_bounds.tolist() == [10.0, 10.0, 40.0, 40.0]
        np.testing.assert_array_equal(masked, column > row)
        np.testing.assert_array_equal(cells[~masked], values[24:54, 10:40][~masked])

    def test_a_crop_that_lacks_one_value_of_such_a_band_uses_it(self):
        """The value has to be free in the cells of the crop only."""
        mask = gpd.GeoDataFrame(
            geometry=[Polygon([(-16, 12), (36, 12), (10, 64)])], crs=4326
        )
        cropped = _every_byte().spatial.crop(mask, touch=False)
        assert cropped.no_data_value == (255,)
        assert cropped.raster.GetRasterBand(1).GetMaskFlags() == gdal.GMF_NODATA


class TestACropOf64BitNumbers:
    """GDAL reports no no-data value for a warped band of `int64` or `uint64`."""

    AREA = box(1, 1, 3, 3).union(box(1, 1, 5, 2))

    @staticmethod
    def _raster(dtype, no_data=99, bands=1):
        values = np.arange(1, 37, dtype=dtype).reshape(6, 6)
        if bands > 1:
            values = np.stack([values] * bands)
        reference = GeoReference(geo=(0.0, 1.0, 0.0, 6.0, 0.0, -1.0), epsg=4326)
        return Dataset.from_array(values, geo_ref=reference, no_data_value=no_data)

    @pytest.mark.parametrize("touch", [True, False])
    @pytest.mark.parametrize("dtype", ["int32", "int64", "uint64", "float64"])
    def test_the_crop_keeps_the_no_data_value(self, dtype, touch):
        """An L of six cells: the other two of its box hold 99, which the result declares."""
        mask = gpd.GeoDataFrame(geometry=[self.AREA], crs=4326)
        cropped = self._raster(dtype).spatial.crop(mask, touch=touch)
        assert cropped.no_data_value[0] == 99
        assert cropped.io.read_array().tolist() == [[20, 21, 99, 99], [26, 27, 28, 29]]
        assert cropped.dtype == [dtype]

    @pytest.mark.parametrize("dtype", ["int64", "uint64"])
    def test_several_bands_with_their_own_values(self, dtype):
        """Each band keeps the value that it declares."""
        mask = gpd.GeoDataFrame(geometry=[self.AREA], crs=4326)
        cropped = self._raster(dtype, no_data=[99, 77], bands=2).spatial.crop(mask)
        assert list(cropped.no_data_value) == [99, 77]
        assert cropped.io.read_array()[:, 0].tolist() == [
            [20, 21, 99, 99],
            [20, 21, 77, 77],
        ]

    @pytest.mark.parametrize("dtype", ["int64", "uint64"])
    def test_a_declared_value_that_gdal_cannot_take_is_left_alone(self, dtype):
        """`-dstnodata` reaches GDAL as a C double, which a value beyond 2**53 does not survive.

        Args:
            dtype: The type of the band, whose greatest value is declared.
        """
        greatest = int(np.iinfo(dtype).max)
        raster = self._raster(dtype, no_data=greatest)
        assert raster.spatial._empty_cell_fills() is None
        assert raster.spatial._empty_cell_marks() == (None, False)


class TestTheValueOfTheEmptyCells:
    """Where the value that marks the empty cells is looked for, and what is done without one."""

    @staticmethod
    def _raster(grid=EUROPE):
        values = np.full((20, 20), 7, "int16")
        values[0, 0] = -9999
        reference = GeoReference(geo=grid, epsg=4326)
        return Dataset.from_array(values, geo_ref=reference, no_data_value=None)

    def test_a_window_gives_its_cells(self):
        """The cells that overlap the bounds."""
        part = self._raster().spatial._part_within((-10.0, 40.0, 0.0, 50.0))
        assert part.shape == (1, 5, 5)
        assert part.total_bounds.tolist() == [-10.0, 40.0, 0.0, 50.0]
        assert self._raster().spatial._empty_cell_fills((-10.0, 40.0, 0.0, 50.0)) == [
            -9999
        ]

    @pytest.mark.parametrize(
        "window, grid",
        [
            (None, EUROPE),
            ((100.0, 0.0, 110.0, 10.0), EUROPE),
            ((-10.0, 40.0, 0.0, 50.0), (-20.0, 2.0, 0.0, 30.0, 0.0, 2.0)),
        ],
        ids=["no window", "a window beside the raster", "a south-up grid"],
    )
    def test_the_whole_raster_is_looked_in_otherwise(self, window, grid):
        """Then the value has to be free in every cell, and -9999 is not."""
        raster = self._raster(grid)
        assert raster.spatial._part_within(window) is None
        assert raster.spatial._empty_cell_fills(window) == [-32768]

    @pytest.mark.parametrize("touch", [True, False])
    def test_a_crop_after_a_reprojection_in_memory(self, touch):
        """GDAL cannot open a warp of a raster in memory again, so a view of it fails to read."""
        warped = _every_byte().spatial.to_crs(3035)
        area = gpd.GeoDataFrame(geometry=[box(*warped.total_bounds)], crs=3035)
        cropped = warped.spatial.crop(area, touch=touch)
        assert cropped.shape == warped.shape
        assert _counts(cropped)[1] == _counts(warped)[1] > 0

    def test_a_declared_value_that_gdal_cannot_take_survives_an_align(self):
        """A reprojection cannot declare it, and GDAL finds no range for what comes out."""
        greatest = int(np.iinfo("int64").max)
        values = np.full((20, 20), 7, "int64")
        values[5:8, 5:8] = greatest
        reference = GeoReference(geo=EUROPE, epsg=4326)
        raster = Dataset.from_array(values, geo_ref=reference, no_data_value=greatest)
        metres = GeoReference(geo=(2e6, 2e5, 0.0, 8e6, 0.0, -2e5), epsg=3035)
        grid = Dataset.from_array(
            np.zeros((40, 40), "int64"), geo_ref=metres, no_data_value=None
        )
        aligned = raster.spatial.align(grid)
        assert int(aligned.no_data_value[0]) == greatest
        assert _counts(aligned)[0] == 0
        assert raster.spatial.to_crs(3035).spatial.to_crs(4326).band_count == 1

    def test_a_band_behind_a_mask_is_read(self):
        """GDAL leaves the cells that a mask hides out of the range of a band."""
        raster = self._raster()
        raster.raster.CreateMaskBand(gdal.GMF_PER_DATASET)
        hidden = np.full((20, 20), 255, "uint8")
        hidden[0, 0] = 0
        raster.raster.GetRasterBand(1).GetMaskBand().WriteArray(hidden)
        assert raster.spatial._band_range(0) is None
        assert raster.spatial._empty_cell_fills() == [-32768]

    def test_the_range_of_the_bands_answers_without_a_read(self, monkeypatch):
        """Two bands whose ranges leave -9999 out are not read."""
        reference = GeoReference(geo=EUROPE, epsg=4326)
        values = np.stack(
            [np.full((20, 20), 7, "int16"), np.full((20, 20), -3, "int16")]
        )
        raster = Dataset.from_array(values, geo_ref=reference, no_data_value=None)
        reads = []
        monkeypatch.setattr(
            type(raster.io), "read_array", lambda *args, **kwargs: reads.append(1)
        )
        assert raster.spatial._empty_cell_fills() == [-9999, -9999]
        assert reads == []

    def test_the_error_names_the_bands_without_a_value(self):
        """A crop with a raster mask cannot fall back on a mask of its own."""
        with pytest.raises(
            Exception, match=r"in band 1, 2 of this uint8 raster"
        ) as refusal:
            _every_byte(2).spatial._crop_fill_values()
        assert type(refusal.value).__name__ == "NoDataValueError"

    @pytest.mark.parametrize("own, template", [("int16", "uint8"), ("int32", "int16")])
    def test_align_onto_a_type_that_cannot_hold_the_value_gets_a_mask(
        self, own, template
    ):
        """The result of `align` has the type of the template.

        Args:
            own: The type of the raster, which declares no no-data value.
            template: The type of the grid that it is put on.
        """
        values = np.full((20, 20), 7, own)
        values[0, 0] = -9999
        reference = GeoReference(geo=EUROPE, epsg=4326)
        raster = Dataset.from_array(values, geo_ref=reference, no_data_value=None)
        grid = Dataset.from_array(
            np.zeros((30, 30), template),
            geo_ref=GeoReference(geo=LARGER, epsg=4326),
            no_data_value=None,
        )
        aligned = raster.spatial.align(grid)
        masked = np.ma.getmaskarray(np.ma.asarray(aligned.io.read_array(masked=True)))
        assert aligned.dtype == [template]
        assert aligned.no_data_value == (None,)
        assert int(masked.sum()) == 500
        assert int((~masked).sum()) == 400


class TestARasterMaskInAnotherCrs:
    """`crop` with a raster mask puts the mask on the grid of the raster first."""

    @staticmethod
    def _mask(dtype, no_data, fill):
        """Ten by ten cells of 1 in the middle of `fill`, reprojected to EPSG:3035."""
        marks = np.full((20, 20), fill, dtype)
        marks[5:15, 5:15] = 1
        reference = GeoReference(geo=EUROPE, epsg=4326)
        raster = Dataset.from_array(marks, geo_ref=reference, no_data_value=no_data)
        return raster.spatial.to_crs(3035)

    @pytest.mark.parametrize("source", ["uint8", "int16"])
    @pytest.mark.parametrize("dtype", ["int16", "float32"])
    def test_a_declared_value_that_the_raster_cannot_hold(self, dtype, source):
        """A mask of -9999 on a byte raster cut nothing, without an error."""
        cropped = _sevens(source).spatial.crop(self._mask(dtype, -9999, -9999))
        assert cropped.shape == (1, 11, 12)
        assert _counts(cropped)[2] == 110

    def test_a_mask_that_uses_every_value(self):
        """Its empty cells are marked by a mask band, and are cut as well."""
        reference = GeoReference(geo=(-10.0, 1.0, 0.0, 60.0, 0.0, -1.0), epsg=4326)
        every = np.arange(256, dtype="uint8").reshape(16, 16)
        mask = Dataset.from_array(every, geo_ref=reference, no_data_value=None)
        cropped = _sevens("uint8").spatial.crop(mask)
        assert cropped.shape == (1, 8, 8)
        assert _counts(cropped)[2] == 64


class TestAnImageWithAnAlphaBand:
    """The alpha band marks the cells without data already, so GDAL carries it over."""

    HALF = gpd.GeoDataFrame(
        geometry=[Polygon([(-20, 6), (45, 6), (-20, 71)])], crs=4326
    )
    CALLS = {
        "to_crs": lambda spatial: spatial.to_crs(3035),
        "to_crs, aligned": lambda spatial: spatial.to_crs(
            3035, maintain_alignment=True
        ),
        "align": lambda spatial: spatial.align(
            Dataset.from_array(
                np.zeros((40, 40), "uint8"),
                geo_ref=GeoReference(geo=LARGER, epsg=4326),
                no_data_value=None,
            )
        ),
        "crop": lambda spatial: spatial.crop(TestAnImageWithAnAlphaBand.HALF),
        "crop, whole cells": lambda spatial: spatial.crop(
            TestAnImageWithAnAlphaBand.HALF, touch=False
        ),
    }

    @staticmethod
    def _image(low=0, high=255):
        """Three colour bands and an alpha band that hides the 64 cells of a corner."""
        colours = np.linspace(low, high, 1024).astype("uint8").reshape(32, 32)
        alpha = np.full((32, 32), 255, "uint8")
        alpha[:8, :8] = 0
        reference = GeoReference(geo=EUROPE, epsg=4326)
        bands = np.stack([colours, colours[::-1], colours.T, alpha])
        image = Dataset.from_array(bands, geo_ref=reference, no_data_value=None)
        image.raster.GetRasterBand(4).SetColorInterpretation(gdal.GCI_AlphaBand)
        return image

    @pytest.mark.parametrize(
        "limits", [(0, 255), (10, 200)], ids=["all values", "some"]
    )
    @pytest.mark.parametrize("call", CALLS)
    def test_the_alpha_band_stays_and_marks_the_empty_cells(self, call, limits):
        """It was lost where the result is built anew, or for an image that uses every value."""
        result = self.CALLS[call](self._image(*limits).spatial)
        last = result.raster.GetRasterBand(4)
        alpha, first = last.ReadAsArray(), result.raster.GetRasterBand(1)
        assert result.band_count == 4
        np.testing.assert_array_equal(first.GetMaskBand().ReadAsArray(), alpha)
        assert all(value is None or value != value for value in result.no_data_value)
        assert last.GetColorInterpretation() == gdal.GCI_AlphaBand
        assert set(np.unique(alpha)) == {0, 255}

    def test_a_band_keeps_its_value_beside_one_that_uses_every_value(self):
        """The bands share one mask, so it cannot replace a value that one of them declares."""
        full = _every_byte().io.read_array()
        holes = np.clip(full, 1, 255)
        holes[:10, :10] = 0
        reference = GeoReference(geo=EUROPE, epsg=4326)
        raster = Dataset.from_array(
            np.stack([holes, full]), geo_ref=reference, no_data_value=[0, None]
        )
        warped = raster.spatial.to_crs(3035)
        cells = np.asarray(warped.io.read_array())
        assert warped.no_data_value[0] == 0
        assert _same(int((cells[0] == 0).sum()), _counts(warped)[1])


class TestACollectionWhoseStepsDiffer:
    """Each step finds its own value, and a collection reads all steps through one."""

    TRIANGLE = Polygon([(-18, 32), (18, 32), (0, 68)])

    @staticmethod
    def _collection(*steps):
        """A collection of one raster for each array."""
        reference = GeoReference(geo=EUROPE, epsg=4326)
        rasters = [
            Dataset.from_array(one, geo_ref=reference, no_data_value=None)
            for one in steps
        ]
        return DatasetCollection(rasters[0], time_length=len(rasters), datasets=rasters)

    def _warped(self, call, collection):
        if call == "to_crs":
            return collection.to_crs(3035)
        mask = gpd.GeoDataFrame(geometry=[self.TRIANGLE], crs=4326)
        return collection.crop(mask, touch=False)

    @pytest.mark.parametrize("call", ["to_crs", "crop"])
    @pytest.mark.parametrize("dtype, used", [("uint8", 255), ("int16", -9999)])
    def test_the_steps_get_one_value(self, dtype, used, call):
        """The results are read-only views, and giving them one value raised an error."""
        first = np.full((20, 20), 7, dtype)
        second = first.copy()
        second[10, 10] = used
        steps = self._warped(call, self._collection(first, second)).datasets
        values = {float(step.no_data_value[0]) for step in steps}
        assert len(values) == 1
        assert used not in values
        assert [_counts(step)[0] for step in steps if 0.0 not in values] in ([], [0, 0])
        assert _counts(steps[0])[1] == _counts(steps[1])[1] > 0

    @pytest.mark.parametrize("full_first", [True, False])
    def test_one_step_uses_every_value(self, full_first):
        """A value for the other step would hide the cells of this one that hold it."""
        full = np.resize(np.arange(256, dtype="uint8"), (20, 20))
        other = np.full((20, 20), 7, "uint8")
        steps = (full, other) if full_first else (other, full)
        warped = self._collection(*steps).to_crs(3035).datasets
        assert [step.no_data_value for step in warped] == [(None,), (None,)]
        masks = [
            step.raster.GetRasterBand(1).GetMaskBand().ReadAsArray() for step in warped
        ]
        np.testing.assert_array_equal(masks[0], masks[1])
        assert set(np.unique(masks[0])) == {0, 255}


class TestBandFilesOnOneGrid:
    """`from_band_files(align=True)` puts every file on the grid of the first."""

    @staticmethod
    def _files(folder, dtype, no_data=(None, None)):
        """Thirty by thirty cells of 5, and twenty by twenty cells of 7 inside them."""
        paths = []
        for size, value, geo, declared in (
            (30, 5, LARGER, no_data[0]),
            (20, 7, EUROPE, no_data[1]),
        ):
            reference = GeoReference(geo=geo, epsg=4326)
            cells = np.full((size, size), value, dtype)
            raster = Dataset.from_array(
                cells, geo_ref=reference, no_data_value=declared
            )
            paths.append(str(folder / f"{value}.tif"))
            raster.io.to_file(paths[-1])
        return paths

    @pytest.mark.parametrize("dtype", ["uint8", "int16", "float32"])
    def test_the_cells_beside_a_smaller_file_are_declared(self, tmp_path, dtype):
        """They held a value that the stack did not declare."""
        stack = Dataset.from_band_files(self._files(tmp_path, dtype), align=True)
        masked = np.ma.getmaskarray(np.ma.asarray(stack.io.read_array(masked=True)))
        assert [int(band.sum()) for band in masked] == [0, 500]
        assert _same(stack.no_data_value[0], FILLS[dtype])
        assert _same(stack.no_data_value[1], FILLS[dtype])
        flags = [stack.raster.GetRasterBand(band).GetMaskFlags() for band in (1, 2)]
        assert flags == [gdal.GMF_NODATA] * 2

    def test_four_byte_files_in_a_geotiff(self, tmp_path):
        """GDAL takes the fourth of four byte bands for an alpha band, which it is not."""
        small, large = self._files(tmp_path, "uint8")[::-1]
        target = str(tmp_path / "stack.tif")
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            Dataset.from_band_files(
                [large, small, small, small], align=True, path=target
            ).close()
        stack = Dataset.read_file(target)
        masked = np.ma.getmaskarray(np.ma.asarray(stack.io.read_array(masked=True)))
        assert list(stack.no_data_value) == [255] * 4
        assert [int(band.sum()) for band in masked] == [0, 500, 500, 500]

    def test_the_caller_asks_for_no_value(self, tmp_path):
        """`None` is an answer, and not the same as leaving the argument out."""
        files = self._files(tmp_path, "int16")
        stack = Dataset.from_band_files(files, align=True, no_data_value=None)
        assert stack.no_data_value == (None, None)
        assert int((np.asarray(stack.io.read_array())[1] == 0).sum()) == 500

    def test_one_file_declares_a_value(self, tmp_path):
        """The stack takes that value, for the cells beside the other file as well."""
        files = self._files(tmp_path, "int16", no_data=(-1, None))
        stack = Dataset.from_band_files(files, align=True)
        cells = np.asarray(stack.io.read_array())
        assert list(stack.no_data_value) == [-1, -1]
        assert int((cells[1] == -1).sum()) == 500


class TestTheMaskLasts:
    """The mask of a band that uses every value, through the calls that follow."""

    @pytest.mark.parametrize("call", ["crop", "resample"])
    def test_a_box_crop_and_a_resample_keep_it(self, call):
        """Both build a new raster from the cells, and left the mask behind."""
        warped = _every_byte(2).spatial.to_crs(3035)
        if call == "crop":
            box_of_all = tuple(float(edge) for edge in warped.total_bounds)
            result = warped.spatial.crop(bbox=box_of_all)
        else:
            result = warped.spatial.resample(warped.cell_size)
        before = np.ma.getmaskarray(np.ma.asarray(warped.io.read_array(masked=True)))
        after = np.ma.getmaskarray(np.ma.asarray(result.io.read_array(masked=True)))
        assert result.raster.GetRasterBand(1).GetMaskFlags() == gdal.GMF_PER_DATASET
        assert abs(int(after.sum()) - int(before.sum())) <= before.sum() * 0.1
        assert after.any()

    @pytest.mark.parametrize("values", ["every", "some"])
    @pytest.mark.parametrize("touch", [True, False])
    def test_a_polygon_crop_keeps_it(self, touch, values):
        """GDAL forgets the mask of a raster where the edge of a polygon crosses it.

        Args:
            touch: Passed to `crop`.
            values: Whether the crop has a value to spare for the cells, or needs a mask.
        """
        warped = _every_byte().spatial.to_crs(3035).copy()
        if values == "some":
            cells = np.clip(warped.raster.GetRasterBand(1).ReadAsArray(), 0, 100)
            warped.raster.GetRasterBand(1).WriteArray(cells)
        west, south, east, north = (float(edge) for edge in warped.total_bounds)
        half = gpd.GeoDataFrame(
            geometry=[Polygon([(west, south), (west, north), (east, north)])], crs=3035
        )
        ones = Dataset.from_array(
            np.ones(warped.shape[1:], "uint8"),
            geo_ref=GeoReference(geo=warped.geotransform, epsg=3035),
            no_data_value=0,
        )
        within = np.asarray(ones.spatial.crop(half, touch=False).io.read_array()) == 1
        hidden = np.ma.getmaskarray(np.ma.asarray(warped.io.read_array(masked=True)))
        cropped = warped.spatial.crop(half, touch=touch)
        left_out = np.ma.getmaskarray(np.ma.asarray(cropped.io.read_array(masked=True)))
        assert (within & hidden).any()
        assert int((~left_out).sum()) == int((within & ~hidden).sum())

    def test_a_crop_with_a_raster_mask_keeps_it(self):
        """The cells that the mask of the raster hides get the value of the cells cut out."""
        raster = _sevens("uint8")
        raster.raster.GetRasterBand(1).WriteArray(
            np.where(np.arange(20)[:, None] < 5, 0, raster.io.read_array())
        )
        give_mask(raster.raster, np.broadcast_to(np.arange(20)[:, None] >= 5, (20, 20)))
        marks = np.ones((20, 20), "uint8")
        marks[10, 3:] = 0
        reference = GeoReference(geo=EUROPE, epsg=4326)
        mask = Dataset.from_array(marks, geo_ref=reference, no_data_value=0)
        cropped = raster.spatial.crop(mask)
        assert _counts(cropped) == (0, 17, 15 * 20 - 17)

    def test_a_raster_mask_on_the_grid_of_the_raster_cuts_by_it(self):
        """A mask that has to be put on that grid first did already."""
        mask = _every_byte().spatial.to_crs(3035).copy()
        raster = Dataset.from_array(
            np.full(mask.shape[1:], 9, "uint8"),
            geo_ref=GeoReference(geo=mask.geotransform, epsg=3035),
            no_data_value=None,
        )
        cropped = raster.spatial.crop(mask)
        assert int((np.asarray(cropped.io.read_array()) == 9).sum()) == (
            mask.rows * mask.columns - _counts(mask)[1]
        )

    @pytest.mark.parametrize("path", [None, "store.nc"])
    def test_a_netcdf_store_says_that_it_cannot_keep_it(self, path, tmp_path):
        """A NetCDF variable has no mask, so the cells read as 0 and a warning says so."""
        values = np.stack([_every_byte().io.read_array()] * 2)
        reference = GeoReference(geo=EUROPE, epsg=4326)
        store = NetCDF.from_array(
            values, geo_ref=reference, variable_name="t", no_data_value=None
        )
        target = None if path is None else str(tmp_path / path)
        with pytest.warns(UserWarning, match="'t' uses every value of its type"):
            store.to_crs(3035, path=target)
