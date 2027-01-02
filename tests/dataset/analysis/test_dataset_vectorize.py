"""Integration tests for Dataset vectorization: to_geodataframe, extract, footprint."""

import warnings
from typing import List

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from geopandas.geodataframe import GeoDataFrame
from osgeo import gdal
from pandas import DataFrame
from shapely import union_all
from shapely.geometry import MultiPoint, Point, Polygon, box

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.dataset.engines.vectorize import _Vector
from pyramids.feature import FeatureCollection
from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core


class TestToGeodataframeNewParams:
    """The parameters to_geodataframe adds beyond the three methods it replaced."""

    @staticmethod
    def _raster() -> Dataset:
        """A 1-band 2x2 raster in EPSG:4326."""
        return Dataset.from_array(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
        )

    @pytest.mark.parametrize("values", [True, False])
    def test_returns_a_feature_collection(self, values):
        """to_geodataframe returns a FeatureCollection (still a GeoDataFrame), both modes."""
        fc = self._raster().vector.to_geodataframe(geometry="point", values=values)
        assert isinstance(fc, FeatureCollection), (
            f"expected FeatureCollection, got {type(fc)}"
        )
        assert isinstance(fc, gpd.GeoDataFrame), (
            "FeatureCollection must remain a GeoDataFrame"
        )

    @pytest.mark.parametrize("geometry", ["line", "", "POINTS", "poly"])
    def test_an_unknown_geometry_is_refused(self, geometry):
        """Only 'point'/'polygon' are valid; anything else raises naming the value."""
        ds = self._raster()
        with pytest.raises(ValueError, match="expected 'point' or 'polygon'"):
            ds.vector.to_geodataframe(geometry=geometry, values=False)

    @pytest.mark.parametrize("geometry", ["point", "polygon"])
    def test_an_unknown_location_is_refused(self, geometry):
        """A garbage location raises for both point and polygon, not silently ignored."""
        ds = self._raster()
        with pytest.raises(ValueError, match="expected 'center' or 'corner'"):
            ds.vector.to_geodataframe(
                geometry=geometry, location="garbage", values=False
            )

    def test_crs_overrides_the_labelled_crs_geometry_only(self):
        """`crs=` relabels the geometry-only frame and warns it does not reproject."""
        ds = self._raster()
        with pytest.warns(
            UserWarning, match=r"relabels the CRS .* Use spatial.to_crs\("
        ):
            gdf = ds.vector.to_geodataframe(geometry="point", values=False, crs=3857)
        assert gdf.crs.to_epsg() == 3857, f"expected EPSG:3857, got {gdf.crs}"

    def test_crs_overrides_the_labelled_crs_with_values(self):
        """`crs=` also relabels the values+geometry frame, with the same warning."""
        ds = self._raster()
        with pytest.warns(
            UserWarning, match=r"relabels the CRS .* Use spatial.to_crs\("
        ):
            gdf = ds.vector.to_geodataframe(geometry="point", values=True, crs=3857)
        assert gdf.crs.to_epsg() == 3857, f"expected EPSG:3857, got {gdf.crs}"

    def test_crs_same_as_raster_does_not_warn(self, recwarn):
        """Relabelling to the CRS the raster already carries must not warn."""
        gdf = self._raster().vector.to_geodataframe(
            geometry="point", values=False, crs=4326
        )
        assert gdf.crs.to_epsg() == 4326
        assert not [w for w in recwarn if "relabels the CRS" in str(w.message)], (
            "relabelling to the same CRS should not warn"
        )

    def test_values_true_with_dropna_false_is_refused(self):
        """The value path always drops gaps, so values=True + dropna=False is a contradiction."""
        ds = self._raster()
        with pytest.raises(ValueError, match="always drops no-data"):
            ds.vector.to_geodataframe(geometry="point", values=True, dropna=False)

    @pytest.mark.parametrize("dropna", [0, 0.0, []])
    def test_values_true_with_falsy_dropna_is_refused(self, dropna):
        """Any falsy-but-not-None dropna with values=True is refused, like dropna=False."""
        ds = self._raster()
        with pytest.raises(ValueError, match="always drops no-data"):
            ds.vector.to_geodataframe(geometry="point", values=True, dropna=dropna)

    def test_mask_shape_is_honoured_on_the_geometry_only_path(self):
        """A non-rectangular mask selects the same cells for values=False and values=True."""
        ds = Dataset.from_array(
            np.arange(9.0).reshape(3, 3),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 3.0, 0.0, -1.0), epsg=4326),
        )
        tri = gpd.GeoDataFrame(geometry=[Polygon([(0, 0), (3, 0), (0, 3)])], crs=4326)
        geom_only = ds.vector.to_geodataframe(
            geometry="polygon", values=False, mask=tri
        )
        with_values = ds.vector.to_geodataframe(
            geometry="polygon", values=True, mask=tri
        )
        assert len(geom_only) == len(with_values), (
            f"geometry-only ({len(geom_only)}) must match values path ({len(with_values)})"
        )
        assert 0 < len(geom_only) < 9, (
            f"a partial mask must drop cells, got {len(geom_only)}"
        )

    def test_multiband_differing_nodata_footprint_does_not_crash(self):
        """A band-1-only no-data cell must not crash values=True; rows follow band-0 domain."""
        arr = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, -9999.0], [7.0, 8.0]]])
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
            no_data_value=-9999.0,
        )
        gdf = ds.vector.to_geodataframe(geometry="point", values=True)
        assert len(gdf) == 4, f"band 0 is all valid, so 4 cells survive, got {len(gdf)}"
        assert gdf["Band_2"].isna().sum() == 1, "the band-1 gap cell keeps a NaN value"

    def test_multiband_differing_nodata_tiled_matches_untiled(self):
        """The tiled path agrees with the untiled path on a per-band no-data footprint."""
        arr = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, -9999.0], [7.0, 8.0]]])
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
            no_data_value=-9999.0,
        )
        untiled = ds.vector.to_geodataframe(geometry="point", values=True, tile=False)
        tiled = ds.vector.to_geodataframe(
            geometry="point", values=True, tile=True, tile_size=1
        )
        assert len(untiled) == len(tiled) == 4, f"{len(untiled)} vs {len(tiled)}"


class TestToGeodataframeBands:
    """The `bands=` selector `to_geodataframe` gained, matching to_dataframe/to_xyz."""

    @staticmethod
    def _three_band() -> Dataset:
        """A 3-band 2x2 raster whose bands are 1-4, 10-40, 100-400."""
        arr = np.array(
            [
                [[1.0, 2.0], [3.0, 4.0]],
                [[10.0, 20.0], [30.0, 40.0]],
                [[100.0, 200.0], [300.0, 400.0]],
            ]
        )
        return Dataset.from_array(
            arr,
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
            no_data_value=-9999.0,
        )

    def test_bands_none_keeps_every_band(self):
        """The default `bands=None` attaches a column for every band."""
        gdf = self._three_band().vector.to_geodataframe(geometry="point")
        assert [c for c in gdf.columns if c != "geometry"] == [
            "Band_1",
            "Band_2",
            "Band_3",
        ]

    def test_bands_int_selects_one_column(self):
        """A plain int selects exactly that band's value column (0-based)."""
        gdf = self._three_band().vector.to_geodataframe(geometry="point", bands=1)
        assert list(gdf.columns) == ["Band_2", "geometry"]
        assert gdf["Band_2"].tolist() == [10.0, 20.0, 30.0, 40.0]

    def test_bands_sequence_preserves_order(self):
        """A sequence keeps the caller's order -- `[2, 0]` is not sorted."""
        gdf = self._three_band().vector.to_geodataframe(geometry="point", bands=[2, 0])
        assert list(gdf.columns) == ["Band_3", "Band_1", "geometry"]
        assert gdf["Band_3"].tolist() == [100.0, 200.0, 300.0, 400.0]

    def test_bands_subset_still_follows_band0_domain(self):
        """Rows stay band 0's cells even when band 0 is not selected (drop keyed on band 0)."""
        arr = np.array([[[1.0, -9999.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, 40.0]]])
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
            no_data_value=-9999.0,
        )
        gdf = ds.vector.to_geodataframe(geometry="point", bands=[1])
        assert list(gdf.columns) == ["Band_2", "geometry"]
        # band 0's gap cell (position 0,1) is dropped, so 3 cells survive, carrying band 1's
        # values at exactly those surviving positions.
        assert gdf["Band_2"].tolist() == [10.0, 30.0, 40.0]

    def test_bands_tiled_matches_untiled(self):
        """A band subset reads identically on the tiled and whole-array paths."""
        ds = self._three_band()
        untiled = ds.vector.to_geodataframe(geometry="point", bands=[2], tile=False)
        tiled = ds.vector.to_geodataframe(
            geometry="point", bands=[2], tile=True, tile_size=1
        )
        assert untiled["Band_3"].tolist() == tiled["Band_3"].tolist()

    def test_bands_tiled_subset_omitting_band0_with_divergent_gaps(self):
        """Tiled read + bands= omitting band 0 + per-band gaps stays row-aligned to band 0."""
        arr = np.array([[[1.0, -9999.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, -9999.0]]])
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
            no_data_value=-9999.0,
        )
        tiled = ds.vector.to_geodataframe(
            geometry="point", bands=[1], tile=True, tile_size=1
        )
        untiled = ds.vector.to_geodataframe(geometry="point", bands=[1], tile=False)
        assert list(tiled.columns) == ["Band_2", "geometry"]
        # band 0's gap at (0,1) drops that cell -> 3 survivors; band 1's own gap at (1,1) rides
        # along as NaN because band 0 is valid there. Tiled and untiled must agree.
        assert len(tiled) == len(untiled) == 3
        tiled_vals, untiled_vals = tiled["Band_2"].tolist(), untiled["Band_2"].tolist()
        assert tiled_vals[:2] == untiled_vals[:2] == [10.0, 30.0]
        assert np.isnan(tiled_vals[2])
        assert np.isnan(untiled_vals[2])

    def test_bands_selects_a_packed_band_physically(self):
        """A selected CF-packed band is unpacked to physical units, like the whole frame."""
        packed = Dataset.from_array(
            np.array([[[1, 2], [3, 4]], [[100, 200], [300, 400]]], dtype="int16"),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
            no_data_value=-9999,
        )
        packed.bands.scale = [1.0, 0.01]
        gdf = packed.vector.to_geodataframe(geometry="point", bands=[1])
        assert gdf["Band_2"].tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_bands_with_values_false_is_refused(self):
        """`bands=` selects value columns, so it cannot be combined with geometry-only."""
        ds = self._three_band()
        with pytest.raises(ValueError, match="values=False"):
            ds.vector.to_geodataframe(values=False, bands=[0])

    def test_bands_out_of_range_is_refused(self):
        """An out-of-range index is rejected by the shared band-selection guard."""
        ds = self._three_band()
        with pytest.raises(ValueError, match="out of range"):
            ds.vector.to_geodataframe(geometry="point", bands=[9])

    def test_bands_duplicate_is_refused(self):
        """A repeated band index is rejected rather than yielding duplicate-label columns."""
        ds = self._three_band()
        with pytest.raises(ValueError, match="duplicate"):
            ds.vector.to_geodataframe(geometry="point", bands=[1, 1])

    def test_bands_guards_unexpected_extract_columns(self, monkeypatch):
        """A future non-band column from the extract must fail loudly, not mislabel data."""
        ds = self._three_band()
        real = _Vector._extract_values_full

        def _with_extra(self, band_names):
            df = real(self, band_names)
            df["__bogus__"] = 0
            return df

        monkeypatch.setattr(_Vector, "_extract_values_full", _with_extra)
        with pytest.raises(RuntimeError, match="band columns"):
            ds.vector.to_geodataframe(geometry="point", bands=[1], tile=False)


class TestToFeatureCollection:
    """Test converting dataset to featurecollection."""

    def test_tiling(self) -> None:
        """Test converting dataset to featurecollection using tiling."""
        arr = np.random.default_rng(0).random((2, 2))
        top_left_corner = (0, 0)
        cell_size = 0.05
        dataset = Dataset.from_array(
            arr,
            geo_ref=GeoReference(
                top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326
            ),
        )
        df = dataset.vector.to_geodataframe(tile=True, tile_size=1, geometry="point")
        # compare extracted data with original data from arr
        np.testing.assert_array_equal(
            df.loc[:, "Band_1"].values, arr.reshape(df.shape[0])
        )

    class TestWithoutMask:
        def test_1band(
            self,
            raster_1band_coello_gdal_dataset: Dataset,
            raster_to_df_arr: np.ndarray,
        ):
            """the input raster is given as a string path on disk.

            Parameters
            ----------
            raster_to_df_arr: array for comparison
            """
            src = Dataset(raster_1band_coello_gdal_dataset)
            gdf = src.vector.to_geodataframe(geometry="Point")
            assert isinstance(gdf, GeoDataFrame)
            rows, cols = raster_to_df_arr.shape
            # get values and reshape arrays for comparison
            arr_flatten = raster_to_df_arr.reshape((rows * cols, 1))
            extracted_values = gdf.loc[:, gdf.columns[0]].values
            extracted_values = extracted_values.reshape(arr_flatten.shape)
            assert np.array_equal(extracted_values, arr_flatten), (
                "the extracted values in the dataframe do not equal the real values in the array"
            )

        def test_multi_band(
            self, era5_image: gdal.Dataset, era5_image_gdf: GeoDataFrame
        ):
            """the input raster is given as a string path on disk."""
            dataset = Dataset(era5_image)
            gdf = dataset.vector.to_geodataframe(geometry="Point")
            assert isinstance(gdf, GeoDataFrame)
            assert gdf.equals(era5_image_gdf), (
                "the extracted values in the dataframe does not equa the real "
                "values in the array"
            )

        def test_cropped_raster(
            self,
            raster_to_df_dataset_with_cropped_cell: gdal.Dataset,
            raster_to_df_arr: np.ndarray,
        ):
            """the input raster is given as a string path on disk.

            Parameters
            ----------
            raster_to_df_arr: array for comparison
            """
            dataset = Dataset(raster_to_df_dataset_with_cropped_cell)
            gdf = dataset.vector.to_geodataframe(geometry="Point")
            assert isinstance(gdf, GeoDataFrame)
            # rows, cols = raster_to_df_arr.shape
            # get values and reshape arrays for comparison
            arr_flatten = (
                list(range(47, 54))
                + list(range(60, 68))
                + list(range(74, 82))
                + list(range(87, 96))
                + list(range(101, 110))
                + list(range(115, 124))
                + list(range(129, 138))
            )
            arr_flatten = np.array(arr_flatten)
            extracted_values = gdf.loc[:, gdf.columns[0]].values
            assert np.array_equal(extracted_values, arr_flatten), (
                "the extracted values in the dataframe does not equa the real "
                "values in the array"
            )

    class TestWithMask:
        CENTRED = [row * 14 + column for row in range(4) for column in range(1, 5)]
        """The cells of the upper left corner whose centre lies in either polygon."""

        def test_polygon_entirely_inside_raster(
            self,
            raster_1band_coello_gdal_dataset: Dataset,
            polygon_corner_coello_gdf: GeoDataFrame,
        ):
            """The input mask vector is given as geodataframe."""
            dataset = Dataset(raster_1band_coello_gdal_dataset)
            gdf = dataset.vector.to_geodataframe(
                mask=polygon_corner_coello_gdf, geometry="Point", touch=False
            )

            poly_gdf = dataset.vector.to_geodataframe(
                mask=polygon_corner_coello_gdf, geometry="Polygon", touch=False
            )
            assert isinstance(gdf, GeoDataFrame)
            assert isinstance(poly_gdf, GeoDataFrame)
            assert np.array_equal(gdf["Band_1"].values, self.CENTRED), (
                "the extracted values in the dataframe does not equal the real values in the array"
            )
            assert all(gdf["geometry"].geom_type == "Point")
            assert np.array_equal(poly_gdf["Band_1"].values, self.CENTRED), (
                "the extracted values in the dataframe does not equal the real values in the array"
            )
            assert all(poly_gdf["geometry"].geom_type == "Polygon")

        def test_polygon_partly_outside_raster(
            self,
            raster_1band_coello_gdal_dataset: Dataset,
            polygon_corner_coello_gdf: GeoDataFrame,
            coello_irregular_polygon_gdf,
        ):
            """The input mask vector is given as geodataframe."""
            dataset = Dataset(raster_1band_coello_gdal_dataset)
            gdf = dataset.vector.to_geodataframe(
                mask=coello_irregular_polygon_gdf, geometry="Point", touch=False
            )
            poly_gdf = dataset.vector.to_geodataframe(
                mask=coello_irregular_polygon_gdf, geometry="Polygon", touch=False
            )
            assert isinstance(gdf, GeoDataFrame)
            assert isinstance(poly_gdf, GeoDataFrame)
            assert np.array_equal(gdf["Band_1"].values, self.CENTRED), (
                "the extracted values in the dataframe "
                "does not "
                "equa the real "
                "values in the array"
            )
            assert all(gdf["geometry"].geom_type == "Point")
            assert np.array_equal(poly_gdf["Band_1"].values, self.CENTRED), (
                "the extracted values in the dataframe "
                "does not "
                "equa the real "
                "values in the array"
            )
            assert all(poly_gdf["geometry"].geom_type == "Polygon")


class TestExtract:
    def test_single_band(
        self,
        src: gdal.Dataset,
        src_no_data_value: float,
    ):
        src = Dataset(src)
        values = src.analysis.extract(exclude_value=0)
        extracted_values = [
            1.0,
            2.0,
            2.0,
            4.0,
            4.0,
            4.0,
            5.0,
            2.0,
            11.0,
            10.0,
            1.0,
            15.0,
            13.0,
            1.0,
            1.0,
            15.0,
            23.0,
            45.0,
            1.0,
            15.0,
            1.0,
            11.0,
            6.0,
            2.0,
            49.0,
            54.0,
            16.0,
            17.0,
            6.0,
            4.0,
            1.0,
            1.0,
            55.0,
            1.0,
            2.0,
            86.0,
            4.0,
            2.0,
            1.0,
            2.0,
            59.0,
            63.0,
            88.0,
            1.0,
            1.0,
            1.0,
        ]
        np.testing.assert_array_equal(values, extracted_values)
        assert len(values) == 46

    def test_multi_band(
        self,
        sentinel_raster: gdal.Dataset,
        src_no_data_value: float,
    ):
        src = Dataset(sentinel_raster)
        values = src.analysis.extract()
        arr = sentinel_raster.ReadAsArray()
        arr = arr.reshape((arr.shape[0], arr.shape[1] * arr.shape[2]))
        assert np.array_equal(arr, values)

    def test_multi_band_with_mask(self):
        """Point-mask extraction indexes the cells that contain the points.

        The raster spans x in [0, 0.2) and y in (-0.2, 0], and every point here is
        boundary-exact (0.1 and 0.2 are whole multiples of the 0.05 cell size). Two
        different rules produce the expected indices (#1693):

        - `Point(0.1, -0.1)` is on an interior cell corner, so the half-open convention
          decides it: the boundary belongs to the upper/right cell, giving `(2, 2)`. The
          old per-axis `argmin` search resolved such ties downward and returned `(1, 1)`.
        - the other three sit on the raster's far edge, so at least one raw index comes
          out as 4 -- off a 4x4 grid -- and reaches 3 only because `extract` calls
          `rowcol(mask, clip=True)`, which reports the nearest edge cell.
        """
        arr = np.random.default_rng(0).integers(1, 5, size=(2, 4, 4))
        top_left_corner = (0, 0)
        cell_size = 0.05
        dataset = Dataset.from_array(
            arr,
            geo_ref=GeoReference(
                top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326
            ),
        )
        points = gpd.GeoDataFrame(
            geometry=[
                Point(0.1, -0.1),
                Point(0.1, -0.2),
                Point(0.2, -0.2),
                Point(0.2, -0.1),
            ],
            crs=4326,
        )

        indices = np.array([[2, 2], [3, 2], [3, 3], [2, 3]])
        arr_extracted_values = arr[:, indices[:, 0], indices[:, 1]]

        with pytest.warns(
            DeprecationWarning, match=r"use Dataset\.analysis\.sample\(\)"
        ):
            values = dataset.analysis.extract(mask=points)
        np.testing.assert_array_equal(values, arr_extracted_values)

    def test_xy_from_array_indices(self):
        arr = np.random.default_rng(0).integers(1, 5, size=(15, 15))
        top_left_corner = (432968.1206170588, 520007.787999178)
        cell_size = 4000
        dataset = Dataset.from_array(
            arr,
            geo_ref=GeoReference(
                top_left_corner=top_left_corner, cell_size=cell_size, epsg=32618
            ),
        )
        tile_xoff = [0, 0, 0, 6, 6, 6, 12, 12, 12]
        tile_yoff = [0, 6, 12, 0, 6, 12, 0, 6, 12]
        x_coords, y_coords = dataset.cell.xy(
            tile_yoff,
            tile_xoff,
            center=False,
        )
        assert x_coords == [
            432968.1206170588,
            432968.1206170588,
            432968.1206170588,
            456968.1206170588,
            456968.1206170588,
            456968.1206170588,
            480968.1206170588,
            480968.1206170588,
            480968.1206170588,
        ]
        assert y_coords == [
            520007.787999178,
            496007.787999178,
            472007.787999178,
            520007.787999178,
            496007.787999178,
            472007.787999178,
            520007.787999178,
            496007.787999178,
            472007.787999178,
        ]

    @pytest.mark.filterwarnings(
        "ignore:.*(nearest_cell|map_to_array_coordinates).*:DeprecationWarning"
    )
    def test_map_to_array_coordinates_using_gdf(
        self,
        coello_gauges: DataFrame,
        src: Dataset,
        points_location_in_array: GeoDataFrame,
    ):
        dataset = Dataset(src)
        loc = dataset.cell.rowcol(coello_gauges, clip=True)
        assert isinstance(loc, np.ndarray)
        np.testing.assert_array_equal(points_location_in_array, loc)

    @pytest.mark.filterwarnings(
        "ignore:.*(nearest_cell|map_to_array_coordinates).*:DeprecationWarning"
    )
    def test_map_to_array_coordinates_using_df(
        self,
        gauges_df: DataFrame,
        src: Dataset,
        points_location_in_array: GeoDataFrame,
    ):
        dataset = Dataset(src)
        loc = dataset.cell.rowcol(gauges_df, clip=True)
        assert isinstance(loc, np.ndarray)
        assert np.array_equal(points_location_in_array, loc)

    def test_extract_with_point_geometry_input(
        self,
        src: gdal.Dataset,
        src_no_data_value: float,
        coello_gauges: GeoDataFrame,
    ):
        src = Dataset(src)
        with pytest.warns(DeprecationWarning, match="sample"):
            values = src.analysis.extract(exclude_value=0, mask=coello_gauges)
        assert len(values) == len(coello_gauges)
        assert np.array_equal(values, [4, 6, 1, 5, 49, 88])

    def test_extract_with_polygon_mask_raises(self, src: gdal.Dataset):
        """extract(mask=) reads one value per point; a polygon mask must raise.

        Regression: a polygon mask previously failed with a cryptic broadcast
        error from map_to_array_coordinates instead of a clear message.
        """
        ds = Dataset(src)
        polys = gpd.GeoDataFrame(
            geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])], crs=ds.epsg
        )
        there = r"Dataset\.analysis\.zonal_stats\(\).*Dataset\.spatial\.crop\(\)"
        with pytest.raises(ValueError, match=f"Point geometries.*{there}"):
            ds.analysis.extract(mask=polys)

    def test_extract_with_multipoint_mask_raises(self, src: gdal.Dataset):
        """MultiPoint masks are rejected — downstream coordinate mapping reads
        one row per point geometry, so multi-part points fail past the guard."""
        ds = Dataset(src)
        mask = gpd.GeoDataFrame(
            geometry=[MultiPoint([(0.0, 0.0), (1.0, 1.0)])], crs=ds.epsg
        )
        with pytest.raises(ValueError, match="Point geometries"):
            ds.analysis.extract(mask=mask)

    def test_extract_with_missing_geometry_raises_cleanly(self, src: gdal.Dataset):
        """A mask holding missing geometries (geom_type nan) must raise the
        clear ValueError, not a TypeError from sorting str against nan."""
        ds = Dataset(src)
        mask = gpd.GeoDataFrame(geometry=[Point(0.0, 0.0), None], crs=ds.epsg)
        with pytest.raises(ValueError, match="Point geometries"):
            ds.analysis.extract(mask=mask)


class TestFootPrint:
    @pytest.mark.fast
    def test_raster_full_of_data(self, test_image: Dataset):
        dataset = Dataset(test_image)
        extent = dataset.analysis.footprint()
        # extent.to_file("tests/data/extent1.geojson")
        # extent column should have one class only
        assert len(set(extent[dataset.band_names[0]])) == 1
        # the class should be 2
        assert next(iter(set(extent[dataset.band_names[0]]))) == 2

    @pytest.mark.fast
    def test_max_depth_raster(self, footprint_test: Dataset, replace_values: List):
        dataset = Dataset(footprint_test)
        extent = dataset.analysis.footprint(exclude_values=replace_values)

        # extent column should have one class only
        assert len(set(extent[dataset.band_names[0]])) == 1
        # the class should be 2
        assert next(iter(set(extent[dataset.band_names[0]]))) == 2

    @pytest.mark.fast
    def test_raster_full_of_no_data_value(
        self, test_image: gdal.Dataset, nan_raster: str
    ):
        dataset = Dataset(nan_raster)
        extent = dataset.analysis.footprint()
        assert extent is None

    @pytest.mark.fast
    def test_modis_with_replace_parameter_several_bands(
        self, modis_surf_temp: gdal.Dataset, replace_values: List
    ):
        dataset = Dataset(modis_surf_temp)
        # modis no_data_value in the gdal object is different than the array
        extent = dataset.analysis.footprint(exclude_values=replace_values)
        # extent column should have one class only
        assert len(set(extent[dataset.band_names[0]])) == 1
        # the class should be 2
        assert next(iter(set(extent[dataset.band_names[0]]))) == 2

    @pytest.mark.fast
    def test_era5_one_band_no_no_data_value_in_raster(
        self, era5_image: gdal.Dataset, replace_values: List
    ):
        dataset = Dataset(era5_image)
        extent = dataset.analysis.footprint(exclude_values=replace_values)
        # extent column should have one class only
        assert len(set(extent[dataset.band_names[0]])) == 1
        # the class should be 2
        assert next(iter(set(extent[dataset.band_names[0]]))) == 2

    def test_max_samples_none_is_exact_full_read(self):
        """The default `max_samples=None` traces the exact full-resolution footprint.

        Test scenario:
            A 200x200 raster with a solid covered block footprints to a polygon whose area
            equals the block's geographic area.
        """
        arr = np.zeros((200, 200), dtype="float32")
        arr[50:150, 60:160] = 5.0
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 200.0), cell_size=1.0, epsg=3857
            ),
        )
        extent = ds.analysis.footprint(exclude_values=[0])
        assert extent is not None, "A covered block must yield a footprint"
        assert float(extent.geometry.area.sum()) == pytest.approx(100 * 100), (
            "Exact footprint area must equal the covered block area"
        )

    def test_max_samples_decimates_and_keeps_extent(self):
        """`max_samples` traces an approximate footprint on a coarser grid over the same extent.

        Test scenario:
            The decimated footprint of a solid block stays inside the raster bounds and
            covers roughly the block's area (coarser, not exact).
        """
        arr = np.zeros((200, 200), dtype="float32")
        arr[50:150, 60:160] = 5.0
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 200.0), cell_size=1.0, epsg=3857
            ),
        )
        approx = ds.analysis.footprint(exclude_values=[0], max_samples=400)
        assert approx is not None, "Decimated footprint must still be produced"
        minx, miny, maxx, maxy = approx.total_bounds
        # The covered block spans x 60..160, y 50..150; decimation (~10-unit cells)
        # blurs the edges, so allow a tile-width tolerance but require the footprint
        # to track the block, not merely stay inside the raster.
        assert minx == pytest.approx(60, abs=12), f"x-min off block: {minx}"
        assert maxx == pytest.approx(160, abs=12), f"x-max off block: {maxx}"
        assert miny == pytest.approx(50, abs=12), f"y-min off block: {miny}"
        assert maxy == pytest.approx(150, abs=12), f"y-max off block: {maxy}"
        assert float(approx.geometry.area.sum()) == pytest.approx(10000, rel=0.3), (
            "Decimated footprint area should be roughly the block area"
        )

    @pytest.mark.parametrize("bad", [0, -5])
    def test_max_samples_below_one_raises(self, bad):
        """A non-positive max_samples is rejected with a clear ValueError.

        Args:
            bad: An invalid max_samples value (zero or negative).

        Test scenario:
            footprint(max_samples=0) and (max_samples=-5) raise ValueError instead of a
            cryptic ZeroDivisionError / complex-round TypeError.
        """
        arr = np.ones((8, 8), dtype="float32")
        ds = Dataset.from_array(
            arr,
            no_data_value=-9.0,
            geo_ref=GeoReference(top_left_corner=(0.0, 8.0), cell_size=1.0, epsg=3857),
        )
        with pytest.raises(ValueError, match="max_samples must be a positive integer"):
            ds.analysis.footprint(max_samples=bad)

    def test_max_samples_preserves_extent_on_rotated_non_square_raster(self):
        """Decimated footprint keeps the exact extent on a rotated, non-square-cell raster.

        Test scenario:
            A fully-covered raster with non-zero rotation terms and non-square cells
            footprints to the same total_bounds exact vs decimated, so a regression dropping
            the geotransform rotation/scale scaling in `_scaled_geotransform` would be caught.
        """
        arr = np.ones((100, 100), dtype="float32")
        geotransform = (0.0, 1.0, 0.2, 50.0, 0.15, -1.0)
        ds = Dataset.from_array(
            arr,
            no_data_value=-9999.0,
            geo_ref=GeoReference(geo=geotransform, epsg=3857),
        )
        exact = ds.analysis.footprint()
        approx = ds.analysis.footprint(max_samples=400)
        assert exact is not None, "exact footprint must exist"
        assert approx is not None, "decimated footprint must exist"
        np.testing.assert_allclose(
            approx.total_bounds,
            exact.total_bounds,
            atol=1e-6,
            err_msg="decimated footprint must preserve the exact extent (rotated/non-square)",
        )


class TestToFeatureCollectionMaskTiling:
    """The mask must be honoured on both the tiled and the non-tiled path."""

    @pytest.fixture(scope="function")
    def masked_dataset(self) -> Dataset:
        """A 10x10 raster of 0..99 on a unit grid anchored at (0, 10).

        Returns:
            Dataset: In-memory single-band dataset.
        """
        array = np.arange(100, dtype="float32").reshape(10, 10)
        raster = gdal.GetDriverByName("MEM").Create("", 10, 10, 1, gdal.GDT_Float32)
        raster.SetGeoTransform((0.0, 1.0, 0.0, 10.0, 0.0, -1.0))
        raster.SetProjection(
            'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
            'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]'
        )
        band = raster.GetRasterBand(1)
        band.WriteArray(array)
        band.SetNoDataValue(-9999.0)
        return Dataset(raster)

    @pytest.fixture(scope="function")
    def box_mask(self) -> GeoDataFrame:
        """A 4x4 box covering a strict subset of the raster.

        Returns:
            GeoDataFrame: Single-polygon mask in EPSG:4326.
        """
        polygon = Polygon([(2.0, 4.0), (6.0, 4.0), (6.0, 8.0), (2.0, 8.0)])
        return gpd.GeoDataFrame(geometry=[polygon], crs="EPSG:4326")

    def test_tiled_and_untiled_agree_under_a_mask(
        self, masked_dataset: Dataset, box_mask: GeoDataFrame
    ) -> None:
        """`tile=True` and `tile=False` return the same rows for the same mask.

        Test scenario:
            The tiled branch previously read the uncropped dataset, so a mask
            covering 16 of 100 cells still produced 100 rows while the
            non-tiled branch produced 16 — and the geometry attached afterwards
            came from the cropped extent, so values and geometry disagreed.
        """
        tiled = masked_dataset.vector.to_geodataframe(
            mask=box_mask, tile=True, tile_size=4
        )
        untiled = masked_dataset.vector.to_geodataframe(mask=box_mask, tile=False)
        assert len(tiled) == len(untiled), (
            f"tiled returned {len(tiled)} rows, non-tiled {len(untiled)}; the mask "
            "must apply to both paths"
        )
        assert len(tiled) < 100, (
            f"the mask must exclude cells, but {len(tiled)} of 100 survived"
        )

    def test_tiled_without_a_mask_still_covers_the_raster(
        self, masked_dataset: Dataset
    ) -> None:
        """Passing no mask leaves the tiled path reading the whole raster.

        Test scenario:
            Guards the other direction of the fix — routing the tiled branch
            through the (possibly uncropped) source must not start dropping
            cells when no mask was given.
        """
        tiled = masked_dataset.vector.to_geodataframe(tile=True, tile_size=4)
        assert len(tiled) == 100, f"expected all 100 cells, got {len(tiled)}"


class TestNearestNeighbourFill:
    """ARC-28: the neighbour search must check bounds before it indexes."""

    NO_DATA = -9999.0

    def test_falls_back_when_the_right_neighbour_is_no_data(self):
        """An interior cell is filled from another direction, not skipped.

        Test scenario:
            The old chain gated every fallback on whether a right-hand
            neighbour *existed*, so an interior cell whose right neighbour was
            itself no-data fell through the entire chain and stayed unfilled.
        """
        array = np.array(
            [[1.0, 2.0, 3.0], [4.0, self.NO_DATA, self.NO_DATA], [7.0, 8.0, 9.0]]
        )
        filled = _Vector._nearest_neighbour(array.copy(), self.NO_DATA, [1], [1])
        assert filled[1, 1] != self.NO_DATA, (
            "a cell with a valid left neighbour must be filled even when the "
            "right neighbour is no-data"
        )

    def test_a_neighbour_in_row_zero_is_not_skipped(self):
        """Row 0 is a legal neighbour row, not an out-of-bounds one.

        Test scenario:
            The old guards read `row - 1 > 0` and `col - 1 > 0` rather than
            `>= 0`, so a cell in row 1 could never be filled from row 0 and a
            cell in column 1 never from column 0 -- the search fell through to a
            further-away neighbour instead. Target `(1, 2)`: its right neighbour
            is out of bounds and its left is no-data, leaving row 0 directly
            above as the nearest valid cell. The old chain rejected it on the
            off-by-one and took the value from two rows down instead.
        """
        array = np.array(
            [[10.0, 20.0, 30.0], [40.0, self.NO_DATA, self.NO_DATA], [70.0, 80.0, 90.0]]
        )
        filled = _Vector._nearest_neighbour(array.copy(), self.NO_DATA, [1], [2])
        assert filled[1, 2] == 30.0, (
            f"expected the cell directly above, 30.0; got {filled[1, 2]} "
            "(90.0 means row 0 was rejected as out of bounds)"
        )

    def test_last_row_does_not_raise(self):
        """A cell on the bottom row is handled without an IndexError.

        Test scenario:
            `array[row + 1, col]` was indexed before its `row + 1 < no_rows`
            guard, so a no-data cell on the last row raised. Reaching that
            branch needs every earlier one to miss: the target sits in the last
            column (no right neighbour), and both its left and upper neighbours
            are themselves no-data. Only the diagonal `(1, 1)` holds a value.
        """
        array = np.array(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, self.NO_DATA],
                [7.0, self.NO_DATA, self.NO_DATA],
            ]
        )
        filled = _Vector._nearest_neighbour(array.copy(), self.NO_DATA, [2], [2])
        assert filled[2, 2] == 5.0, (
            f"the bottom-right cell must be filled from its only valid neighbour "
            f"5.0, got {filled[2, 2]}"
        )

    def test_documented_case_is_unchanged(self):
        """The behaviour shown in the docstring still holds."""
        array = np.array([[1.0, 2.0, 3.0], [4.0, self.NO_DATA, 6.0], [7.0, 8.0, 9.0]])
        filled = _Vector._nearest_neighbour(array.copy(), self.NO_DATA, [1], [1])
        assert filled[1, 1] == 6.0, (
            f"the documented example must still yield 6.0, got {filled[1, 1]}"
        )

    def test_isolated_cell_stays_no_data(self):
        """A cell with no valid neighbour at all is left alone."""
        array = np.full((3, 3), self.NO_DATA)
        filled = _Vector._nearest_neighbour(array.copy(), self.NO_DATA, [1], [1])
        assert filled[1, 1] == self.NO_DATA, (
            f"an isolated cell must stay no-data, got {filled[1, 1]}"
        )


class TestTiledRowOrder:
    """L3: tiling changes how the raster is read, not what comes back."""

    @pytest.fixture(scope="function")
    def uneven(self) -> Dataset:
        """A 37x53 raster whose dimensions are not multiples of the tile size.

        Partial edge tiles are where a flat "tile index times tile size" offset
        would drift, so the fixture is deliberately not tile-aligned.

        Returns:
            Dataset: In-memory single-band dataset with two no-data cells.
        """
        array = (np.arange(37 * 53, dtype="float64").reshape(37, 53) % 97) + 1.0
        array[5, 5] = -9999.0
        array[20, 40] = -9999.0
        return Dataset.from_array(
            array,
            no_data_value=-9999.0,
            geo_ref=GeoReference(top_left_corner=(0.0, 37.0), cell_size=1.0, epsg=4326),
        )

    def test_the_tiled_frame_matches_the_untiled_one(self, uneven):
        """Both paths return the same rows in the same order.

        Test scenario:
            Rows used to come out tile-major -- tile by tile, row-major within
            each tile -- against the untiled path's row-major, so the two
            frames held the same values in a different order.
        """
        untiled = uneven.vector.to_geodataframe(tile=False)
        tiled = uneven.vector.to_geodataframe(tile=True, tile_size=8)
        pd.testing.assert_frame_equal(
            untiled.reset_index(drop=True), tiled.reset_index(drop=True)
        )

    def test_geometry_pairs_with_the_right_value_when_tiled(self, uneven):
        """`tile=True` with a `geometry` no longer mis-georeferences rows.

        Test scenario:
            `to_geodataframe` zips values and geometry positionally, and
            the geometry is built row-major, so tile-major values landed on the
            wrong cells whenever the raster spanned more than one tile.
        """
        untiled = uneven.vector.to_geodataframe(tile=False, geometry="point")
        tiled = uneven.vector.to_geodataframe(tile=True, tile_size=8, geometry="point")
        assert untiled.geometry.equals(tiled.geometry), (
            "the same cell must carry the same point on both paths"
        )
        pd.testing.assert_frame_equal(
            untiled.drop(columns="geometry").reset_index(drop=True),
            tiled.drop(columns="geometry").reset_index(drop=True),
        )

    def test_a_single_tile_covering_the_raster_is_unchanged(self, uneven):
        """A tile larger than the raster is the untiled path by another name."""
        untiled = uneven.vector.to_geodataframe(tile=False)
        one_tile = uneven.vector.to_geodataframe(tile=True, tile_size=512)
        pd.testing.assert_frame_equal(
            untiled.reset_index(drop=True), one_tile.reset_index(drop=True)
        )

    def test_no_data_cells_are_dropped_on_both_paths(self, uneven):
        """The two no-data cells are absent from both frames."""
        tiled = uneven.vector.to_geodataframe(tile=True, tile_size=8)
        assert len(tiled) == 37 * 53 - 2, (
            f"expected the two no-data cells dropped, got {len(tiled)} rows"
        )
        assert not (tiled.to_numpy() == -9999.0).any(), (
            "no sentinel may survive into the frame"
        )

    def test_auto_reads_the_whole_array_below_the_threshold(self, uneven, mocker):
        """`tile=None` reads the whole array when it fits under the byte threshold.

        Test scenario:
            The 37x53 fixture is far below 256 MiB, so the default call takes the fast
            whole-array path, not the tiled one.
        """
        full_spy = mocker.spy(_Vector, "_extract_values_full")
        tiled_spy = mocker.spy(_Vector, "_extract_values_tiled")
        uneven.vector.to_geodataframe()
        assert full_spy.call_count == 1, "small raster should read the whole array"
        assert tiled_spy.call_count == 0, "small raster should not tile"

    def test_auto_tiles_above_the_threshold_byte_identical(
        self, uneven, mocker, monkeypatch
    ):
        """`tile=None` tiles a raster above the threshold, byte-identical to the full read.

        Test scenario:
            Drop the auto-tile threshold to 1 byte so the fixture exceeds it; the default
            call then takes the tiled path and returns exactly the rows the untiled path
            returns, in the same order.
        """
        monkeypatch.setattr("pyramids.dataset.engines.vectorize._AUTO_TILE_BYTES", 1)
        tiled_spy = mocker.spy(_Vector, "_extract_values_tiled")
        auto = uneven.vector.to_geodataframe(tile_size=8)
        assert tiled_spy.call_count == 1, "large raster should tile"
        untiled = uneven.vector.to_geodataframe(tile=False)
        pd.testing.assert_frame_equal(
            auto.reset_index(drop=True), untiled.reset_index(drop=True)
        )

    def test_explicit_tile_false_overrides_the_auto_threshold(
        self, uneven, mocker, monkeypatch
    ):
        """An explicit `tile=False` reads the whole array even above the threshold.

        Test scenario:
            With the threshold dropped to 1 byte (which would auto-tile), passing
            `tile=False` still takes the whole-array path.
        """
        monkeypatch.setattr("pyramids.dataset.engines.vectorize._AUTO_TILE_BYTES", 1)
        full_spy = mocker.spy(_Vector, "_extract_values_full")
        tiled_spy = mocker.spy(_Vector, "_extract_values_tiled")
        uneven.vector.to_geodataframe(tile=False)
        assert full_spy.call_count == 1, "explicit tile=False must read the whole array"
        assert tiled_spy.call_count == 0, "explicit tile=False must not tile"


class TestMaskTouch:
    """`touch` decides which cells a mask selects, on a raster and on a cube (#1974)."""

    @staticmethod
    def _sources():
        values = np.arange(1.0, 17.0).reshape(4, 4)
        geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326)
        raster = Dataset.from_array(values, geo_ref=geo_ref, no_data_value=-9999.0)
        cube = NetCDFBase.from_array(
            values, geo_ref=geo_ref, variable_name="v", no_data_value=-9999.0
        )
        return {"raster": raster, "cube": cube.get_variable("v")}

    @pytest.mark.parametrize("source", ["raster", "cube"])
    @pytest.mark.parametrize("epsg", [4326, 3857])
    def test_overlapped_cells_or_centres(self, source, epsg):
        """The mask overlaps nine cells and holds the centre of one, row 2, column 1."""
        mask = GeoDataFrame(geometry=[box(0.6, 0.6, 2.4, 2.4)], crs=4326).to_crs(epsg)
        vector = self._sources()[source].vector
        touched = vector.to_geodataframe(mask=mask)
        assert sorted(touched.iloc[:, 0]) == [5, 6, 7, 9, 10, 11, 13, 14, 15]
        centred = vector.to_geodataframe(mask=mask, touch=False)
        assert centred.iloc[:, 0].tolist() == [10.0]

    @pytest.mark.parametrize("source", ["raster", "cube"])
    @pytest.mark.parametrize(
        "bounds, rows",
        [
            ((1.2, 1.2, 1.8, 1.8), [10]),
            ((1.2, 0.2, 1.8, 2.8), [6, 10, 14]),
            ((0.2, 0.2, 2.8, 2.8), [5, 6, 7, 9, 10, 11, 13, 14, 15]),
            ((0.6, 0.6, 1.4, 1.4), []),
            ((9.0, 9.0, 9.9, 9.9), []),
        ],
        ids=["inside one cell", "narrow", "wide", "across a corner", "outside"],
    )
    def test_only_the_centre_counts(self, source, bounds, rows):
        """`touch=False` takes a cell that sticks out of the mask, if its centre is inside."""
        mask = GeoDataFrame(geometry=[box(*bounds)], crs=4326)
        found = self._sources()[source].vector.to_geodataframe(mask=mask, touch=False)
        assert found.iloc[:, 0].tolist() == rows

    @pytest.mark.parametrize("source", ["north-up", "south-up", "cube"])
    @pytest.mark.parametrize("kind", ["uint8", "float32"])
    @pytest.mark.parametrize("touch", [True, False])
    def test_a_raster_without_a_no_data_value(self, source, kind, touch):
        """Each cell that the mask left out became a row of zeros. All 256 bytes are in use."""
        values = np.arange(256).reshape(16, 16).astype(kind)
        grid = (0.0, 1.0, 0.0, 16.0, 0.0, -1.0)
        if source == "south-up":
            grid, values = (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), values[::-1]
        options = {"geo_ref": GeoReference(geo=grid, epsg=4326), "no_data_value": None}
        if source == "cube":
            cube = NetCDFBase.from_array(values, variable_name="v", **options)
            dataset = cube.get_variable("v")
        else:
            dataset = Dataset.from_array(values, **options)
        triangle = Polygon([(2.3, 2.3), (9.4, 2.3), (2.3, 9.4)])
        inside = [
            16.0 * row + column
            for row in range(16)
            for column in range(16)
            if (
                box(column, 15 - row, column + 1, 16 - row).intersects(triangle)
                if touch
                else Point(column + 0.5, 15.5 - row).within(triangle)
            )
        ]
        mask = GeoDataFrame(geometry=[triangle], crs=4326)
        table = dataset.vector.to_geodataframe(mask=mask, touch=touch)
        assert sorted(table.iloc[:, 0]) == inside
        outlines = dataset.vector.to_geodataframe(mask=mask, touch=touch, values=False)
        assert len(outlines) == len(inside)

    @pytest.mark.parametrize("source", ["north-up", "south-up", "cube"])
    @pytest.mark.parametrize("no_data", [-9999.0, None])
    @pytest.mark.parametrize("touch", [True, False])
    @pytest.mark.parametrize("geometry", ["point", "polygon"])
    def test_a_gap_in_the_mask_moves_no_cell(self, source, no_data, touch, geometry):
        """The rows and columns between two fields were cut out, and the rest moved up."""
        values = np.arange(1.0, 145.0).reshape(12, 12)
        grid = (0.0, 1.0, 0.0, 12.0, 0.0, -1.0)
        if source == "south-up":
            grid, values = (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), values[::-1]
        options = {
            "geo_ref": GeoReference(geo=grid, epsg=4326),
            "no_data_value": no_data,
        }
        if source == "cube":
            cube = NetCDFBase.from_array(values, variable_name="v", **options)
            dataset = cube.get_variable("v")
        else:
            dataset = Dataset.from_array(values, **options)
        fields = [box(1.1, 8.1, 3.9, 10.9), box(7.1, 1.1, 9.9, 3.9)]
        mask = GeoDataFrame(geometry=fields, crs=4326)
        table = dataset.vector.to_geodataframe(
            mask=mask, touch=touch, geometry=geometry
        )
        outlines = dataset.vector.to_geodataframe(
            mask=mask, touch=touch, geometry=geometry, values=False
        )
        assert len(table) == len(outlines) == 18
        for column in (table, outlines):
            centres = column.geometry.centroid
            assert centres.within(union_all(fields)).all()
        centres = table.geometry.centroid
        expected = (11.5 - centres.y) * 12 + centres.x + 0.5
        assert table.iloc[:, 0].tolist() == expected.tolist()

    def test_an_empty_row_in_the_data_moves_no_cell(self):
        """The land between two seas has no temperature, and the box holds no other gap."""
        path = "tests/data/netcdf/cf__7v__1d3-2d3-3d1__y-asc.nc"
        cube = NetCDFBase.read_file(path).get_variable("tos").isel(time=0)
        whole = cube.vector.to_geodataframe()
        area = GeoDataFrame(geometry=[box(10, -40, 30, 45)], crs=4326)
        for touch in (True, False):
            table = cube.vector.to_geodataframe(mask=area, touch=touch)
            both = table.merge(whole, on="geometry", suffixes=("", "_whole"))
            assert len(both) == len(table) == 213
            assert (both.iloc[:, 0] == both.iloc[:, 2]).all()

    @pytest.mark.parametrize("touch", [True, False])
    @pytest.mark.parametrize("no_data", [None, 999])
    @pytest.mark.parametrize("kind", ["uint16", "int32", "float32"])
    def test_the_bands_keep_their_names_and_types(self, touch, no_data, kind):
        """The gaps are `NaN` on the way, which an integer cannot hold."""
        values = np.arange(32, dtype=kind).reshape(2, 4, 4)
        geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326)
        raster = Dataset.from_array(values, geo_ref=geo_ref, no_data_value=no_data)
        raster.band_names = ["red", "nir"]
        mask = GeoDataFrame(geometry=[box(0.6, 0.6, 2.4, 2.4)], crs=4326)
        table = raster.vector.to_geodataframe(mask=mask, touch=touch)
        assert table.columns.tolist() == ["red", "nir", "geometry"]
        assert table.dtypes.iloc[:2].tolist() == [np.dtype(kind)] * 2
        assert (table["nir"] - table["red"] == 16).all()

    @pytest.mark.parametrize("bands", [None, [1], [3, 2]])
    def test_each_band_has_a_type_of_its_own(self, bands):
        """A packed band, two plain ones, and an integer one that declares a gap."""
        source = gdal.GetDriverByName("MEM").Create("", 4, 4, 0)
        source.SetGeoTransform((0.0, 1.0, 0.0, 4.0, 0.0, -1.0))
        cells = np.arange(16).reshape(4, 4)
        for kind in (gdal.GDT_Int16, gdal.GDT_Byte, gdal.GDT_Float32, gdal.GDT_Int32):
            source.AddBand(kind)
            source.GetRasterBand(source.RasterCount).WriteArray(cells)
        source.GetRasterBand(1).SetScale(0.5)
        source.GetRasterBand(4).SetNoDataValue(9)
        raster = Dataset(source)
        mask = GeoDataFrame(geometry=[box(1.1, 1.1, 2.9, 2.9)])
        table = raster.vector.to_geodataframe(mask=mask, touch=False, bands=bands)
        whole = [
            (np.dtype("float64"), [2.5, 3.0, 4.5, 5.0]),
            (np.dtype("uint8"), [5, 6, 9, 10]),
            (np.dtype("float32"), [5.0, 6.0, 9.0, 10.0]),
            (np.dtype("float64"), [5.0, 6.0, None, 10.0]),
        ]
        expected = [whole[band] for band in (bands or range(4))]
        found = [table.iloc[:, index] for index in range(len(expected))]
        assert [column.dtype for column in found] == [kind for kind, _ in expected]
        assert [
            [None if np.isnan(value) else value for value in column] for column in found
        ] == [values for _, values in expected]

    def test_a_packed_band_stays_in_physical_units(self):
        """Its values are not integers, whatever the band stores."""
        geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326)
        stored = np.arange(16, dtype="int16").reshape(4, 4)
        raster = Dataset.from_array(stored, geo_ref=geo_ref, no_data_value=None)
        raster.bands.scale = [0.5]
        mask = GeoDataFrame(geometry=[box(0.6, 0.6, 2.4, 2.4)], crs=4326)
        table = raster.vector.to_geodataframe(mask=mask, touch=False)
        assert table.iloc[:, 0].tolist() == [4.5]

    def test_a_mask_without_any_data(self):
        """It is an error where the mask touches no cell that holds data, as in a crop."""
        raster = self._sources()["raster"]
        mask = GeoDataFrame(geometry=[box(9, 9, 10, 10)], crs=4326)
        with pytest.raises(ValueError, match="no valid pixels"):
            raster.vector.to_geodataframe(mask=mask)

    @pytest.mark.parametrize("source", ["raster", "cube"])
    @pytest.mark.parametrize("touch", [True, False])
    def test_a_raster_mask_says_itself_which_cells(self, source, touch):
        """`touch` is about polygons."""
        marks = np.where(np.arange(16).reshape(4, 4) % 5 == 0, 1.0, -9999.0)
        geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326)
        mask = Dataset.from_array(marks, geo_ref=geo_ref, no_data_value=-9999.0)
        table = self._sources()[source].vector.to_geodataframe(mask=mask, touch=touch)
        assert table.iloc[:, 0].tolist() == [1, 6, 11, 16]

    def test_crop_keeps_its_own_rule(self):
        """`crop` takes a mask by the cell centres, whatever `touch` says."""
        mask = GeoDataFrame(geometry=[box(0.6, 0.6, 2.4, 2.4)], crs=4326)
        cropped = self._sources()["raster"].spatial.crop(mask)
        assert cropped.io.read_array().tolist() == [[10.0]]


class TestShapesOfARasterWithoutACrs:
    """`to_polygons`, `contour` and `footprint` said EPSG:4326 for a raster that has no CRS."""

    METRES = (500000.0, 10.0, 0.0, 4000000.0, 0.0, -10.0)
    CALLS = {
        "to_polygons": lambda raster: raster.vector.to_polygons(),
        "to_polygons of a list": lambda raster: raster.vector.to_polygons([0]),
        "contour": lambda raster: raster.vector.contour(interval=1),
        "footprint": lambda raster: raster.analysis.footprint(),
    }

    @staticmethod
    def _raster(crs=None):
        geo_ref = GeoReference(geo=TestShapesOfARasterWithoutACrs.METRES, epsg=None)
        values = np.array([[1, 1], [2, 3]], dtype="int32")
        raster = Dataset.from_array(values, geo_ref=geo_ref)
        if crs is not None:
            raster.spatial.set_crs(crs=crs)
        return raster

    @pytest.mark.parametrize("call", CALLS)
    def test_the_shapes_have_no_crs_either(self, call):
        """The coordinates are metres, so a label of degrees makes a reprojection give `inf`."""
        shapes = self.CALLS[call](self._raster())
        assert shapes.crs is None
        assert shapes.total_bounds.tolist()[0] == 500000.0

    @pytest.mark.parametrize("call", CALLS)
    def test_a_crs_with_an_epsg_code_is_passed_on(self, call):
        """The label is only dropped when there is nothing to say."""
        utm = Dataset.from_array(
            np.array([[1, 1], [2, 3]], dtype="int32"),
            geo_ref=GeoReference(geo=self.METRES, epsg=32636),
        )
        assert self.CALLS[call](utm).crs.to_epsg() == 32636

    @pytest.mark.parametrize("call", CALLS)
    def test_a_crs_without_an_epsg_code_is_passed_on(self, call):
        """GeoJSON cannot name such a CRS, so it comes from the layer."""
        orthographic = "+proj=ortho +lat_0=40 +lon_0=30 +datum=WGS84 +units=m +no_defs"
        wkt = gpd.GeoSeries([], crs=orthographic).crs.to_wkt()
        shapes = self.CALLS[call](self._raster(crs=wkt))
        assert shapes.crs is not None
        assert shapes.crs.to_epsg() is None
        assert shapes.crs.coordinate_operation.method_name == "Orthographic"
