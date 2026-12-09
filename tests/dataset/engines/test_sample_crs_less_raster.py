"""A CRS-less raster still reads, even from CRS-carrying features (round 2: R2-H1).

Round 1's H2 fix made `sample` adopt the features' declared CRS when the caller passes no
`points_crs`. That reached `require_crs_spec` unconditionally, so a raster with a geotransform
but NO projection started raising `CRSError` where it used to return a value -- a regression
introduced by the fix, not a pre-existing defect.

The repo pins this contract for the sibling COG methods in
`tests/base/test_crs_less_semantics.py::...::test_omitting_the_crs_still_reads`: "Omitting the
CRS reads in the raster's own coordinates, and works." `sample` has to honour the same rule, and
so do both `extract_series` entry points, which route through it.
"""

import geopandas as gpd
import numpy as np
import pytest
from osgeo import gdal
from shapely.geometry import Point

from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection


@pytest.fixture
def crs_less_raster(tmp_path) -> str:
    """A 4x4 GeoTIFF with a geotransform and no projection.

    Mirrors the fixture the CRS-less contract tests already use, so the two pin the same shape.
    """
    path = str(tmp_path / "nocrs.tif")
    dataset = gdal.GetDriverByName("GTiff").Create(path, 4, 4, 1, gdal.GDT_Float32)
    dataset.SetGeoTransform([0, 1, 0, 0, 0, -1])
    dataset.GetRasterBand(1).WriteArray(np.arange(16, dtype="float32").reshape(4, 4))
    dataset.FlushCache()
    dataset = None
    return path


class TestACrsLessRasterStillReads:
    """The regression, and the contract it broke."""

    def test_crs_carrying_features_do_not_raise(self, crs_less_raster):
        """Measured after round 1's H2 fix: CRSError. On origin/main it returned a value.

        There is no CRS to reproject INTO, so adopting the features' declared one is not just
        unhelpful -- it is impossible, and raising is the wrong answer to "read here".
        """
        dataset = Dataset.read_file(crs_less_raster)
        features = gpd.GeoDataFrame(geometry=[Point(0.5, -0.5)], crs=4326)
        values = np.asarray(
            dataset.analysis.sample(FeatureCollection(features), bands=0)
        )
        assert np.isfinite(values).all(), values

    def test_the_value_is_the_rasters_own_coordinate_read(self, crs_less_raster):
        """ "Reads in the raster's own coordinates" -- so (0.5, -0.5) is row 0, col 0."""
        dataset = Dataset.read_file(crs_less_raster)
        features = gpd.GeoDataFrame(geometry=[Point(0.5, -0.5)], crs=4326)
        values = np.asarray(
            dataset.analysis.sample(FeatureCollection(features), bands=0)
        )
        np.testing.assert_allclose(values.ravel(), [0.0])

    def test_a_crs_less_feature_set_is_unaffected(self, crs_less_raster):
        """The path that never involved a CRS at all must keep working."""
        dataset = Dataset.read_file(crs_less_raster)
        features = gpd.GeoDataFrame(geometry=[Point(2.5, -2.5)], crs=None)
        values = np.asarray(
            dataset.analysis.sample(FeatureCollection(features), bands=0)
        )
        np.testing.assert_allclose(values.ravel(), [10.0])

    def test_an_explicit_points_crs_still_raises(self, crs_less_raster):
        """Asking for a reprojection the raster cannot support must still be refused.

        This is the difference between "the caller declared a CRS incidentally" and "the caller
        asked to be reprojected". The second is unsatisfiable here and says so.
        """
        dataset = Dataset.read_file(crs_less_raster)
        features = gpd.GeoDataFrame(geometry=[Point(0.5, -0.5)], crs=4326)
        with pytest.raises(Exception, match="(?i)crs"):
            dataset.analysis.sample(
                FeatureCollection(features), points_crs=4326, bands=0
            )

    def test_as_series_also_works_on_a_crs_less_raster(self, crs_less_raster):
        """`as_series=True` routes through the same code, so it inherits the regression."""
        dataset = Dataset.read_file(crs_less_raster)
        features = gpd.GeoDataFrame(
            {"name": ["p"]}, geometry=[Point(0.5, -0.5)], crs=4326
        )
        series = dataset.analysis.sample(FeatureCollection(features), as_series=True)
        np.testing.assert_allclose(np.asarray(series["value"].data).ravel(), [0.0])

    def test_extract_series_also_works_on_a_crs_less_raster(self, crs_less_raster):
        """And so does the extraction built on top of it."""
        dataset = Dataset.read_file(crs_less_raster)
        features = gpd.GeoDataFrame(
            {"name": ["p"]}, geometry=[Point(0.5, -0.5)], crs=4326
        )
        series = dataset.analysis.extract_series(FeatureCollection(features))
        np.testing.assert_allclose(np.asarray(series["value"].data).ravel(), [0.0])

    def test_a_raster_with_a_crs_still_reprojects(self, crs_less_raster):
        """The H2 behaviour must survive the narrowing -- this is the regression guard's guard."""
        import pyproj

        source = Dataset.read_file(
            "tests/data/geotiff/"
            "S2A_MSIL2A_20200215T082021_N0214_R121_T36SXA_20200215T110825_image_0_0.tif"
        )
        x0, y0, x1, y1 = source.total_bounds
        x, y = x0 + (x1 - x0) * 0.37, y0 + (y1 - y0) * 0.37
        native = FeatureCollection.from_xyz([x], [y], crs=source.epsg)
        native["name"] = ["p"]
        transformer = pyproj.Transformer.from_crs(source.epsg, 3857, always_xy=True)
        moved_x, moved_y = transformer.transform(x, y)
        moved = FeatureCollection.from_xyz([moved_x], [moved_y], crs=3857)
        moved["name"] = ["p"]
        np.testing.assert_allclose(
            np.asarray(source.analysis.sample(moved)),
            np.asarray(source.analysis.sample(native)),
        )
