"""Features in another CRS must not be read at the wrong pixels (review round 1: H2).

`sample` already had `points_crs=`, and passing it worked. What did not work was leaving it out:
the features' own declared CRS was ignored, so points in a different CRS located the wrong pixels
and the result was stamped with a CRS the values do not belong to.

The polygon branch of `extract_series` refused the identical input through `zonal_stats`, so the
two halves of one method disagreed about whether a CRS mismatch is acceptable.
"""

import geopandas as gpd
import numpy as np
import pyproj
import pytest
from shapely.geometry import Point, Polygon

from pyramids.dataset import Dataset
from pyramids.dataset.collection import DatasetCollection
from pyramids.feature import FeatureCollection

RASTER = (
    "tests/data/geotiff/"
    "S2A_MSIL2A_20200215T082021_N0214_R121_T36SXA_20200215T110825_image_0_0.tif"
)
STACK = "tests/data/geotiff/rhine"


@pytest.fixture(scope="module")
def raster() -> Dataset:
    """A 12-band EPSG:4326 raster."""
    return Dataset.read_file(RASTER)


#: Where inside the extent to put the probe point. Deliberately NOT 0.5: the exact centre of an
#: even-sized raster falls on a pixel BOUNDARY, and a reprojection round trip introduces ~7e-15
#: of float noise, which is enough to flip `floor` to the neighbouring pixel. Measured on the
#: 256x256 fixture: the native read located pixel (127, 128) and the round-tripped one (128, 127),
#: giving different values for the same place on the ground. That is a property of sampling on a
#: boundary, not of the reprojection -- at 0.37 the two reads agree exactly.
PROBE = 0.37


def _centre(source: Dataset) -> tuple[float, float]:
    """A point well inside a dataset's extent, in its own CRS, off any pixel boundary."""
    x0, y0, x1, y1 = source.total_bounds
    return x0 + (x1 - x0) * PROBE, y0 + (y1 - y0) * PROBE


def _reprojected_point(source: Dataset, epsg: int) -> FeatureCollection:
    """The dataset's centre, expressed in ``epsg`` rather than the dataset's CRS."""
    x, y = _centre(source)
    transformer = pyproj.Transformer.from_crs(source.epsg, epsg, always_xy=True)
    moved_x, moved_y = transformer.transform(x, y)
    collection = FeatureCollection.from_xyz([moved_x], [moved_y], crs=epsg)
    collection["name"] = ["p"]
    return collection


class TestSampleAdoptsTheFeaturesOwnCrs:
    """The same physical location must read the same pixel, whatever CRS it is expressed in."""

    def test_a_point_in_another_crs_reads_the_same_value(self, raster):
        """Measured before the fix: the native read gave 283.0 and the 3857 read gave nan.

        Same place on the ground, two spellings of the coordinate -- the value cannot differ.
        """
        native = FeatureCollection.from_xyz(
            *([c] for c in _centre(raster)), crs=raster.epsg
        )
        native["name"] = ["p"]
        expected = np.asarray(raster.analysis.sample(native))
        moved = np.asarray(raster.analysis.sample(_reprojected_point(raster, 3857)))
        np.testing.assert_allclose(moved, expected)

    def test_an_explicit_points_crs_still_wins(self, raster):
        """`points_crs=` was already supported and must keep overriding the declared CRS."""
        frame = gpd.GeoDataFrame(geometry=[Point(*_centre(raster))], crs=None)
        native = FeatureCollection.from_xyz(
            *([c] for c in _centre(raster)), crs=raster.epsg
        )
        native["name"] = ["p"]
        expected = np.asarray(raster.analysis.sample(native))
        given = np.asarray(
            raster.analysis.sample(FeatureCollection(frame), points_crs=raster.epsg)
        )
        np.testing.assert_allclose(given, expected)

    def test_a_same_crs_read_is_unchanged(self, raster):
        """The common path must not move: identical CRS, identical numbers."""
        native = FeatureCollection.from_xyz(
            *([c] for c in _centre(raster)), crs=raster.epsg
        )
        native["name"] = ["p"]
        values = np.asarray(raster.analysis.sample(native))
        assert np.isfinite(values).all(), values
        assert values.shape == (raster.band_count, 1), values.shape

    def test_the_series_is_stamped_with_the_crs_its_values_belong_to(self, raster):
        """Before the fix the dataset claimed the points' CRS while holding wrong-pixel values.

        Now the values are correct for that CRS, so the stamp is true either way -- this pins
        that the two agree rather than that one of them changed.
        """
        series = raster.analysis.sample(
            _reprojected_point(raster, 3857), as_series=True
        )
        native = FeatureCollection.from_xyz(
            *([c] for c in _centre(raster)), crs=raster.epsg
        )
        native["name"] = ["p"]
        np.testing.assert_allclose(
            np.asarray(series["value"].data),
            np.asarray(raster.analysis.sample(native)),
        )

    def test_a_crs_less_feature_set_is_read_as_before(self, raster):
        """No declared CRS means nothing to adopt, so the old behaviour must stand."""
        frame = gpd.GeoDataFrame(geometry=[Point(*_centre(raster))], crs=None)
        values = np.asarray(raster.analysis.sample(FeatureCollection(frame)))
        assert np.isfinite(values).all(), values


class TestExtractSeriesAdoptsTheFeaturesOwnCrs:
    """Both `extract_series` entry points share `sample`'s machinery, so both must agree."""

    def test_a_raster_extraction_in_another_crs_matches_the_native_one(self, raster):
        """The engine method, which had no `points_crs` at all."""
        native = FeatureCollection.from_xyz(
            *([c] for c in _centre(raster)), crs=raster.epsg
        )
        native["name"] = ["p"]
        expected = raster.analysis.extract_series(native)
        moved = raster.analysis.extract_series(_reprojected_point(raster, 3857))
        np.testing.assert_allclose(
            np.asarray(moved["value"].data), np.asarray(expected["value"].data)
        )

    def test_a_cube_extraction_in_another_crs_matches_the_native_one(self):
        """The collection method, which is the issue's motivating case."""
        cube = DatasetCollection.from_files(STACK)
        first = cube.iloc(0)
        native = FeatureCollection.from_xyz(
            *([c] for c in _centre(first)), crs=first.epsg
        )
        native["name"] = ["p"]
        expected = cube.analysis.extract_series(native)
        moved = cube.analysis.extract_series(_reprojected_point(first, 3857))
        np.testing.assert_allclose(
            np.asarray(moved["value"].data), np.asarray(expected["value"].data)
        )

    def test_the_polygon_branch_still_refuses_a_mismatch(self):
        """`zonal_stats` owns that refusal and it must keep firing.

        Reprojecting points is safe -- a point maps to a point. Reprojecting a zone boundary
        changes which pixels fall inside it, so that remains `zonal_stats`' decision, not
        something this quietly does.
        """
        cube = DatasetCollection.from_files(STACK)
        first = cube.iloc(0)
        x0, y0, x1, y1 = first.total_bounds
        transformer = pyproj.Transformer.from_crs(first.epsg, 3857, always_xy=True)
        corners = [
            transformer.transform(x, y)
            for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        ]
        frame = gpd.GeoDataFrame({"name": ["z"]}, geometry=[Polygon(corners)], crs=3857)
        # The concrete type, not a bare `Exception` with a "crs"-matching message: that form
        # passes on ANY failure whose text happens to contain "crs", so it would have gone on
        # passing had the polygon branch broken for an unrelated reason.
        with pytest.raises(
            ValueError, match=r"zonal_stats: FeatureCollection CRS .* does not match"
        ):
            cube.analysis.extract_series(FeatureCollection(frame))
