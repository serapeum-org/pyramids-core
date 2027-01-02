"""Regression test for issue #629.

Cropping a NetCDF variable by a polygon cutline used to log a GDAL warning —
``the input vector layer has a SRS, but the source raster dataset does not``
— because the variable's backing raster (the ``AsClassicDataset`` view, or a
``wrap_longitude`` MEM raster) carried no projection string even though the
variable tracks its EPSG. ``_Selection._crop_one`` now stamps the known CRS onto
the raster before the affine cutline warp, so the warning is gone and a cutline
in a different CRS would be correctly reprojected rather than mis-clipped.
"""

from __future__ import annotations

import logging

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon

from pyramids.dataset import GeoReference
from pyramids.feature import FeatureCollection
from pyramids.netcdf import NetCDF, NetCDFBase

pytestmark = pytest.mark.core

FIXTURE = "tests/data/netcdf/cf__7v__1d3-2d3-3d1__y-asc.nc"
GDAL_LOGGER = "pyramids.base.config.gdal"
# Gulf of Mexico + Caribbean, in -180..180 longitudes (matches the wrapped grid).
REGION = [
    (-98, 18),
    (-93, 30),
    (-80, 31),
    (-75, 27),
    (-63, 22),
    (-60, 16),
    (-65, 10),
    (-75, 9),
    (-84, 8),
    (-92, 11),
    (-98, 18),
]


class _Capture(logging.Handler):
    """Collect emitted log messages for assertion."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _area(epsg):
    """A box over a part of the globe, in degrees."""
    return FeatureCollection.from_bbox((20, -50, 160, 50), epsg=epsg)


class TestCRSFromTheAxes:
    """A variable can know its CRS although its raster declares no projection (#2156).

    One that is set is written on the raster (#2176).
    """

    @staticmethod
    def _variable(declared):
        """One on a grid from 0 to 360 degrees, with the CRS of its axes or a declared one."""
        if declared is None:
            return NetCDFBase.read_file(FIXTURE).get_variable("tos")
        grid = GeoReference(geo=(0.0, 45.0, 0.0, 90.0, 0.0, -45.0), epsg=None)
        store = NetCDF.from_array(np.ones((2, 4, 8)), geo_ref=grid, variable_name="t")
        variable = store.get_variable("t")
        variable.spatial.set_crs(epsg=declared)
        return variable

    @pytest.mark.parametrize(
        "operation",
        [
            lambda variable: variable.spatial.wrap_longitude(),
            lambda variable: variable.bands.select([1]),
            lambda variable: variable.bands.select([1], lazy=True),
            lambda variable: variable.vector.translate(),
            lambda variable: variable.spatial.crop(_area(variable.epsg)),
            lambda variable: variable.spatial.crop(_area(variable.epsg), touch=False),
            lambda variable: variable.spatial.crop(
                _area(variable.epsg), all_touched=True
            ),
        ],
        ids=[
            "wrap_longitude",
            "select",
            "select, lazy",
            "translate",
            "crop",
            "crop, whole cells",
            "crop, all touched",
        ],
    )
    @pytest.mark.parametrize("declared", [None, 4322], ids=["axes", "set_crs"])
    def test_an_operation_keeps_it(self, operation, declared):
        """Only the default of `crop` gave it back, right or wrong."""
        variable, expected = self._variable(declared), declared or 4326
        assert variable.epsg == expected
        assert bool(variable.raster.GetProjection()) is (declared is not None)
        result = operation(variable)
        assert result.epsg == expected
        area = FeatureCollection.from_bbox((20, -50, 100, 50), epsg=expected)
        assert result.spatial.crop(area).epsg == expected

    @pytest.mark.parametrize("options", [{}, {"touch": False}, {"all_touched": True}])
    @pytest.mark.parametrize("declared", [None, 4322], ids=["axes", "set_crs"])
    def test_a_mask_in_another_crs_is_brought_over(self, options, declared):
        """The CRS of the variable decides, also when its raster does not name it."""
        variable = self._variable(declared)
        area = _area(variable.epsg)
        expected = variable.spatial.crop(area, **options)
        found = variable.spatial.crop(area.to_crs(3857), **options)
        assert found.geotransform == pytest.approx(expected.geotransform)
        np.testing.assert_array_equal(found.io.read_array(), expected.io.read_array())

    @pytest.mark.parametrize(
        "options, shape",
        [({}, (2, 4)), ({"touch": False}, (2, 2)), ({"all_touched": True}, (4, 4))],
    )
    def test_the_options_of_the_crop_are_kept(self, options, shape):
        """The cells are 45 degrees wide, so each rule keeps others."""
        variable = self._variable(4322)
        cropped = variable.spatial.crop(_area(4322), **options)
        assert cropped.shape == (2, *shape)

    def test_a_crs_that_is_asked_for_wins(self):
        """`translate(outputSRS=...)` is the caller's choice."""
        variable = self._variable(None)
        assert variable.vector.translate(outputSRS="EPSG:4269").epsg == 4269


class TestVariableCutlineCropSRS:
    """`crop` on a NetCDF variable stamps its CRS before the cutline warp (issue #629)."""

    def _crop(self):
        """Wrap ``tos`` to -180..180 and crop it by the Gulf/Caribbean polygon."""
        nc = NetCDFBase.read_file(FIXTURE)
        tos = nc.get_variable("tos").spatial.wrap_longitude()
        aoi = FeatureCollection(gpd.GeoDataFrame(geometry=[Polygon(REGION)], crs=4326))
        return tos.crop(aoi)

    def test_no_missing_raster_srs_warning(self):
        """The cutline crop logs no "source raster dataset does not [have a SRS]" warning.

        Test scenario:
            Capture the GDAL logger across the wrapped-variable cutline crop and
            assert nothing mentions the missing-raster-SRS cutline warning.
        """
        handler = _Capture()
        gdal_logger = logging.getLogger(GDAL_LOGGER)
        gdal_logger.addHandler(handler)
        try:
            self._crop()
        finally:
            gdal_logger.removeHandler(handler)
        offending = [
            m for m in handler.messages if "SRS" in m or "cutline" in m.lower()
        ]
        assert not offending, f"cutline SRS warning logged: {offending}"

    def test_crop_result_is_correct(self):
        """The crop clips to the polygon's extent on the wrapped (-180..180) grid.

        Test scenario:
            The Gulf/Caribbean polygon spans lon -98..-60 and lat 8..31; the
            cropped variable's bounds match that window and it stays EPSG:4326.
        """
        result = self._crop()
        bounds = [round(b, 1) for b in result.total_bounds]
        assert result.epsg == 4326, f"expected EPSG:4326, got {result.epsg}"
        assert bounds == [-98.0, 8.0, -60.0, 30.0], f"unexpected crop bounds: {bounds}"

    def test_result_raster_carries_projection(self):
        """The cropped variable's raster carries a non-empty projection.

        Test scenario:
            After the fix stamps the source CRS, the warp output is a normal
            georeferenced raster — its GDAL projection string is populated rather
            than empty.
        """
        result = self._crop()
        assert result._raster.GetProjection(), "result raster has no projection set"
