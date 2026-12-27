"""Fixtures shared by the tests of the OGC readers."""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal, osr

from pyramids.dataset import _ogc_coverages, _wcs, _wms


@pytest.fixture
def one_source(monkeypatch):
    """Every reader opens the same 0.1 degree raster, with a no-data corner."""
    raster = gdal.GetDriverByName("MEM").Create("", 40, 30, 2, gdal.GDT_Float32)
    raster.SetGeoTransform((2.0, 0.1, 0.0, 51.0, 0.0, -0.1))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    # As the GDAL drivers return it: x is the longitude.
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    raster.SetSpatialRef(srs)
    for band in (1, 2):
        values = np.arange(1200, dtype="float32").reshape(30, 40) * band
        values[:3, :4] = -1.0
        raster.GetRasterBand(band).WriteArray(values)
        raster.GetRasterBand(band).SetNoDataValue(-1.0)
    monkeypatch.setattr(_wcs, "_get_capabilities", lambda *_a: (None, frozenset()))
    monkeypatch.setattr(_wcs, "_open_service", lambda *_a: raster)
    monkeypatch.setattr(_ogc_coverages, "_get_collections", lambda *_a: frozenset())
    monkeypatch.setattr(_ogc_coverages, "_open_coverage", lambda *_a: raster)
    monkeypatch.setattr(_wms, "_open", lambda *_a: raster)
