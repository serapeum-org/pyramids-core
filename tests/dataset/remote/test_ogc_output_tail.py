"""The four raster OGC readers reproject and write a fetched raster in the same way."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr

from pyramids.dataset import Dataset, _ogc_coverages, _wcs, _wms

pytestmark = pytest.mark.core

BBOX = (2.0, 48.0, 6.0, 51.0)
READERS = {
    "from_wcs": {"coverage": "c"},
    "from_ogc_coverages": {"coverage": "c", "resolution": 0.1},
    "from_wms": {"layers": "c", "size": (40, 30)},
    "from_wmts": {"layer": "c"},
}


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


@pytest.mark.usefixtures("one_source")
class TestTheTailIsShared:
    """The readers differ in how they fetch, not in what they do with the result."""

    @pytest.mark.parametrize("resample", ["nearest", "bilinear", "average"])
    @pytest.mark.parametrize("output_crs", [None, "EPSG:3857", "EPSG:32631"])
    def test_same_raster_and_same_file(self, tmp_path, output_crs, resample):
        """Values, grid, CRS, no-data and the bytes of the written file agree."""
        results = {}
        for reader, own in READERS.items():
            path = tmp_path / f"{reader}.tif"
            dataset = getattr(Dataset, reader)(
                "https://h/ogc",
                bbox=BBOX,
                output_crs=output_crs,
                resample=resample,
                output=path,
                **own,
            )
            results[reader] = (
                dataset.io.read_array().tobytes(),
                dataset.geotransform,
                dataset.crs,
                dataset.no_data_value,
                path.read_bytes(),
            )
        reference = results.pop("from_wcs")
        assert results == dict.fromkeys(results, reference)

    @pytest.mark.parametrize("reader", READERS)
    def test_nothing_is_written_without_a_path(self, tmp_path, monkeypatch, reader):
        """`output=None` returns the raster and leaves the disk alone."""
        monkeypatch.chdir(tmp_path)
        getattr(Dataset, reader)("https://h/ogc", bbox=BBOX, **READERS[reader])
        assert list(Path(tmp_path).iterdir()) == []

    def test_wcs_resamples_in_the_native_crs(self):
        """A WCS `resolution` without `output_crs` still resamples the fetched grid."""
        dataset = Dataset.from_wcs(
            "https://h/ogc", coverage="c", bbox=BBOX, resolution=0.2
        )
        assert dataset.epsg == 4326
        assert (dataset.columns, dataset.rows) == (20, 15)
