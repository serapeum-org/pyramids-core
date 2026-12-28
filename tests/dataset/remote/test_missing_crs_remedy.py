"""A coverage or layer without a CRS: the error names an argument that the reader accepts."""

from __future__ import annotations

import inspect
import re

import numpy as np
import pytest
from osgeo import gdal

from pyramids.dataset import Dataset, _ogc_coverages, _wcs, _wms
from pyramids.errors import OGCAPIError, WCSError, WMSError

BBOX = (2.0, 2.0, 4.0, 4.0)

#: Reader, its error type, the argument naming the source, and the argument that supplies a CRS.
READERS = [
    pytest.param("from_wcs", WCSError, "coverage", "coverage_crs", id="wcs"),
    pytest.param(
        "from_ogc_coverages", OGCAPIError, "coverage", "coverage_crs", id="ogc-api"
    ),
    pytest.param("from_wmts", WMSError, "layer", "layer_crs", id="wmts"),
]


@pytest.fixture
def crs_less_service(monkeypatch):
    """Every reader opens the same 10 x 10 degree raster that has no spatial reference."""
    raster = gdal.GetDriverByName("MEM").Create("", 20, 20, 1, gdal.GDT_Float32)
    raster.SetGeoTransform((0.0, 0.5, 0.0, 10.0, 0.0, -0.5))
    raster.GetRasterBand(1).WriteArray(np.arange(400, dtype="float32").reshape(20, 20))
    monkeypatch.setattr(_wcs, "_get_capabilities", lambda *_a: (None, frozenset()))
    monkeypatch.setattr(_wcs, "_open_service", lambda *_a: raster)
    monkeypatch.setattr(_ogc_coverages, "_get_collections", lambda *_a: frozenset())
    monkeypatch.setattr(_ogc_coverages, "_open_coverage", lambda *_a: raster)
    monkeypatch.setattr(_wms, "_open", lambda *_a: raster)


@pytest.mark.parametrize(("reader", "error", "source", "remedy"), READERS)
def test_the_error_names_an_argument_the_reader_accepts(
    crs_less_service, reader, error, source, remedy
):
    """The message says which argument to pass, and that argument exists on the reader.

    Test scenario:
        `from_ogc_coverages` said only that the CRS was missing, and `from_wmts` recommended
        `coverage_crs=`, which it rejects with a `TypeError`.
    """
    read = getattr(Dataset, reader)
    with pytest.raises(error, match="no resolvable spatial reference") as caught:
        read("https://h/service", bbox=BBOX, **{source: "src"})
    advised = re.findall(r"Pass (\w+)=", str(caught.value))
    assert advised == [remedy], f"{reader} advised {advised}: {caught.value}"
    assert remedy in inspect.signature(read).parameters


@pytest.mark.parametrize(("reader", "error", "source", "remedy"), READERS)
def test_following_the_advice_reads_the_source(
    crs_less_service, reader, error, source, remedy
):
    """Passing the advised argument gives a raster in that CRS."""
    read = getattr(Dataset, reader)
    dataset = read(
        "https://h/service", bbox=BBOX, **{source: "src", remedy: "EPSG:4326"}
    )
    assert dataset.epsg == 4326
    assert dataset.bounds.total_bounds.tolist() == pytest.approx(list(BBOX))


@pytest.mark.parametrize(("reader", "error", "source", "remedy"), READERS)
def test_a_bad_value_is_reported_under_its_own_name(
    crs_less_service, reader, error, source, remedy
):
    """A CRS that cannot be read is blamed on the argument the caller passed."""
    with pytest.raises(ValueError, match=f"^{remedy} could not be interpreted"):
        getattr(Dataset, reader)(
            "https://h/service", bbox=BBOX, **{source: "src", remedy: "not-a-crs"}
        )


def test_the_ogc_api_error_still_names_the_coverage(crs_less_service):
    """`from_ogc_coverages` keeps the coverage name that its message had before."""
    with pytest.raises(OGCAPIError, match="'elevation'") as caught:
        Dataset.from_ogc_coverages("https://h/ogc", coverage="elevation", bbox=BBOX)
    assert "Pass coverage_crs=" in str(caught.value.__cause__)
