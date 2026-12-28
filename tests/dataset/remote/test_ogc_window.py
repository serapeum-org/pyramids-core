"""`OgcWindow` in place of `bbox` reads what the separate keywords read."""

from __future__ import annotations

import inspect

import pytest

from pyramids.dataset import Dataset
from pyramids.ogc import OgcWindow

pytestmark = pytest.mark.core

BBOX = (2.5, 48.5, 5.0, 50.5)
READERS = {
    "from_wcs": {"coverage": "c"},
    "from_ogc_coverages": {"coverage": "c"},
    "from_wms": {"layers": "c"},
    "from_wmts": {"layer": "c"},
}
#: `from_wms` has no default size, so it needs the resolution of every call.
SIZED = {"resolution": 0.25}


def _read(reader: str, bbox, **options) -> tuple:
    """What one reader returns, in a form that compares."""
    dataset = getattr(Dataset, reader)(
        "https://h/ogc", bbox=bbox, **READERS[reader], **options
    )
    return dataset.io.read_array().tobytes(), dataset.geotransform, dataset.crs


@pytest.mark.usefixtures("one_source")
@pytest.mark.parametrize("reader", READERS)
class TestOgcWindow:
    """The box, its CRS and the resolution, as keywords or as one object."""

    def test_both_forms_read_the_same_window(self, reader):
        window = OgcWindow(BBOX, resolution=0.25)
        assert _read(reader, window) == _read(reader, BBOX, **SIZED)

    def test_the_defaults_read_the_same_window(self, reader):
        size = {"size": (10, 8)} if reader == "from_wms" else {}
        assert _read(reader, OgcWindow(BBOX), **size) == _read(reader, BBOX, **size)

    def test_both_forms_at_once_are_refused(self, reader):
        with pytest.raises(ValueError, match="bbox= or .* got resolution="):
            _read(reader, OgcWindow(BBOX), resolution=0.5)

    def test_the_keyword_defaults_are_the_field_defaults(self, reader):
        parameters = inspect.signature(getattr(Dataset, reader)).parameters
        window = OgcWindow(BBOX)
        assert parameters["resolution"].default == window.resolution
        if "crs" in parameters:
            assert parameters["crs"].default == window.crs


@pytest.mark.usefixtures("one_source")
@pytest.mark.parametrize("reader", ["from_wcs", "from_wmts"])
def test_the_crs_of_the_window_is_used(reader):
    """A box in another CRS is reprojected, whichever way the CRS was given."""
    metres = (333958.0, 6274861.0, 445278.0, 6446276.0)
    grouped = _read(reader, OgcWindow(metres, crs="EPSG:3857"))
    assert grouped == _read(reader, metres, crs="EPSG:3857")
    _, geotransform, _ = grouped
    assert geotransform[0] == pytest.approx(3.0, abs=0.11)


@pytest.mark.usefixtures("one_source")
def test_the_ogc_api_reader_refuses_another_crs():
    """`from_ogc_coverages` has no `crs`, so a window that names one cannot be honoured."""
    with pytest.raises(ValueError, match="lon/lat.*got 'EPSG:3857'"):
        _read("from_ogc_coverages", OgcWindow((0, 0, 1, 1), crs="EPSG:3857"))
