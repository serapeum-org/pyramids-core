"""The four raster OGC readers reproject and write a fetched raster in the same way."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from pyramids.dataset import Dataset
from pyramids.ogc import OgcOutput

pytestmark = pytest.mark.core

BBOX = (2.0, 48.0, 6.0, 51.0)
READERS = {
    "from_wcs": {"coverage": "c"},
    "from_ogc_coverages": {"coverage": "c", "resolution": 0.1},
    "from_wms": {"layers": "c", "size": (40, 30)},
    "from_wmts": {"layer": "c"},
}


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


@pytest.mark.usefixtures("one_source")
@pytest.mark.parametrize("reader", READERS)
class TestOgcOutput:
    """`output` takes a path, or an `OgcOutput` with the CRS and the resampling method."""

    @staticmethod
    def _read(reader: str, **options) -> tuple:
        """What one reader returns, in a form that compares."""
        dataset = getattr(Dataset, reader)(
            "https://h/ogc", bbox=BBOX, **READERS[reader], **options
        )
        return dataset.io.read_array().tobytes(), dataset.geotransform, dataset.crs

    def test_both_forms_give_the_same_raster_and_file(self, tmp_path, reader):
        separate, grouped = tmp_path / "separate.tif", tmp_path / "grouped.tif"
        expected = self._read(
            reader, output=separate, output_crs="EPSG:32631", resample="bilinear"
        )
        output = OgcOutput(grouped, crs="EPSG:32631", resample="bilinear")
        assert self._read(reader, output=output) == expected
        assert grouped.read_bytes() == separate.read_bytes()

    def test_the_defaults_give_the_same_raster(self, reader):
        assert self._read(reader, output=OgcOutput()) == self._read(reader)

    @pytest.mark.parametrize(
        "extra", [{"output_crs": "EPSG:3857"}, {"resample": "cubic"}], ids=str
    )
    def test_both_forms_at_once_are_refused(self, reader, extra):
        with pytest.raises(ValueError, match=f"output= or .* got {next(iter(extra))}="):
            self._read(reader, output=OgcOutput(), **extra)

    def test_the_keyword_defaults_are_the_field_defaults(self, reader):
        parameters = inspect.signature(getattr(Dataset, reader)).parameters
        output = OgcOutput()
        assert parameters["output"].default == output.path
        assert parameters["output_crs"].default == output.crs
        assert parameters["resample"].default == output.resample
