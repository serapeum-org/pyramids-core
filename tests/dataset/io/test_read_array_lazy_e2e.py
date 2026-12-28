"""A chunked read of a raster file, with the installed `pyramids-lazy` (#2052).

Marked `lazy`, so it runs only in the `e2e` environment, through the `mesh_lazy` row of `tests.yml`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyramids.dataset import Dataset, GeoReference

pytestmark = pytest.mark.lazy

_DATA = Path(__file__).resolve().parents[2] / "data"


@pytest.mark.parametrize(
    "name", ["acc4000.tif", "geotiff/era5_land_monthly_averaged.tif"]
)
@pytest.mark.parametrize("squeeze", [True, False])
@pytest.mark.parametrize("band", [None, 0])
def test_a_lazy_read_has_the_shape_and_values_of_the_eager_one(name, squeeze, band):
    """`squeeze` and `band` mean the same with `chunks=` as without."""
    dataset = Dataset.read_file(str(_DATA / name))
    eager = dataset.io.read_array(band=band, squeeze=squeeze)
    lazy = dataset.io.read_array(band=band, squeeze=squeeze, chunks=2)
    assert lazy.shape == eager.shape
    if band is None and not squeeze:
        assert lazy.shape == dataset.shape
    np.testing.assert_array_equal(lazy.compute(), eager)


@pytest.mark.parametrize("chunks", [(1, 5, 7), {0: 1, 1: 5, 2: 7}])
def test_chunks_count_the_axes_of_the_array_that_is_returned(chunks):
    """One band read with its axis takes the `(bands, rows, columns)` that several bands take."""
    read = Dataset.read_file(str(_DATA / "acc4000.tif")).io.read_array
    lazy = read(chunks=chunks, squeeze=False)
    assert lazy.chunks == ((1,), (5, 5, 3), (7, 7))
    np.testing.assert_array_equal(lazy.compute(), read(squeeze=False))


def test_a_packed_band_is_unpacked_on_the_three_axes(tmp_path):
    """The recipe of the band broadcasts over a lazy read that keeps the axis."""
    dataset = Dataset.from_array(
        np.array([[100, 200]], dtype="int16"),
        geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
        path=str(tmp_path / "packed.tif"),
    )
    dataset.bands.scale = [0.01]
    lazy = dataset.io.read_array(chunks=(1, 1, 1), squeeze=False)
    assert lazy.compute().tolist() == [[[1.0, 2.0]]]
