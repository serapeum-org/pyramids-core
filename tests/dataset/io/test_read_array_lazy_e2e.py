"""A chunked read of a raster file, with the installed `pyramids-lazy` (#2052).

Marked `lazy`, so it runs only in the `e2e` environment, through the `mesh_lazy` row of `tests.yml`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyramids.dataset import Dataset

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
