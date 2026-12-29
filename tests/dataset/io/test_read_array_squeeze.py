"""`Dataset.io.read_array(squeeze=...)`: whether a single band keeps its band axis (#2052)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyramids.dataset import Dataset, GeoReference, Window

pytestmark = pytest.mark.core

_DATA = Path(__file__).resolve().parents[2] / "data"
#: Real files, with one band and with nine.
ONE_BAND = "acc4000.tif"
NINE_BANDS = "geotiff/era5_land_monthly_averaged.tif"


@pytest.mark.parametrize("name", [ONE_BAND, NINE_BANDS])
def test_an_unsqueezed_read_has_the_shape_of_the_dataset(name):
    """`squeeze=False` returns `(bands, rows, columns)` whatever the number of bands."""
    dataset = Dataset.read_file(str(_DATA / name))
    assert dataset.io.read_array(squeeze=False).shape == dataset.shape


@pytest.mark.parametrize("name, shape", [(ONE_BAND, (13, 14)), (NINE_BANDS, (9, 3, 2))])
@pytest.mark.parametrize("squeeze", [{}, {"squeeze": True}])
def test_the_default_still_drops_the_axis_of_a_single_band(name, shape, squeeze):
    """Existing callers get the array they got before."""
    assert Dataset.read_file(str(_DATA / name)).io.read_array(**squeeze).shape == shape


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"window": [1, 2, 4, 3]},
        {"out_shape": (5, 6)},
        {"window": Window(-1, -1, 4, 3), "boundless": True},
        {"thread_safe": True},
        {"unpack": False},
        {"masked": True},
        {"masked": True, "out_shape": (5, 6)},
        {"masked": True, "window": Window(-1, -1, 4, 3), "boundless": True},
    ],
    ids=lambda options: " ".join(options) or "plain",
)
def test_every_way_of_reading_keeps_the_axis(options):
    """Only the axis is added: the values, the type and the mask are those of the default."""
    dataset = Dataset.read_file(str(_DATA / ONE_BAND))
    flat = dataset.io.read_array(**options)
    kept = dataset.io.read_array(**options, squeeze=False)
    assert kept.shape == (1, *flat.shape)
    assert kept.dtype == flat.dtype
    assert type(kept) is type(flat)
    np.testing.assert_array_equal(np.ma.getmaskarray(kept)[0], np.ma.getmaskarray(flat))
    np.testing.assert_array_equal(kept[0], flat)


@pytest.mark.parametrize("name, shape", [(ONE_BAND, (13, 14)), (NINE_BANDS, (3, 2))])
def test_a_named_band_is_two_dimensional_either_way(name, shape):
    """`band=0` picks one plane, as an integer index does in NumPy and `band=` on a NetCDF."""
    dataset = Dataset.read_file(str(_DATA / name))
    assert dataset.io.read_array(band=0, squeeze=False).shape == shape


def test_a_packed_band_is_unpacked_before_the_axis_is_added():
    """The recipe of band 0 applies, and the value is the physical one."""
    dataset = Dataset.from_array(
        np.array([[100, 200]], dtype="int16"),
        geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
    )
    dataset.bands.scale = [0.01]
    assert dataset.io.read_array(squeeze=False).tolist() == [[[1.0, 2.0]]]
