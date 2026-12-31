"""What `finalize_zarr_metadata` writes into a Zarr store, `read_geobox` reads back."""

import numpy as np
import pytest

from pyramids.base.crs import sr_from_epsg, sr_from_wkt
from pyramids.dataset.ops import _geobox_zarr

try:
    import zarr
except ImportError:
    zarr = None

pytestmark = [pytest.mark.lazy, pytest.mark.zarr]
GT = (100.0, 2.0, 0.0, 50.0, 0.0, -2.0)


def _store(epsg: int | None, *, with_geotransform: bool = True) -> "zarr.Group":
    """A store with a 3 by 4 array `data` and the geobox of `epsg`."""
    store = zarr.storage.MemoryStore()
    zarr.open_group(store, mode="w").create_array("data", data=np.ones((3, 4)))
    wkt = "" if epsg is None else sr_from_epsg(epsg).ExportToWkt()
    _geobox_zarr.finalize_zarr_metadata(
        store,
        root_attrs={},
        data_attrs={},
        epsg=epsg,
        geotransform=GT,
        crs_wkt=wkt,
        rows=3,
        cols=4,
        dims=["y", "x"],
    )
    group = zarr.open_group(store, mode="r+")
    if not with_geotransform:
        attrs = dict(group["spatial_ref"].attrs)
        attrs.pop("GeoTransform")
        group["spatial_ref"].attrs.put(attrs)
    return group


@pytest.mark.parametrize("epsg", [4326, 32636])
def test_the_grid_and_the_crs_come_back(epsg):
    box = _geobox_zarr.read_geobox(_store(epsg))
    assert tuple(box["geotransform"]) == GT
    assert sr_from_wkt(_geobox_zarr.geobox_crs(box)).IsSame(sr_from_epsg(epsg))


def test_a_store_without_a_crs_says_so():
    box = _geobox_zarr.read_geobox(_store(None))
    assert tuple(box["geotransform"]) == GT
    assert _geobox_zarr.geobox_crs(box) is None


def test_the_grid_is_rebuilt_from_x_and_y_when_it_is_not_stored():
    box = _geobox_zarr.read_geobox(_store(4326, with_geotransform=False))
    assert tuple(box["geotransform"]) == pytest.approx(GT)


@pytest.mark.parametrize(
    "declared, other_shape",
    [(True, (2, 3, 4)), (False, (4,))],
    ids=["by its grid mapping", "by its dimensions"],
)
def test_the_data_array_is_told_from_another_one(declared, other_shape):
    """The data is the array with a grid mapping, or else the one with the most dimensions.

    Args:
        declared: Whether `rain` keeps the attribute that names its grid mapping.
        other_shape: The shape of the array beside it.

    Test scenario:
        An array called `data` is taken by its name alone, so these have other names. `quality` would win if
        the rule in question were not there: it has more dimensions than `rain`, or it comes first by name.
    """
    group = zarr.open_group(zarr.storage.MemoryStore(), mode="w")
    group.create_array("rain", data=np.ones((3, 4)))
    group.create_array("quality", data=np.ones(other_shape))
    _geobox_zarr.write_geobox(
        group,
        data_name="rain",
        epsg=4326,
        geotransform=GT,
        crs_wkt=sr_from_epsg(4326).ExportToWkt(),
        rows=3,
        cols=4,
        dims=["y", "x"],
    )
    if not declared:
        del group["rain"].attrs["grid_mapping"]
    assert _geobox_zarr.detect_data_var(group) == "rain"
