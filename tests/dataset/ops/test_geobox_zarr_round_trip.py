"""What `finalize_zarr_metadata` writes into a Zarr store, `read_geobox` reads back."""

import numpy as np
import pytest

from pyramids.base.crs import sr_from_epsg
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


@pytest.mark.parametrize("epsg", [4326, 32636, None])
def test_the_grid_and_the_crs_come_back(epsg):
    box = _geobox_zarr.read_geobox(_store(epsg))
    assert tuple(box["geotransform"]) == GT
    crs = _geobox_zarr.geobox_crs(box)
    assert (
        (crs is None)
        if epsg is None
        else sr_from_epsg(epsg).IsSame(sr_from_epsg(epsg)) and str(epsg) in str(crs)
    )


def test_the_grid_is_rebuilt_from_x_and_y_when_it_is_not_stored():
    box = _geobox_zarr.read_geobox(_store(4326, with_geotransform=False))
    assert tuple(box["geotransform"]) == pytest.approx(GT)


def test_the_data_array_is_told_from_the_coordinates():
    assert _geobox_zarr.detect_data_var(_store(4326)) == "data"
