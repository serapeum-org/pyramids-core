"""Writing labels that neither rise nor fall all the way says so, and which ones (#2129).

CF requires it of a dimension's coordinate. The labels are the caller's, so they are written as they
are: refusing them would break who has them for a reason.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF
from pyramids.netcdf._mdim import unordered_coordinates

pytestmark = pytest.mark.core

PLACE = GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=4326)


def _cube(labels, path=None) -> NetCDF:
    """Three levels of a small grid, with these labels."""
    return NetCDF.from_array(
        np.arange(60.0).reshape(3, 4, 5),
        geo_ref=PLACE,
        variable_name="v",
        dims=ExtraDimensions(name="level", values=labels),
        path=path,
    )


def _labels(path) -> list:
    """The labels in a file."""
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    return root.OpenMDArray("level").ReadAsArray().tolist()


WAYS = {
    "to_file": lambda labels, path: _cube(labels).to_file(path),
    "copy": lambda labels, path: _cube(labels).copy(path),
    "from_array": lambda labels, path: _cube(labels, path),
    "an operation": lambda labels, path: _cube(labels).to_crs(3857, path=path),
    "a variable": lambda labels, path: _cube(labels).get_variable("v").to_file(path),
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("labels", [[3.0, 1.0, 2.0], [1.0, 1.0, 2.0]])
def test_the_dimension_is_named(way, labels, tmp_path):
    """Once, on the caller's line, and the labels are written."""
    path = tmp_path / "out.nc"
    with pytest.warns(UserWarning, match="'level'.*CF requires") as caught:
        made = WAYS[way](labels, path)
    del made
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert _labels(path) == labels


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("labels", [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [7, 9, 10]])
def test_ordered_labels_are_written_without_a_word(way, labels, tmp_path):
    """Up or down."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        made = WAYS[way](labels, tmp_path / "out.nc")
    del made
    assert _labels(tmp_path / "out.nc") == labels


def test_a_store_in_memory_says_nothing():
    """Members may be chosen in any order; only a file claims to follow CF."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        picked = _cube([1.0, 2.0, 3.0]).isel(level=[2, 0, 1])
    assert picked.get_variable("v").band_count == 3


@pytest.mark.interop
def test_from_xarray_warns_for_a_file_that_was_asked_for(tmp_path):
    """And not for the temporary one behind the store that it gives back without a path."""
    # The module is `core`, whose wheel jobs have no xarray; the marker keeps this out of them.
    import xarray as xr

    cube = xr.Dataset(
        {"v": (("level", "y", "x"), np.ones((3, 2, 2)))},
        coords={"level": [3.0, 1.0, 2.0], "y": [1.0, 0.0], "x": [0.0, 1.0]},
    )
    with pytest.warns(UserWarning, match="'level'.*CF requires"):
        NetCDF.from_xarray(cube, path=tmp_path / "out.nc")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store = NetCDF.from_xarray(cube)
    assert store.get_variable("v").band_count == 3


@pytest.mark.parametrize(
    "values, dtype, ordered",
    [
        ([1, 2, 3], gdal.GDT_Byte, True),
        ([3, 2, 1], gdal.GDT_Byte, True),
        ([3, 1, 2], gdal.GDT_Byte, False),
        ([10**18, 10**18 + 1, 10**18 + 2], gdal.GDT_Int64, True),
        ([1.0, float("nan"), 3.0], gdal.GDT_Float64, False),
        ([2.0, 2.0], gdal.GDT_Float64, False),
        ([5.0], gdal.GDT_Float64, True),
    ],
)
def test_the_order_is_exact(values, dtype, ordered):
    """Of unsigned numbers, of dates in nanoseconds, and of a missing label."""
    store = gdal.GetDriverByName("MEM").CreateMultiDimensional("store")
    root = store.GetRootGroup()
    level = root.CreateDimension("level", None, None, len(values))
    kind = gdal.ExtendedDataType.Create(dtype)
    stored = np.array(
        values, gdal.GetDataTypeName(dtype).lower().replace("byte", "uint8")
    )
    root.CreateMDArray("level", [level], kind).Write(stored)
    assert unordered_coordinates(root) == ([] if ordered else ["level"])


def test_a_store_without_records_is_saved(tmp_path):
    """GDAL refuses to read an empty coordinate, which is in order anyway."""
    path = tmp_path / "empty.nc"
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    time = root.CreateDimension("time", None, None, 0, ["UNLIMITED=YES"])
    axes = [root.CreateDimension(name, None, None, 2) for name in ("lat", "lon")]
    root.CreateMDArray("time", [time], number)
    root.CreateMDArray("v", [time, *axes], number)
    root.CreateMDArray("w", axes, number).Write(np.ones((2, 2)))
    del root, time, axes, store
    NetCDF.read_file(path).to_file(tmp_path / "saved.nc")
    saved = NetCDF.read_file(tmp_path / "saved.nc")
    assert saved.dimension_sizes["time"] == 0
    assert saved.get_variable("w").read_array().tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_only_a_numeric_coordinate_counts():
    """Not text, not another variable on the dimension; and one in a group is named by its path."""
    store = gdal.GetDriverByName("MEM").CreateMultiDimensional("store")
    root = store.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    name = root.CreateDimension("name", None, None, 2)
    text = root.CreateMDArray("name", [name], gdal.ExtendedDataType.CreateString())
    text.Write(["b", "a"])
    root.CreateMDArray("other", [name], number).Write(np.array([2.0, 2.0]))
    group = root.CreateGroup("deep")
    step = group.CreateDimension("step", None, None, 2)
    group.CreateMDArray("step", [step], number).Write(np.array([2.0, 2.0]))
    assert unordered_coordinates(root) == ["deep/step"]
