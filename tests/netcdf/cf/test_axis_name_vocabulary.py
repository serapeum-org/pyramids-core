"""The NetCDF readers know every axis name `pyramids.base._axes` declares (#2029)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base._axes import AXIS_NAME_FAMILIES, X_AXIS_NAMES, Y_AXIS_NAMES
from pyramids.netcdf import NetCDF
from pyramids.netcdf.cf import detect_axis

pytestmark = pytest.mark.core

#: One `(y, x)` pair for each x spelling, and the two the reader knew that the shared list does not.
PAIRS = [
    (ys[min(index, len(ys) - 1)], x)
    for xs, ys in AXIS_NAME_FAMILIES
    for index, x in enumerate(xs)
] + [("grid_latitude", "grid_longitude"), ("south_north", "west_east")]


def _write(path: Path, dims: dict[str, int], arrays: dict[str, tuple]) -> str:
    """A netCDF file whose arrays carry no attributes, so only their names say what they are."""
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    group = store.GetRootGroup()
    axes = {
        name: group.CreateDimension(name, None, None, size)
        for name, size in dims.items()
    }
    kind = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    for name, (spans, values) in arrays.items():
        array = group.CreateMDArray(name, [axes[span] for span in spans], kind)
        array.Write(np.ascontiguousarray(values, dtype="float64"))
    return str(path)


@pytest.mark.parametrize("name", sorted(X_AXIS_NAMES))
def test_an_x_name_is_detected(name: str):
    """Every declared x spelling, in any case and with stray spaces."""
    assert detect_axis(name, {}) == "X"
    assert detect_axis(f" {name.upper()} ", {}) == "X"


@pytest.mark.parametrize("name", sorted(Y_AXIS_NAMES))
def test_a_y_name_is_detected(name: str):
    """Every declared y spelling."""
    assert detect_axis(name, {}) == "Y"


@pytest.mark.parametrize(
    "name, axis",
    [
        ("time", "T"),
        ("lev", "Z"),
        ("level", "Z"),
        ("depth", "Z"),
        ("height", "Z"),
        ("z", "Z"),
    ],
)
def test_the_other_axes_are_still_detected(name: str, axis: str):
    """The shared list holds horizontal names only, so these stay with the CF reader."""
    assert detect_axis(name, {}) == axis


def test_an_attribute_still_outranks_the_name():
    """A name is the last resort."""
    assert detect_axis("rlon", {"axis": "Y"}) == "Y"


@pytest.mark.parametrize("y_name, x_name", PAIRS)
def test_a_whole_file_operation_finds_the_grid(
    y_name: str, x_name: str, tmp_path: Path
):
    """`cumsum` over a file said `time` was no dimension of any variable."""
    path = _write(
        tmp_path / "grid.nc",
        {"time": 2, y_name: 3, x_name: 4},
        {
            y_name: ([y_name], [30.0, 20.0, 10.0]),
            x_name: ([x_name], [1.0, 2.0, 3.0, 4.0]),
            "t": (["time", y_name, x_name], np.ones((2, 3, 4))),
        },
    )
    total = NetCDF.read_file(path).cumsum("time").get_variable("t").read_array()
    np.testing.assert_array_equal(total[:, 0, 0], [1.0, 2.0])
