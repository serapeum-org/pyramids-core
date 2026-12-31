"""What lies along the latitude stays at its place when the rows are written the other way round.

Many files store their rows from the south. A result has them from the north, and a series on that
axis was copied as it was, so the value of the south was at the label of the north.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.core

DATA = Path(__file__).parents[2] / "data" / "netcdf"
WRF = DATA / "none__17v__1d1-2d5-3d6-4d5__stag-str.nc"
LATITUDES = [10.0, 20.0, 30.0, 40.0]


def _write(path: Path, latitudes: np.ndarray) -> None:
    """A grid with what lies along its latitude: each cell of all of it holds the latitude."""
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = []
    for name, labels, unit in (
        ("time", np.arange(3.0), "days since 2001-01-01"),
        ("lat", latitudes, "degrees_north"),
        ("lon", np.array([0.0, 10.0, 20.0]), "degrees_east"),
    ):
        axes.append(root.CreateDimension(name, None, None, len(labels)))
        array = root.CreateMDArray(name, axes[-1:], number)
        array.SetUnit(unit)
        array.Write(labels)
    sides = root.CreateDimension("side", None, None, 2)
    for name, dimensions, cells in (
        ("t", axes, np.ones((3, 4, 3)) * latitudes[:, None]),
        ("mask", axes[1:], np.ones((4, 3)) * latitudes[:, None]),
        ("zone", axes[1:2], latitudes),
        ("edges", [axes[1], sides], np.ones((4, 2)) * latitudes[:, None]),
    ):
        root.CreateMDArray(name, dimensions, number).Write(cells.copy())
    text = root.CreateMDArray("name", axes[1:2], gdal.ExtendedDataType.CreateString())
    text.Write([str(one) for one in latitudes])


@pytest.fixture(params=["from the south", "from the north"])
def store(request, tmp_path) -> NetCDF:
    """The file, with its rows from either side."""
    step = 1 if request.param == "from the south" else -1
    _write(tmp_path / "store.nc", np.array(LATITUDES)[::step])
    return NetCDF.read_file(tmp_path / "store.nc")


def _by_latitude(nc: NetCDF, name: str) -> list[float]:
    """The first cell of a variable at each latitude, from the south to the north."""
    root = nc._raster.GetRootGroup()
    array = root.OpenMDArray(name)
    axis = array.GetDimensions()[0]
    labels = axis.GetIndexingVariable().ReadAsArray()
    cells = array.Read() if name == "name" else array.ReadAsArray().reshape(4, -1)[:, 0]
    return [float(cells[row]) for row in np.argsort(labels)]


@pytest.mark.parametrize(
    "operation",
    [
        lambda one: one.cumsum("time"),
        lambda one: one.isel(time=[0, 1]),
        lambda one: one.reduce("time", "mean"),
        lambda one: one.analysis.fillna(0.0),
        lambda one: one.analysis.clip(0.0, 100.0),
    ],
    ids=["cumsum", "isel", "reduce", "fillna", "clip"],
)
def test_what_lies_along_the_latitude(operation, store):
    """A series, the edges of the cells and a text."""
    made = operation(store)
    for name in ("zone", "edges", "name"):
        assert _by_latitude(made, name) == LATITUDES
    rows = made.get_variable("t").read_array()
    assert rows.reshape(-1, 4, 3)[0, :, 0].tolist() == LATITUDES[::-1]


@pytest.mark.parametrize("onto", ["the source", "the result"])
def test_a_variable_that_is_added(onto, store):
    """Between a file and a result of it, in both directions."""
    result = store.cumsum("time")
    one, other = (store.copy(), result) if onto == "the source" else (result, store)
    for name in ("mask", "zone"):
        one.variables.add(other, name)
        assert _by_latitude(one, f"{name}-new") == LATITUDES
    np.testing.assert_array_equal(
        one.get_variable("mask-new").read_array(), one.get_variable("mask").read_array()
    )


def test_the_edges_of_a_gaussian_grid():
    """Its rows are not evenly spaced, and those of a result are."""
    store = NetCDF.read_file(DATA / "cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
    root = store.cumsum("time")._raster.GetRootGroup()
    assert np.all(np.diff(root.OpenMDArray("lat").ReadAsArray()) < 0)
    assert root.OpenMDArray("lat_bnds").ReadAsArray()[0].tolist() == (
        pytest.approx([88.233220, 90.0])
    )


def test_new_dates_move_nothing(store):
    """The labels are others, and what lies along them stays in its order."""
    made = store.copy()
    time = made._raster.GetRootGroup().OpenMDArray("t").GetDimensions()[:1]
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    series = made._raster.GetRootGroup().CreateMDArray("flag", time, number)
    series.Write(np.array([0.0, 1.0, 2.0]))
    made._invalidate_caches()
    made = made.assign_coords(time=[2.0, 1.0, 0.0])
    root = made._raster.GetRootGroup()
    assert root.OpenMDArray("flag").ReadAsArray().tolist() == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("onto", ["the source", "the result"])
def test_rows_without_labels_run_from_the_south(onto):
    """As a WRF file has them, and as they are read."""
    source = NetCDF.read_file(WRF)
    result = source.cumsum("Time")
    wind = source.get_variable("U").read_array()
    np.testing.assert_array_equal(result.get_variable("U").read_array(), wind)
    one, other = (source.copy(), result) if onto == "the source" else (result, source)
    one.variables.add(other, "T2")
    np.testing.assert_array_equal(
        one.get_variable("T2-new").read_array(), other.get_variable("T2").read_array()
    )
