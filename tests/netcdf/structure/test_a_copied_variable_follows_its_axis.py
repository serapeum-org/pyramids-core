"""What lies along the latitude stays at its place when the rows are written the other way round.

Many files store their rows from the south. A result has them from the north, and a series on that
axis was copied as it was, so the value of the south was at the label of the north.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal
from scipy.io import netcdf_file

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


@pytest.mark.parametrize(
    "operation",
    [
        lambda one: one.crop(bbox=(-5, 5, 25, 45), epsg=4326),
        lambda one: one.resample(5.0),
        lambda one: one.to_crs(3857),
    ],
    ids=["crop", "resample", "to_crs"],
)
def test_after_a_new_grid_all_is_copied_as_it_is(operation, store, tmp_path):
    """The rows are others then, and `lat` is left without labels. So all on it has one order."""
    made = operation(store)
    made.to_file(tmp_path / "made.nc")
    source = store._raster.GetRootGroup()
    for one in (made, NetCDF.read_file(tmp_path / "made.nc")):
        root = one._raster.GetRootGroup()
        for name in ("zone", "edges"):
            np.testing.assert_array_equal(
                root.OpenMDArray(name).ReadAsArray(),
                source.OpenMDArray(name).ReadAsArray(),
            )
        assert root.OpenMDArray("name").Read() == source.OpenMDArray("name").Read()


def test_a_series_on_rows_without_labels():
    """It is turned with the rows that it belongs to, in both directions."""
    memory = gdal.GetDriverByName("MEM").CreateMultiDimensional("")
    root = memory.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = [
        root.CreateDimension(name, None, None, size)
        for name, size in (("time", 2), ("south_north", 4), ("west_east", 3))
    ]
    rows = np.array([3.0, 1.0, 4.0, 2.0])
    root.CreateMDArray("t", axes, number).Write(np.ones((2, 4, 3)) * rows[:, None])
    root.CreateMDArray("zone", axes[1:2], number).Write(rows)
    store = NetCDF(memory)
    result = store.cumsum("time")
    for one in (store, result):
        one.variables.add(result if one is store else store, "zone")
        group = one._raster.GetRootGroup()
        cells = group.OpenMDArray("t").ReadAsArray()[0, :, 0].tolist()
        assert group.OpenMDArray("zone").ReadAsArray().tolist() == cells
        assert group.OpenMDArray("zone-new").ReadAsArray().tolist() == cells


@pytest.mark.parametrize("onto", ["the source", "the result"])
def test_the_labels_are_read_as_they_are_packed(onto):
    """Those of GOES are stored as 0 to 499 with a negative factor, so they run down."""
    source = NetCDF.read_file(DATA / "cf__9v__1d7-2d2__geos__y-desc.nc")
    result = source.analysis.clip(-1e9, 1e9)
    one, other = (source.copy(), result) if onto == "the source" else (result, source)
    one.variables.add(other, "CMI")
    np.testing.assert_allclose(
        one.get_variable("CMI-new").read_array(), other.get_variable("CMI").read_array()
    )


def test_longitudes_across_the_seam(tmp_path):
    """150, 165, -180, -165 run to the east, although the last is less than the first."""
    longitudes = [150.0, 165.0, -180.0, -165.0]
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(
        str(tmp_path / "seam.nc")
    )
    root = dataset.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    time = root.CreateDimension("time", None, None, 2)
    lat = root.CreateDimension("lat", None, None, 2)
    lon = root.CreateDimension("lon", None, None, 4)
    for name, axis, labels, unit in (
        ("time", time, [0.0, 1.0], "days since 2001-01-01"),
        ("lat", lat, [10.0, 0.0], "degrees_north"),
        ("lon", lon, longitudes, "degrees_east"),
    ):
        array = root.CreateMDArray(name, [axis], number)
        array.SetUnit(unit)
        array.Write(np.array(labels))
    root.CreateMDArray("t", [time, lat, lon], number).Write(np.ones((2, 2, 4)))
    root.CreateMDArray("zone", [lon], number).Write(np.array(longitudes))
    del dataset, root, time, lat, lon, axis, array
    store = NetCDF.read_file(tmp_path / "seam.nc")
    for made in (store.cumsum("time"), store * 2.0):
        assert made.get_variable("zone").values.tolist() == longitudes


@pytest.mark.parametrize("step", [1, -1], ids=["from the south", "from the north"])
def test_a_file_that_is_saved_array_by_array(step, tmp_path, monkeypatch):
    """GDAL cannot copy two columns of text in one call. A copy of a store turns nothing."""
    latitudes = np.array(LATITUDES)[::step]
    path = tmp_path / "in.nc"
    with netcdf_file(str(path), "w") as file:
        for name, size in (("lat", 4), ("lon", 2), ("wide", 6), ("narrow", 5)):
            file.createDimension(name, size)
        file.createVariable("t", "d", ("lat", "lon"))[:] = latitudes[:, None]
        for name, word, width in (
            ("station", "KDEN12", "wide"),
            ("report", "METAR", "narrow"),
        ):
            letters = np.array([list(word)] * 4, dtype="S1")
            file.createVariable(name, "c", ("lat", width))[:] = letters
        file.createVariable("lat", "d", ("lat",))[:] = latitudes
        file.createVariable("lon", "d", ("lon",))[:] = [0.0, 10.0]
    copied = []
    by_array = NetCDF._manual_netcdf_copy
    monkeypatch.setattr(
        NetCDF,
        "_manual_netcdf_copy",
        lambda self, path: (copied.append(path), by_array(self, path)),
    )
    source = NetCDF.read_file(path)
    source.to_file(tmp_path / "out.nc")
    assert copied, "GDAL copied the file itself, so this no longer tests the fallback"
    saved = NetCDF.read_file(tmp_path / "out.nc")._raster.GetRootGroup()
    assert saved.OpenMDArray("lat").ReadAsArray().tolist() == latitudes.tolist()
    assert saved.OpenMDArray("t").ReadAsArray()[:, 0].tolist() == latitudes.tolist()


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
