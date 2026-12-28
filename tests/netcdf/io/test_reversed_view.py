"""Whole bands of a variable stored from south to north, or from east to west (#2101, #2100).

Such a variable is shown through a reversed GDAL view. GDAL reads that view slowly, and in some
layouts not at all, so its bands are read from the rows as stored and turned around in NumPy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.core

STEPS, ROWS, COLUMNS = 3, 20, 24
REVERSED = [("lat",), ("lon",), ("lat", "lon")]


def _write(path: Path, reversed_axes: tuple[str, ...], chunks: str | None) -> Path:
    """`v` on `(t, lat, lon)`, the same values on the map however the axes run in the file.

    A chunked one declares a no-data value, which no cell has. The other declares none.
    """
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    sizes = {"t": STEPS, "lat": ROWS, "lon": COLUMNS}
    dims = {n: root.CreateDimension(n, None, None, size) for n, size in sizes.items()}
    lat = 19.5 - 0.5 * np.arange(ROWS)
    lon = 30.0 + 0.5 * np.arange(COLUMNS)
    values = (np.arange(STEPS * ROWS * COLUMNS) % 7.0).reshape(STEPS, ROWS, COLUMNS)
    if "lat" in reversed_axes:
        lat, values = lat[::-1], values[:, ::-1]
    if "lon" in reversed_axes:
        lon, values = lon[::-1], values[:, :, ::-1]
    for name, unit, axis in (
        ("lat", "degrees_north", lat),
        ("lon", "degrees_east", lon),
    ):
        array = root.CreateMDArray(name, [dims[name]], number)
        array.SetUnit(unit)
        array.Write(np.ascontiguousarray(axis))
    options = [f"BLOCKSIZE={chunks}"] if chunks else []
    array = root.CreateMDArray("v", list(dims.values()), number, options)
    if chunks:
        array.SetNoDataValueDouble(-999)
    array.Write(np.ascontiguousarray(values))
    return path


@pytest.fixture(params=REVERSED, ids="-".join)
def reversed_axes(request) -> tuple[str, ...]:
    """The axes that run the other way in the file than on the map."""
    return request.param


@pytest.fixture(params=[None, "1,8,8"], ids=["contiguous", "chunked"])
def chunks(request) -> str | None:
    """The chunk shape of the variable in the file."""
    return request.param


@pytest.fixture
def variable(tmp_path, reversed_axes, chunks):
    """The variable, read from a file."""
    path = _write(tmp_path / "reversed.nc", reversed_axes, chunks)
    return NetCDF.read_file(path).get_variable("v")


@pytest.fixture
def as_drawn(tmp_path):
    """The same variable from a file whose axes run as they do on the map."""
    path = _write(tmp_path / "drawn.nc", (), None)
    return NetCDF.read_file(path).get_variable("v")


@pytest.fixture
def through_the_view(variable, monkeypatch) -> list[int]:
    """The bands of the reversed view whose values are read, by number."""
    view = variable._raster
    seen = []

    def watch(name):
        call = getattr(gdal.Band, name)

        def recording(band, *args, **kwargs):
            owner = band.GetDataset()
            if owner is not None and owner.this == view.this:
                seen.append(band.GetBand())
            return call(band, *args, **kwargs)

        monkeypatch.setattr(gdal.Band, name, recording)

    # A mask band does not say which raster it is of, so asking for it counts as reading it.
    watch("ReadAsArray")
    watch("GetMaskBand")
    view.GetRasterBand(1).ReadAsArray()
    view.GetRasterBand(2).GetMaskBand()
    assert seen == [1, 2], "a read of the view has to be seen"
    seen.clear()
    return seen


@pytest.mark.parametrize(
    "read",
    [
        lambda v: v.read_array(),
        lambda v: v.read_array(band=2),
        lambda v: v.read_array(squeeze=False),
        lambda v: np.ma.filled(v.read_array(masked=True), -1),
        lambda v: v.isel(t=1).read_array(),
        lambda v: v.isel(t=[0, 2]).read_array(),
        lambda v: v.analysis.apply(np.sqrt).read_array(),
        lambda v: v.analysis.get_mask(1),
        lambda v: v.analysis.read_masks(),
    ],
    ids="all band unsqueezed masked step steps apply mask masks".split(),
)
def test_whole_bands_come_from_the_rows_as_stored(
    variable, as_drawn, through_the_view, read
):
    """The values are those of the file drawn the other way, and none passes the reversed view."""
    values = read(variable)
    np.testing.assert_array_equal(values, read(as_drawn))
    assert values.flags["C_CONTIGUOUS"]
    assert through_the_view == []
    assert not variable._md_view_materialized, "the variable was copied into memory"


def test_polygons_are_those_of_the_band_as_drawn(variable, as_drawn):
    """GDAL could not read a chunked band from south to north: `arrayStartIdx[1] ... < 0`."""
    polygons = variable.vector.to_polygons(band=1)
    expected = as_drawn.vector.to_polygons(band=1)
    assert len(polygons) == len(expected) > 100
    assert polygons.drop(columns="geometry").equals(expected.drop(columns="geometry"))
    assert polygons.geometry.geom_equals(expected.geometry).all()
    assert polygons.crs == expected.crs
    assert not variable._md_view_materialized, "the other bands were copied too"


def test_contours_do_not_fail_after_statistics_were_saved(
    tmp_path, reversed_axes, chunks, as_drawn
):
    """GDAL writes them beside the file, and then reads the band for contours in another way."""
    path = _write(tmp_path / "reversed.nc", reversed_axes, chunks)
    NetCDF.read_file(path).get_variable("v").stats()
    assert (tmp_path / "reversed.nc.aux.xml").exists()
    variable = NetCDF.read_file(path).get_variable("v")
    lines = variable.vector.contour(interval=2, band=1)
    assert len(lines) == len(as_drawn.vector.contour(interval=2, band=1)) > 50
    assert not variable._md_view_materialized, "the other bands were copied too"


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"distance_units": "GEO"},
        {"target_values": [5], "max_distance": 2, "nodata": -1},
    ],
    ids=["cells", "degrees", "targets"],
)
def test_proximity_is_that_of_the_band_as_drawn(variable, as_drawn, options):
    """It failed on the same layouts as the polygons."""
    distance = variable.analysis.proximity(band=1, **options)
    expected = as_drawn.analysis.proximity(band=1, **options)
    np.testing.assert_array_equal(distance.read_array(), expected.read_array())
    assert distance.geotransform == pytest.approx(expected.geotransform)
    assert distance.epsg == expected.epsg
    assert not variable._md_view_materialized, "the other bands were copied too"


def test_the_rows_as_stored_are_opened_once(tmp_path, monkeypatch):
    """GDAL builds every band to open them, so once per band took 34 s for 400 bands."""
    path = _write(tmp_path / "reversed.nc", ("lat",), None)
    variable = NetCDF.read_file(path).get_variable("v")
    opened = []
    as_classic = gdal.MDArray.AsClassicDataset

    def recording(array, *args, **kwargs):
        opened.append(array.GetName())
        return as_classic(array, *args, **kwargs)

    monkeypatch.setattr(gdal.MDArray, "AsClassicDataset", recording)
    for band in range(STEPS):
        variable.read_array(band=band)
    variable.analysis.apply(np.sqrt)
    assert opened == ["v"]


@pytest.mark.parametrize("how", ["closed", "copied", "changed"])
def test_the_rows_as_stored_are_let_go(tmp_path, how):
    """They would keep the file open, or give its values after the variable has others."""
    path = _write(tmp_path / "reversed.nc", ("lat",), None)
    variable = NetCDF.read_file(path).get_variable("v")
    before = variable.read_array(band=0)
    if how == "closed":
        variable.close()
    elif how == "copied":
        variable.read_array(window=[0, 0, 2, 2])
        np.testing.assert_array_equal(variable.read_array(band=0), before)
    else:
        variable.analysis.apply(lambda values: values * 0 + 7, inplace=True)
        assert (variable.read_array(band=0) == 7).all()
    assert variable._stored_rows is None


def test_a_no_data_value_set_in_front_of_the_file_decides_the_mask(tmp_path):
    """The file's own value would mark other cells."""
    path = _write(tmp_path / "reversed.nc", ("lat",), None)
    variable = NetCDF.read_file(path).get_variable("v")
    variable._view_source = variable._raster
    variable._raster = gdal.Translate("", variable._raster, format="VRT")
    assert variable.analysis.get_mask(0).all(), "the file marks no cell"
    variable._raster.GetRasterBand(1).SetNoDataValue(3)
    np.testing.assert_array_equal(
        variable.analysis.get_mask(0) == 0, variable.read_array(band=0) == 3
    )
