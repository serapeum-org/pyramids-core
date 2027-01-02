"""Whole bands of a variable stored from south to north, or from east to west (#2101, #2100).

Such a variable is shown through a reversed GDAL view. GDAL reads that view slowly, and in some
layouts not at all, so its bands are read from the rows as stored and turned around in NumPy.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from osgeo import gdal
from shapely.geometry import Point

from pyramids.dataset import Window
from pyramids.feature import FeatureCollection
from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.core

TEMPERATURE = (
    Path(__file__).parents[2] / "data" / "netcdf" / "cf__5v__1d4-4d1__y-asc.nc"
)
STEPS, ROWS, COLUMNS = 3, 20, 24
REVERSED = [("lat",), ("lon",), ("lat", "lon")]


def _write(
    path: Path,
    reversed_axes: tuple[str, ...],
    chunks: str | None,
    no_data: float | None = None,
) -> Path:
    """`v` on `(t, lat, lon)`, the same values on the map however the axes run in the file.

    A chunked one declares a no-data value, which no cell has. The other declares none, unless
    `no_data` gives one.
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
    if chunks or no_data is not None:
        array.SetNoDataValueDouble(-999 if no_data is None else no_data)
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


def test_polygons_lie_on_their_cells_without_coordinates(tmp_path):
    """GDAL gives the view no place on the map then, and the polygons came back upside down."""
    path = tmp_path / "bare.nc"
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    axes = [
        root.CreateDimension(n, None, None, 3) for n in ("south_north", "west_east")
    ]
    number = gdal.ExtendedDataType.Create(gdal.GDT_Int32)
    root.CreateMDArray("v", axes, number).Write(
        np.arange(1, 10, dtype="int32").reshape(3, 3)
    )
    del axes, root, store
    variable = NetCDF.read_file(path).get_variable("v")
    polygons = variable.vector.to_polygons()
    values = variable.read_array()
    transform = variable.geotransform
    assert len(polygons) == 9
    for value, shape in zip(polygons.iloc[:, 0], polygons.geometry):
        column = int((shape.centroid.x - transform[0]) / transform[1])
        row = int((shape.centroid.y - transform[3]) / transform[5])
        assert values[row, column] == value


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


POINTS = gpd.GeoDataFrame(
    geometry=[Point(31.1, 11.1), Point(40.2, 18.3), Point(33.3, 15.2), Point(50, 50)],
    crs=4326,
)
WINDOWS = [
    Window(1, 2, 5, 3),
    Window(0, 0, COLUMNS, ROWS),
    Window(17, 13, 7, 7),
    Window(23, 19, 1, 1),
    Window(8, 8, 8, 8),
]


@pytest.mark.parametrize(
    "read",
    [
        lambda v: [v.analysis.read_masks(2, window=window) for window in WINDOWS],
        lambda v: [v.analysis.read_masks(window=window) for window in WINDOWS],
        lambda v: [v.analysis.sample(POINTS)],
        lambda v: [v.analysis.sample(POINTS.iloc[[n]]) for n in range(len(POINTS))],
        lambda v: list(v.io.get_tile(7)),
        lambda v: list(v.io.get_tile(COLUMNS)),
        lambda v: [v.cog.point(x, y) for x, y in ((33.1, 12.1), (41.3, 19.4))],
    ],
    ids="mask masks points point tiles tile cell".split(),
)
@pytest.mark.parametrize("chunks", [None, "1,8,8", "1,20,24", "3,7,9"])
def test_a_part_of_a_band_is_that_of_the_band_as_drawn(
    tmp_path, reversed_axes, chunks, read
):
    """GDAL could not read some parts through the reversed view: `arrayStartIdx[1] = 4 >= 3`."""
    drawn = _write(tmp_path / "drawn.nc", (), "1,8,8", no_data=2)
    path = _write(tmp_path / "reversed.nc", reversed_axes, chunks, no_data=2)
    variable = NetCDF.read_file(path).get_variable("v")
    parts = read(variable)
    expected = read(NetCDF.read_file(drawn).get_variable("v"))
    assert len(parts) == len(expected)
    for part, other in zip(parts, expected):
        np.testing.assert_array_equal(part, other)
    assert not variable._md_view_materialized, "the variable was copied into memory"


def test_the_tiles_of_a_variable_with_one_band(tmp_path, reversed_axes):
    """A tile of a raster with one band has no band axis."""
    tiles = []
    for axes in (reversed_axes, ()):
        path = tmp_path / f"{len(axes)}.nc"
        store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
        root = store.GetRootGroup()
        number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
        values = np.arange(48.0).reshape(6, 8)
        dims = []
        for name, unit, stop in (
            ("lat", "degrees_north", 6),
            ("lon", "degrees_east", 8),
        ):
            axis = np.arange(stop, dtype="float64")
            # Rows run from north to south on the map, and columns from west to east.
            flip = (name == "lat") != (name in axes)
            dims.append(root.CreateDimension(name, None, None, stop))
            array = root.CreateMDArray(name, [dims[-1]], number)
            array.SetUnit(unit)
            array.Write(np.ascontiguousarray(axis[::-1] if flip else axis))
            if name in axes:
                values = np.flip(values, len(dims) - 1)
        root.CreateMDArray("v", dims, number).Write(np.ascontiguousarray(values))
        del array, dims, root, store
        tiles.append(list(NetCDF.read_file(path).get_variable("v").io.get_tile(4)))
    assert [tile.shape for tile in tiles[0]] == [(4, 4), (4, 4), (2, 4), (2, 4)]
    for tile, drawn in zip(*tiles, strict=True):
        np.testing.assert_array_equal(tile, drawn)


def test_the_file_is_opened_once_and_no_other_view_of_it_is_built(
    tmp_path, monkeypatch
):
    """A view builds every band, which took 0.7 s for 8760 steps, to read one of them."""
    path = _write(tmp_path / "reversed.nc", ("lat",), None)
    variable = NetCDF.read_file(path).get_variable("v")
    opened, views = [], []
    open_array = gdal.Group.OpenMDArray

    def recording(group, name, *args, **kwargs):
        opened.append(name)
        return open_array(group, name, *args, **kwargs)

    monkeypatch.setattr(gdal.Group, "OpenMDArray", recording)
    monkeypatch.setattr(gdal.MDArray, "AsClassicDataset", lambda *a: views.append(a))
    for band in range(STEPS):
        variable.read_array(band=band)
    assert opened == ["v"]
    variable.analysis.apply(np.sqrt)
    assert views == []


def test_each_band_of_two_dimensions_is_the_one_its_view_shows():
    """The bands run over the times and levels in the order that GDAL gives them."""
    shown = NetCDF.read_file(TEMPERATURE).get_variable("temperature")
    read = NetCDF.read_file(TEMPERATURE).get_variable("temperature")
    assert shown._is_reversed_view()
    assert shown._band_dim_sizes == (4, 3)
    for band in range(shown.band_count):
        np.testing.assert_array_equal(
            read._read_whole_band(band),
            shown._raster.GetRasterBand(band + 1).ReadAsArray(),
        )


@pytest.mark.parametrize("how", ["closed", "copied", "changed"])
def test_the_file_is_let_go(tmp_path, how):
    """Its array would keep the file open, or give its values after the variable has others."""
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
    assert variable._stored_array is None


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


@pytest.mark.parametrize("why", ["it cannot be opened", "it cannot be read"])
def test_the_view_serves_when_the_array_does_not(tmp_path, monkeypatch, why):
    """Slowly, and with the same values."""
    path = _write(tmp_path / "reversed.nc", ("lat",), None)
    expected = NetCDF.read_file(path).get_variable("v").read_array()
    variable = NetCDF.read_file(path).get_variable("v")
    if why == "it cannot be opened":
        variable._gdal_rg_ref = None
    else:

        def refusing(array, *args, **kwargs):
            raise RuntimeError("no values")

        monkeypatch.setattr(gdal.MDArray, "ReadAsArray", refusing)
    assert variable._stored_plane(0) is None
    part = variable._part_reader(0)(0, 0, COLUMNS, ROWS)
    np.testing.assert_array_equal(part, expected[0])
    np.testing.assert_array_equal(variable.read_array(), expected)


@pytest.fixture(scope="module", params=REVERSED, ids="-".join)
def large_file(request, tmp_path_factory) -> Path:
    """`v` on 2 by 180 by 360 cells of one degree, in chunks of a quarter of a map.

    GDAL cannot read some parts of a reversed view of it. A smaller one has no such parts.
    """
    path = tmp_path_factory.mktemp("large") / "large.nc"
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = {"lat": 89.5 - np.arange(180.0), "lon": -179.5 + np.arange(360.0)}
    values = np.arange(2.0 * 180 * 360).reshape(2, 180, 360)
    dims = [root.CreateDimension("t", None, None, 2)]
    for axis, (name, labels) in enumerate(axes.items(), start=1):
        if name in request.param:
            labels, values = labels[::-1], np.flip(values, axis)
        dims.append(root.CreateDimension(name, None, None, labels.size))
        array = root.CreateMDArray(name, dims[-1:], number)
        array.SetUnit("degrees_north" if name == "lat" else "degrees_east")
        array.Write(labels.copy())
    root.CreateMDArray("v", dims, number, ["BLOCKSIZE=1,90,180"]).Write(values.copy())
    return path


@pytest.mark.parametrize("declared", [None, 4258], ids=["axes", "set_crs"])
@pytest.mark.parametrize("mask", ["a box", "a polygon in metres"])
def test_a_crop_of_most_of_a_chunked_variable(large_file, declared, mask):
    """It is read into memory first, also when a CRS was set on it."""
    variable = NetCDF.read_file(large_file).get_variable("v")
    if declared is not None:
        variable.spatial.set_crs(epsg=declared)
    box = (-170.0, -80.0, 170.0, 80.0)
    if mask == "a box":
        cropped = variable.crop(bbox=box, epsg=variable.epsg, touch=False)
    else:
        area = FeatureCollection.from_bbox(box, epsg=variable.epsg)
        cropped = variable.crop(mask=area.to_crs(3857), touch=False)
    cells = np.arange(2.0 * 180 * 360).reshape(2, 180, 360)[:, 10:170, 10:350]
    np.testing.assert_array_equal(cropped.read_array(), cells)


@pytest.fixture(params=["t, lat, lon", "lat, lon, t"])
def stored(request, tmp_path) -> Path:
    """A file of 2 by 20 by 24 cells from the north, with its steps first or last."""
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(
        str(tmp_path / "stored.nc")
    )
    root = store.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = {"lat": 19.5 - 0.5 * np.arange(20), "lon": 30.0 + 0.5 * np.arange(24)}
    dims = {"t": root.CreateDimension("t", None, None, 2)}
    for name, labels in axes.items():
        dims[name] = root.CreateDimension(name, None, None, labels.size)
        array = root.CreateMDArray(name, [dims[name]], number)
        array.SetUnit("degrees_north" if name == "lat" else "degrees_east")
        array.Write(labels)
    names = request.param.split(", ")
    values = np.arange(960.0).reshape(2, 20, 24)
    values = values.transpose(["t, lat, lon".split(", ").index(one) for one in names])
    array = root.CreateMDArray("v", [dims[one] for one in names], number)
    array.Write(values.copy())
    return tmp_path / "stored.nc"


@pytest.mark.parametrize("epsg", [4326, 3857])
def test_what_a_crop_reads_into_memory(stored, epsg):
    """All of a variable for most of its cells, and only a part of it for a few of them.

    A view of a file that stores its steps last is read up to 50 times slower than the copy.
    """
    values = np.arange(960.0).reshape(2, 20, 24)
    for box, rows, columns, whole in (
        ((30.1, 11.1, 40.9, 18.9), slice(2, 17), slice(1, 22), True),
        ((31.6, 14.6, 33.4, 16.4), slice(7, 10), slice(4, 7), False),
    ):
        variable = NetCDF.read_file(stored).get_variable("v")
        area = FeatureCollection.from_bbox(box, epsg=4326).to_crs(epsg)
        cropped = variable.crop(mask=area, touch=False)
        np.testing.assert_array_equal(cropped.read_array(), values[:, rows, columns])
        assert variable._md_view_materialized is whole
