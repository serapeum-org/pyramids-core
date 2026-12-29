"""A variable that uses one dimension twice is read without ending the process (#2086).

GDAL's netCDF driver caches a region it is about to read in memory, and creates the region's
dimensions there by name. The second one of a name is refused, and GDAL then uses it anyway. It does
this for every read that is resampled or does not start and end on the file's chunks.

Nothing can catch that, so each layout is read in a child process: this file, run as a script. Every
operation there is taken on the variable and on a twin whose dimensions all differ, and has to give
the same answer. A child that dies fails the test with the operation it died in.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# A platform wheel holds `osgeo`, and some the vector packages too, inside `pyramids`, which puts them
# on the path when it is imported. `tests/conftest.py` does that first for a test run, but a child
# process that runs this file has no conftest.
# isort: off
import pyramids
import geopandas as gpd
from osgeo import gdal
from shapely.geometry import Point, box

# isort: on
from pyramids.base.crs import sr_from_epsg
from pyramids.dataset import Dataset, GeoReference
from pyramids.netcdf import ExtraDimensions, NetCDF, NetCDFBase
from pyramids.netcdf._mdim import repeated_dimension

pytestmark = pytest.mark.core

FIXTURE = (
    Path(__file__).parents[2] / "data" / "netcdf" / "cf__40v__1d28-2d9-3d3__nc4.nc"
)
KERNEL = "O3.COLUMN.PARTIAL_AVK"
SIZES = {"t": 2, "k": 3, "j": 3, "p": 18, "q": 18, "r": 18, "lat": 20, "lon": 24}


def _write(path: Path, dims: tuple[str, ...], plane: str = "grid") -> Path:
    """A chunked, packed `v` on `dims`, whose rows are stored from south to north.

    Args:
        path: The file to write.
        dims: The names of `v`'s dimensions, from `SIZES`; the same name twice is one dimension.
        plane: `"grid"` gives `lat` and `lon` their coordinates, `"curvilinear"` gives the grid
            2-D ones, and `"nested"` puts `v` in a group with a `k` of its own.
    """
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    axes = {
        name: root.CreateDimension(name, None, None, SIZES[name])
        for name in dict.fromkeys(dims)
    }
    home, spans = root, [axes[name] for name in dims]
    if plane == "nested":
        home = root.CreateGroup("g")
        spans[1] = home.CreateDimension(dims[1], None, None, SIZES[dims[1]])
    latitudes = 10.0 + 0.5 * np.arange(SIZES["lat"])
    longitudes = 30.0 + 0.5 * np.arange(SIZES["lon"])
    if plane == "curvilinear":
        lon, lat = np.meshgrid(longitudes, latitudes[::-1])
        coordinates = [("yc", lat + 0.01 * lon, spans[-2:]), ("xc", lon, spans[-2:])]
    else:
        coordinates = [
            (name, values, [axes[name]])
            for name, values in (("lat", latitudes), ("lon", longitudes))
            if name in axes
        ]
    for (name, values, on), unit in zip(coordinates, ("degrees_north", "degrees_east")):
        array = root.CreateMDArray(name, on, number)
        array.SetUnit(unit)
        array.Write(np.ascontiguousarray(values))
    chunks = ",".join(["1"] * (len(dims) - 2) + ["8", "8"])
    counts = gdal.ExtendedDataType.Create(gdal.GDT_Int16)
    array = home.CreateMDArray("v", spans, counts, [f"BLOCKSIZE={chunks}"])
    array.SetScale(0.5)
    array.SetOffset(1.0)
    array.SetUnit("1")
    array.SetNoDataValueDouble(-999)
    if plane == "grid" and "lat" in axes:
        array.SetSpatialRef(sr_from_epsg(4326))
    if plane == "curvilinear":
        text = gdal.ExtendedDataType.CreateString()
        array.CreateAttribute("coordinates", [], text).Write("xc yc")
    shape = [SIZES[name] for name in dims]
    values = np.arange(np.prod(shape), dtype="int16").reshape(shape)
    values[..., 3, 4] = -999
    array.Write(values)
    return path


def _saved(write: Callable[[str], Any]) -> np.ndarray:
    """The values of the GeoTIFF that `write` puts at the path it is given."""
    path = str(Path(tempfile.mkdtemp()) / "out.tif")
    write(path)
    return gdal.Open(path).ReadAsArray()


def _set_crs_then_read(variable: Any) -> np.ndarray:
    """A window read after the CRS setter, which keeps the raster and rebuilds the rest."""
    variable.epsg = 4326
    return variable.read_array(window=[1, 2, 5, 3])


def _change_then_read(variable: Any) -> np.ndarray:
    """A window read after a change made in place, which puts another raster under the variable."""
    variable.analysis.apply(lambda values: values * 0 + 7, inplace=True)
    return variable.read_array(window=[1, 2, 5, 3])


def _change_then_save(variable: Any) -> np.ndarray:
    """The file written after a change made in place."""
    variable.analysis.apply(lambda values: values * 0 + 7, inplace=True)
    return _saved(variable.to_file)


POINTS = gpd.GeoDataFrame(geometry=[Point(33.1, 12.1), Point(36.2, 15.3)], crs=4326)
AREA = gpd.GeoDataFrame(geometry=[box(32.0, 12.0, 37.0, 16.0)], crs=4326)
OTHER_GRID = GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=4326)

#: What a caller can do with a variable that makes GDAL read a part of it.
READS: dict[str, Callable[[Any], Any]] = {
    "window": lambda v: v.read_array(window=[1, 2, 5, 3]),
    "window of a band": lambda v: v.read_array(
        band=v.band_count - 1, window=[1, 2, 5, 3]
    ),
    "the raster itself": lambda v: v.raster.GetRasterBand(1).ReadAsArray(1, 2, 5, 3),
    "all of it": lambda v: v.read_array(),
}
OPERATIONS: dict[str, Callable[[Any], Any]] = {
    **READS,
    "to_file": lambda v: _saved(v.to_file),
    "to_cog": lambda v: _saved(v.cog.to_cog),
    "copy": lambda v: v.copy().read_array(),
    "georeference": lambda v: [*v.geotransform, v.epsg, *v.total_bounds],
    "georeference of the raster": lambda v: v.raster.GetGeoTransform(),
    "one band": lambda v: v.read_array(band=v.band_count - 1),
    "one step": lambda v: v.isel(**{v._band_dim_names[0]: 1}).read_array(),
    "crop": lambda v: v.crop(AREA).read_array(),
    "change_no_data_value": lambda v: v.bands.change_no_data_value(-5).read_array(),
    "add_band": lambda v: v.bands.add_band(
        np.zeros((v.rows, v.columns))
    ).raster.ReadAsArray(),
    "iter_blocks": lambda v: len(list(v.iter_blocks())),
    "get_tile": lambda v: np.concatenate([np.ravel(tile) for tile in v.io.get_tile(7)]),
    "preview": lambda v: v.cog.preview(max_size=6),
    "point": lambda v: v.cog.point(33.1, 12.1),
    "read_part": lambda v: v.cog.read_part([32.0, 12.0, 36.0, 16.0]),
    "to_crs": lambda v: v.to_crs(3857).read_array(),
    "resample": lambda v: v.resample(1.0).read_array(),
    "align": lambda v: v.spatial.align(
        Dataset.from_array(np.zeros((10, 12)), geo_ref=OTHER_GRID)
    ).read_array(),
    "sample": lambda v: v.analysis.sample(POINTS),
    "proximity": lambda v: v.analysis.proximity().read_array(),
    "get_mask": lambda v: v.analysis.get_mask(1),
    "read_masks": lambda v: v.analysis.read_masks(),
    "masked": lambda v: np.ma.getmaskarray(v.read_array(masked=True)),
    "to_polygons": lambda v: len(v.vector.to_polygons()),
    "contour": lambda v: len(v.vector.contour(interval=20)),
    "epsg, then a window": _set_crs_then_read,
    "a change in place, then a window": _change_then_read,
    "a change in place, then to_file": _change_then_save,
    "assign_coords, then a window": lambda v: v.assign_coords(
        **{v._band_dim_names[0]: [7.0, 8.0, 9.0]}
    ).read_array(window=[1, 2, 5, 3]),
}


def _rebuilt(result: Any) -> np.ndarray:
    """The values of `v` in what an operation built, a variable or a container."""
    return (result if result._is_subset else result.get_variable("v")).read_array()


def _through_a_file(variable: Any) -> np.ndarray:
    """The values of the variable after it was saved to a `.nc` file."""
    path = str(Path(tempfile.mkdtemp()) / "out.nc")
    variable.to_file(path)
    return _rebuilt(NetCDF.read_file(path))


#: What builds a new container, from a variable that has a `t` dimension (#2102).
REBUILDS: dict[str, Callable[[Any], Any]] = {
    "cumsum": lambda v: _rebuilt(v.cumsum("t")),
    "diff": lambda v: _rebuilt(v.diff("t")),
    "shift": lambda v: _rebuilt(v.shift("t")),
    "pad": lambda v: _rebuilt(v.pad(t=1)),
    "reduce": lambda v: _rebuilt(v.reduce("t", "mean")),
    "to a .nc file": _through_a_file,
}
#: The same, on the whole file. It needs a grid: an ordinary file without one is refused too.
ON_THE_GRID: dict[str, Callable[[Any], Any]] = {
    "isel of the file": lambda v: _rebuilt(v._parent_nc.isel(t=1)),
    "cumsum of the file": lambda v: _rebuilt(v._parent_nc.cumsum("t")),
    "reduce of the file": lambda v: _rebuilt(v._parent_nc.reduce("t", "max")),
    "to_crs of the file": lambda v: _rebuilt(v._parent_nc.to_crs(3857)),
    "resample of the file": lambda v: _rebuilt(v._parent_nc.resample(1.0)),
    "crop of the file": lambda v: _rebuilt(v._parent_nc.crop(AREA)),
}


def _compare(paths: list[str], name: str, operations: list[str]) -> None:
    """Run in the child: print each operation before it runs, then whether the two files agree."""
    warnings.simplefilter("ignore")
    for operation in operations:
        print(json.dumps(["start", operation]), flush=True)
        answers = []
        for path in paths:
            variable = NetCDF.read_file(path).get_variable(name)
            if path == paths[1]:
                # The twin is read as the in-memory raster these operations always end up with, so
                # that what is compared is the values and not how each one reads a view.
                variable._materialize_md_view()
            answers.append(np.asarray(EVERYTHING[operation](variable)))
        same = np.array_equal(*answers, equal_nan=answers[0].dtype.kind == "f")
        print(json.dumps(["done", operation, bool(same)]), flush=True)


EVERYTHING = {**OPERATIONS, **REBUILDS, **ON_THE_GRID}


def _python(*arguments: Any) -> subprocess.CompletedProcess[str]:
    """Run Python in a child process, on the pyramids that these tests import."""
    return subprocess.run(
        [sys.executable, *map(str, arguments)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(pyramids.__file__).parents[1])},
        timeout=240,
    )


def _run_child(paths: list[Path], name: str, operations: list[str]) -> dict[str, bool]:
    """Whether each operation gives the twin's answer, by name.

    Raises:
        AssertionError: The child ended early. The message names the operation it was in.
    """
    child = _python(__file__, name, *paths, *operations)
    lines = [json.loads(line) for line in child.stdout.splitlines() if line[:1] == "["]
    assert child.returncode == 0, (
        f"the process ended with {child.returncode} in {lines[-1:]}\n"
        f"{child.stderr[-2000:]}"
    )
    return {line[1]: line[2] for line in lines if line[0] == "done"}


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, list[Path]]:
    """By plane, a kernel on `(k, k, lat, lon)` and its twin on `(k, j, lat, lon)`."""
    written = {}
    for plane in ("grid", "curvilinear"):
        folder = tmp_path_factory.mktemp(plane)
        written[plane] = [
            _write(folder / "repeated.nc", ("k", "k", "lat", "lon"), plane),
            _write(folder / "twin.nc", ("k", "j", "lat", "lon"), plane),
        ]
    return written


@pytest.fixture
def gridded(files) -> list[Path]:
    """The two files whose `lat` and `lon` are the raster's own axes."""
    return files["grid"]


@pytest.mark.parametrize("plane", ["grid", "curvilinear"])
def test_every_operation_gives_the_right_values(files, plane):
    """Most of these ended the process, whether or not they copied the raster first."""
    results = _run_child(files[plane], "v", list(OPERATIONS))
    assert results == dict.fromkeys(OPERATIONS, True)


@pytest.mark.parametrize(
    "repeated, twin, plane",
    [
        (("t", "p", "p"), ("t", "p", "q"), "grid"),
        (("p", "p"), ("p", "q"), "grid"),
        (("p", "q", "p"), ("p", "q", "r"), "grid"),
        (("k", "k", "lat", "lon"), ("k", "j", "lat", "lon"), "nested"),
    ],
    ids=["the-plane", "two-dimensions", "apart", "one-name-two-groups"],
)
def test_every_layout_can_be_read(repeated, twin, plane, tmp_path):
    """In the last one the two dimensions differ, `/k` and `/g/k`. GDAL trips on the name."""
    paths = [
        _write(tmp_path / "repeated.nc", repeated, plane),
        _write(tmp_path / "twin.nc", twin, plane),
    ]
    name = "g/v" if plane == "nested" else "v"
    assert _run_child(paths, name, list(READS)) == dict.fromkeys(READS, True)


@pytest.mark.parametrize(
    "repeated, twin, operations",
    [
        ("t k k lat lon", "t k j lat lon", [*REBUILDS, *ON_THE_GRID]),
        ("t p p", "t p q", list(REBUILDS)),
        ("t p q p", "t p q r", list(REBUILDS)),
    ],
    ids=["two-bands", "the-plane", "a-band-and-a-column"],
)
def test_a_container_can_be_built(repeated, twin, operations, tmp_path):
    """Each raised `A dimension with same name already exists`, or refused the raster's axes."""
    paths = [
        _write(tmp_path / "repeated.nc", tuple(repeated.split())),
        _write(tmp_path / "twin.nc", tuple(twin.split())),
    ]
    assert _run_child(paths, "v", operations) == dict.fromkeys(operations, True)


def _dimensions(path: Path) -> list[str]:
    """The names of the dimensions of `v` in a file."""
    root = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    return [dim.GetName() for dim in root.OpenMDArray("v").GetDimensions()]


def test_a_saved_variable_uses_its_dimension_twice(tmp_path):
    """One `k` of 3, not a second dimension under another name."""
    path = _write(tmp_path / "repeated.nc", ("t", "k", "k", "lat", "lon"))
    variable = NetCDF.read_file(path).get_variable("v")
    variable.to_file(str(tmp_path / "saved.nc"))
    assert _dimensions(tmp_path / "saved.nc") == ["t", "k", "k", "y", "x"]
    summed = variable.cumsum("t")
    assert summed._band_dim_names == ("t", "k", "k")
    assert summed._band_dim_sizes == (2, 3, 3)


@pytest.mark.parametrize(
    "dims, built",
    [
        ("t k k lat lon", ["t", "k", "k", "lat", "lon"]),
        ("t p p", ["t", "y", "x"]),
        ("t p q p", ["t", "p", "y", "x"]),
    ],
)
def test_the_raster_axes_keep_their_names_unless_another_axis_has_one(
    dims, built, tmp_path
):
    """Two raster axes cannot be one dimension, and neither can a raster axis and a band axis."""
    path = _write(tmp_path / "repeated.nc", tuple(dims.split()))
    summed = NetCDF.read_file(path).get_variable("v").cumsum("t")
    assert summed._md_array_dims == built


@pytest.mark.parametrize("second", [[4.0, 5.0, 6.0], [1.0, 2.0]])
def test_one_name_for_two_axes_that_differ_is_refused(second):
    """A dimension has one length and one set of coordinates."""
    with pytest.raises(ValueError, match="'k' names two axes"):
        NetCDF.from_array(
            np.zeros((3, len(second), 4, 5)),
            geo_ref=OTHER_GRID,
            dims=ExtraDimensions(dims=[("k", [1.0, 2.0, 3.0]), ("k", second)]),
        )


LEVELS = np.array([1000.0, 850.0, 500.0])


def _write_kernel(path: Path, labelled: bool = True, after: bool = False) -> Path:
    """A kernel on `(t, k, k, lat, lon)`: each cell holds `10000 * first level + second level`.

    Args:
        path: The file to write.
        labelled: Give `k` its levels.
        after: Write another variable on `(t, k, lat, lon)` before the kernel.
    """
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    sizes = {"t": 2, "k": 3, "lat": 4, "lon": 5}
    axes = {n: root.CreateDimension(n, None, None, size) for n, size in sizes.items()}
    coordinates = {
        "lat": ("degrees_north", 20.0 - np.arange(4)),
        "lon": ("degrees_east", np.arange(5.0)),
        **({"k": ("hPa", LEVELS)} if labelled else {}),
    }
    for name, (unit, values) in coordinates.items():
        array = root.CreateMDArray(name, [axes[name]], number)
        array.SetUnit(unit)
        array.Write(values)
    if after:
        dims = [axes[name] for name in ("t", "k", "lat", "lon")]
        array = root.CreateMDArray("first", dims, number)
        array.Write(np.zeros((2, 3, 4, 5)))
    pairs = 10000 * LEVELS[:, None] + LEVELS
    dims = [axes[name] for name in ("t", "k", "k", "lat", "lon")]
    array = root.CreateMDArray("v", dims, number)
    array.Write(np.broadcast_to(pairs[None, :, :, None, None], (2, 3, 3, 4, 5)).copy())
    return path


def test_the_two_axes_share_a_dimension_in_a_later_variable_too(tmp_path):
    """The second variable of a file had its two axes on dimensions called `k_3` and `k_3_2`."""
    container = NetCDF.read_file(_write_kernel(tmp_path / "two.nc", False, after=True))
    assert container.variable_names == ["first", "v"]
    names = container.reduce("t", "mean").get_variable("v")._band_dim_names
    assert names[0] == names[1]
    assert len(names) == 2


CHANGES: dict[str, Callable[[Any], Any]] = {
    "reversed": lambda one: one.isel(k=slice(None, None, -1)),
    "interpolated": lambda one: one.interp(k=[900.0, 800.0, 600.0]),
    "sorted": lambda one: one.sortby("k"),
}


@pytest.mark.parametrize("after", [False, True], ids=["first", "second"])
@pytest.mark.parametrize("of", ["variable", "file"])
@pytest.mark.parametrize("change", list(CHANGES))
def test_one_of_the_two_axes_cannot_get_labels_of_its_own(change, of, after, tmp_path):
    """The new labels were written for both axes, so the cells of the second had wrong ones."""
    if change == "sorted" and of == "file":
        pytest.skip("`sortby` is for one variable")
    one = NetCDF.read_file(_write_kernel(tmp_path / "kernel.nc", after=after))
    if of == "variable":
        one = one.get_variable("v")
    with pytest.raises(ValueError, match="'k' names two axes"):
        CHANGES[change](one)


@pytest.mark.parametrize("of", ["variable", "file"])
def test_one_of_two_axes_without_labels_cannot_be_reversed(of, tmp_path):
    """Position 0 would be the first step on one axis and the last step on the other."""
    one = NetCDF.read_file(_write_kernel(tmp_path / "kernel.nc", labelled=False))
    if of == "variable":
        one = one.get_variable("v")
    with pytest.raises(ValueError, match="'k' names two axes"):
        one.isel(k=slice(None, None, -1))


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v.isel(k=slice(None)),
        lambda v: v.isel(k=[2, 0, 1]),
        lambda v: v.sortby("k", ascending=False),
        lambda v: v.isel(t=slice(None, None, -1)),
        lambda v: v.assign_coords(k=[1000.0, 850.0, 500.0]),
        lambda v: v.shift("t"),
    ],
    ids=["all", "in-order", "as-sorted", "another-axis", "both", "shifted"],
)
def test_every_cell_is_saved_under_its_own_two_labels(change, tmp_path):
    """What leaves the two axes alike can be saved."""
    variable = NetCDF.read_file(_write_kernel(tmp_path / "in.nc")).get_variable("v")
    change(variable).to_file(str(tmp_path / "out.nc"))
    root = gdal.OpenEx(str(tmp_path / "out.nc"), gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    levels = root.OpenMDArray("k").ReadAsArray()
    cells = root.OpenMDArray("v").ReadAsArray()[..., 0, 0]
    pairs = 10000 * levels[:, None] + levels
    step = cells[-1] if np.isfinite(cells[-1]).all() else cells[0]
    np.testing.assert_array_equal(step, pairs)


@pytest.mark.parametrize("after", [False, True], ids=["first", "second"])
def test_a_step_of_a_whole_file_is_refused_by_name(after, tmp_path):
    """For the second variable of a file it was an error of GDAL's about an index."""
    container = NetCDF.read_file(_write_kernel(tmp_path / "kernel.nc", after=after))
    with pytest.raises(ValueError, match="'k' names two axes"):
        container.isel(k=0)


def test_a_step_of_one_of_the_two_leaves_axes_that_differ(tmp_path):
    """`isel` takes from the first `k`, so the two are no longer one dimension."""
    path = _write(tmp_path / "repeated.nc", ("t", "k", "k", "lat", "lon"))
    one = NetCDF.read_file(path).get_variable("v").isel(k=0)
    assert one._band_dim_sizes == (2, 1, 3)
    with pytest.raises(ValueError, match="'k' names two axes"):
        one.cumsum("t")


def test_the_averaging_kernel_of_the_omi_file(tmp_path):
    """The case of the issue, against the file's own values."""
    whole = NetCDF.read_file(FIXTURE).get_variable(KERNEL).read_array()
    code = (
        "import sys, numpy as np\n"
        "from pyramids.netcdf import NetCDF\n"
        "from osgeo import gdal\n"
        "source, out = sys.argv[1:]\n"
        f"open_kernel = lambda: NetCDF.read_file(source).get_variable({KERNEL!r})\n"
        "part = open_kernel().read_array(window=[3, 5, 4, 2])\n"
        "open_kernel().io.to_file(out + '/plain.tif')\n"
        "open_kernel().cog.to_cog(out + '/cog.tif')\n"
        "tifs = [gdal.Open(f'{out}/{n}.tif').ReadAsArray() for n in ('plain', 'cog')]\n"
        "np.savez(out + '/read.npz', part=part, plain=tifs[0], cog=tifs[1])\n"
    )
    child = _python("-c", code, FIXTURE, tmp_path)
    assert child.returncode == 0, child.stderr[-2000:]
    read = np.load(tmp_path / "read.npz")
    np.testing.assert_array_equal(read["part"], whole[:, 5:7, 3:7])
    np.testing.assert_array_equal(read["plain"], whole)
    np.testing.assert_array_equal(read["cog"], whole)


@pytest.fixture
def copies(monkeypatch) -> list[str]:
    """The variables whose values were copied into memory, in order."""
    made = []
    copy = NetCDFBase._materialize_md_view

    def recording(self):
        if not self._md_view_materialized and self._is_subset:
            made.append(self._source_var_name)
        copy(self)

    monkeypatch.setattr(NetCDFBase, "_materialize_md_view", recording)
    return made


@pytest.mark.parametrize("plane", ["grid", "curvilinear"])
def test_looking_at_a_file_reads_no_kernel(files, plane, copies):
    """The values are taken when they are asked for, not when the file is described."""
    container = NetCDF.read_file(files[plane][0])
    assert container.dtypes["v"] == "int16"
    assert container.nbytes >= 3 * 3 * 20 * 24 * 2
    container.info(io.StringIO())
    variable = container.get_variable("v")
    described = [str(container), str(variable), repr(variable)]
    described += [variable.dtype, variable.band_names, variable.crs, variable.epsg]
    bands = variable.bands
    described += [bands.scale, bands.offset, bands.band_color, variable.geotransform]
    described += [bands.metadata, variable.io.overview_count]
    assert all(described)
    assert variable.analysis.mask_flags().nodata
    georef = variable.georef
    assert georef.gcps == []
    assert georef.gcp_count == 0
    assert not georef.has_gcps
    assert not georef.has_rpcs
    assert georef.gcp_projection is None
    assert georef.rpcs is None
    assert bands.color_table.empty
    assert copies == []


@pytest.mark.parametrize("plane", ["grid", "curvilinear"])
def test_one_band_or_step_is_read_without_the_others(files, plane, copies):
    """GDAL reads a whole band of the view safely, so a large kernel need not fit in memory."""
    variable = NetCDF.read_file(files[plane][0]).get_variable("v")
    one = variable.read_array(band=4)
    step = variable.isel(k=1).read_array()
    assert copies == []
    whole = variable.read_array()
    np.testing.assert_array_equal(one, whole[1, 1])
    np.testing.assert_array_equal(np.squeeze(step), whole[1])
    assert variable.raster.RasterCount == 9
    assert copies == ["v"]


@pytest.mark.parametrize(
    "dims, expected",
    [
        (("t", "p", "p"), "p"),
        (("k", "k", "p", "p"), "k"),
        (("t", "lat", "lon"), None),
    ],
)
def test_repeated_dimension(dims, expected):
    """The first name that comes back, or none."""
    store = gdal.GetDriverByName("MEM").CreateMultiDimensional("store")
    root = store.GetRootGroup()
    axes = {n: root.CreateDimension(n, None, None, 2) for n in dict.fromkeys(dims)}
    kind = gdal.ExtendedDataType.Create(gdal.GDT_Byte)
    array = root.CreateMDArray("v", [axes[name] for name in dims], kind)
    assert repeated_dimension(array) == expected
    assert repeated_dimension(None) is None


class TestTheRasterHandedOut:
    """`raster` is a copy for such a variable, and the view for any other.

    These read whole bands only, so a regression fails them and does not end the test run.
    """

    @staticmethod
    def _described(raster: gdal.Dataset) -> list[Any]:
        """What a raster says about itself and its bands, the values included."""
        bands = [raster.GetRasterBand(i + 1) for i in range(raster.RasterCount)]
        return [
            raster.GetGeoTransform(),
            raster.GetSpatialRef().ExportToWkt(),
            raster.GetMetadata(),
            *(
                (
                    band.DataType,
                    band.GetDescription(),
                    band.GetMetadata(),
                    band.GetUnitType(),
                    band.GetScale(),
                    band.GetOffset(),
                    band.GetNoDataValue(),
                    band.ReadAsArray().tolist(),
                )
                for band in bands
            ),
        ]

    def test_it_is_a_copy_that_says_what_the_view_said(self, gridded):
        """Made once, on the first request."""
        variable = NetCDF.read_file(gridded[0]).get_variable("v")
        assert variable._raster.GetDriver() is None, "the variable starts on a view"
        view = self._described(variable._raster)
        copy = variable.raster
        assert copy.GetDriver().ShortName == "MEM"
        assert self._described(copy) == view
        assert variable.raster is copy

    def test_the_copy_is_read_from_the_rows_as_stored(self, gridded, monkeypatch):
        """Through the reversed view it took 9 s for a file of 6 MB."""
        variable = NetCDF.read_file(gridded[0]).get_variable("v")
        view = variable._raster
        assert variable._md_y_flipped
        read = []
        whole_band = gdal.Band.ReadAsArray

        def recording(band, *args, **kwargs):
            read.append(band.GetDataset().GetGeoTransform())
            return whole_band(band, *args, **kwargs)

        monkeypatch.setattr(gdal.Band, "ReadAsArray", recording)
        assert variable.raster.GetGeoTransform() == view.GetGeoTransform()
        assert len(read) >= view.RasterCount
        assert read[0][5] > 0, "the first read is of rows from south to north"

    @pytest.mark.parametrize("lost", ["the group", "the array"])
    def test_the_view_serves_when_the_stored_rows_cannot(
        self, gridded, monkeypatch, lost
    ):
        """Slower, and the same values the same way up."""
        variable = NetCDF.read_file(gridded[0]).get_variable("v")
        view = self._described(variable._raster)
        if lost == "the group":
            variable._gdal_rg_ref = None
        else:

            def refusing(array, *args, **kwargs):
                raise RuntimeError("no classic view")

            monkeypatch.setattr(gdal.MDArray, "AsClassicDataset", refusing)
        assert variable._raw_view() is None
        assert self._described(variable.raster) == view

    def test_any_other_variable_keeps_its_view(self, gridded):
        """A small read of a large file reads only what it needs."""
        variable = NetCDF.read_file(gridded[1]).get_variable("v")
        assert variable.raster is variable._raster
        assert variable.raster.GetDriver() is None

    def test_the_reversed_plane_of_the_omi_file_is_seen(self):
        """Its view renames one of the two, so the names have to come from the file."""
        variable = NetCDF.read_file(FIXTURE).get_variable(KERNEL)
        assert variable._md_array_dims.count("PRESSURE") == 1
        assert variable._md_repeated_dim == "PRESSURE"
        assert variable.raster.GetDriver().ShortName == "MEM"

    def test_the_statistics_of_the_omi_file_are_those_of_its_view(self, tmp_path):
        """GDAL samples whole blocks: one of 18 by 18 in the view, but single rows in a copy."""
        path = shutil.copy(FIXTURE, tmp_path / "omi.nc")
        variable = NetCDF.read_file(path).get_variable(KERNEL)
        band = variable.read_array(band=0).astype("float64")
        assert variable.stats(band=0).iloc[0, :2].tolist() == [-20809, 13571]
        assert [np.nanmin(band), np.nanmax(band)] == [-20809, 13571]
        assert variable._raster.GetDriver() is None, "no copy was made"

    def test_a_relabelled_variable_shares_the_copy(self, gridded):
        """The new wrapper does not know the file, so it cannot make the copy itself."""
        variable = NetCDF.read_file(gridded[0]).get_variable("v")
        relabelled = variable.assign_coords(k=[7.0, 8.0, 9.0])
        assert relabelled._raster.GetDriver().ShortName == "MEM"

    @pytest.mark.parametrize("file", [0, 1], ids=["repeated", "ordinary"])
    def test_a_change_in_place_is_not_taken_from_the_file_again(
        self, gridded, copies, file
    ):
        """A window read brought back the file's values, or ended the process for a repeat."""
        variable = NetCDF.read_file(gridded[file]).get_variable("v")
        variable.analysis.apply(lambda values: values * 0 + 7, inplace=True)
        assert variable._md_repeated_dim is None
        assert variable._md_view_materialized, "a window read would take the file's"
        assert np.nanmax(variable.read_array(window=[1, 2, 5, 3])) == 7
        assert np.nanmax(variable.read_array()) == 7
        assert copies == []

    @pytest.mark.parametrize("cause", [None, RuntimeError("disk")])
    def test_values_that_cannot_be_read_are_reported(self, gridded, monkeypatch, cause):
        """The error names the variable and the dimension, where GDAL would end the process."""

        def failing(band, *args, **kwargs):
            if cause is not None:
                raise cause

        variable = NetCDF.read_file(gridded[0]).get_variable("v")
        monkeypatch.setattr(gdal.Band, "ReadAsArray", failing)
        with pytest.raises(RuntimeError, match="'v'.*'k' more than once") as raised:
            variable.raster
        assert raised.value.__cause__ is cause


def test_a_variable_without_a_repeat_is_copied_by_gdal(gridded, monkeypatch):
    """The twin keeps the path it had."""
    copies = []
    by_gdal = NetCDF._copy_raw_view
    variable = NetCDF.read_file(gridded[1]).get_variable("v")
    monkeypatch.setattr(
        type(variable),
        "_copy_raw_view",
        lambda self: (copies.append(self), by_gdal(self))[1],
    )
    variable.read_array(window=[0, 0, 2, 2])
    assert copies == [variable]


def test_a_curvilinear_view_stays_when_gdal_builds_no_vrt(files, monkeypatch):
    """The variable is not said to be on a grid that its raster is not on."""
    monkeypatch.setattr(gdal, "Translate", lambda *args, **kwargs: None)
    variable = NetCDF.read_file(files["curvilinear"][1]).get_variable("v")
    assert variable._raster.GetDriver() is None
    assert variable.geotransform[1:3] == (1.0, 0.0), "still the index grid"


if __name__ == "__main__":
    _compare(sys.argv[2:4], sys.argv[1], sys.argv[4:])
