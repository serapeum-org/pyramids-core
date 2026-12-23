"""An array built in memory tells GDAL which of its dimensions are y and x (#1892).

GDAL places an array through a mapping from CRS axes to array dimensions. Attached without one,
a CRS is matched to the first dimensions, so whether longitude and latitude came out swapped
depended on the rank of the array and on which axis the CRS puts first.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.base.crs import sr_from_user_input
from pyramids.dataset import Dataset
from pyramids.netcdf import GeoReference, NetCDF
from pyramids.netcdf.engines.interop import _build_multidim

pytestmark = pytest.mark.core

CUBE = "tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc"
#: `CUBE` in web mercator, from the variable as read.
MERCATOR = [-1168854.7, 4771854.3, -526110.5, 5543147.2]
SPHERE = "+proj=longlat +a=6371229 +b=6371229 +no_defs"
#: A CRS and the origin of a one-unit or one-kilometre grid inside its area of use.
GRIDS = {
    "latitude first": (4326, (-10.0, 1.0, 0.0, 44.0, 0.0, -1.0)),
    "latitude first, as WKT": (
        sr_from_user_input(4326).ExportToWkt(),
        (-10.0, 1.0, 0.0, 44.0, 0.0, -1.0),
    ),
    "longitude first, no code": (SPHERE, (-10.0, 1.0, 0.0, 44.0, 0.0, -1.0)),
    "easting first": (32629, (500000.0, 1000.0, 0.0, 4600000.0, 0.0, -1000.0)),
    "northing first": (3035, (3000000.0, 1000.0, 0.0, 2000000.0, 0.0, -1000.0)),
}


def _bounds(variable) -> list[float]:
    """The bounding box, to a tenth of a unit."""
    return [round(float(edge), 1) for edge in variable.total_bounds]


@pytest.fixture
def temperature():
    """A `(time, pressure_level, latitude, longitude)` variable read from a file, EPSG:4326."""
    return NetCDF.read_file(CUBE).get_variable("temperature")


class TestAComputedVariable:
    """The result of an operation stays where its source is."""

    @pytest.mark.parametrize(
        "compute",
        [
            lambda v: v.diff("time"),
            lambda v: v.reduce("time", "mean"),
            lambda v: v.rolling("time", 2),
            lambda v: v.shift("time", 1),
        ],
        ids=["diff", "reduce", "rolling", "shift"],
    )
    def test_it_reprojects_to_the_place_of_its_source(self, temperature, compute):
        """`to_crs` after an operation lands where `to_crs` before it does.

        Args:
            temperature: The variable.
            compute: The operation.
        """
        assert _bounds(compute(temperature).to_crs(3857)) == MERCATOR

    def test_it_can_be_cropped(self, temperature):
        """The box used to fall outside the swapped grid.

        Args:
            temperature: The variable.
        """
        cropped = temperature.diff("time").crop(bbox=(-10.4, 39.6, -7.6, 44.4))

        assert cropped.shape == (9, 5, 3)

    @pytest.mark.parametrize(
        "derive",
        [
            lambda nc: nc.diff("time"),
            lambda nc: nc.diff("time").copy(),
            lambda nc: nc.diff("time").rename_dims(time="step"),
        ],
        ids=["computed", "copied", "renamed"],
    )
    def test_a_whole_file_stays_in_place(self, derive):
        """The same for every variable of a container, and for copies of its arrays.

        Args:
            derive: Builds the container.
        """
        moved = derive(NetCDF.read_file(CUBE)).to_crs(3857)

        assert _bounds(moved.get_variable("temperature")) == MERCATOR


class TestAnArrayBuiltInMemory:
    """Neither the rank of the array nor the axis order of the CRS moves the grid."""

    @pytest.mark.parametrize("shape", [(4, 5), (3, 4, 5), (2, 3, 4, 5)], ids=len)
    @pytest.mark.parametrize("grid", GRIDS)
    def test_it_reprojects_like_a_plain_raster(self, grid, shape):
        """A `NetCDF` lands where a `Dataset` on the same grid does.

        Args:
            grid: The entry of `GRIDS`.
            shape: The array's shape, two to four dimensions.
        """
        crs, geo = GRIDS[grid]
        # Into another CRS than its own, whichever that is.
        target = 3857 if geo[1] == 1.0 else 4326
        where = GeoReference(geo=geo, epsg=crs)
        plain = Dataset.from_array(np.ones((4, 5)), geo_ref=where)
        cube = NetCDF.from_array(np.ones(shape), geo_ref=where, variable_name="a")

        moved = cube.get_variable("a").to_crs(target)

        assert moved.total_bounds == pytest.approx(
            plain.spatial.to_crs(target).total_bounds
        )

    @pytest.mark.parametrize("grid", GRIDS)
    def test_a_variable_added_to_a_container_lands_there_too(self, grid):
        """`variables.set` attaches the CRS in a place of its own.

        Args:
            grid: The entry of `GRIDS`.
        """
        crs, geo = GRIDS[grid]
        target = 3857 if geo[1] == 1.0 else 4326
        where = GeoReference(geo=geo, epsg=crs)
        cube = NetCDF.from_array(np.ones((3, 4, 5)), geo_ref=where, variable_name="a")
        plain = Dataset.from_array(np.ones((4, 5)), geo_ref=where)

        cube.variables.set("b", plain)

        moved = cube.get_variable("b").to_crs(target)
        assert moved.total_bounds == pytest.approx(
            plain.spatial.to_crs(target).total_bounds
        )


@pytest.mark.parametrize(
    ("dims", "mapping"),
    [
        (("time", "lat", "lon"), [2, 3]),
        (("lat", "lon", "time"), [1, 2]),
        (("lon", "lat"), [2, 1]),
        (("station", "level"), [1, 2]),
        (("time",), [1, 2]),
    ],
    ids=["last two", "first two", "x before y", "no names to go by", "one dimension"],
)
def test_the_writer_finds_the_spatial_dimensions_wherever_they_are(dims, mapping):
    """`_build_multidim` takes its variables in any dimension order.

    Args:
        dims: The dimensions of the variable.
        mapping: The dimension number of the latitude axis, then of the longitude axis. With one
            dimension there is no pair to name, and the CRS keeps the mapping it came with.
    """
    sizes = dict.fromkeys(dims, 2)
    values = np.zeros((2,) * len(dims), dtype="float32")

    store = _build_multidim(
        sizes, {}, {"a": (dims, values, {})}, {}, sr_from_user_input(4326).ExportToWkt()
    )

    attached = store.GetRootGroup().OpenMDArray("a").GetSpatialRef()
    assert attached.GetDataAxisToSRSAxisMapping() == mapping
