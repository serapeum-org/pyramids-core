"""`interp_like`, `broadcast_like` and `update` refuse a cube that is on another grid (#1947)."""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import osr

from pyramids.errors import AlignmentError
from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF
from pyramids.netcdf.engines.selection import _same_spatial_grid

pytestmark = pytest.mark.core

GEOS_GRID = (0.0, 3000.0, 0.0, 0.0, 0.0, -3000.0)
UTM_GRID = (500000.0, 30.0, 0.0, 5000000.0, 0.0, -30.0)
UTM_ONE_CELL_NORTH = (500000.0, 30.0, 0.0, 5000030.0, 0.0, -30.0)
UTM_ONE_CENTIMETRE_EAST = (500000.01, 30.0, 0.0, 5000000.0, 0.0, -30.0)


def _geostationary(longitude: float) -> str:
    """A geostationary CRS over `longitude`, which carries no EPSG code."""
    srs = osr.SpatialReference()
    srs.SetFromUserInput(f"+proj=geos +h=35785831 +lon_0={longitude} +ellps=WGS84")
    return srs.ExportToWkt()


def _cube(crs: int | str, geo: tuple, steps: int = 2) -> NetCDF:
    """A small cube with a `time` axis on the given grid."""
    return NetCDF.from_array(
        np.ones((steps, 4, 4)),
        geo_ref=GeoReference(geo=geo, epsg=crs),
        variable_name="t",
        dims=ExtraDimensions(name="time", values=[float(i) for i in range(steps)]),
    )


DIFFERENT_GRIDS = [
    pytest.param(
        (_geostationary(0.0), GEOS_GRID),
        (_geostationary(41.5), GEOS_GRID),
        id="two CRSs without an EPSG code",
    ),
    pytest.param(
        (32636, UTM_GRID), (32636, UTM_ONE_CELL_NORTH), id="one 30 m cell apart"
    ),
]

SAME_GRID = [
    pytest.param(
        (_geostationary(41.5), GEOS_GRID),
        (_geostationary(41.5), GEOS_GRID),
        id="one CRS without an EPSG code",
    ),
    pytest.param(
        (32636, UTM_GRID), (32636, UTM_ONE_CENTIMETRE_EAST), id="1 cm of rounding"
    ),
]


@pytest.mark.parametrize("mine, theirs", DIFFERENT_GRIDS)
class TestAnotherGridIsRefused:
    """Cells that lie in different places must not be combined."""

    def test_the_predicate_says_no(self, mine: tuple, theirs: tuple):
        """The two cubes do not share a grid, as variables or as containers."""
        a, b = _cube(*mine), _cube(*theirs)
        assert _same_spatial_grid(a.get_variable("t"), b.get_variable("t")) is False
        assert _same_spatial_grid(a, b) is False

    def test_interp_like(self, mine: tuple, theirs: tuple):
        """`interp_like` refuses the donor."""
        cube = _cube(*mine).get_variable("t")
        donor = _cube(*theirs, steps=3).get_variable("t")
        with pytest.raises(ValueError, match="spatial grids"):
            cube.interp_like(donor)

    def test_broadcast_like(self, mine: tuple, theirs: tuple):
        """`broadcast_like` refuses the donor."""
        cube = _cube(*mine).get_variable("t")
        donor = _cube(*theirs).get_variable("t")
        with pytest.raises(AlignmentError, match="spatial grids"):
            cube.broadcast_like(donor)

    def test_update(self, mine: tuple, theirs: tuple):
        """`update` refuses the donor and leaves the receiver as it was."""
        cube = _cube(*mine)
        donor = _cube(*theirs).get_variable("t")
        with pytest.raises(AlignmentError, match="different grid"):
            cube.update({"u": donor})
        assert cube.variable_names == ["t"]


@pytest.mark.parametrize("mine, theirs", SAME_GRID)
class TestTheSameGridIsAccepted:
    """The stricter check still accepts one grid."""

    def test_the_predicate_says_yes(self, mine: tuple, theirs: tuple):
        """An equal CRS and rounding noise are the same grid."""
        a, b = _cube(*mine).get_variable("t"), _cube(*theirs).get_variable("t")
        assert _same_spatial_grid(a, b) is True

    def test_interp_like(self, mine: tuple, theirs: tuple):
        """`interp_like` accepts the donor and takes its steps."""
        result = (
            _cube(*mine)
            .get_variable("t")
            .interp_like(_cube(*theirs, steps=3).get_variable("t"))
        )
        assert result.band_count == 3
