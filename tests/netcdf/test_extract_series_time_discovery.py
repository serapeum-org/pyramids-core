"""The time coordinate is discovered, not named (review round 2: R2-M4).

`_series_axis` called `get_time_values()`, which defaults to `var_name="time"`, so a file whose
coordinate is called anything else lost it silently and fell back to positional band indices --
while the method's docstring promised "the axis takes the file's own time coordinate and is named
`time`".

This is the same defect `_identifier_name` was written to fix on the CF reader side: locating a
coordinate by the name *this* project happens to use rather than by what identifies it. Committed
fixtures use `valid_time` (ERA5 style) alongside the plain `time`, and this repo's own writer
treats the name as configurable (`DatasetCollection.to_netcdf(time_dim=...)`), so the name is not
a safe key.
"""

import numpy as np
import pytest

from pyramids.feature import FeatureCollection
from pyramids.netcdf import NetCDF

#: A fixture whose time dimension IS called `time`, so the fast path stays covered.
PLAIN_TIME = "tests/data/netcdf/cf__20v__1d3-3d17__y-desc.nc"
#: An ERA5-style fixture whose time dimension is `valid_time`, which used to be dropped.
RENAMED_TIME = "tests/data/netcdf/cf__5v__1d4-3d1__geog__y-desc.nc"


def _probe(variable) -> FeatureCollection:
    """One named point inside a variable's extent."""
    x0, y0, x1, y1 = variable.total_bounds
    collection = FeatureCollection.from_xyz(
        [x0 + (x1 - x0) * 0.37], [y0 + (y1 - y0) * 0.37], crs=variable.epsg or 4326
    )
    collection["name"] = ["p"]
    return collection


def _first_band_variable(path: str):
    """The first variable in a file that actually carries bands."""
    container = NetCDF.read_file(path)
    for name in container.variable_names:
        candidate = container.variables[name]
        if getattr(candidate, "band_count", 0) > 1:
            return candidate
    pytest.skip(f"no multi-band variable in {path}")


class TestARenamedTimeCoordinateIsFound:
    """The coordinate exists under another name and must still be used."""

    def test_the_axis_is_named_time(self):
        """Measured before the fix: `'band'`, with the file's coordinate silently dropped."""
        variable = _first_band_variable(RENAMED_TIME)
        series = variable.analysis.extract_series(_probe(variable))
        assert series.series_axis.name == "time", series.series_axis.name

    def test_the_axis_is_not_positional(self):
        """Positional indices are what the fallback produced, so their absence is the signal."""
        variable = _first_band_variable(RENAMED_TIME)
        values = np.asarray(
            variable.analysis.extract_series(_probe(variable)).series_axis.values
        )
        assert not np.array_equal(values, np.arange(len(values))), values.tolist()

    def test_the_axis_length_matches_the_band_count(self):
        """A coordinate of the wrong length is not this variable's time and must be rejected."""
        variable = _first_band_variable(RENAMED_TIME)
        series = variable.analysis.extract_series(_probe(variable))
        assert len(series.series_axis) == variable.band_count


class TestThePlainTimeCoordinateStillWorks:
    """The fast path -- the source's own default -- is tried first and must not regress."""

    def test_the_axis_is_named_time(self):
        variable = _first_band_variable(PLAIN_TIME)
        series = variable.analysis.extract_series(_probe(variable))
        assert series.series_axis.name == "time", series.series_axis.name

    def test_the_values_are_the_files_own(self):
        """Compared against the variable's own coordinate, not merely "not arange"."""
        variable = _first_band_variable(PLAIN_TIME)
        series = variable.analysis.extract_series(_probe(variable))
        np.testing.assert_allclose(
            np.asarray(series.series_axis.values, dtype="float64"),
            np.asarray(variable.get_time_values(), dtype="float64"),
        )


class TestAPlainRasterKeepsABandAxis:
    """A source with no time coordinate must not acquire one from the search."""

    def test_a_geotiff_axis_is_still_named_band(self):
        """Trying several candidate names must not end up inventing a coordinate."""
        from pyramids.dataset import Dataset

        raster = Dataset.read_file(
            "tests/data/geotiff/"
            "S2A_MSIL2A_20200215T082021_N0214_R121_T36SXA_20200215T110825_image_0_0.tif"
        )
        x0, y0, x1, y1 = raster.total_bounds
        points = FeatureCollection.from_xyz(
            [x0 + (x1 - x0) * 0.37], [y0 + (y1 - y0) * 0.37], crs=raster.epsg
        )
        points["name"] = ["p"]
        series = raster.analysis.extract_series(points)
        assert series.series_axis.name == "band", series.series_axis.name
        np.testing.assert_array_equal(
            np.asarray(series.series_axis.values), np.arange(raster.band_count)
        )
