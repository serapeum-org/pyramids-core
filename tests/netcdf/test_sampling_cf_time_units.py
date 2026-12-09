"""A dated axis writes as CF numeric time (review round 2: R2-H2).

A `DatasetCollection` read from dated file names carries real timestamps, so its extracted axis
is a `<U10` string array -- and `write_cf_timeseries` failed outright with
`ValueError: could not convert string to float`. Only the unlabelled positional fallback was
writable, which meant the more informative axis was the one that could not be saved. Round 1's
four tests for that axis asserted its values and never attempted a round trip.

CF stores time as a NUMBER plus a reference (`units = "seconds since ..."`), never as a date
string, so the writer converts.
"""

import numpy as np
import pandas as pd
import pytest
from osgeo import gdal

from pyramids.dataset.collection import DatasetCollection
from pyramids.feature import FeatureCollection
from pyramids.netcdf.sampling_io import read_cf_timeseries, write_cf_timeseries

STACK = "tests/data/geotiff/rhine"
DATES = ["1979-01-01", "1979-01-02", "1979-01-03"]
#: 1979-01-01 .. 1979-01-03 as whole seconds since the Unix epoch, computed by hand so the test
#: does not verify the conversion against the same expression that performs it.
EPOCH_SECONDS = [283996800.0, 284083200.0, 284169600.0]


@pytest.fixture()
def dated_series(tmp_path):
    """A one-gauge series extracted from a cube whose `time` is real dates."""
    cube = DatasetCollection.from_files(STACK)
    first = cube.iloc(0)
    x0, y0, x1, y1 = first.total_bounds
    gauges = FeatureCollection.from_xyz(
        [x0 + (x1 - x0) * 0.37], [y0 + (y1 - y0) * 0.37], crs=first.epsg
    )
    gauges["name"] = ["g0"]
    cube.time = DATES
    try:
        yield cube.analysis.extract_series(gauges)
    finally:
        cube.time = None


class TestADatedAxisIsWritable:
    """The failure, and what the file ends up containing."""

    def test_the_in_memory_axis_keeps_the_dates(self, dated_series):
        """The conversion is a WRITE concern -- in memory the dates stay readable."""
        assert [str(value) for value in dated_series.series_axis.values] == DATES

    def test_the_write_succeeds(self, dated_series, tmp_path):
        """Measured before the fix: ValueError: could not convert string to float."""
        path = write_cf_timeseries(dated_series, str(tmp_path / "dated.nc"))
        assert path.endswith("dated.nc")

    def test_the_file_holds_numeric_seconds(self, dated_series, tmp_path):
        """Checked against hand-computed epoch seconds, not against the writer's own maths.

        An earlier attempt divided a pandas `view("int64")` by 1e9 and produced 283996.8 instead
        of 283996800 -- the view's unit was microseconds, not nanoseconds. Comparing against a
        literal is what catches that; comparing against the same expression would not have.
        """
        path = write_cf_timeseries(dated_series, str(tmp_path / "dated.nc"))
        handle = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        array = handle.GetRootGroup().OpenMDArray("time")
        values = np.asarray(array.ReadAsArray(), dtype="float64")
        array = None
        handle = None
        np.testing.assert_allclose(values, EPOCH_SECONDS)

    def test_the_file_declares_the_cf_reference(self, dated_series, tmp_path):
        """A number without its reference is meaningless -- CF requires the `units`."""
        path = write_cf_timeseries(dated_series, str(tmp_path / "dated.nc"))
        handle = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        array = handle.GetRootGroup().OpenMDArray("time")
        unit = array.GetUnit()
        array = None
        handle = None
        assert unit == "seconds since 1970-01-01 00:00:00", unit

    def test_the_dates_survive_the_round_trip(self, dated_series, tmp_path):
        """Decoding the read-back seconds must give the dates that went in."""
        path = write_cf_timeseries(dated_series, str(tmp_path / "dated.nc"))
        seconds = np.asarray(read_cf_timeseries(path).series_axis.values)
        decoded = [str(stamp.date()) for stamp in pd.to_datetime(seconds, unit="s")]
        assert decoded == DATES, decoded


class TestAPositionalAxisIsUnchanged:
    """The fallback was already writable and must stay byte-identical."""

    @staticmethod
    def _positional():
        """The same extraction with no `time` set on the cube."""
        cube = DatasetCollection.from_files(STACK)
        first = cube.iloc(0)
        x0, y0, x1, y1 = first.total_bounds
        gauges = FeatureCollection.from_xyz(
            [x0 + (x1 - x0) * 0.37], [y0 + (y1 - y0) * 0.37], crs=first.epsg
        )
        gauges["name"] = ["g0"]
        return cube.analysis.extract_series(gauges)

    def test_it_still_writes(self, tmp_path):
        """No regression on the path that already worked."""
        path = write_cf_timeseries(self._positional(), str(tmp_path / "plain.nc"))
        assert read_cf_timeseries(path).n_station == 1

    def test_the_values_stay_the_step_indices(self, tmp_path):
        """A bare step number is not a time, so it must not be reinterpreted as one."""
        path = write_cf_timeseries(self._positional(), str(tmp_path / "plain.nc"))
        np.testing.assert_allclose(
            np.asarray(read_cf_timeseries(path).series_axis.values), [0.0, 1.0, 2.0]
        )

    def test_no_time_reference_is_invented(self, tmp_path):
        """Stamping "seconds since 1970" on a step index would assert a reference it has none of."""
        path = write_cf_timeseries(self._positional(), str(tmp_path / "plain.nc"))
        handle = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        array = handle.GetRootGroup().OpenMDArray("time")
        unit = array.GetUnit()
        array = None
        handle = None
        assert unit == "", repr(unit)
