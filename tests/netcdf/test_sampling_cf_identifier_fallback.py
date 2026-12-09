"""The identifier fallback and the no-obs-dimension arm (issue #1778, B5 follow-up)."""

import numpy as np
from osgeo import gdal

from pyramids.netcdf.sampling_io import read_cf_timeseries


def _file_without_cf_role(path: str) -> str:
    """A CF `timeSeries` file naming its identifier `station_name` but omitting `cf_role`.

    Plausible in the wild -- a writer that follows the common naming but forgets the attribute --
    and the reason `_identifier_name` falls back to the conventional name instead of refusing.
    """
    handle = gdal.GetDriverByName("netCDF").CreateMultiDimensional(path)
    root = handle.GetRootGroup()
    root.CreateAttribute("featureType", [], gdal.ExtendedDataType.CreateString()).Write(
        "timeSeries"
    )
    instance = root.CreateDimension("station", None, None, 2)
    clock = root.CreateDimension("time", None, None, 3)
    double = gdal.ExtendedDataType.Create(gdal.GDT_Float64)

    names = root.CreateMDArray(
        "station_name", [instance], gdal.ExtendedDataType.CreateString()
    )
    names.Write(["alpha", "beta"])

    times = root.CreateMDArray("time", [clock], double)
    times.CreateAttribute(
        "standard_name", [], gdal.ExtendedDataType.CreateString()
    ).Write("time")
    times.Write(np.arange(3.0))
    for name, values, standard in (
        ("lat", [51.0, 52.0], "latitude"),
        ("lon", [3.0, 4.0], "longitude"),
    ):
        array = root.CreateMDArray(name, [instance], double)
        array.CreateAttribute(
            "standard_name", [], gdal.ExtendedDataType.CreateString()
        ).Write(standard)
        array.Write(np.array(values))
    data = root.CreateMDArray("temp", [instance, clock], double)
    data.Write(np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]))

    data = None
    times = None
    names = None
    clock = None
    instance = None
    root = None
    handle = None
    return path


class TestTheIdentifierFallback:
    """A file with the conventional name but no `cf_role` still reads."""

    def test_the_conventional_name_is_used_when_no_role_is_declared(self, tmp_path):
        """Refusing here would reject files that are only missing one attribute."""
        dataset = read_cf_timeseries(_file_without_cf_role(str(tmp_path / "norole.nc")))
        assert dataset.station_names == ["alpha", "beta"], dataset.station_names

    def test_the_series_still_reads_in_the_right_orientation(self, tmp_path):
        """The fallback must not change how the values are oriented."""
        dataset = read_cf_timeseries(_file_without_cf_role(str(tmp_path / "norole.nc")))
        assert dataset["temp"].shape == (3, 2), dataset["temp"].shape
        np.testing.assert_allclose(
            dataset.series_for("beta", "temp"), [10.0, 20.0, 30.0]
        )
