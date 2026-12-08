"""Reading CF `timeSeries` files this writer did not produce (issue #1778, B5).

`sampling_io`'s docstring states the reader is verified against the specification and against its
own writer, **not** against third-party output. Checking that limit against a real NCEI "gold
standard" template file found a genuine defect: the reader located the station identifier by the
NAME this writer happens to give it (`station_name`), where CF locates it by
`cf_role = "timeseries_id"` and says nothing about the name.

The NCEI file calls that array `timeSeries`, so the reader raised a raw GDAL
`RuntimeError: Array station_name does not exist` on a valid, compliant file.

The fixtures below reproduce that shape by hand rather than committing the NCEI file, whose own
`license` attribute reads "Freely available" -- not a public-domain dedication.
"""

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf.sampling_io import (
    read_cf_timeseries,
    sniff_timeseries_layout,
)


def _foreign_timeseries(path: str, id_name: str = "timeSeries") -> str:
    """Write a CF `timeSeries` file whose identifier array is named ``id_name``.

    Mirrors the NCEI v2.0 orthogonal template's structure: a `cf_role`-tagged identifier over an
    instance dimension, per-instance `lat`/`lon`, a shared `time`, and data as
    ``(instance, time)``. Built with raw GDAL rather than this module's writer, so it is genuinely
    not our own output.

    Args:
        path: Destination path.
        id_name: What to call the identifier array. The point of the fixture is that CF does not
            constrain this.

    Returns:
        str: ``path``.
    """
    handle = gdal.GetDriverByName("netCDF").CreateMultiDimensional(path)
    root = handle.GetRootGroup()
    root.CreateAttribute("featureType", [], gdal.ExtendedDataType.CreateString()).Write(
        "timeSeries"
    )
    root.CreateAttribute("Conventions", [], gdal.ExtendedDataType.CreateString()).Write(
        "CF-1.6"
    )
    instance = root.CreateDimension(id_name, None, None, 2)
    clock = root.CreateDimension("time", None, None, 3)

    identifier = root.CreateMDArray(
        id_name, [instance], gdal.ExtendedDataType.CreateString()
    )
    identifier.CreateAttribute(
        "cf_role", [], gdal.ExtendedDataType.CreateString()
    ).Write("timeseries_id")
    identifier.Write(["alpha", "beta"])

    double = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    times = root.CreateMDArray("time", [clock], double)
    times.CreateAttribute(
        "standard_name", [], gdal.ExtendedDataType.CreateString()
    ).Write("time")
    times.Write(np.array([0.0, 1.0, 2.0]))

    for name, values in (("lat", [51.0, 52.0]), ("lon", [3.0, 4.0])):
        array = root.CreateMDArray(name, [instance], double)
        array.CreateAttribute(
            "standard_name", [], gdal.ExtendedDataType.CreateString()
        ).Write("latitude" if name == "lat" else "longitude")
        array.Write(np.array(values))

    data = root.CreateMDArray("temp", [instance, clock], double)
    data.Write(np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]))

    data = None
    times = None
    identifier = None
    clock = None
    instance = None
    root = None
    handle = None
    return path


class TestAForeignIdentifierName:
    """CF ties the identifier to `cf_role`, not to a name."""

    def test_a_file_naming_its_identifier_differently_is_read(self, tmp_path):
        """Measured before the fix: RuntimeError: Array station_name does not exist."""
        path = _foreign_timeseries(str(tmp_path / "foreign.nc"))
        dataset = read_cf_timeseries(path)
        assert dataset.n_station == 2, dataset.n_station

    def test_the_names_come_from_the_cf_role_array(self, tmp_path):
        """The identifier's values are the station names, whatever the array is called."""
        path = _foreign_timeseries(str(tmp_path / "foreign.nc"))
        assert read_cf_timeseries(path).station_names == ["alpha", "beta"]

    def test_the_values_are_read_in_the_right_orientation(self, tmp_path):
        """Stored `(instance, time)`; the dataset's leading axis must be time.

        Getting this backwards is silent -- the shape is plausible either way for a square
        block -- so the fixture is deliberately 2 stations by 3 steps.
        """
        path = _foreign_timeseries(str(tmp_path / "foreign.nc"))
        dataset = read_cf_timeseries(path)
        assert dataset["temp"].shape == (3, 2), dataset["temp"].shape
        np.testing.assert_allclose(
            dataset.series_for("beta", "temp"), [10.0, 20.0, 30.0]
        )

    def test_the_layout_is_sniffed_as_orthogonal(self, tmp_path):
        """A shared time coordinate is CF's orthogonal multidimensional layout."""
        path = _foreign_timeseries(str(tmp_path / "foreign.nc"))
        assert sniff_timeseries_layout(path) == "orthogonal"

    def test_our_own_spelling_still_works(self, tmp_path):
        """The fix must not break the name this writer uses."""
        path = _foreign_timeseries(str(tmp_path / "ours.nc"), id_name="station_name")
        assert read_cf_timeseries(path).station_names == ["alpha", "beta"]

    def test_a_file_with_no_cf_role_anywhere_is_refused_by_name(self, tmp_path):
        """Without an identifier there is nothing to name the stations, and a raw GDAL
        RuntimeError is not an answer a caller can act on."""
        path = str(tmp_path / "noid.nc")
        handle = gdal.GetDriverByName("netCDF").CreateMultiDimensional(path)
        root = handle.GetRootGroup()
        root.CreateAttribute(
            "featureType", [], gdal.ExtendedDataType.CreateString()
        ).Write("timeSeries")
        clock = root.CreateDimension("time", None, None, 2)
        times = root.CreateMDArray(
            "time", [clock], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
        )
        times.CreateAttribute(
            "standard_name", [], gdal.ExtendedDataType.CreateString()
        ).Write("time")
        times.Write(np.array([0.0, 1.0]))
        times = None
        clock = None
        root = None
        handle = None
        with pytest.raises(ValueError, match="(?i)timeseries_id|identifier"):
            read_cf_timeseries(path)


class TestANumericIdentifier:
    """CF does not require the station identifier to be text.

    NCEI's template uses `int32`, and two things broke on it: `MDArray.Read()` returns raw bytes
    for a numeric array (a 1-element int32 came back as a 4-byte bytearray, which pandas rejected
    with "Length of values (4) does not match length of index (1)"), and the reader assumed the
    values were already strings. Our own files hid both, because this writer makes the identifier
    a string array.
    """

    @staticmethod
    def _numeric_id_file(path: str) -> str:
        """A CF `timeSeries` file whose `cf_role` identifier is `int32`, not text."""
        handle = gdal.GetDriverByName("netCDF").CreateMultiDimensional(path)
        root = handle.GetRootGroup()
        root.CreateAttribute(
            "featureType", [], gdal.ExtendedDataType.CreateString()
        ).Write("timeSeries")
        instance = root.CreateDimension("station", None, None, 2)
        clock = root.CreateDimension("time", None, None, 3)

        identifier = root.CreateMDArray(
            "station", [instance], gdal.ExtendedDataType.Create(gdal.GDT_Int32)
        )
        identifier.CreateAttribute(
            "cf_role", [], gdal.ExtendedDataType.CreateString()
        ).Write("timeseries_id")
        identifier.Write(np.array([41001, 41002], dtype="int32"))

        double = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
        times = root.CreateMDArray("time", [clock], double)
        times.CreateAttribute(
            "standard_name", [], gdal.ExtendedDataType.CreateString()
        ).Write("time")
        times.Write(np.array([0.0, 1.0, 2.0]))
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
        identifier = None
        clock = None
        instance = None
        root = None
        handle = None
        return path

    def test_a_numeric_identifier_is_read(self, tmp_path):
        """Measured before the fix: ValueError: Length of values (4) does not match ... (1)."""
        dataset = read_cf_timeseries(
            self._numeric_id_file(str(tmp_path / "numeric.nc"))
        )
        assert dataset.n_station == 2, dataset.n_station

    def test_numeric_identifiers_become_strings(self, tmp_path):
        """The `name` column must be text, because selection by name is what it is for."""
        dataset = read_cf_timeseries(
            self._numeric_id_file(str(tmp_path / "numeric.nc"))
        )
        assert dataset.station_names == ["41001", "41002"], dataset.station_names

    def test_the_numeric_names_are_selectable(self, tmp_path):
        """A stringified id is only useful if it round-trips through `sel`."""
        dataset = read_cf_timeseries(
            self._numeric_id_file(str(tmp_path / "numeric.nc"))
        )
        picked = dataset.sel(names=["41002"])
        np.testing.assert_allclose(
            picked.series_for("41002", "temp"), [10.0, 20.0, 30.0]
        )


class TestInstanceMetadataIsNotASeries:
    """CF's `z(instance)` is the station's own vertical position, not a one-step variable.

    The reader excluded structural arrays by a fixed NAME list, which `z` is not on. A real NCEI
    file carries `z(timeSeries)`, so it was read as a data variable and the dataset refused it:
    "variable 'z' has 1 steps but the 'time' axis has 10". The rule is now structural -- a data
    variable spans the observation dimension; anything else is per-instance metadata.
    """

    @staticmethod
    def _with_instance_metadata(path: str) -> str:
        """A CF `timeSeries` file carrying `z` and a second per-instance array."""
        handle = gdal.GetDriverByName("netCDF").CreateMultiDimensional(path)
        root = handle.GetRootGroup()
        root.CreateAttribute(
            "featureType", [], gdal.ExtendedDataType.CreateString()
        ).Write("timeSeries")
        instance = root.CreateDimension("timeSeries", None, None, 2)
        clock = root.CreateDimension("time", None, None, 4)
        double = gdal.ExtendedDataType.Create(gdal.GDT_Float64)

        identifier = root.CreateMDArray(
            "timeSeries", [instance], gdal.ExtendedDataType.CreateString()
        )
        identifier.CreateAttribute(
            "cf_role", [], gdal.ExtendedDataType.CreateString()
        ).Write("timeseries_id")
        identifier.Write(["alpha", "beta"])

        times = root.CreateMDArray("time", [clock], double)
        times.CreateAttribute(
            "standard_name", [], gdal.ExtendedDataType.CreateString()
        ).Write("time")
        times.Write(np.arange(4.0))
        for name, values, standard in (
            ("lat", [51.0, 52.0], "latitude"),
            ("lon", [3.0, 4.0], "longitude"),
            ("z", [-5.0, -12.0], "depth"),
            ("platform_height", [2.5, 3.5], None),
        ):
            array = root.CreateMDArray(name, [instance], double)
            if standard is not None:
                array.CreateAttribute(
                    "standard_name", [], gdal.ExtendedDataType.CreateString()
                ).Write(standard)
            array.Write(np.array(values))
        data = root.CreateMDArray("temp", [instance, clock], double)
        data.Write(np.arange(8.0).reshape(2, 4))

        data = None
        times = None
        identifier = None
        clock = None
        instance = None
        root = None
        handle = None
        return path

    def test_the_file_reads(self, tmp_path):
        """Measured before the fix: ValueError about 'z' having 1 step against a 4-step axis."""
        dataset = read_cf_timeseries(
            self._with_instance_metadata(str(tmp_path / "meta.nc"))
        )
        assert dataset.n_station == 2, dataset.n_station

    def test_z_is_not_a_variable(self, tmp_path):
        """`z` is where the station is, not something measured over time."""
        dataset = read_cf_timeseries(
            self._with_instance_metadata(str(tmp_path / "meta.nc"))
        )
        assert "z" not in dataset.variables, list(dataset.variables)

    def test_any_per_instance_array_is_excluded_not_just_z(self, tmp_path):
        """The rule is structural, so it covers arrays no name list would have anticipated."""
        dataset = read_cf_timeseries(
            self._with_instance_metadata(str(tmp_path / "meta.nc"))
        )
        assert "platform_height" not in dataset.variables, list(dataset.variables)

    def test_the_real_series_variable_survives(self, tmp_path):
        """Excluding metadata must not exclude the data."""
        dataset = read_cf_timeseries(
            self._with_instance_metadata(str(tmp_path / "meta.nc"))
        )
        assert list(dataset.variables) == ["temp"], list(dataset.variables)
        np.testing.assert_allclose(
            dataset.series_for("beta", "temp"), [4.0, 5.0, 6.0, 7.0]
        )
