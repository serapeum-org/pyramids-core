"""Every reader of a time axis takes the nanosecond one the collection writer produces (#1943).

`cftime` counts in microseconds at best and refuses `nanoseconds since ...` in both directions.
`test_cf_time_nanosecond_axis.py` covers the decoder itself; this covers what is built on it.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import cftime
import numpy as np
import pytest

from pyramids.dataset import Dataset, DatasetCollection
from pyramids.errors import TimeDecodingWarning
from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF
from pyramids.netcdf.engines import interop
from pyramids.netcdf.labeled import LabeledDataset
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.dataset import TIME_CALENDAR_ATTR, TIME_UNITS_ATTR
from pyramids.netcdf.utils import (
    create_time_conversion_func,
    decode_cf_time,
    encode_cf_time,
)

pytestmark = pytest.mark.core

NANOSECONDS = "nanoseconds since 1970-01-01 00:00:00"
MICROSECONDS = "microseconds since 1970-01-01 00:00:00"
#: Daily steps over a leap day, the second with digits only a nanosecond count holds.
DATES = np.array(
    ["2024-02-28", "2024-02-29T00:00:00.123456789", "2024-03-01"],
    dtype="datetime64[ns]",
)


@pytest.fixture
def cube(tmp_path: Path) -> NetCDF:
    """A cube read from a file `DatasetCollection.to_netcdf` wrote."""
    geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326)
    steps = [
        Dataset.from_array(np.full((2, 2), float(step)), geo_ref=geo_ref)
        for step in range(3)
    ]
    path = tmp_path / "cube.nc"
    DatasetCollection(steps[0], 3, datasets=steps).to_netcdf(
        str(path), time_coords=DATES
    )
    return NetCDF.read_file(str(path))


class TestCalendarMembers:
    """`convert_calendar`, `interp_calendar` and `anomaly` on the written cube."""

    def test_convert_calendar_drops_the_leap_day(self, cube: NetCDF):
        """`noleap` has no 29 February, so that step goes."""
        assert cube.convert_calendar("noleap").time_stamp == [
            "2024-02-28",
            "2024-03-01",
        ]

    def test_the_result_counts_in_microseconds(self, cube: NetCDF):
        """No other reader takes nanoseconds on a model calendar."""
        converted = cube.convert_calendar("noleap").get_variable("Band_1")
        assert converted._resolved_band_dim_time_attrs()["time"] == (
            MICROSECONDS,
            "noleap",
        )

    def test_the_result_survives_a_file(self, cube: NetCDF, tmp_path: Path):
        """The converted axis is written and read back."""
        path = str(tmp_path / "noleap.nc")
        cube.convert_calendar("noleap").to_file(path)
        assert NetCDF.read_file(path).time_stamp == ["2024-02-28", "2024-03-01"]

    def test_on_a_variable(self, cube: NetCDF):
        """A variable converts as its container does."""
        converted = cube.get_variable("Band_1").convert_calendar("360_day")
        assert converted.band_count == 3

    def test_interp_calendar(self, cube: NetCDF):
        """A cube interpolated onto its own stamps is itself, stamps and units included."""
        result = cube.interp_calendar(cube)
        variable = result.get_variable("Band_1")
        np.testing.assert_allclose(variable.read_array()[:, 0, 0], [0.0, 1.0, 2.0])
        assert variable._resolved_band_dim_time_attrs()["time"][0] == NANOSECONDS
        assert (
            list(result.get_dimension_values("time")) == DATES.astype("int64").tolist()
        )

    def test_anomaly(self, cube: NetCDF):
        """February's two steps are centred on their own mean."""
        result = cube.get_variable("Band_1").anomaly("time", z=False).read_array()
        np.testing.assert_allclose(result[:, 0, 0], [-0.5, 0.5, 0.0])

    def test_an_infinite_offset_is_refused(self):
        """`cftime` masks it, and without the mask it would read as the origin."""
        broken = NetCDF.from_array(
            np.zeros((2, 2, 2)),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
            variable_name="t",
            dims=ExtraDimensions(
                name="time",
                values=[0.0, np.inf],
                attrs={"time": {"units": "days since 2001-01-01"}},
            ),
        )
        with pytest.raises(ValueError, match="time"):
            broken.convert_calendar("noleap")


class TestTheXarrayBridge:
    """`to_xarray` decodes the axis and `from_xarray` writes it back unchanged."""

    # to_xarray()/from_xarray() are the only xarray-backed members in this module; everything
    # else here calls the pure-python interop._encode/_decode helpers. The module is
    # `pytest.mark.core`, so without this marker the extras-free `-m core` wheel legs select
    # these two and OptionalPackageDoesNotExist fails all 15 of them. `interop` is the gate for
    # the xarray peer (tests/_marks.py) and routes them to the interop extras row, which
    # installs xarray>=2023.1.0 (pure-wheel-test.yml:235).
    @pytest.mark.interop
    def test_the_coordinate_is_datetime64(self, cube: NetCDF):
        """Decoded to the nanosecond, with nothing to report."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", TimeDecodingWarning)
            time = cube.to_xarray()["time"]
        np.testing.assert_array_equal(time.values, DATES)
        assert time.dtype == DATES.dtype

    @pytest.mark.interop
    def test_the_axis_round_trips_exactly(self, cube: NetCDF):
        """The stored integers and their units come back as they were."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", TimeDecodingWarning)
            back = NetCDF.from_xarray(cube.to_xarray())
        time = back._raster.GetRootGroup().OpenMDArray("time")
        assert time.ReadAsArray().tolist() == DATES.astype("int64").tolist()
        assert time.GetUnit() == NANOSECONDS

    def test_a_date_far_from_the_origin_is_still_read_back(self):
        """The exact path stops short of the type's range; what it leaves is still decoded."""
        values = np.array(["2024-02-29T01:02:03.123456"], dtype="datetime64[ns]")
        units = "nanoseconds since 2200-01-01"
        offsets = interop._encode_in_declared_units(values, units, "standard")
        decoded = interop._decode_cf_offsets(offsets, units, "standard", "time")
        np.testing.assert_array_equal(decoded, values)

    def test_a_step_added_up_lands_on_its_time(self):
        """The bridge rounds to the microsecond, so the error of the sum is not a time."""
        seconds = np.cumsum(np.full(100_000, 0.1))
        decoded = interop._decode_cf_offsets(
            seconds, "seconds since 2024-01-01", "standard", "time"
        )
        steps = np.arange(1, 100_001) * np.timedelta64(100, "ms")
        np.testing.assert_array_equal(decoded, np.datetime64("2024-01-01") + steps)

    def test_a_missing_instant_encodes_as_nan(self):
        """An integer count has no `NaN`, so the axis becomes float."""
        values = np.array(["1970-01-01", "NaT"], dtype="datetime64[ns]")
        offsets = interop._encode_in_declared_units(values, NANOSECONDS, "standard")
        np.testing.assert_array_equal(offsets, [0.0, np.nan])

    @pytest.mark.parametrize(
        "date, units",
        [
            pytest.param("3000-01-01", NANOSECONDS, id="date out of range"),
            pytest.param(
                "2200-01-01", "nanoseconds since 1700-01-01", id="count out of range"
            ),
        ],
    )
    def test_a_count_that_does_not_fit_is_not_wrapped(self, date: str, units: str):
        """The axis falls back to the epoch encoding, and says so."""
        values = np.array([date], dtype="datetime64[us]")
        with pytest.warns(TimeDecodingWarning):
            offsets = interop._encode_in_declared_units(values, units, "standard")
        assert offsets is None


class TestOrdinaryAxesDecodeAsBefore:
    """Decoding through the shared decoder keeps what `cftime` gave the bridge."""

    @pytest.mark.parametrize(
        "origin, expected",
        [
            ("1970-01-01T00:00:00Z", "1970-01-01T01:00"),
            ("1970-01-01 00:00:00+00:00", "1970-01-01T01:00"),
            ("1970-01-01 00:00:00 +02:00", "1969-12-31T23:00"),
        ],
    )
    def test_an_origin_with_a_zone(self, origin: str, expected: str):
        """The zone is applied, and does not fail the export."""
        decoded = interop._decode_cf_offsets(
            np.array([3600]), f"seconds since {origin}", "standard", "time"
        )
        assert decoded.tolist() == [np.datetime64(expected, "ns").item()]

    def test_a_zone_in_a_time_stamp(self):
        """`time_stamp` applies the zone too, where it used to raise."""
        convert = create_time_conversion_func(
            "seconds since 1970-01-01 00:00:00 +02:00", "%Y-%m-%d %H:%M"
        )
        assert convert(3600) == "1969-12-31 23:00"

    @pytest.mark.parametrize(
        "offset, units, expected",
        [
            (19723.5, "days since 1970-01-01", "2024-01-01T12:00"),
            (1086936, "hours since 1900-01-01", "2023-12-31T00:00"),
        ],
    )
    def test_a_float32_axis(self, offset: float, units: str, expected: str):
        """The offset is scaled in double precision, so the hour is right."""
        decoded = interop._decode_cf_offsets(
            np.array([offset], dtype="float32"), units, "standard", "time"
        )
        assert decoded.tolist() == [np.datetime64(expected, "ns").item()]

    @pytest.mark.parametrize("period, code", [("hours", "h"), ("days", "D")])
    def test_ten_minute_steps_far_from_the_origin(self, period: str, code: str):
        """Every step of a month in 1900-based float offsets lands on its minute."""
        steps = np.arange(
            np.datetime64("2024-01-01"),
            np.datetime64("2024-02-01"),
            np.timedelta64(10, "m"),
        )
        offsets = (steps - np.datetime64("1900-01-01")) / np.timedelta64(1, code)
        decoded = interop._decode_cf_offsets(
            offsets, f"{period} since 1900-01-01", "standard", "time"
        )
        np.testing.assert_array_equal(decoded, steps)


HOURS = np.arange(24) * np.timedelta64(1, "h") + np.datetime64("2024-01-01", "ns")


@pytest.mark.parametrize(
    "units, unit, step",
    [
        ("days since 1970-01-01", "D", np.timedelta64(1, "h")),
        ("days since 1900-01-01", "D", np.timedelta64(10, "m")),
        ("days since 2017-01-01", "D", np.timedelta64(1, "h")),
        ("hours since 2000-01-01", "h", np.timedelta64(1, "m")),
        ("minutes since 1970-01-01", "m", np.timedelta64(1, "s")),
        ("seconds since 1970-01-01", "s", np.timedelta64(100, "ms")),
    ],
)
def test_the_decoder_lands_on_the_step(units: str, unit: str, step: np.timedelta64):
    """A float offset's own rounding error is not part of the time."""
    steps = np.datetime64("2024-01-01", "ns") + np.arange(5000) * step
    offsets = (steps - np.datetime64(units[-10:])) / np.timedelta64(1, unit)
    np.testing.assert_array_equal(decode_cf_time(offsets, units), steps)


def test_the_decoder_keeps_nanoseconds_a_float_can_hold():
    """Near its origin a float offset is finer than a nanosecond, and nothing is rounded."""
    decoded = decode_cf_time(np.array([0.123456789]), "seconds since 2024-01-01")
    assert str(decoded[0]) == "2024-01-01T00:00:00.123456789"


def test_an_hourly_axis_in_days_reads_on_the_hour(tmp_path: Path):
    """`LabeledDataset` hands over what the decoder returns."""
    days = (HOURS - np.datetime64("1970-01-01")) / np.timedelta64(1, "D")
    path = str(tmp_path / "hourly.nc")
    NetCDF.from_array(
        np.zeros((24, 2, 2)),
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
        variable_name="t",
        dims=ExtraDimensions(
            name="time",
            values=days.tolist(),
            attrs={"time": {"units": "days since 1970-01-01"}},
        ),
    ).to_file(path)
    np.testing.assert_array_equal(LabeledDataset.read_file(path)["time"].values, HOURS)


class TestAMissingOffset:
    """A `NaN` or infinite offset is missing, not the origin."""

    def test_nat_survives_the_bridge(self):
        """`NaT` encodes to `NaN` and decodes to `NaT`."""
        values = np.array(
            ["2024-01-01T00", "NaT", "2024-01-01T12"], dtype="datetime64[ns]"
        )
        units = "hours since 2024-01-01"
        offsets = interop._encode_in_declared_units(values, units, "standard")
        decoded = interop._decode_cf_offsets(offsets, units, "standard", "time")
        np.testing.assert_array_equal(decoded, values)

    def test_an_infinite_offset_is_missing(self):
        """`inf` names no instant either."""
        decoded = interop._decode_cf_offsets(
            np.array([0.0, np.inf]), "days since 1970-01-01", "standard", "time"
        )
        assert np.isnat(decoded).tolist() == [False, True]

    def test_a_model_calendar_with_a_missing_offset_is_declined(self):
        """The reason names the calendar's own type, not the missing value's."""
        with pytest.warns(TimeDecodingWarning, match="DatetimeNoLeap"):
            decoded = interop._decode_cf_offsets(
                np.array([np.nan, 0.0]), "days since 1970-01-01", "noleap", "time"
            )
        assert decoded is None


def test_the_decoder_reads_nanoseconds_on_a_model_calendar():
    """`is_cf_time_units` admits the axis, so the decoder must not refuse it."""
    decoded = decode_cf_time(np.array([0, 86_400 * 10**9]), NANOSECONDS, "noleap")
    assert decoded.tolist() == [
        cftime.DatetimeNoLeap(1970, 1, 1),
        cftime.DatetimeNoLeap(1970, 1, 2),
    ]


class TestTheScalarEncoder:
    """`encode_cf_time`, which selection bounds and the mesh writer use."""

    @pytest.mark.parametrize("calendar", ["standard", "noleap"])
    def test_nanoseconds(self, calendar: str):
        """One day is 86,400 seconds in either calendar."""
        assert encode_cf_time("1970-01-02", NANOSECONDS, calendar) == 86_400e9

    def test_a_date_range_selects_on_the_axis(self, cube: NetCDF):
        """`LabeledDataset.sel` turns each bound into an offset."""
        store = LabeledDataset.read_file(cube.file_name)
        picked = store.sel(time=slice("2024-02-29", "2024-03-01"))
        assert picked["time"].shape == (2,)


class TestAMesh:
    """The mesh counterparts."""

    @pytest.fixture
    def mesh(self) -> MeshDataset:
        """Two triangles with three dated steps, counted in nanoseconds."""
        dataset = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"depth": np.arange(6.0).reshape(3, 2)},
            data_locations={"depth": "face"},
        )
        dataset["depth"].dimensions = ("time", "mesh2d_nFaces")
        dataset["depth"].attributes = {
            **dataset["depth"].attributes,
            "time_values": list(DATES.astype("datetime64[D]").astype(DATES.dtype)),
            TIME_UNITS_ATTR: NANOSECONDS,
            TIME_CALENDAR_ATTR: "standard",
        }
        return dataset

    def test_the_dates_survive_a_file(self, mesh: MeshDataset, tmp_path: Path):
        """The writer used to warn and drop the time axis."""
        path = str(tmp_path / "mesh.nc")
        mesh.io.to_file(path)
        stamps = MeshDataset.read_file(path).time_stamp
        assert [str(stamp)[:10] for stamp in stamps] == [
            "2024-02-28",
            "2024-02-29",
            "2024-03-01",
        ]

    def test_interp_calendar_keeps_the_targets_units(self, mesh: MeshDataset):
        """The result lines up with the target, units included."""
        result = mesh.selection.interp_calendar(mesh)
        assert result["depth"].attributes[TIME_UNITS_ATTR] == NANOSECONDS

    def test_convert_calendar(self, mesh: MeshDataset, tmp_path: Path):
        """The converted axis is written and read back."""
        path = str(tmp_path / "mesh.nc")
        mesh.selection.convert_calendar("noleap").io.to_file(path)
        assert list(MeshDataset.read_file(path).time_stamp) == [
            cftime.DatetimeNoLeap(2024, 2, 28),
            cftime.DatetimeNoLeap(2024, 3, 1),
        ]
