"""A `SamplingDataset`'s global attributes survive a CF `timeSeries` file (#1955)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyramids.feature import FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
from pyramids.netcdf.sampling_io import read_cf_timeseries, write_cf_timeseries

pytestmark = pytest.mark.core


def _dataset(attributes: dict) -> SamplingDataset:
    """Two gauges with three steps, carrying `attributes`."""
    gauges = FeatureCollection.from_xyz([3.0, 4.0], [51.0, 52.0], crs=4326)
    gauges["name"] = ["a", "b"]
    level = SamplingVariable(
        name="level",
        location="station",
        shape=(3, 2),
        units="m",
        _data=np.arange(6.0).reshape(3, 2),
    )
    return SamplingDataset(
        stations=gauges,
        cross_sections=None,
        variables={"level": level},
        axis=SeriesAxis(values=np.arange(3.0)),
        crs_wkt=gauges.crs.to_wkt(),
        global_attributes=attributes,
    )


def _round_trip(attributes: dict, path: Path) -> dict:
    """`attributes` as they come back from a file."""
    write_cf_timeseries(_dataset(attributes), str(path))
    return read_cf_timeseries(str(path)).global_attributes


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("demo", id="str"),
        pytest.param(3, id="int"),
        pytest.param(1.5, id="float"),
        pytest.param(True, id="bool"),
        pytest.param([1.0, 2.0], id="list of float"),
        pytest.param(2**40, id="int beyond 32 bits"),
        pytest.param(np.int64(7), id="numpy int"),
        pytest.param(np.float32(2.5), id="numpy float"),
        pytest.param(np.bool_(True), id="numpy bool"),
    ],
)
def test_a_value_survives_the_file(value, tmp_path: Path):
    """An attribute comes back equal, and as a number when it was one."""
    back = _round_trip({"key": value}, tmp_path / "gauges.nc")
    assert back["key"] == value
    assert isinstance(back["key"], str) == isinstance(value, str)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(np.array([1.0, 2.0]), id="array"),
        pytest.param(list(np.array([1, 2])), id="list of numpy int"),
        pytest.param(tuple(np.array([1, 2], dtype="float32")), id="tuple of float32"),
    ],
)
def test_numpy_numbers_come_back_as_a_list(value, tmp_path: Path):
    """Several NumPy numbers are a vector attribute, not the text of their repr."""
    back = _round_trip({"pair": value}, tmp_path / "gauges.nc")
    assert back["pair"] == [1.0, 2.0]


@pytest.mark.parametrize("value", [2**70, np.uint64(2**63 + 5)])
def test_an_integer_no_type_holds_keeps_its_digits(value, tmp_path: Path):
    """An integer beyond 64 bits is written as text, since GDAL would clamp it."""
    back = _round_trip({"key": value}, tmp_path / "gauges.nc")
    assert back["key"] == str(value)


def test_a_numpy_value_that_is_no_number_is_text(tmp_path: Path):
    """A date has no netCDF type, so it is written as it reads."""
    back = _round_trip({"key": np.datetime64("2024-01-01")}, tmp_path / "gauges.nc")
    assert back["key"] == "2024-01-01"


def test_every_attribute_survives_a_second_write(tmp_path: Path):
    """What is read can be written again without a change."""
    first = _round_trip({"title": "demo", "version": 3}, tmp_path / "first.nc")
    assert {"title": "demo", "version": 3}.items() <= first.items()
    assert _round_trip(first, tmp_path / "second.nc") == first


def test_the_feature_type_is_the_writers_own(tmp_path: Path):
    """An attribute named `featureType` cannot make the file unreadable."""
    back = _round_trip({"featureType": "trajectory"}, tmp_path / "gauges.nc")
    assert back["featureType"] == "timeSeries"
