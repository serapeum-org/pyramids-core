"""Tests for :mod:`pyramids.feature.series` -- the sampling data model (issue #1758).

Fixtures here are deliberately **asymmetric**: ``n_station``, ``n_section`` and the axis length are
all different, and every station carries a distinct value. A symmetric fixture (3 stations, 3 steps,
equal values) passes just as happily when the value table is transposed or offset by one station,
which is precisely the defect class the constructor invariants exist to catch.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from pyramids.feature import FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis

N_TIME = 5
N_STATION = 3
N_SECTION = 2


def _stations(crs=4326) -> FeatureCollection:
    """Three named point gauges, at distinct coordinates."""
    collection = FeatureCollection.from_xyz(
        [0.0, 1.0, 2.0], [10.0, 11.0, 12.0], crs=crs
    )
    collection["name"] = ["gauge_a", "gauge_b", "gauge_c"]
    return collection


def _sections(crs=4326) -> FeatureCollection:
    """Two named polyline cross-sections."""
    frame = gpd.GeoDataFrame(
        {"name": ["weir", "outlet"]},
        geometry=[LineString([(0, 0), (0, 1)]), LineString([(5, 0), (5, 1)])],
        crs=crs,
    )
    return FeatureCollection(frame)


def _axis() -> SeriesAxis:
    """A five-step shared time axis."""
    return SeriesAxis(values=np.arange(N_TIME, dtype="float64"), name="time")


def _waterlevel() -> SamplingVariable:
    """A station-located variable whose every column is distinguishable.

    Column ``j`` holds ``100 * j + step``, so a transposed or shifted table cannot match.
    """
    data = np.array(
        [
            [100.0 * station + step for station in range(N_STATION)]
            for step in range(N_TIME)
        ]
    )
    return SamplingVariable(
        name="waterlevel",
        location="station",
        shape=(N_TIME, N_STATION),
        units="m",
        standard_name="sea_surface_height",
        _data=data,
    )


def _discharge() -> SamplingVariable:
    """A cross-section-located variable, integrated flux rather than a point sample."""
    data = np.array(
        [
            [1000.0 * section + step for section in range(N_SECTION)]
            for step in range(N_TIME)
        ]
    )
    return SamplingVariable(
        name="discharge",
        location="cross_section",
        shape=(N_TIME, N_SECTION),
        units="m3 s-1",
        _data=data,
    )


def _dataset(**overrides) -> SamplingDataset:
    """A dataset carrying both location kinds, with keyword overrides for refusal tests."""
    kwargs = {
        "stations": _stations(),
        "cross_sections": _sections(),
        "variables": {"waterlevel": _waterlevel(), "discharge": _discharge()},
        "axis": _axis(),
        "crs_wkt": _stations().crs.to_wkt(),
    }
    kwargs.update(overrides)
    return SamplingDataset(**kwargs)


class TestItHoldsBothLocationKinds:
    """The headline capability: one container, two genuinely different location kinds (#1758)."""

    def test_a_dataset_carries_stations_and_cross_sections_at_once(self):
        """A single history file holds both against one shared axis, so one object must too.

        Splitting them into two objects would duplicate the axis, the CRS and the global
        attributes, and make a driver hand back a pair that has to be kept in step.
        """
        dataset = _dataset()
        assert dataset.n_station == N_STATION, dataset.n_station
        assert dataset.n_section == N_SECTION, dataset.n_section

    def test_the_two_groups_have_independent_counts(self):
        """``n_station`` and ``n_section`` are unrelated, which is why one table cannot hold both."""
        dataset = _dataset()
        assert dataset.n_station != dataset.n_section, (
            "the fixture stopped being asymmetric"
        )

    def test_station_and_section_names_are_readable(self):
        """Selecting by name is the thing a nodes-only ``Mesh2d`` cannot do, so names are modelled."""
        dataset = _dataset()
        assert dataset.station_names == ["gauge_a", "gauge_b", "gauge_c"], (
            dataset.station_names
        )
        assert dataset.section_names == ["weir", "outlet"], dataset.section_names

    def test_a_station_only_dataset_is_valid(self):
        """Cross-sections are optional -- plenty of files carry gauges and nothing else."""
        dataset = _dataset(cross_sections=None, variables={"waterlevel": _waterlevel()})
        assert dataset.n_section == 0, dataset.n_section
        assert dataset.cross_sections is None

    def test_a_section_only_dataset_is_valid(self):
        """And the mirror case: sections with no gauges."""
        dataset = _dataset(stations=None, variables={"discharge": _discharge()})
        assert dataset.n_station == 0, dataset.n_station
        assert dataset.stations is None


class TestVariableAccess:
    """Variables are reached by name and carry their own metadata."""

    def test_a_variable_is_reached_by_name(self):
        """``dataset[name]`` returns the variable, not a bare array -- units survive."""
        dataset = _dataset()
        variable = dataset["waterlevel"]
        assert variable.units == "m", variable.units
        assert variable.shape == (N_TIME, N_STATION), variable.shape

    def test_membership_is_testable(self):
        """``in`` works, so a caller can probe without catching KeyError."""
        dataset = _dataset()
        assert "waterlevel" in dataset
        assert "nonexistent" not in dataset

    def test_variable_names_are_listed(self):
        """Both kinds' variables live in one namespace."""
        dataset = _dataset()
        assert sorted(dataset.variable_names) == ["discharge", "waterlevel"]

    def test_an_unknown_variable_name_is_refused_by_name(self):
        """The message has to say what was asked for, or a typo is unfindable."""
        dataset = _dataset()
        with pytest.raises(KeyError, match="nonexistent"):
            _ = dataset["nonexistent"]

    def test_a_lazy_variable_defers_its_read_until_touched(self):
        """Geometry and the axis load eagerly; a 50k-step table should not.

        The loader counter proves the deferral rather than assuming it: constructing must not
        call it, and the first ``.data`` access must.
        """
        calls = []
        expected = np.zeros((N_TIME, N_STATION))

        def loader():
            calls.append(1)
            return expected

        variable = SamplingVariable(
            name="lazy", location="station", shape=(N_TIME, N_STATION), _loader=loader
        )
        _dataset(variables={"lazy": variable})
        assert calls == [], "constructing the dataset read the values"
        np.testing.assert_array_equal(variable.data, expected)
        assert calls == [1], "the loader did not fire exactly once on first access"


class TestTheConstructorRefusesMeaninglessStates:
    """Five states are representable and meaningless; each is refused where it is cheap to catch.

    The type is handed to downstream code that cannot re-check these, so a silent accept turns
    into a wrong answer much later. Each test here fails if its guard is removed.
    """

    def test_a_dataset_with_neither_group_is_refused(self):
        """With no stations and no sections there is nowhere for a value to live."""
        with pytest.raises(ValueError, match="at least one"):
            SamplingDataset(
                stations=None, cross_sections=None, variables={}, axis=_axis()
            )

    def test_a_variable_naming_an_absent_group_is_refused(self):
        """``location='cross_section'`` with no cross-sections is unsatisfiable.

        The assertion pins the *absent-group* wording, not just the variable name. Matching the
        name alone passed with this guard disabled: the call then fell through to the
        location-count check, whose message also names the variable, so the test could not tell
        the two guards apart. Measured -- mutating the guard away left all 22 tests green.
        """
        variables = {"discharge": _discharge()}
        with pytest.raises(ValueError, match=r"has no 'cross_section' group"):
            SamplingDataset(
                stations=_stations(),
                cross_sections=None,
                variables=variables,
                axis=_axis(),
            )

    def test_a_variable_with_an_unknown_location_is_refused(self):
        """``location`` is a closed two-value set, not an open vocabulary."""
        variable = SamplingVariable(
            name="odd",
            location="structure",
            shape=(N_TIME, 1),
            _data=np.zeros((N_TIME, 1)),
        )
        with pytest.raises(ValueError, match="structure"):
            _dataset(variables={"odd": variable})

    def test_an_axis_length_mismatch_is_refused(self):
        """``shape[0]`` must equal the axis length, or every slice is silently wrong."""
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(N_TIME + 1, N_STATION),
            _data=np.zeros((N_TIME + 1, N_STATION)),
        )
        with pytest.raises(ValueError, match="axis"):
            _dataset(variables={"waterlevel": variable})

    def test_a_location_count_mismatch_is_refused(self):
        """The defect that bites hardest: a 3-station file with a 4-column table.

        Left unchecked it reads fine and every value is attributed to the wrong gauge from there
        on -- no exception, no warning, and the numbers look plausible.
        """
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(N_TIME, N_STATION + 1),
            _data=np.zeros((N_TIME, N_STATION + 1)),
        )
        with pytest.raises(ValueError, match="station"):
            _dataset(variables={"waterlevel": variable})

    def test_the_count_mismatch_message_names_both_numbers(self):
        """The caller cannot fix a mapping the message does not quantify."""
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(N_TIME, N_STATION + 1),
            _data=np.zeros((N_TIME, N_STATION + 1)),
        )
        with pytest.raises(ValueError) as excinfo:
            _dataset(variables={"waterlevel": variable})
        message = str(excinfo.value)
        assert "4" in message and "3" in message, message

    def test_a_crs_disagreement_is_refused(self):
        """One file has one CRS, so two groups read from it cannot legitimately differ."""
        with pytest.raises(ValueError, match="(?i)crs"):
            _dataset(cross_sections=_sections(crs=3857))

    def test_a_group_without_a_name_column_is_refused(self):
        """Names are part of the model -- selection by name is the headline capability.

        A group with no ``name`` column cannot answer ``sel(names=...)``, so it is refused at
        construction rather than failing later at the point of use.
        """
        nameless = FeatureCollection.from_xyz(
            [0.0, 1.0, 2.0], [10.0, 11.0, 12.0], crs=4326
        )
        with pytest.raises(ValueError, match="(?i)name"):
            _dataset(stations=nameless)

    def test_an_active_mask_of_the_wrong_shape_is_refused(self):
        """A mask that does not match its data would blank the wrong elements."""
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(N_TIME, N_STATION),
            _data=np.zeros((N_TIME, N_STATION)),
            active=np.ones((N_TIME, N_STATION + 1), dtype=bool),
        )
        with pytest.raises(ValueError, match="(?i)active"):
            _dataset(variables={"waterlevel": variable})


class TestAxisAndCrsSurface:
    """The axis is named but not required to be time, and CRS comes from one authority."""

    def test_the_axis_is_reachable_with_its_name(self):
        """``axis_name`` defaults to time but the type does not require it."""
        dataset = _dataset()
        assert dataset.axis_name == "time", dataset.axis_name
        np.testing.assert_array_equal(dataset.axis, np.arange(N_TIME, dtype="float64"))

    def test_a_non_time_axis_is_accepted(self):
        """A band axis is why the parameter is not called ``time``.

        ``Dataset`` has no time property -- its leading axis is bands -- so a time-only
        parameter would need a breaking rename the moment it becomes a producer.
        """
        axis = SeriesAxis(values=np.arange(N_TIME), name="band")
        dataset = _dataset(axis=axis)
        assert dataset.axis_name == "band", dataset.axis_name

    def test_the_epsg_comes_from_the_dataset_crs(self):
        """One authority, so there is no question which of three sources wins."""
        dataset = _dataset()
        assert dataset.epsg == 4326, dataset.epsg
