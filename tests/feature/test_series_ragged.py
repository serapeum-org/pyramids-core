"""Ragged and per-location series axes -- CF chapter 9's other three layouts (issue #1758).

CF defines four ``timeSeries`` layouts. One shares a single axis across every location; the other
three give each location its own. The two ragged forms (contiguous and indexed) collapse to the
same in-memory shape -- flat values plus CSR offsets -- so the model needs **three** storage modes,
not four:

====================================  =====================================  =====================
CF layout                             Axis ``values``                        ``counts``
====================================  =====================================  =====================
orthogonal multidimensional           1-D, shared                            ``None``
incomplete multidimensional           2-D ``(n_location, n_step)``            ``None``
contiguous / indexed ragged           1-D flat, ``sum(counts)`` long          per-location lengths
====================================  =====================================  =====================

Fixtures are deliberately uneven: the per-location counts differ by more than one, so an
off-by-one in the offset arithmetic cannot hide behind a symmetric layout.
"""

import numpy as np
import pytest

from pyramids.feature import FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
from tests.feature.conftest import point_gauges

COUNTS = (2, 5, 3)
TOTAL = sum(COUNTS)


def _ragged_axis() -> SeriesAxis:
    """A flat axis of 10 steps split 2 / 5 / 3 between the gauges."""
    return SeriesAxis(
        values=np.arange(TOTAL, dtype="float64"), name="time", counts=np.array(COUNTS)
    )


def _ragged_variable() -> SamplingVariable:
    """A flat value table, with each gauge's run distinguishable by magnitude.

    Gauge ``j``'s run holds ``100 * j + k``, so a run read at the wrong offset is obvious.
    """
    data = np.concatenate(
        [100.0 * gauge + np.arange(count) for gauge, count in enumerate(COUNTS)]
    )
    return SamplingVariable(
        name="waterlevel", location="station", shape=(TOTAL,), units="m", _data=data
    )


def _ragged() -> SamplingDataset:
    """A ragged dataset: three gauges, uneven run lengths."""
    return SamplingDataset(
        stations=point_gauges(3, names=["short", "long", "mid"]),
        cross_sections=None,
        variables={"waterlevel": _ragged_variable()},
        axis=_ragged_axis(),
    )


class TestTheAxisKnowsItsLayout:
    """One discriminator, so a reader and the invariants agree on which mode they are in."""

    def test_a_one_dimensional_axis_with_no_counts_is_orthogonal(self):
        """The common case: every location on one shared axis."""
        axis = SeriesAxis(values=np.arange(5.0))
        assert axis.layout == "orthogonal", axis.layout
        assert axis.counts is None

    def test_a_two_dimensional_axis_is_incomplete(self):
        """Each location has its own times, all runs the same length."""
        axis = SeriesAxis(values=np.zeros((3, 5)))
        assert axis.layout == "incomplete", axis.layout

    def test_counts_make_it_ragged(self):
        """Differing run lengths, flat values -- CF's contiguous and indexed forms both land here."""
        assert _ragged_axis().layout == "ragged"

    def test_the_three_layouts_are_distinguishable_without_a_flag(self):
        """``values.ndim`` plus ``counts is None`` settles it, so no caller passes a mode string.

        A mode the caller declares can disagree with the arrays; one derived from them cannot.
        """
        layouts = {
            SeriesAxis(values=np.arange(5.0)).layout,
            SeriesAxis(values=np.zeros((3, 5))).layout,
            _ragged_axis().layout,
        }
        assert layouts == {"orthogonal", "incomplete", "ragged"}, layouts

    def test_a_two_dimensional_axis_with_counts_is_refused(self):
        """That combination describes two layouts at once, so it has no meaning."""
        with pytest.raises(ValueError, match="(?i)both"):
            SeriesAxis(values=np.zeros((3, 5)), counts=np.array([5, 5, 5]))

    def test_an_axis_of_more_than_two_dimensions_is_refused(self):
        """Nothing in CF describes it, so accepting it would invent a layout."""
        with pytest.raises(ValueError, match="(?i)1-d or 2-d"):
            SeriesAxis(values=np.zeros((2, 3, 4)))


class TestOffsets:
    """CSR offsets are how a ragged run is addressed, so they are part of the contract."""

    def test_offsets_are_the_cumulative_counts(self):
        """``offsets[j]:offsets[j+1]`` is gauge ``j``'s run."""
        np.testing.assert_array_equal(_ragged_axis().offsets, np.array([0, 2, 7, 10]))

    def test_the_last_offset_is_the_total_length(self):
        """If it is not, some values belong to no location and are unreachable."""
        axis = _ragged_axis()
        assert axis.offsets[-1] == TOTAL == len(np.asarray(axis.values))

    def test_offsets_are_none_for_a_rectangular_axis(self):
        """Offsets only mean something when runs differ, so they are absent otherwise."""
        assert SeriesAxis(values=np.arange(5.0)).offsets is None

    def test_counts_that_do_not_sum_to_the_values_length_are_refused(self):
        """A mismatch leaves values orphaned or reads past the end -- both silent corruption."""
        with pytest.raises(ValueError, match="(?i)sum"):
            SeriesAxis(values=np.arange(9.0), counts=np.array(COUNTS))

    def test_a_negative_count_is_refused(self):
        """A negative run makes the offsets non-monotonic, so every later run is wrong."""
        with pytest.raises(ValueError, match="(?i)negative"):
            SeriesAxis(
                values=np.arange(TOTAL, dtype="float64"), counts=np.array([2, -1, 9])
            )

    def test_a_zero_count_is_allowed(self):
        """A gauge that recorded nothing in the window is normal, not an error."""
        axis = SeriesAxis(values=np.arange(5.0), counts=np.array([2, 0, 3]))
        np.testing.assert_array_equal(axis.offsets, np.array([0, 2, 2, 5]))


class TestRaggedInvariants:
    """The rectangular invariants do not apply, so they are replaced rather than skipped."""

    def test_a_ragged_dataset_is_accepted(self):
        """Flat values of total length, with per-location counts, is a valid dataset."""
        dataset = _ragged()
        assert dataset.axis_layout == "ragged", dataset.axis_layout
        assert dataset["waterlevel"].shape == (TOTAL,), dataset["waterlevel"].shape

    def test_a_flat_variable_whose_length_misses_the_total_is_refused(self):
        """``shape[0]`` must equal ``offsets[-1]``, or some run reads past its end."""
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(TOTAL + 1,),
            _data=np.zeros(TOTAL + 1),
        )
        stations_arg = point_gauges(3, names=["short", "long", "mid"])
        axis_arg = _ragged_axis()
        with pytest.raises(ValueError, match="(?i)ragged|total"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=None,
                variables={"waterlevel": variable},
                axis=axis_arg,
            )

    def test_the_counts_must_match_the_location_count(self):
        """Three gauges need three runs; two would leave a gauge with no series at all."""
        axis = SeriesAxis(values=np.arange(7.0), counts=np.array([2, 5]))
        variable = SamplingVariable(
            name="waterlevel", location="station", shape=(7,), _data=np.zeros(7)
        )
        stations_arg = point_gauges(3, names=["short", "long", "mid"])
        with pytest.raises(ValueError, match="(?i)counts|location"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=None,
                variables={"waterlevel": variable},
                axis=axis,
            )

    def test_an_incomplete_axis_must_match_the_location_count(self):
        """``values`` is ``(n_location, n_step)``, so its first extent is not free."""
        axis = SeriesAxis(values=np.zeros((2, 5)))
        variable = SamplingVariable(
            name="waterlevel", location="station", shape=(5, 3), _data=np.zeros((5, 3))
        )
        stations_arg = point_gauges(3, names=["short", "long", "mid"])
        with pytest.raises(ValueError, match="(?i)location"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=None,
                variables={"waterlevel": variable},
                axis=axis,
            )

    def test_an_incomplete_dataset_is_accepted(self):
        """Per-location times of equal length is CF's incomplete multidimensional layout."""
        axis = SeriesAxis(values=np.tile(np.arange(5.0), (3, 1)))
        variable = SamplingVariable(
            name="waterlevel", location="station", shape=(5, 3), _data=np.zeros((5, 3))
        )
        dataset = SamplingDataset(
            stations=point_gauges(3, names=["short", "long", "mid"]),
            cross_sections=None,
            variables={"waterlevel": variable},
            axis=axis,
        )
        assert dataset.axis_layout == "incomplete", dataset.axis_layout


class TestReadingARaggedRun:
    """The point of the offsets: get one location's series back, correctly."""

    def test_a_run_is_read_by_location_name(self):
        """Gauge ``j``'s run holds ``100 * j + k``, so a wrong offset is unmistakable.

        ``long`` is gauge 1 with five steps, so its run must be ``[100, 101, 102, 103, 104]``.
        Reading at the wrong offset yields the 0- or 200-series, or a short slice.
        """
        dataset = _ragged()
        np.testing.assert_array_equal(
            dataset.series_for("long", "waterlevel"),
            np.array([100.0, 101.0, 102.0, 103.0, 104.0]),
        )

    def test_the_first_and_last_runs_are_read_correctly(self):
        """The boundaries are where off-by-one lives."""
        dataset = _ragged()
        np.testing.assert_array_equal(
            dataset.series_for("short", "waterlevel"), np.array([0.0, 1.0])
        )
        np.testing.assert_array_equal(
            dataset.series_for("mid", "waterlevel"), np.array([200.0, 201.0, 202.0])
        )

    def test_the_axis_values_for_a_run_are_read_correctly(self):
        """The times must come from the same offsets as the values, or they label the wrong points."""
        dataset = _ragged()
        np.testing.assert_array_equal(
            dataset.axis_for("long"), np.array([2.0, 3.0, 4.0, 5.0, 6.0])
        )

    def test_an_unknown_location_is_refused(self):
        """A typo must not read some other gauge's run."""
        dataset = _ragged()
        with pytest.raises(KeyError, match="nope"):
            dataset.series_for("nope", "waterlevel")

    def test_series_for_works_on_an_orthogonal_dataset_too(self):
        """One accessor across layouts, or every caller writes the branch itself."""
        collection = point_gauges(3, names=["short", "long", "mid"])
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(4, 3),
            _data=np.array([[0.0, 100.0, 200.0]] * 4),
        )
        dataset = SamplingDataset(
            stations=collection,
            cross_sections=None,
            variables={"waterlevel": variable},
            axis=SeriesAxis(values=np.arange(4.0)),
        )
        np.testing.assert_array_equal(
            dataset.series_for("long", "waterlevel"), np.array([100.0] * 4)
        )


class TestAPerLocationAxisCannotServeTwoGroups:
    """One ``counts`` array cannot describe two independent location groups (#1758).

    Found by mutation: the per-variable run-count check survived its own test, because with one
    group present the dataset-level check catches the same mismatch first. Probing why exposed the
    real hole -- with *both* groups present nothing was checking it at all, and a single
    per-location axis there is not merely unchecked but meaningless, since station and
    cross-section counts are unrelated.
    """

    @staticmethod
    def _sections() -> FeatureCollection:
        """Two named polyline cross-sections."""
        import geopandas as gpd
        from shapely.geometry import LineString

        return FeatureCollection(
            gpd.GeoDataFrame(
                {"name": ["weir", "outlet"]},
                geometry=[LineString([(0, 0), (0, 1)]), LineString([(5, 0), (5, 1)])],
                crs=4326,
            )
        )

    def test_a_ragged_axis_with_both_groups_is_refused(self):
        """Whose runs would ``counts`` describe? There is no answer, so it is refused."""
        stations_arg = point_gauges(3, names=["short", "long", "mid"])
        cross_sections_arg = self._sections()
        axis_arg = _ragged_axis()
        variables_arg = {"waterlevel": _ragged_variable()}
        with pytest.raises(ValueError, match="(?i)two independent groups"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=cross_sections_arg,
                variables=variables_arg,
                axis=axis_arg,
            )

    def test_an_incomplete_axis_with_both_groups_is_refused(self):
        """Same reasoning for the 2-D per-location layout."""
        variable = SamplingVariable(
            name="waterlevel", location="station", shape=(5, 3), _data=np.zeros((5, 3))
        )
        stations_arg = point_gauges(3, names=["short", "long", "mid"])
        cross_sections_arg = self._sections()
        with pytest.raises(ValueError, match="(?i)two independent groups"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=cross_sections_arg,
                variables={"waterlevel": variable},
                axis=SeriesAxis(values=np.tile(np.arange(5.0), (3, 1))),
            )

    def test_a_shared_axis_with_both_groups_is_fine(self):
        """Without this the two above would pass for a dataset that refuses both groups entirely.

        An orthogonal axis is shared by every location of every kind, so it has no such conflict.
        """
        station_var = SamplingVariable(
            name="waterlevel", location="station", shape=(5, 3), _data=np.zeros((5, 3))
        )
        section_var = SamplingVariable(
            name="discharge",
            location="cross_section",
            shape=(5, 2),
            _data=np.zeros((5, 2)),
        )
        dataset = SamplingDataset(
            stations=point_gauges(3, names=["short", "long", "mid"]),
            cross_sections=self._sections(),
            variables={"waterlevel": station_var, "discharge": section_var},
            axis=SeriesAxis(values=np.arange(5.0)),
        )
        assert dataset.axis_layout == "orthogonal", dataset.axis_layout
        assert (dataset.n_station, dataset.n_section) == (3, 2)


class TestRequireOffsets:
    """``require_offsets`` is the typed form of "I already checked the layout"."""

    def test_it_returns_the_offsets_for_a_ragged_axis(self):
        """The ordinary path, which every ragged read goes through."""
        np.testing.assert_array_equal(
            _ragged_axis().require_offsets(), np.array([0, 2, 7, 10])
        )

    def test_it_refuses_a_rectangular_axis(self):
        """A rectangular axis has no offsets, and returning ``None`` here would defer the failure.

        The callers inside this module all check ``layout`` first, so this raise is defensive --
        but it is the runtime half of a guarantee that otherwise lives only in control flow, and a
        future caller that skips the check gets a message instead of a ``NoneType`` subscript.
        """
        axis = SeriesAxis(values=np.arange(5.0))
        with pytest.raises(ValueError, match="(?i)not ragged"):
            axis.require_offsets()
