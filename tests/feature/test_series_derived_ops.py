"""Derived operations must carry every field (review round 1: H1, H3, M1, M2).

The rectangular/orthogonal path was well covered; the three non-rectangular states the type
advertises -- incomplete axis, ragged axis, ragged depth -- were not carried through `isel` / `sel`
/ `to_crs` / `reduce`. Each test here failed before its fix.

The root cause was structural: `to_crs` and `_subset` each hand-wrote the constructor's field list,
so any field either forgot was silently dropped and any field added later would be dropped by
default. `_rebuild` replaced both.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from pyramids.base.vertical import LayerCoordinate, RaggedLayers
from pyramids.feature import FeatureCollection
from pyramids.feature.series import (
    SamplingDataset,
    SamplingVariable,
    SeriesAxis,
    _runs_for,
)


def _gauges(n: int = 3, crs: int = 4326) -> FeatureCollection:
    """``n`` named gauges, at distinct coordinates."""
    collection = FeatureCollection.from_xyz(
        [float(i) for i in range(n)], [50.0 + i for i in range(n)], crs=crs
    )
    collection["name"] = [f"g{i}" for i in range(n)]
    return collection


class TestEveryFieldSurvivesADerivedOperation:
    """H1: `to_crs` rebuilt the dataset from a partial field list."""

    def test_to_crs_keeps_a_uniform_vertical_coordinate(self):
        """Measured before the fix: ``n_layer`` went 2 -> None and ``layers_for`` raised.

        Reprojecting is a horizontal operation; it has no business discarding the depths.
        """
        variable = SamplingVariable(
            name="sal", location="station", shape=(4, 3, 2), _data=np.zeros((4, 3, 2))
        )
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={"sal": variable},
            axis=SeriesAxis(values=np.arange(4.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        moved = dataset.to_crs(3857)
        assert moved.n_layer == 2, moved.n_layer
        np.testing.assert_allclose(moved.layers_for("g0"), [-1.0, -2.0])

    def test_to_crs_keeps_ragged_layers(self):
        """The ragged half of the same defect."""
        layers = RaggedLayers(values=-np.arange(1.0, 7.0), counts=np.array([1, 2, 3]))
        variable = SamplingVariable(
            name="sal", location="station", shape=(4, 6), _data=np.zeros((4, 6))
        )
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={"sal": variable},
            axis=SeriesAxis(values=np.arange(4.0)),
            ragged_layers=layers,
            crs_wkt=_gauges().crs.to_wkt(),
        )
        moved = dataset.to_crs(3857)
        assert moved.ragged_layers is not None, "to_crs dropped the ragged layering"
        np.testing.assert_array_equal(moved.layer_counts, np.array([1, 2, 3]))

    def test_to_crs_keeps_the_global_attributes_and_file_name(self):
        """The other two fields a hand-written list can lose without any test noticing."""
        variable = SamplingVariable(
            name="wl", location="station", shape=(4, 3), _data=np.zeros((4, 3))
        )
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={"wl": variable},
            axis=SeriesAxis(values=np.arange(4.0)),
            global_attributes={"title": "network"},
            file_name="gauges.nc",
            crs_wkt=_gauges().crs.to_wkt(),
        )
        moved = dataset.to_crs(3857)
        assert moved.global_attributes == {"title": "network"}, moved.global_attributes
        assert moved.file_name == "gauges.nc", moved.file_name

    def test_a_selection_keeps_the_vertical_coordinate(self):
        """`_subset` forwarded `layer_coordinate` but not `ragged_layers` -- half a field list."""
        layers = RaggedLayers(values=-np.arange(1.0, 7.0), counts=np.array([1, 2, 3]))
        variable = SamplingVariable(
            name="sal", location="station", shape=(4, 6), _data=np.zeros((4, 6))
        )
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={"sal": variable},
            axis=SeriesAxis(values=np.arange(4.0)),
            ragged_layers=layers,
        )
        picked = dataset.isel(axis=slice(0, 2))
        assert picked.ragged_layers is not None, (
            "an axis selection dropped the ragged layering"
        )


class TestRaggedReduce:
    """H2: `reduce()` collapsed every station's observations into one scalar."""

    @staticmethod
    def _ragged() -> SamplingDataset:
        """Runs of 2 / 3 / 1 whose per-station means are 0.5, 11.0 and 100.0 -- all distinct."""
        data = np.concatenate([[0.0, 1.0], [10.0, 11.0, 12.0], [100.0]])
        variable = SamplingVariable(
            name="wl", location="station", shape=(6,), units="m", _data=data
        )
        return SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={"wl": variable},
            axis=SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1])),
            crs_wkt=_gauges().crs.to_wkt(),
        )

    def test_the_mean_is_per_station(self):
        """Measured before the fix: ``[22.33, 22.33, 22.33]`` -- the global mean, broadcast.

        pandas broadcasts a scalar across every row, so the wrong answer looked like a column of
        plausible numbers rather than raising.
        """
        collection = self._ragged().reduce()
        np.testing.assert_allclose(np.asarray(collection["wl"]), [0.5, 11.0, 100.0])

    def test_max_is_per_station_too(self):
        """Not just the default reducer -- any reducer has to see one run at a time."""
        collection = self._ragged().to_feature_collection("station", reducer=np.max)
        np.testing.assert_allclose(np.asarray(collection["wl"]), [1.0, 12.0, 100.0])

    def test_a_station_with_no_observations_reduces_to_nan(self):
        """An empty run has no mean; NaN says so, where 0.0 would be a fabricated reading."""
        data = np.array([0.0, 1.0, 100.0])
        variable = SamplingVariable(
            name="wl", location="station", shape=(3,), _data=data
        )
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={"wl": variable},
            axis=SeriesAxis(values=np.arange(3.0), counts=np.array([2, 0, 1])),
        )
        values = np.asarray(dataset.reduce()["wl"], dtype="float64")
        assert np.isnan(values[1]), (
            f"the empty station reduced to {values[1]!r}, not NaN"
        )
        np.testing.assert_allclose(values[[0, 2]], [0.5, 100.0])


class TestRaggedDepthSelection:
    """H3: a name selection sliced the LAYER axis, because depth folds locations into it."""

    @staticmethod
    def _layered() -> SamplingDataset:
        """Layer runs 1 / 2 / 3, values chosen so each station's profile is unmistakable."""
        layers = RaggedLayers(values=-np.arange(1.0, 7.0), counts=np.array([1, 2, 3]))
        variable = SamplingVariable(
            name="sal",
            location="station",
            shape=(4, 6),
            _data=np.array([[10.0, 20.0, 21.0, 30.0, 31.0, 32.0]] * 4),
        )
        return SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={"sal": variable},
            axis=SeriesAxis(values=np.arange(4.0)),
            ragged_layers=layers,
            crs_wkt=_gauges().crs.to_wkt(),
        )

    def test_selecting_a_middle_station_takes_its_own_layer_run(self):
        """g1 owns layer columns 1..2, so its profile is ``[20, 21]`` -- not column 1 alone.

        g0 was chosen in the original report and is a trap: it has exactly one layer, so column 0
        *is* its data and the bug returned the right answer by coincidence. g1 exposes it.
        """
        picked = self._layered().sel(names=["g1"])
        np.testing.assert_allclose(np.asarray(picked["sal"].data)[0], [20.0, 21.0])

    def test_the_selection_keeps_the_matching_layer_counts(self):
        """The layering must be subset alongside the values, or the depths label the wrong columns."""
        picked = self._layered().sel(names=["g1"])
        assert picked.ragged_layers is not None, "the ragged layering was dropped"
        np.testing.assert_array_equal(picked.layer_counts, np.array([2]))
        np.testing.assert_allclose(picked.layers_for("g1"), [-2.0, -3.0])

    def test_selecting_the_last_station_takes_the_tail_run(self):
        """The boundary case, where an offset slip runs off the end."""
        picked = self._layered().sel(names=["g2"])
        np.testing.assert_allclose(
            np.asarray(picked["sal"].data)[0], [30.0, 31.0, 32.0]
        )
        np.testing.assert_array_equal(picked.layer_counts, np.array([3]))

    def test_selecting_two_stations_concatenates_their_runs_in_order(self):
        """Order is the caller's, and the runs must follow it."""
        picked = self._layered().sel(names=["g2", "g0"])
        np.testing.assert_allclose(
            np.asarray(picked["sal"].data)[0], [30.0, 31.0, 32.0, 10.0]
        )
        np.testing.assert_array_equal(picked.layer_counts, np.array([3, 1]))


class TestTheIncompleteLayoutCanBeSelected:
    """M1: every selection form failed on a 2-D axis, blaming the dataset."""

    @staticmethod
    def _incomplete() -> SamplingDataset:
        """Per-station times of equal length -- CF's incomplete multidimensional layout."""
        axis = SeriesAxis(
            values=np.array(
                [
                    [0.0, 1.0, 2.0, 3.0],
                    [10.0, 11.0, 12.0, 13.0],
                    [20.0, 21.0, 22.0, 23.0],
                ]
            ),
            name="time",
        )
        variable = SamplingVariable(
            name="wl",
            location="station",
            shape=(4, 3),
            _data=np.array([[0.0, 10.0, 20.0]] * 4),
        )
        return SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={"wl": variable},
            axis=axis,
            crs_wkt=_gauges().crs.to_wkt(),
        )

    def test_an_axis_slice_works(self):
        """Measured before the fix: ValueError blaming the dataset for having 3 stations.

        ``_axis_positions`` built its index range from ``len(values)``, which is ``n_location`` on a
        2-D axis, so the sliced axis then described the wrong number of locations.
        """
        picked = self._incomplete().isel(axis=slice(0, 2))
        assert picked["wl"].shape == (2, 3), picked["wl"].shape
        assert np.asarray(picked.series_axis.values).shape == (3, 2), (
            picked.series_axis.values.shape
        )

    def test_the_layout_is_still_incomplete_after_slicing(self):
        """A 2-D axis sliced on its step axis stays per-location."""
        assert self._incomplete().isel(axis=slice(0, 2)).axis_layout == "incomplete"

    def test_a_name_selection_subsets_the_axis_rows(self):
        """Each location owns a row, so dropping a location drops its row."""
        picked = self._incomplete().sel(names=["g1"])
        np.testing.assert_allclose(
            np.asarray(picked.series_axis.values), [[10.0, 11.0, 12.0, 13.0]]
        )

    def test_axis_for_still_reads_the_right_row_after_selection(self):
        """The whole point of the per-location axis is that each one keeps its own times."""
        picked = self._incomplete().sel(names=["g2"])
        np.testing.assert_allclose(picked.axis_for("g2"), [20.0, 21.0, 22.0, 23.0])


class TestRaggedAxisSelection:
    """M2: selecting on a ragged axis dropped `counts` and failed unclearly."""

    @staticmethod
    def _ragged() -> SamplingDataset:
        """Runs of 2 / 3 / 1, values encoding which station each observation belongs to."""
        data = np.concatenate([[0.0, 1.0], [10.0, 11.0, 12.0], [100.0]])
        variable = SamplingVariable(
            name="wl", location="station", shape=(6,), _data=data
        )
        return SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={"wl": variable},
            axis=SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1])),
            crs_wkt=_gauges().crs.to_wkt(),
        )

    def test_selecting_a_station_keeps_only_its_run(self):
        """A ragged location selection is a run selection, not a column selection."""
        picked = self._ragged().sel(names=["g1"])
        np.testing.assert_allclose(np.asarray(picked["wl"].data), [10.0, 11.0, 12.0])
        np.testing.assert_array_equal(picked.series_axis.counts, np.array([3]))

    def test_the_axis_values_follow_the_same_run(self):
        """Values and their coordinates must be sliced through one set of offsets."""
        picked = self._ragged().sel(names=["g1"])
        np.testing.assert_allclose(
            np.asarray(picked.series_axis.values), [2.0, 3.0, 4.0]
        )

    def test_series_for_still_works_on_the_selection(self):
        """The result has to be a usable dataset, not just the right numbers."""
        picked = self._ragged().sel(names=["g2"])
        np.testing.assert_allclose(picked.series_for("g2", "wl"), [100.0])

    def test_an_axis_selection_on_a_ragged_dataset_is_refused(self):
        """Positional axis selection has no meaning when each station has its own run.

        Silently slicing the flat observation array would cut across station boundaries, so this
        refuses rather than returning a dataset whose runs no longer match its counts.
        """
        subject = self._ragged()
        with pytest.raises(ValueError, match="(?i)ragged"):
            subject.isel(axis=slice(0, 2))


class TestRaggedReduceEdges:
    """The branches `_reduce_ragged` added that its own round-1 tests do not reach."""

    @staticmethod
    def _mixed() -> SamplingDataset:
        """A ragged-axis dataset carrying a variable on each location group.

        The axis describes the stations, and the cross-section variable is along for the ride --
        which is the case that exercises the kind filter rather than the reduction.
        """
        frame = gpd.GeoDataFrame(
            {"name": ["c0"]}, geometry=[LineString([(0, 0), (1, 1)])], crs=4326
        )
        data = np.concatenate([[0.0, 1.0], [10.0, 11.0, 12.0], [100.0]])
        return SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location="station", shape=(6,), _data=data
                )
            },
            axis=SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1])),
            crs_wkt=_gauges().crs.to_wkt(),
            global_attributes={"sections": str(frame.shape)},
        )

    def test_a_ragged_reduce_without_a_reducer_is_refused(self):
        """A ragged axis always has more than one observation, so there is nothing to default to.

        The rectangular path exempts a single-step axis and takes the first value; a ragged axis
        has no equivalent, so the reducer is required rather than silently guessed.
        """
        subject = self._mixed()
        with pytest.raises(ValueError, match="pass `reducer=`"):
            subject.to_feature_collection("station", reducer=None)

    def test_the_refusal_names_the_axis(self):
        """The message has to say WHICH axis is ragged, since the name is the caller's."""
        subject = self._mixed()
        with pytest.raises(ValueError, match="'time'"):
            subject.to_feature_collection("station", reducer=None)

    def test_a_vertical_dataset_is_refused_rather_than_collapsed(self):
        """Replaces a round-1 test of mine that asserted a tautology (R2-L3).

        The old one built a `GeoDataFrame` it never attached to a dataset and then asserted
        `len(sections) == 3` -- a fact about the fixture, not about the code, which would have
        passed with the filter it claimed to cover deleted. The reachable behaviour on that path
        is the vertical refusal, so that is what this tests.
        """
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal",
                    location="station",
                    shape=(4, 3, 2),
                    _data=np.zeros((4, 3, 2)),
                )
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        with pytest.raises(ValueError, match="still have a vertical dimension"):
            dataset.reduce()

    def test_the_vertical_refusal_names_the_variable_and_a_way_forward(self):
        """A caller needs to know which variable and what to do, not just that it failed."""
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "salinity": SamplingVariable(
                    name="salinity",
                    location="station",
                    shape=(4, 3, 2),
                    _data=np.zeros((4, 3, 2)),
                )
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        with pytest.raises(ValueError, match="salinity"):
            dataset.reduce()
        with pytest.raises(ValueError, match=r"isel\(layer="):
            dataset.reduce()

    def test_choosing_a_level_makes_it_reducible(self):
        """The prescribed remedy has to actually work -- that is the whole of R2-M3."""
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal",
                    location="station",
                    shape=(4, 3, 2),
                    _data=np.stack(
                        [np.full((4, 3), 1.0), np.full((4, 3), 9.0)], axis=2
                    ),
                )
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        collection = dataset.isel(layer=[0]).reduce()
        np.testing.assert_allclose(np.asarray(collection["sal"]), [1.0, 1.0, 1.0])

    def test_a_ragged_depth_dataset_is_refused_with_its_own_message(self):
        """Ragged depth cannot pick a level, so it gets different advice (R2-M3)."""
        layers = RaggedLayers(values=-np.arange(1.0, 7.0), counts=np.array([1, 2, 3]))
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal", location="station", shape=(4, 6), _data=np.zeros((4, 6))
                )
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            ragged_layers=layers,
            crs_wkt=_gauges().crs.to_wkt(),
        )
        with pytest.raises(ValueError, match=r"\[1, 2, 3\] layers"):
            dataset.reduce()
        with pytest.raises(ValueError, match="profile_for"):
            dataset.reduce()


class TestTheIncompleteAxisRefusesByValue:
    """R2-M2: a by-value step selection on a per-location axis has no single meaning."""

    @staticmethod
    def _incomplete() -> SamplingDataset:
        """Per-location times where the same step index holds different values per location."""
        axis = SeriesAxis(
            values=np.array(
                [
                    [0.0, 1.0, 2.0, 3.0],
                    [10.0, 11.0, 12.0, 13.0],
                    [20.0, 21.0, 22.0, 23.0],
                ]
            )
        )
        return SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl",
                    location="station",
                    shape=(4, 3),
                    _data=np.array([[0.0, 10.0, 20.0]] * 4),
                )
            },
            axis=axis,
            crs_wkt=_gauges().crs.to_wkt(),
        )

    def test_a_by_value_selection_is_refused(self):
        """Measured before the fix: it matched location 0's row and raised "it runs 0.0..3.0".

        11.0 genuinely exists on this axis -- it is g1's step 1 -- so a KeyError saying it is
        absent was simply wrong. Refusing names the real reason instead.
        """
        subject = self._incomplete()
        with pytest.raises(ValueError, match="per-location"):
            subject.sel(axis=[11.0])

    def test_the_refusal_points_at_the_two_operations_that_do_work(self):
        """Positional selection means the same step everywhere; axis_for reads one location's."""
        subject = self._incomplete()
        with pytest.raises(ValueError, match=r"isel\(axis="):
            subject.sel(axis=[11.0])
        subject = self._incomplete()
        with pytest.raises(ValueError, match="axis_for"):
            subject.sel(axis=[11.0])

    def test_a_positional_selection_still_works(self):
        """The refusal must not catch the form it recommends."""
        picked = self._incomplete().isel(axis=[1])
        np.testing.assert_allclose(picked.axis_for("g1"), [11.0])

    def test_axis_for_still_reads_the_value_the_refusal_mentioned(self):
        """11.0 is real, which is why a KeyError calling it absent was the wrong answer."""
        np.testing.assert_allclose(
            self._incomplete().axis_for("g1"), [10.0, 11.0, 12.0, 13.0]
        )

    def test_a_shared_axis_still_selects_by_value(self):
        """An orthogonal axis has one value per step, so by-value remains well defined."""
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl",
                    location="station",
                    shape=(4, 3),
                    _data=np.array([[0.0, 10.0, 20.0]] * 4),
                )
            },
            axis=SeriesAxis(values=np.array([0.0, 11.0, 22.0, 33.0])),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        picked = dataset.sel(axis=[11.0])
        np.testing.assert_allclose(np.asarray(picked.series_axis.values), [11.0])


class TestKindIsTiedToNames:
    """`kind` is only resolved when locations are named -- the coupling `_subset` relies on.

    `_subset` narrows the groups when `kind` is set and indexes them with `location_positions`
    unconditionally. That is only sound because both `sel` and `isel` derive the kind as
    `None if locations is None else self._resolve_kind(kind)`. These tests pin that coupling, so
    a future caller cannot set one without the other and reach an index with `None`.
    """

    @staticmethod
    def _mixed() -> SamplingDataset:
        """Three stations and two cross-sections, each with its own variable."""
        sections = gpd.GeoDataFrame(
            {"name": ["c0", "c1"]},
            geometry=[LineString([(0, 0), (1, 1)]), LineString([(2, 2), (3, 3)])],
            crs=4326,
        )
        return SamplingDataset(
            stations=_gauges(),
            cross_sections=FeatureCollection(sections),
            variables={
                "wl": SamplingVariable(
                    name="wl", location="station", shape=(4, 3), _data=np.zeros((4, 3))
                ),
                "q": SamplingVariable(
                    name="q",
                    location="cross_section",
                    shape=(4, 2),
                    _data=np.zeros((4, 2)),
                ),
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            crs_wkt=_gauges().crs.to_wkt(),
        )

    def test_a_kind_without_names_leaves_both_groups_alone(self):
        """`kind=` alone is not a filter: with no names there is nothing to select.

        Measured, rather than assumed -- an earlier version of this test asserted that
        `sel(kind="station")` dropped the cross-sections, and it does not.
        """
        picked = self._mixed().sel(kind="station")
        assert picked.n_station == 3, picked.n_station
        assert picked.n_section == 2, picked.n_section
        assert sorted(picked.variables) == ["q", "wl"], sorted(picked.variables)

    def test_naming_stations_drops_the_cross_sections(self):
        """Naming locations DOES narrow to that kind, and takes its variables with it."""
        picked = self._mixed().sel(names=["g1"], kind="station")
        assert picked.n_station == 1, picked.n_station
        assert picked.n_section == 0, picked.n_section
        assert list(picked.variables) == ["wl"], list(picked.variables)

    def test_naming_cross_sections_drops_the_stations(self):
        """The mirror case, so the narrowing is not station-shaped by accident."""
        picked = self._mixed().sel(names=["c0"], kind="cross_section")
        assert picked.n_section == 1, picked.n_section
        assert picked.n_station == 0, picked.n_station
        assert list(picked.variables) == ["q"], list(picked.variables)
        assert picked.section_names == ["c0"], picked.section_names

    def test_an_ambiguous_name_selection_is_refused_without_a_kind(self):
        """Both groups present and no kind: a station and a section may share a name."""
        subject = self._mixed()
        with pytest.raises(ValueError, match="pass `kind=`"):
            subject.sel(names=["g1"])


class TestAMetadataOnlyVariableSurvivesARaggedSelection:
    """`_selected_shape`'s `series_runs` / `depth_runs` arms.

    A variable with no data and no loader carries only a declared shape, so a selection has to
    recompute that shape arithmetically rather than measuring the sliced array. The eager path was
    covered; this is the shape-only path, and it is the one whose arithmetic can silently disagree
    with the dataset's own invariants.
    """

    def test_a_ragged_axis_selection_updates_a_declared_shape(self):
        """Station g1 owns 3 of the 6 observations, so the shape must become (3,)."""
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "flag": SamplingVariable(name="flag", location="station", shape=(6,)),
            },
            axis=SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1])),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        picked = dataset.sel(names=["g1"])
        assert picked["flag"].shape == (3,), picked["flag"].shape
        assert picked["flag"].data is None, (
            "a metadata-only variable must stay data-free"
        )

    def test_a_ragged_depth_selection_updates_a_declared_shape(self):
        """Station g2 owns 3 of the 6 layers, so the last extent must become 3."""
        layers = RaggedLayers(values=-np.arange(1.0, 7.0), counts=np.array([1, 2, 3]))
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "flag": SamplingVariable(name="flag", location="station", shape=(4, 6)),
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            ragged_layers=layers,
            crs_wkt=_gauges().crs.to_wkt(),
        )
        picked = dataset.sel(names=["g2"])
        assert picked["flag"].shape == (4, 3), picked["flag"].shape

    def test_an_active_mask_is_sliced_through_the_same_runs_as_the_data(self):
        """`data` and `active` go through one slicer now, so a ragged run must move both.

        A drifted `active` shape is refused by a constructor invariant, so this would fail loudly
        rather than blank the wrong observations -- which is why the shared slicer matters.
        """
        data = np.concatenate([[0.0, 1.0], [10.0, 11.0, 12.0], [100.0]])
        mask = np.array([True, False, True, True, False, True])
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location="station", shape=(6,), _data=data, active=mask
                )
            },
            axis=SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1])),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        picked = dataset.sel(names=["g1"])
        np.testing.assert_array_equal(picked["wl"].active, [True, True, False])
        assert picked["wl"].active.shape == picked["wl"].data.shape


class TestRunsForEdges:
    """`_runs_for`: the CSR gather both ragged modes share."""

    def test_an_empty_run_contributes_nothing(self):
        """A station that logged nothing has an empty run, which is a real state."""
        offsets = np.array([0, 2, 2, 3])
        np.testing.assert_array_equal(_runs_for(offsets, np.array([1])), [])

    def test_runs_come_back_in_the_order_asked_for(self):
        """Order is the caller's; a sorted result would silently reorder their selection."""
        offsets = np.array([0, 2, 5, 6])
        np.testing.assert_array_equal(_runs_for(offsets, np.array([2, 0])), [5, 0, 1])

    def test_selecting_only_empty_runs_gives_an_empty_result(self):
        """Concatenating nothing must not raise -- the boundary `np.concatenate` refuses."""
        offsets = np.array([0, 0, 0])
        result = _runs_for(offsets, np.array([0, 1]))
        assert result.size == 0, result
        assert result.dtype == np.dtype("int64"), result.dtype


class TestAMetadataOnlyVariableSurvivesALayerSelection:
    """`_selected_shape`'s uniform-depth arm, which the ragged arms do not reach."""

    def test_a_layer_selection_updates_a_declared_three_dimensional_shape(self):
        """Picking one of two layers must leave the declared shape claiming one.

        The eager path measures the sliced array; a variable with no data and no loader has only
        its declared shape, and the dataset's own invariants are checked against that -- so the
        arithmetic has to agree with what a real slice would have produced.
        """
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={
                "flag": SamplingVariable(
                    name="flag", location="station", shape=(4, 3, 2)
                ),
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        picked = dataset.isel(layer=[0])
        assert picked["flag"].shape == (4, 3, 1), picked["flag"].shape
        assert picked.n_layer == 1, picked.n_layer

    def test_the_eager_and_declared_paths_agree_on_the_same_selection(self):
        """The two paths must not drift: same selection, same resulting shape.

        This is the property that matters -- a declared shape that disagreed with the measured
        one would make the constructor refuse a dataset that is in fact consistent.
        """
        eager = SamplingVariable(
            name="sal", location="station", shape=(4, 3, 2), _data=np.zeros((4, 3, 2))
        )
        declared = SamplingVariable(name="flag", location="station", shape=(4, 3, 2))
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={"sal": eager, "flag": declared},
            axis=SeriesAxis(values=np.arange(4.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        picked = dataset.isel(layer=[1])
        assert picked["sal"].shape == picked["flag"].shape, (
            f"measured {picked['sal'].shape} but declared {picked['flag'].shape}"
        )
