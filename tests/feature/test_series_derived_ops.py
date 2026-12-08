"""Derived operations must carry every field (review round 1: H1, H3, M1, M2).

The rectangular/orthogonal path was well covered; the three non-rectangular states the type
advertises -- incomplete axis, ragged axis, ragged depth -- were not carried through `isel` / `sel`
/ `to_crs` / `reduce`. Each test here failed before its fix.

The root cause was structural: `to_crs` and `_subset` each hand-wrote the constructor's field list,
so any field either forgot was silently dropped and any field added later would be dropped by
default. `_rebuild` replaced both.
"""

import numpy as np
import pytest

from pyramids.base.vertical import LayerCoordinate, RaggedLayers
from pyramids.feature import FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis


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
        with pytest.raises(ValueError, match="(?i)ragged"):
            self._ragged().isel(axis=slice(0, 2))
