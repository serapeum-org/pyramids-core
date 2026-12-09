"""Ragged vertical layering on a SamplingDataset (issue #1758).

The hardest shape in this design: a variable can be ragged along the **series axis** and ragged
along **depth** at the same time, so one value is addressed by two independent sets of CSR offsets.
These tests pin the uniform case, the ragged-depth case, and the both-at-once case separately, so a
failure says which dimension broke.

Fixtures are uneven on purpose -- layer counts differ by more than one, and differ from the series
counts -- so an off-by-one cannot hide behind a coincidence between the two dimensions.
"""

import numpy as np
import pytest

from pyramids.base.vertical import LayerCoordinate, RaggedLayers
from pyramids.feature import FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis

LAYER_COUNTS = (2, 4, 3)
TOTAL_LAYERS = sum(LAYER_COUNTS)
N_TIME = 5


def _stations() -> FeatureCollection:
    """Three named gauges, matching ``LAYER_COUNTS``."""
    collection = FeatureCollection.from_xyz([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], crs=4326)
    collection["name"] = ["shallow", "deep", "mid"]
    return collection


def _ragged_layers() -> RaggedLayers:
    """Nine layer centres split 2 / 4 / 3 between the gauges."""
    return RaggedLayers(
        values=-np.arange(1.0, TOTAL_LAYERS + 1.0),
        counts=np.array(LAYER_COUNTS),
        standard_name="depth",
        units="m",
    )


def _layered_ragged_variable() -> SamplingVariable:
    """A ``(n_time, total_layers)`` table: rectangular in time, ragged in depth.

    Column ``k`` holds ``100 * k + step``, so a column read at the wrong depth offset is obvious.
    """
    data = np.array(
        [
            [100.0 * column + step for column in range(TOTAL_LAYERS)]
            for step in range(N_TIME)
        ]
    )
    return SamplingVariable(
        name="salinity",
        location="station",
        shape=(N_TIME, TOTAL_LAYERS),
        units="1e-3",
        _data=data,
    )


class TestRaggedLayersValidation:
    """The vertical CSR has the same failure modes as the series one, so the same guards."""

    def test_counts_that_do_not_sum_to_the_values_are_refused(self):
        """A mismatch orphans layers or reads past the end -- both silent corruption."""
        with pytest.raises(ValueError, match="(?i)sum"):
            RaggedLayers(values=np.arange(8.0), counts=np.array(LAYER_COUNTS))

    def test_a_negative_layer_count_is_refused(self):
        """It makes the offsets non-monotonic, so every later location reads wrong layers."""
        with pytest.raises(ValueError, match="(?i)negative"):
            RaggedLayers(
                values=np.arange(TOTAL_LAYERS * 1.0), counts=np.array([2, -1, 8])
            )

    def test_two_dimensional_values_are_refused(self):
        """The ragged form is flat by definition; 2-D would be the uniform case in disguise."""
        with pytest.raises(ValueError, match="(?i)1-d"):
            RaggedLayers(values=np.zeros((3, 3)), counts=np.array([3, 3, 3]))

    def test_offsets_are_the_cumulative_counts(self):
        """``offsets[j]:offsets[j+1]`` is location ``j``'s layers."""
        np.testing.assert_array_equal(_ragged_layers().offsets, np.array([0, 2, 6, 9]))

    def test_layers_for_reads_one_location_s_layers(self):
        """The middle location is where an off-by-one on either side shows up."""
        np.testing.assert_allclose(
            _ragged_layers().layers_for(1), [-3.0, -4.0, -5.0, -6.0]
        )

    def test_the_first_and_last_locations_read_correctly(self):
        """The boundaries are the other place off-by-one lives."""
        layers = _ragged_layers()
        np.testing.assert_allclose(layers.layers_for(0), [-1.0, -2.0])
        np.testing.assert_allclose(layers.layers_for(2), [-7.0, -8.0, -9.0])


class TestRaggedDepthOnADataset:
    """A dataset may carry uniform depth, ragged depth, or neither -- never both."""

    def _dataset(self, **overrides) -> SamplingDataset:
        """A ragged-depth dataset, with keyword overrides for refusal tests."""
        kwargs = {
            "stations": _stations(),
            "cross_sections": None,
            "variables": {"salinity": _layered_ragged_variable()},
            "axis": SeriesAxis(values=np.arange(float(N_TIME))),
            "ragged_layers": _ragged_layers(),
        }
        kwargs.update(overrides)
        return SamplingDataset(**kwargs)

    def test_a_ragged_depth_dataset_is_accepted(self):
        """Rectangular in time, ragged in depth, is a valid combination."""
        dataset = self._dataset()
        assert dataset.ragged_layers is not None
        assert dataset["salinity"].shape == (N_TIME, TOTAL_LAYERS)

    def test_n_layer_is_none_for_ragged_depth(self):
        """There is no single layer count, so reporting one would be a lie.

        ``None`` here means "not one number", distinct from ``None`` for a 2-D dataset meaning
        "no vertical axis" -- :attr:`layer_counts` distinguishes them.
        """
        assert self._dataset().n_layer is None

    def test_layer_counts_reports_the_per_location_counts(self):
        """The honest answer to "how deep is each gauge"."""
        np.testing.assert_array_equal(
            self._dataset().layer_counts, np.array(LAYER_COUNTS)
        )

    def test_layer_counts_is_none_without_any_vertical_axis(self):
        """A 2-D dataset has no layers at all, which is not the same as ragged ones."""
        variable = SamplingVariable(
            name="level",
            location="station",
            shape=(N_TIME, 3),
            _data=np.zeros((N_TIME, 3)),
        )
        dataset = self._dataset(variables={"level": variable}, ragged_layers=None)
        assert dataset.layer_counts is None
        assert dataset.n_layer is None

    def test_uniform_and_ragged_depth_together_are_refused(self):
        """They describe the vertical axis twice, and nothing says which wins."""
        with pytest.raises(ValueError, match="(?i)both"):
            self._dataset(layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]))

    def test_layer_counts_that_disagree_with_the_location_count_are_refused(self):
        """Three gauges need three layer runs; two would leave a gauge with no depths."""
        layers = RaggedLayers(values=np.arange(6.0), counts=np.array([2, 4]))
        variable = SamplingVariable(
            name="salinity",
            location="station",
            shape=(N_TIME, 6),
            _data=np.zeros((N_TIME, 6)),
        )
        with pytest.raises(ValueError, match="(?i)location"):
            self._dataset(variables={"salinity": variable}, ragged_layers=layers)

    def test_a_variable_whose_width_misses_the_layer_total_is_refused(self):
        """``shape[-1]`` must equal ``offsets[-1]``, or a location reads past its layers."""
        variable = SamplingVariable(
            name="salinity",
            location="station",
            shape=(N_TIME, TOTAL_LAYERS + 1),
            _data=np.zeros((N_TIME, TOTAL_LAYERS + 1)),
        )
        with pytest.raises(ValueError, match="(?i)layer"):
            self._dataset(variables={"salinity": variable})

    def test_a_column_is_read_for_one_location(self):
        """The payoff: one gauge's depth profile, at the right offsets.

        ``deep`` is gauge 1 with four layers at columns 2..5, so step 0 must read
        ``[200, 300, 400, 500]``. A wrong offset yields the shallow or mid gauge's columns.
        """
        dataset = self._dataset()
        profile = dataset.profile_for("deep", "salinity")
        assert profile.shape == (N_TIME, 4), profile.shape
        np.testing.assert_allclose(profile[0], [200.0, 300.0, 400.0, 500.0])

    def test_the_boundary_locations_read_correctly(self):
        """Both ends, where off-by-one lives."""
        dataset = self._dataset()
        np.testing.assert_allclose(
            dataset.profile_for("shallow", "salinity")[0], [0.0, 100.0]
        )
        np.testing.assert_allclose(
            dataset.profile_for("mid", "salinity")[0], [600.0, 700.0, 800.0]
        )

    def test_the_layer_values_for_a_location_come_from_the_same_offsets(self):
        """Depths and values must be read through one offset set, or they mislabel each other."""
        dataset = self._dataset()
        np.testing.assert_allclose(dataset.layers_for("deep"), [-3.0, -4.0, -5.0, -6.0])

    def test_layers_for_works_on_a_uniform_dataset_too(self):
        """One accessor across both depth modes, or every caller writes the branch itself."""
        variable = SamplingVariable(
            name="salinity",
            location="station",
            shape=(N_TIME, 3, 2),
            _data=np.zeros((N_TIME, 3, 2)),
        )
        dataset = self._dataset(
            variables={"salinity": variable},
            ragged_layers=None,
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
        )
        np.testing.assert_allclose(dataset.layers_for("deep"), [-1.0, -2.0])


class TestBothDimensionsRaggedAtOnceIsRefused:
    """Two independent CSR vectors cannot express both raggednesses at once (#1758).

    The design notes claimed this was merely "the hardest shape in the design space". Implementing
    it showed it is not expressible at all with the chosen representation, and the refusal is the
    honest outcome rather than a half-working accept:

    - a **ragged series axis** folds the location dimension into a flat observation dimension;
    - **ragged layers** fold the location dimension into a flat layer dimension.

    Use both and the layer extent varies *per observation*, which needs a nested ragged structure
    (an offset per obs into a per-location layer run), not two parallel offset arrays. Each
    raggedness works on its own; only the combination is refused, and it says why.
    """

    def test_a_ragged_axis_with_ragged_layers_is_refused(self):
        """The message must name the reason, or a caller cannot tell what to use instead."""
        series_counts = np.array([2, 5, 3])
        total_obs = int(series_counts.sum())
        variable = SamplingVariable(
            name="salinity",
            location="station",
            shape=(total_obs,),
            _data=np.arange(float(total_obs)),
        )
        stations_arg = _stations()
        ragged_layers_arg = _ragged_layers()
        with pytest.raises(ValueError, match="(?i)nested ragged structure"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=None,
                variables={"salinity": variable},
                axis=SeriesAxis(
                    values=np.arange(float(total_obs)), counts=series_counts
                ),
                ragged_layers=ragged_layers_arg,
            )

    def test_a_ragged_axis_with_uniform_layers_is_accepted(self):
        """One of the two supported combinations -- without this the refusal looks total."""
        series_counts = np.array([2, 5, 3])
        total_obs = int(series_counts.sum())
        variable = SamplingVariable(
            name="salinity",
            location="station",
            shape=(total_obs, 2),
            _data=np.zeros((total_obs, 2)),
        )
        dataset = SamplingDataset(
            stations=_stations(),
            cross_sections=None,
            variables={"salinity": variable},
            axis=SeriesAxis(values=np.arange(float(total_obs)), counts=series_counts),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
        )
        assert dataset.axis_layout == "ragged", dataset.axis_layout
        assert dataset.n_layer == 2, dataset.n_layer

    def test_a_shared_axis_with_ragged_layers_is_accepted(self):
        """The other supported combination."""
        dataset = SamplingDataset(
            stations=_stations(),
            cross_sections=None,
            variables={"salinity": _layered_ragged_variable()},
            axis=SeriesAxis(values=np.arange(float(N_TIME))),
            ragged_layers=_ragged_layers(),
        )
        assert dataset.axis_layout == "orthogonal", dataset.axis_layout
        np.testing.assert_array_equal(dataset.layer_counts, np.array(LAYER_COUNTS))


class TestLayerCoordinateValidation:
    """``LayerCoordinate``'s own refusal, reached directly rather than through a dataset."""

    def test_two_dimensional_values_are_refused(self):
        """Layer centres are a 1-D list of depths; 2-D would be the ragged case in disguise."""
        with pytest.raises(ValueError, match="(?i)1-d array of layer centres"):
            LayerCoordinate(values=np.zeros((2, 3)))

    def test_n_layer_reports_the_value_count(self):
        """The count a uniform 3-D variable's last dimension must match."""
        assert LayerCoordinate(values=[-1.0, -2.0, -3.0]).n_layer == 3


class TestRaggedLayersWithTwoGroups:
    """One per-location layering cannot serve two independent location groups either."""

    def test_ragged_layers_with_both_groups_is_refused(self):
        """Station and cross-section layer counts are unrelated, so one array cannot describe both.

        The same reasoning as the per-location *axis* refusal, applied to the vertical dimension.
        """
        import geopandas as gpd
        from shapely.geometry import LineString

        sections = FeatureCollection(
            gpd.GeoDataFrame(
                {"name": ["weir"]}, geometry=[LineString([(0, 0), (0, 1)])], crs=4326
            )
        )
        stations_arg = _stations()
        ragged_layers_arg = _ragged_layers()
        variables_arg = {"salinity": _layered_ragged_variable()}
        axis_arg = SeriesAxis(values=np.arange(float(N_TIME)))
        with pytest.raises(ValueError, match="(?i)two independent groups"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=sections,
                variables=variables_arg,
                axis=axis_arg,
                ragged_layers=ragged_layers_arg,
            )


class TestRaggedDepthStillChecksTheAxis:
    """Review round 1, M5: the ragged-depth branch skipped the axis-extent check too.

    Ragged depth folds the LOCATION dimension into the layer dimension, so the location-count
    check genuinely cannot apply. The axis check is independent of that and was being skipped
    with it, which let a variable claim any number of steps.
    """

    @staticmethod
    def _gauges() -> FeatureCollection:
        """Three named gauges."""
        collection = FeatureCollection.from_xyz(
            [0.0, 1.0, 2.0], [50.0, 51.0, 52.0], crs=4326
        )
        collection["name"] = ["g0", "g1", "g2"]
        return collection

    @staticmethod
    def _layers() -> RaggedLayers:
        """Layer runs of 1 / 2 / 3, totalling 6."""
        return RaggedLayers(values=-np.arange(1.0, 7.0), counts=np.array([1, 2, 3]))

    def test_a_variable_claiming_the_wrong_step_count_is_refused(self):
        """Measured before the fix: 99 steps against a 4-step axis was ACCEPTED.

        Every slice of the axis would then be misaligned, which is precisely what the
        rectangular branch's identical check exists to prevent.
        """
        variable = SamplingVariable(
            name="sal", location="station", shape=(99, 6), _data=np.zeros((99, 6))
        )
        stations_arg = self._gauges()
        ragged_layers_arg = self._layers()
        with pytest.raises(ValueError, match="99 steps"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=None,
                variables={"sal": variable},
                axis=SeriesAxis(values=np.arange(4.0)),
                ragged_layers=ragged_layers_arg,
            )

    def test_the_layer_total_is_still_checked(self):
        """The check that WAS there must survive the new one."""
        variable = SamplingVariable(
            name="sal", location="station", shape=(4, 5), _data=np.zeros((4, 5))
        )
        stations_arg = self._gauges()
        ragged_layers_arg = self._layers()
        with pytest.raises(ValueError, match="totals 6"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=None,
                variables={"sal": variable},
                axis=SeriesAxis(values=np.arange(4.0)),
                ragged_layers=ragged_layers_arg,
            )

    def test_a_correct_ragged_depth_dataset_is_still_accepted(self):
        """The new check must not refuse the shape the type exists to hold."""
        variable = SamplingVariable(
            name="sal", location="station", shape=(4, 6), _data=np.zeros((4, 6))
        )
        dataset = SamplingDataset(
            stations=self._gauges(),
            cross_sections=None,
            variables={"sal": variable},
            axis=SeriesAxis(values=np.arange(4.0)),
            ragged_layers=self._layers(),
        )
        np.testing.assert_array_equal(dataset.layer_counts, np.array([1, 2, 3]))

    def test_the_location_count_is_still_NOT_read_off_the_layer_dimension(self):
        """The skip that is correct stays: 6 layers must not be read as 6 stations.

        Three stations with six total layers is the normal case, and a location-count check on
        ``shape[1]`` would refuse it -- which is why that check is skipped here and the layer
        total is checked instead.
        """
        variable = SamplingVariable(
            name="sal", location="station", shape=(4, 6), _data=np.zeros((4, 6))
        )
        dataset = SamplingDataset(
            stations=self._gauges(),
            cross_sections=None,
            variables={"sal": variable},
            axis=SeriesAxis(values=np.arange(4.0)),
            ragged_layers=self._layers(),
        )
        assert dataset.n_station == 3, dataset.n_station


class TestRaggedDepthLayerSelectionIsRefusedTruthfully:
    """R2-M3: `isel(layer=)` on ragged depth claimed the dataset had no vertical axis."""

    @staticmethod
    def _ragged_depth() -> SamplingDataset:
        """Three gauges with 1, 2 and 3 layers -- six columns in total."""
        stations = FeatureCollection.from_xyz(
            [0.0, 1.0, 2.0], [50.0, 51.0, 52.0], crs=4326
        )
        stations["name"] = ["g0", "g1", "g2"]
        return SamplingDataset(
            stations=stations,
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal", location="station", shape=(4, 6), _data=np.zeros((4, 6))
                )
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            ragged_layers=RaggedLayers(
                values=-np.arange(1.0, 7.0), counts=np.array([1, 2, 3])
            ),
            crs_wkt=stations.crs.to_wkt(),
        )

    def test_the_message_does_not_claim_there_is_no_vertical_axis(self):
        """Measured before the fix: "this dataset has no vertical axis" -- flatly untrue.

        The dataset has layers; it has a different number of them per location. Round 1's M7
        refusal pointed callers straight at this call, so the false message was the only advice
        on offer.
        """
        subject = self._ragged_depth()
        with pytest.raises(ValueError) as caught:
            subject.isel(layer=[0])
        assert "no vertical axis" not in str(caught.value), str(caught.value)

    def test_the_message_reports_the_actual_layer_counts(self):
        """Naming [1, 2, 3] is what makes "no single level" concrete rather than abstract."""
        subject = self._ragged_depth()
        with pytest.raises(ValueError, match=r"\[1, 2, 3\] layers"):
            subject.isel(layer=[0])

    def test_the_message_points_at_the_operations_that_do_work(self):
        """A refusal without a way forward is where the round-1 version failed."""
        subject = self._ragged_depth()
        with pytest.raises(ValueError, match="profile_for"):
            subject.isel(layer=[0])
        subject = self._ragged_depth()
        with pytest.raises(ValueError, match=r"sel\(names="):
            subject.isel(layer=[0])

    def test_the_operations_it_recommends_actually_work(self):
        """Verify the advice rather than just asserting the text contains it."""
        dataset = self._ragged_depth()
        assert dataset.profile_for("g1", "sal")[0].shape == (2,)
        np.testing.assert_array_equal(
            dataset.sel(names=["g1"]).layer_counts, np.array([2])
        )

    def test_a_dataset_with_no_vertical_axis_at_all_says_so(self):
        """The other state keeps its own message, now naming both fields."""
        stations = FeatureCollection.from_xyz(
            [0.0, 1.0, 2.0], [50.0, 51.0, 52.0], crs=4326
        )
        stations["name"] = ["g0", "g1", "g2"]
        dataset = SamplingDataset(
            stations=stations,
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location="station", shape=(4, 3), _data=np.zeros((4, 3))
                )
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            crs_wkt=stations.crs.to_wkt(),
        )
        with pytest.raises(ValueError, match="no vertical axis"):
            dataset.isel(layer=[0])
