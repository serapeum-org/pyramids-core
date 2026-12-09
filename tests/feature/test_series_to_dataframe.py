"""`SamplingDataset.to_dataframe(layout=...)` (issue #1778, D1).

Two layouts, because they answer different questions and neither covers the other:

- `"long"` (the default) is one row per observation, so it holds every storage mode -- both
  location kinds at once, a ragged axis, ragged depth -- without padding anything.
- `"wide"` mirrors the in-memory `(n_step, n_location)` block and reads naturally for a shared
  axis, but cannot represent the modes where a location does not share the others' steps. It is
  **refused** there rather than NaN-padded into something that looks complete.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Polygon

from pyramids.base.vertical import LayerCoordinate, RaggedLayers
from pyramids.feature import CROSS_SECTION, STATION, ZONE, FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis


def _gauges(n: int = 3) -> FeatureCollection:
    """``n`` named points."""
    collection = FeatureCollection.from_xyz(
        [float(i) for i in range(n)], [50.0 + i for i in range(n)], crs=4326
    )
    collection["name"] = [f"g{i}" for i in range(n)]
    return collection


def _shared() -> SamplingDataset:
    """An orthogonal dataset: 4 steps, 3 gauges, one variable."""
    data = np.arange(12.0).reshape(4, 3)
    return SamplingDataset(
        stations=_gauges(),
        cross_sections=None,
        variables={
            "wl": SamplingVariable(
                name="wl", location=STATION, shape=(4, 3), units="m", _data=data
            )
        },
        axis=SeriesAxis(values=np.arange(4.0), name="time"),
        crs_wkt=_gauges().crs.to_wkt(),
    )


class TestLongLayout:
    """One row per observation."""

    def test_the_default_layout_is_long(self):
        """The layout that works everywhere is the one you get without asking."""
        assert _shared().to_dataframe().equals(_shared().to_dataframe(layout="long"))

    def test_one_row_per_location_and_step(self):
        """4 steps x 3 gauges = 12 rows."""
        frame = _shared().to_dataframe()
        assert len(frame) == 12, len(frame)

    def test_the_columns_are_name_kind_axis_then_variables(self):
        """A caller should be able to group by name or kind without guessing a column."""
        frame = _shared().to_dataframe()
        assert list(frame.columns) == ["name", "kind", "time", "wl"], list(
            frame.columns
        )

    def test_the_axis_column_takes_the_axis_name(self):
        """The axis is not always time, so the column cannot be hard-coded to it."""
        dataset = SamplingDataset(
            stations=_gauges(1),
            cross_sections=None,
            variables={
                "v": SamplingVariable(
                    name="v", location=STATION, shape=(3, 1), _data=np.zeros((3, 1))
                )
            },
            axis=SeriesAxis(values=np.arange(3.0), name="band"),
        )
        assert "band" in dataset.to_dataframe().columns, list(
            dataset.to_dataframe().columns
        )

    def test_a_locations_values_survive_in_axis_order(self):
        """g1 is column 1, so its series is 1, 4, 7, 10."""
        frame = _shared().to_dataframe()
        rows = frame[frame["name"] == "g1"].sort_values("time")
        np.testing.assert_allclose(rows["wl"].to_numpy(), [1.0, 4.0, 7.0, 10.0])

    def test_the_kind_column_distinguishes_the_groups(self):
        """The reason both kinds fit in one frame at all."""
        sections = gpd.GeoDataFrame(
            {"name": ["x0"]}, geometry=[LineString([(0, 0), (1, 1)])], crs=4326
        )
        dataset = SamplingDataset(
            stations=_gauges(2),
            cross_sections=FeatureCollection(sections),
            variables={
                "wl": SamplingVariable(
                    name="wl", location=STATION, shape=(3, 2), _data=np.zeros((3, 2))
                ),
                "q": SamplingVariable(
                    name="q",
                    location=CROSS_SECTION,
                    shape=(3, 1),
                    _data=np.ones((3, 1)),
                ),
            },
            axis=SeriesAxis(values=np.arange(3.0)),
        )
        frame = dataset.to_dataframe()
        assert set(frame["kind"]) == {STATION, CROSS_SECTION}, set(frame["kind"])
        assert len(frame) == 9, len(frame)

    def test_a_ragged_axis_gives_one_row_per_real_observation(self):
        """Runs of 2, 3, 1 -- six rows, no padding."""
        data = np.array([0.0, 1.0, 10.0, 11.0, 12.0, 100.0])
        dataset = SamplingDataset(
            stations=_gauges(3),
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location=STATION, shape=(6,), _data=data
                )
            },
            axis=SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1])),
        )
        frame = dataset.to_dataframe()
        assert len(frame) == 6, len(frame)
        assert frame["name"].tolist() == ["g0", "g0", "g1", "g1", "g1", "g2"]
        np.testing.assert_allclose(frame["wl"].to_numpy(), data)

    def test_an_incomplete_axis_keeps_each_locations_own_steps(self):
        """Each location owns a row of axis values, and the frame must show them."""
        axis = SeriesAxis(
            values=np.array([[0.0, 1.0], [10.0, 11.0], [20.0, 21.0]]), name="time"
        )
        dataset = SamplingDataset(
            stations=_gauges(3),
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location=STATION, shape=(2, 3), _data=np.zeros((2, 3))
                )
            },
            axis=axis,
        )
        frame = dataset.to_dataframe()
        g1 = frame[frame["name"] == "g1"]
        np.testing.assert_allclose(sorted(g1["time"].to_numpy()), [10.0, 11.0])

    def test_uniform_depth_adds_a_layer_column(self):
        """A 3-D dataset has a third index, so the long frame needs a third key."""
        dataset = SamplingDataset(
            stations=_gauges(2),
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal",
                    location=STATION,
                    shape=(3, 2, 2),
                    _data=np.zeros((3, 2, 2)),
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
        )
        frame = dataset.to_dataframe()
        assert "layer" in frame.columns, list(frame.columns)
        assert len(frame) == 12, len(frame)
        assert sorted(set(frame["layer"])) == [-2.0, -1.0], sorted(set(frame["layer"]))

    def test_ragged_depth_gives_each_location_its_own_layers(self):
        """Layer runs of 1, 2, 3 across 4 steps -- 4 * 6 rows, each with its real depth."""
        dataset = SamplingDataset(
            stations=_gauges(3),
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal", location=STATION, shape=(4, 6), _data=np.zeros((4, 6))
                )
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            ragged_layers=RaggedLayers(
                values=-np.arange(1.0, 7.0), counts=np.array([1, 2, 3])
            ),
        )
        frame = dataset.to_dataframe()
        assert len(frame) == 24, len(frame)
        assert len(frame[frame["name"] == "g0"]) == 4, "g0 has 1 layer x 4 steps"
        assert len(frame[frame["name"] == "g2"]) == 12, "g2 has 3 layers x 4 steps"


class TestWideLayout:
    """One row per step, one column per location -- where that is well defined."""

    def test_one_row_per_step_and_one_column_per_location(self):
        """The in-memory block, transposed into a table."""
        frame = _shared().to_dataframe(layout="wide")
        assert len(frame) == 4, len(frame)
        assert list(frame.columns) == ["g0", "g1", "g2"], list(frame.columns)

    def test_the_index_is_the_axis(self):
        """A wide frame's row key is the step, named for the axis."""
        frame = _shared().to_dataframe(layout="wide")
        assert frame.index.name == "time", frame.index.name
        np.testing.assert_allclose(frame.index.to_numpy(), [0.0, 1.0, 2.0, 3.0])

    def test_the_values_match_the_block(self):
        """No reshuffling: column g1 is the variable's column 1."""
        frame = _shared().to_dataframe(layout="wide")
        np.testing.assert_allclose(frame["g1"].to_numpy(), [1.0, 4.0, 7.0, 10.0])

    def test_a_multi_variable_dataset_gets_a_column_pair_per_variable(self):
        """Two variables cannot share one column space, so the columns carry both keys."""
        dataset = SamplingDataset(
            stations=_gauges(2),
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location=STATION, shape=(3, 2), _data=np.zeros((3, 2))
                ),
                "t": SamplingVariable(
                    name="t", location=STATION, shape=(3, 2), _data=np.ones((3, 2))
                ),
            },
            axis=SeriesAxis(values=np.arange(3.0)),
        )
        frame = dataset.to_dataframe(layout="wide")
        assert isinstance(frame.columns, pd.MultiIndex), type(frame.columns)
        np.testing.assert_allclose(frame[("t", "g0")].to_numpy(), [1.0, 1.0, 1.0])


class TestWideRefusals:
    """The modes a wide frame cannot represent are refused, never padded."""

    def test_a_ragged_axis_is_refused(self):
        """Each location has its own run, so there is no shared row to key on."""
        dataset = SamplingDataset(
            stations=_gauges(3),
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location=STATION, shape=(6,), _data=np.zeros(6)
                )
            },
            axis=SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1])),
        )
        with pytest.raises(ValueError, match="(?i)ragged"):
            dataset.to_dataframe(layout="wide")

    def test_an_incomplete_axis_is_refused(self):
        """Step 0 means a different instant per location, so one index would be a lie."""
        dataset = SamplingDataset(
            stations=_gauges(3),
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location=STATION, shape=(2, 3), _data=np.zeros((2, 3))
                )
            },
            axis=SeriesAxis(values=np.array([[0.0, 1.0], [10.0, 11.0], [20.0, 21.0]])),
        )
        with pytest.raises(ValueError, match="(?i)per-location|incomplete"):
            dataset.to_dataframe(layout="wide")

    def test_two_location_groups_are_refused(self):
        """A station and a cross-section may share a name, so the columns would collide."""
        sections = gpd.GeoDataFrame(
            {"name": ["x0"]}, geometry=[LineString([(0, 0), (1, 1)])], crs=4326
        )
        dataset = SamplingDataset(
            stations=_gauges(2),
            cross_sections=FeatureCollection(sections),
            variables={
                "wl": SamplingVariable(
                    name="wl", location=STATION, shape=(3, 2), _data=np.zeros((3, 2))
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
        )
        with pytest.raises(ValueError, match="(?i)one location group|two"):
            dataset.to_dataframe(layout="wide")

    def test_ragged_depth_is_refused(self):
        """A column per location cannot also hold a varying number of layers."""
        dataset = SamplingDataset(
            stations=_gauges(3),
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal", location=STATION, shape=(4, 6), _data=np.zeros((4, 6))
                )
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            ragged_layers=RaggedLayers(
                values=-np.arange(1.0, 7.0), counts=np.array([1, 2, 3])
            ),
        )
        with pytest.raises(ValueError, match="(?i)ragged"):
            dataset.to_dataframe(layout="wide")

    def test_the_refusal_points_at_the_long_layout(self):
        """A refusal with no way forward is the failure mode this project keeps hitting."""
        dataset = SamplingDataset(
            stations=_gauges(3),
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location=STATION, shape=(6,), _data=np.zeros(6)
                )
            },
            axis=SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1])),
        )
        with pytest.raises(ValueError, match='layout="long"'):
            dataset.to_dataframe(layout="wide")

    def test_an_unknown_layout_is_refused(self):
        """A typo must not silently fall back to a layout the caller did not ask for."""
        dataset = _shared()
        with pytest.raises(ValueError, match="(?i)layout"):
            dataset.to_dataframe(layout="tall")


class TestZonesInADataframe:
    """The third kind must round-trip through both layouts."""

    @staticmethod
    def _zonal() -> SamplingDataset:
        """Two polygon zones with a 3-step series."""
        frame = gpd.GeoDataFrame(
            {"name": ["west", "east"]},
            geometry=[
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(2, 2), (3, 2), (3, 3), (2, 3)]),
            ],
            crs=4326,
        )
        return SamplingDataset(
            stations=None,
            cross_sections=None,
            zones=FeatureCollection(frame),
            variables={
                "rain": SamplingVariable(
                    name="rain",
                    location=ZONE,
                    shape=(3, 2),
                    _data=np.arange(6.0).reshape(3, 2),
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
        )

    def test_the_long_frame_marks_them_as_zones(self):
        """The `kind` column is how a caller tells an area-aggregate from a point sample."""
        frame = self._zonal().to_dataframe()
        assert set(frame["kind"]) == {ZONE}, set(frame["kind"])
        assert len(frame) == 6, len(frame)

    def test_the_wide_frame_uses_zone_names_as_columns(self):
        """A single group, so wide is well defined for zones too."""
        frame = self._zonal().to_dataframe(layout="wide")
        assert list(frame.columns) == ["west", "east"], list(frame.columns)
