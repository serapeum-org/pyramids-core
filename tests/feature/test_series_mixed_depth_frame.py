"""`to_dataframe("long")` on a dataset whose variables differ in depth (review round 1: H1).

`_long_rows_at` chose its depth branch from the DATASET's vertical mode and then indexed every
variable as if it were 3-D, so any variable without a layer axis raised
`IndexError: too many indices for array: array is 2-dimensional, but 3 were indexed`.

Three legal shapes triggered it, and the project's own messages prescribe two of them:

- a **ragged axis with uniform layers** -- named verbatim in the constructor's refusal of the one
  combination that cannot work ("...or a ragged axis with uniform layers");
- a `layer_coordinate` beside a plain `(n_step, n_location)` variable -- `_check_layer_extent`
  returns early for rank <= 2, and `reduce()` on that mix emits a guided error naming only the 3-D
  variable, which is how the repo says the shape is supported;
- any of the above reached from `_wide_obstacle`, whose refusal points the caller at
  `layout="long"` for exactly the dataset that then crashed.
"""

import numpy as np
import pytest

from pyramids.base.vertical import LayerCoordinate, RaggedLayers
from pyramids.feature import STATION, FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis


def _gauges(n: int = 2) -> FeatureCollection:
    """``n`` named points."""
    collection = FeatureCollection.from_xyz(
        [float(i) for i in range(n)], [50.0 + i for i in range(n)], crs=4326
    )
    collection["name"] = [f"g{i}" for i in range(n)]
    return collection


def _flat(name: str, shape: tuple[int, ...]) -> SamplingVariable:
    """A variable with no layer axis."""
    return SamplingVariable(
        name=name, location=STATION, shape=shape, _data=np.zeros(shape)
    )


class TestAProfileBesideASurfaceVariable:
    """The realistic mix: a 3-D profile and a 2-D surface reading in one dataset."""

    @staticmethod
    def _mixed() -> SamplingDataset:
        """`temp` is (3 steps, 2 gauges, 2 layers); `level` is (3 steps, 2 gauges)."""
        return SamplingDataset(
            stations=_gauges(2),
            cross_sections=None,
            variables={
                "temp": SamplingVariable(
                    name="temp",
                    location=STATION,
                    shape=(3, 2, 2),
                    _data=np.arange(12.0).reshape(3, 2, 2),
                ),
                "level": _flat("level", (3, 2)),
            },
            axis=SeriesAxis(values=np.arange(3.0), name="time"),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
        )

    def test_the_long_frame_is_produced(self):
        """Measured before the fix: IndexError, 2-dimensional array indexed with 3."""
        assert len(self._mixed().to_dataframe()) > 0

    def test_the_layered_variable_gets_one_row_per_step_and_layer(self):
        """`temp` has a real layer axis, so its granularity is (step, layer)."""
        frame = self._mixed().to_dataframe()
        rows = frame[frame["temp"].notna()]
        assert len(rows) == 12, len(rows)
        assert sorted(set(rows["layer"].dropna())) == [-2.0, -1.0]

    def test_the_flat_variable_gets_one_row_per_step_with_no_layer(self):
        """`level` is a surface reading; it has no depth, and the frame must not invent one."""
        frame = self._mixed().to_dataframe()
        rows = frame[frame["level"].notna()]
        assert len(rows) == 6, len(rows)
        assert rows["layer"].isna().all(), rows["layer"].tolist()

    def test_a_layered_value_is_not_duplicated_across_layers(self):
        """Repeating the surface value once per layer would fabricate observations."""
        frame = self._mixed().to_dataframe()
        g0 = frame[(frame["name"] == "g0") & frame["level"].notna()]
        np.testing.assert_allclose(sorted(g0["time"].to_numpy()), [0.0, 1.0, 2.0])

    def test_the_profile_values_are_the_real_ones(self):
        """g0 at step 0 holds temp layers [0.0, 1.0] in the source block."""
        frame = self._mixed().to_dataframe()
        rows = frame[
            (frame["name"] == "g0") & (frame["time"] == 0.0) & frame["temp"].notna()
        ].sort_values("layer", ascending=False)
        np.testing.assert_allclose(rows["temp"].to_numpy(), [0.0, 1.0])


class TestARaggedAxisWithUniformLayers:
    """The shape the constructor's own refusal message prescribes."""

    @staticmethod
    def _ragged_with_layers() -> SamplingDataset:
        """Runs of 2 and 1 observations, each carrying 2 uniform layers."""
        return SamplingDataset(
            stations=_gauges(2),
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal",
                    location=STATION,
                    shape=(3, 2),
                    _data=np.arange(6.0).reshape(3, 2),
                )
            },
            axis=SeriesAxis(values=np.arange(3.0), counts=np.array([2, 1])),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
        )

    def test_the_combination_is_accepted_by_the_constructor(self):
        """Not an invented shape -- the refusal of the unsupported one names this as the way out."""
        assert self._ragged_with_layers().n_layer == 2

    def test_the_long_frame_is_produced(self):
        """Measured before the fix: IndexError."""
        assert len(self._ragged_with_layers().to_dataframe()) > 0

    def test_each_location_keeps_its_own_run_length_times_its_layers(self):
        """g0 owns 2 observations and g1 owns 1, each at 2 layers.

        My first version of this asserted 2 and 1 -- the observation counts -- and failed. The
        code was right: a long frame's granularity here is (observation, layer), so g0 is 2x2 = 4
        rows and g1 is 1x2 = 2. Recording the correction rather than quietly editing the number.
        """
        frame = self._ragged_with_layers().to_dataframe()
        assert len(frame[frame["name"] == "g0"]) == 4, len(frame[frame["name"] == "g0"])
        assert len(frame[frame["name"] == "g1"]) == 2, len(frame[frame["name"] == "g1"])
        assert sorted(set(frame["layer"])) == [-2.0, -1.0], sorted(set(frame["layer"]))


class TestALayerCoordinateWithOnlyFlatVariables:
    """A declared vertical axis that no variable uses -- legal, since rank <= 2 returns early."""

    @staticmethod
    def _declared_only() -> SamplingDataset:
        """`layer_coordinate` is set but the single variable is 2-D."""
        return SamplingDataset(
            stations=_gauges(2),
            cross_sections=None,
            variables={"level": _flat("level", (3, 2))},
            axis=SeriesAxis(values=np.arange(3.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
        )

    def test_the_long_frame_is_produced(self):
        """Measured before the fix: IndexError."""
        assert len(self._declared_only().to_dataframe()) == 6

    def test_no_layer_is_attributed_to_a_flat_variable(self):
        """The dataset declares depths; this variable does not carry them."""
        frame = self._declared_only().to_dataframe()
        assert frame["layer"].isna().all(), frame["layer"].tolist()


class TestTheWideRefusalsEscapeHatchWorks:
    """`_wide_obstacle` points at `layout="long"`; that has to be true for these shapes."""

    @pytest.mark.parametrize(
        "builder",
        [
            TestAProfileBesideASurfaceVariable._mixed,
            TestARaggedAxisWithUniformLayers._ragged_with_layers,
        ],
        ids=["profile-beside-surface", "ragged-axis-uniform-layers"],
    )
    def test_the_prescribed_long_layout_works_for_what_wide_refuses(self, builder):
        """A refusal that recommends a broken path is worse than no recommendation."""
        dataset = builder()
        with pytest.raises(ValueError, match='layout="long"'):
            dataset.to_dataframe(layout="wide")
        assert len(dataset.to_dataframe(layout="long")) > 0
