"""`to_dataframe` must not present the nodata sentinel as a measurement (round 2: R2-M1).

Round 1 established the invariant for the reducers -- "the fill value must not come back as an
answer" -- and wired `_without_nodata` into those two paths only. The sibling exporter added by
the same diff read `variable.data` / `series_for(...)` raw, so a declared sentinel reached a CSV
or a plot as a reading from the accessor most likely to be exported, while `reduce()` next door
excluded it.
"""

import numpy as np
import pytest

from pyramids.base.vertical import LayerCoordinate
from pyramids.feature import STATION, FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
from tests.feature.conftest import point_gauges

#: The sentinel the rhine stack actually declares, so the number is not invented for the test.
SENTINEL = 2147483648.0


def _with_one_sentinel_cell() -> SamplingDataset:
    """Station `a`'s second step is the fill value; everything else is a real reading."""
    data = np.array([[1.0, 2.0], [SENTINEL, 3.0], [3.0, 4.0]])
    return SamplingDataset(
        stations=point_gauges(2, names=["a", "b"]),
        cross_sections=None,
        variables={
            "value": SamplingVariable(
                name="value",
                location=STATION,
                shape=(3, 2),
                _data=data,
                nodata=SENTINEL,
            )
        },
        axis=SeriesAxis(values=np.arange(3.0)),
        crs_wkt=point_gauges(2, names=["a", "b"]).crs.to_wkt(),
    )


class TestTheSentinelIsBlankedInBothLayouts:
    """The two layouts and the reducer must agree about what is a measurement."""

    def test_the_long_frame_blanks_it(self):
        """Measured before the fix: 2147483648.0 sitting in the `value` column."""
        values = _with_one_sentinel_cell().to_dataframe()["value"].to_numpy()
        assert np.isnan(values).sum() == 1, values.tolist()
        assert SENTINEL not in values.tolist()

    def test_the_wide_frame_blanks_it(self):
        """The same cell, reached through the other layout."""
        column = _with_one_sentinel_cell().to_dataframe(layout="wide")["a"].to_numpy()
        np.testing.assert_allclose(column, [1.0, np.nan, 3.0])

    def test_the_real_readings_are_untouched(self):
        """Masking must blank the sentinel and nothing else."""
        frame = _with_one_sentinel_cell().to_dataframe()
        kept = frame.loc[~frame["value"].isna(), "value"].tolist()
        assert sorted(kept) == [1.0, 2.0, 3.0, 3.0, 4.0], sorted(kept)

    def test_the_frames_agree_with_reduce(self):
        """The invariant round 1 set for the reducers, now holding across all three."""
        dataset = _with_one_sentinel_cell()
        reduced = np.asarray(dataset.reduce(how=np.mean)["value"])
        assert np.isnan(reduced[0])
        np.testing.assert_allclose(reduced[1], 3.0)
        assert SENTINEL not in dataset.to_dataframe()["value"].tolist()

    def test_a_variable_with_no_sentinel_is_unchanged(self):
        """Nothing is masked when nothing is declared -- the sentinel number stays a datum."""
        data = np.array([[1.0, 2.0], [SENTINEL, 3.0], [3.0, 4.0]])
        dataset = SamplingDataset(
            stations=point_gauges(2, names=["a", "b"]),
            cross_sections=None,
            variables={
                "value": SamplingVariable(
                    name="value", location=STATION, shape=(3, 2), _data=data
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=point_gauges(2, names=["a", "b"]).crs.to_wkt(),
        )
        assert SENTINEL in dataset.to_dataframe()["value"].tolist()


class TestTheLayeredLayoutsAlsoMask:
    """The layered reads are separate code paths and were equally raw."""

    def test_the_rectangular_layered_frame_masks(self):
        """`_layered_rows_at` reads a `(step, location, layer)` block directly."""
        data = np.arange(12.0).reshape(3, 2, 2)
        data[1, 0, 1] = SENTINEL
        dataset = SamplingDataset(
            stations=point_gauges(2, names=["a", "b"]),
            cross_sections=None,
            variables={
                "value": SamplingVariable(
                    name="value",
                    location=STATION,
                    shape=(3, 2, 2),
                    _data=data,
                    nodata=SENTINEL,
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=point_gauges(2, names=["a", "b"]).crs.to_wkt(),
        )
        values = dataset.to_dataframe()["value"].to_numpy()
        assert np.isnan(values).sum() == 1, values.tolist()
        assert SENTINEL not in values.tolist()


class TestAStringColumnSurvives:
    """Masking must not break a variable that cannot hold NaN."""

    def test_a_text_variable_is_returned_untouched(self):
        """The same guard `_without_nodata` needed -- a string array cannot take NaN."""
        dataset = SamplingDataset(
            stations=point_gauges(2, names=["a", "b"]),
            cross_sections=None,
            variables={
                "label": SamplingVariable(
                    name="label",
                    location=STATION,
                    shape=(3, 2),
                    _data=np.array([["x", "y"], ["z", "w"], ["p", "q"]]),
                    nodata=SENTINEL,
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=point_gauges(2, names=["a", "b"]).crs.to_wkt(),
        )
        assert sorted(dataset.to_dataframe()["label"].tolist()) == [
            "p",
            "q",
            "w",
            "x",
            "y",
            "z",
        ]
