"""`reduce()` and `to_dataframe()` must agree about what carries depth (round 2: R2-M3).

The vertical rule had been learned four separate times, once per consumer, and this was the
fifth: `_refuse_vertical_reduction` re-derived the rank test instead of asking `_has_depth`, the
one layout-aware check in the module. Under a ragged axis a layered variable is
`(total_obs, n_layer)` -- rank 2 -- so the re-derived test missed it and `reduce()` silently
averaged over time AND depth, while the rectangular equivalent of the same dataset was refused.

A refusal in one layout and a silent wrong number in the other is exactly the failure the
refusal's own message exists to prevent.
"""

import numpy as np
import pytest

from pyramids.base.vertical import LayerCoordinate
from pyramids.feature import STATION, FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis


def _gauges(n: int = 2) -> FeatureCollection:
    """``n`` named points."""
    collection = FeatureCollection.from_xyz(
        [float(i) for i in range(n)], [50.0 + i for i in range(n)], crs=4326
    )
    collection["name"] = [f"g{i}" for i in range(n)]
    return collection


def _ragged_with_layers() -> SamplingDataset:
    """A ragged axis (runs of 2 and 3) with two uniform layers -- rank-2 layered variable."""
    return SamplingDataset(
        stations=_gauges(2),
        cross_sections=None,
        variables={
            "level": SamplingVariable(
                name="level",
                location=STATION,
                shape=(5, 2),
                _data=np.arange(10.0).reshape(5, 2),
            )
        },
        axis=SeriesAxis(values=np.arange(5.0), counts=np.array([2, 3])),
        layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
        crs_wkt=_gauges().crs.to_wkt(),
    )


def _rectangular_with_layers() -> SamplingDataset:
    """The same dataset in the rectangular layout -- rank-3 layered variable."""
    return SamplingDataset(
        stations=_gauges(2),
        cross_sections=None,
        variables={
            "level": SamplingVariable(
                name="level",
                location=STATION,
                shape=(3, 2, 2),
                _data=np.arange(12.0).reshape(3, 2, 2),
            )
        },
        axis=SeriesAxis(values=np.arange(3.0)),
        layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
        crs_wkt=_gauges().crs.to_wkt(),
    )


class TestBothLayoutsRefuseADepthAverage:
    """The asymmetry, closed."""

    def test_the_ragged_layout_is_refused(self):
        """Measured before the fix: reduce(np.mean) returned 1.5 and 6.5, silently.

        Those are means over time *and* depth -- the collapse the message says it will not guess
        at.
        """
        dataset = _ragged_with_layers()
        with pytest.raises(ValueError, match="still have a vertical dimension"):
            dataset.reduce(how=np.mean)

    def test_the_rectangular_layout_is_still_refused(self):
        """It always was; this pins that the fix did not loosen it."""
        dataset = _rectangular_with_layers()
        with pytest.raises(ValueError, match="still have a vertical dimension"):
            dataset.reduce(how=np.mean)

    def test_both_refusals_name_the_variable(self):
        """Whichever layout a caller is in, they need to know which variable is layered."""
        for builder in (_ragged_with_layers, _rectangular_with_layers):
            dataset = builder()
            with pytest.raises(ValueError, match="level"):
                dataset.reduce(how=np.mean)

    def test_to_feature_collection_agrees_with_reduce(self):
        """`reduce` is a thin wrapper, so the guard must hold at the public method too."""
        dataset = _ragged_with_layers()
        with pytest.raises(ValueError, match="still have a vertical dimension"):
            dataset.to_feature_collection(STATION, reducer=np.mean)


class TestTheLongFrameStillHandlesBoth:
    """The refusal must not cost the layout that genuinely supports these shapes."""

    def test_the_ragged_long_frame_still_works(self):
        """H1 made this work; M3's fix must not take it away."""
        frame = _ragged_with_layers().to_dataframe()
        assert len(frame) == 10, len(frame)
        assert sorted(set(frame["layer"])) == [-2.0, -1.0], sorted(set(frame["layer"]))

    def test_the_rectangular_long_frame_still_works(self):
        """The other arm of the same accessor."""
        frame = _rectangular_with_layers().to_dataframe()
        assert len(frame) == 12, len(frame)

    def test_choosing_a_level_makes_the_rectangular_one_reducible(self):
        """The way out the refusal recommends still has to work."""
        collection = _rectangular_with_layers().isel(layer=[0]).reduce(how=np.mean)
        assert len(collection) == 2, len(collection)


class TestASingleLayerIsStillReducible:
    """The single-level rule the other four consumers learned must survive here too."""

    def test_one_uniform_layer_reduces(self):
        """A one-layer dataset IS one value per (step, location), so it is not refused."""
        dataset = SamplingDataset(
            stations=_gauges(2),
            cross_sections=None,
            variables={
                "level": SamplingVariable(
                    name="level",
                    location=STATION,
                    shape=(3, 2, 1),
                    _data=np.arange(6.0).reshape(3, 2, 1),
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0]),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        collection = dataset.reduce(how=np.mean)
        np.testing.assert_allclose(np.asarray(collection["level"]), [2.0, 3.0])

    def test_a_layer_less_dataset_reduces(self):
        """And the ordinary 2-D case is untouched."""
        dataset = SamplingDataset(
            stations=_gauges(2),
            cross_sections=None,
            variables={
                "level": SamplingVariable(
                    name="level",
                    location=STATION,
                    shape=(3, 2),
                    _data=np.arange(6.0).reshape(3, 2),
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=_gauges().crs.to_wkt(),
        )
        np.testing.assert_allclose(
            np.asarray(dataset.reduce(how=np.mean)["level"]), [2.0, 3.0]
        )
