"""Branches the #1778 work added that its own tests did not reach.

Found by measuring coverage of the new lines rather than of the whole module -- the module
percentages are dominated by thousands of pre-existing lines and hide a handful of new ones.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point

from pyramids.base.vertical import LayerCoordinate
from pyramids.feature import CROSS_SECTION, STATION, FeatureCollection
from pyramids.feature.series import (
    SamplingDataset,
    SamplingVariable,
    SeriesAxis,
    as_named_locations,
)


def _gauges(n: int = 2) -> FeatureCollection:
    """``n`` named points in EPSG:4326."""
    collection = FeatureCollection.from_xyz(
        [float(i) for i in range(n)], [50.0 + i for i in range(n)], crs=4326
    )
    collection["name"] = [f"g{i}" for i in range(n)]
    return collection


class TestAsNamedLocationsStampsAMissingCrs:
    """`as_named_locations(crs=...)`: the arm that fills in an absent CRS."""

    def test_a_crs_less_frame_takes_the_supplied_crs(self):
        """An extraction knows its raster's CRS even when the caller's features do not."""
        frame = gpd.GeoDataFrame({"name": ["a"]}, geometry=[Point(0.0, 0.0)], crs=None)
        group = as_named_locations(FeatureCollection(frame), STATION, crs=4326)
        assert group.crs is not None, "the supplied CRS was not stamped on"
        assert group.crs.to_epsg() == 4326, group.crs.to_epsg()

    def test_an_existing_crs_is_not_overwritten(self):
        """The features' own CRS wins -- a supplied one is a fallback, not an override."""
        group = as_named_locations(_gauges(), STATION, crs=3857)
        assert group.crs.to_epsg() == 4326, group.crs.to_epsg()

    def test_no_crs_anywhere_stays_none(self):
        """Nothing to stamp, so nothing is invented."""
        frame = gpd.GeoDataFrame({"name": ["a"]}, geometry=[Point(0.0, 0.0)], crs=None)
        group = as_named_locations(FeatureCollection(frame), STATION, crs=None)
        assert group.crs is None, group.crs


class TestLongFrameWithNothingToShow:
    """The empty and partially-empty arms of the long frame."""

    def test_a_dataset_with_no_variables_gives_an_empty_frame(self):
        """A group with no values contributes no observations, so the frame has no rows.

        It still carries its key columns, so a caller can concat or group by them without
        special-casing the empty case.
        """
        dataset = SamplingDataset(
            stations=_gauges(),
            cross_sections=None,
            variables={},
            axis=SeriesAxis(values=np.arange(3.0), name="time"),
        )
        frame = dataset.to_dataframe()
        assert len(frame) == 0, len(frame)
        assert list(frame.columns) == ["name", "kind", "time"], list(frame.columns)

    def test_a_group_without_variables_is_skipped_not_padded(self):
        """Two groups, one with no variables: only the one with values produces rows."""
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
        frame = dataset.to_dataframe()
        assert set(frame["kind"]) == {STATION}, set(frame["kind"])
        assert CROSS_SECTION not in set(frame["kind"])
        assert len(frame) == 6, len(frame)


class TestWideRefusesAUniformVerticalAxis:
    """The one `_wide_obstacle` arm the layout tests did not reach."""

    @staticmethod
    def _three_dimensional() -> SamplingDataset:
        """A 3-D dataset with uniform depth -- two layers per station."""
        return SamplingDataset(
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

    def test_a_uniform_three_dimensional_dataset_is_refused(self):
        """There is no single value per (step, location) cell to put in a wide table."""
        dataset = self._three_dimensional()
        with pytest.raises(ValueError, match="(?i)vertical layers"):
            dataset.to_dataframe(layout="wide")

    def test_the_refusal_names_the_layer_count(self):
        """Saying "2 vertical layers" is what makes the obstacle concrete."""
        dataset = self._three_dimensional()
        with pytest.raises(ValueError, match="2 vertical layers"):
            dataset.to_dataframe(layout="wide")

    def test_choosing_one_level_makes_it_wide_able(self):
        """The way out has to work, which is the test that keeps the message honest."""
        frame = self._three_dimensional().isel(layer=[0]).to_dataframe(layout="wide")
        assert list(frame.columns) == ["g0", "g1"], list(frame.columns)

    def test_the_long_layout_holds_it_as_is(self):
        """The refusal points at `layout="long"`, so that must work unchanged."""
        frame = self._three_dimensional().to_dataframe()
        assert "layer" in frame.columns, list(frame.columns)
        assert len(frame) == 12, len(frame)
