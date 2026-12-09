"""Every location kind must be handled by every group-aware path (review round 1: M1, M2).

Adding `zone` threaded it through `bounds`, `sizes`, `present`, `_subset` and `to_crs` -- and
missed `_check_named` and `_resolve_crs`. That is the fourth and fifth time in this PR that a
hand-maintained list of kinds silently dropped the new one.

These tests are written against `LOCATIONS` rather than against the three names, so a sixth kind
cannot be added without them failing until every path handles it.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from pyramids.feature import FeatureCollection
from pyramids.feature.series import (
    CROSS_SECTION,
    LOCATIONS,
    STATION,
    ZONE,
    SamplingDataset,
    SamplingVariable,
    SeriesAxis,
)

GEOMETRY = {
    STATION: lambda i: Point(float(i), 50.0 + i),
    CROSS_SECTION: lambda i: LineString([(i, i), (i + 1, i + 1)]),
    ZONE: lambda i: Polygon([(i, i), (i + 1, i), (i + 1, i + 1), (i, i + 1)]),
}


def _group(
    kind: str, n: int = 2, crs: int = 4326, named: bool = True
) -> FeatureCollection:
    """A group of ``kind`` with ``n`` features, optionally without its `name` column."""
    columns = {"name": [f"{kind}_{i}" for i in range(n)]} if named else {}
    frame = gpd.GeoDataFrame(
        columns, geometry=[GEOMETRY[kind](i) for i in range(n)], crs=crs
    )
    return FeatureCollection(frame)


def _only(kind: str, **kwargs) -> SamplingDataset:
    """A dataset carrying exactly one group, of ``kind``."""
    groups = dict.fromkeys(LOCATIONS)
    groups[kind] = kwargs.pop("group", _group(kind))
    variable = SamplingVariable(
        name="v", location=kind, shape=(3, 2), _data=np.zeros((3, 2))
    )
    return SamplingDataset(
        stations=groups[STATION],
        cross_sections=groups[CROSS_SECTION],
        zones=groups[ZONE],
        variables={"v": variable},
        axis=SeriesAxis(values=np.arange(3.0)),
        **kwargs,
    )


class TestEveryKindIsRefusedWithoutNames:
    """M1: `_check_named` ran on two kinds, so an unnamed zone group constructed then broke."""

    @pytest.mark.parametrize("kind", LOCATIONS)
    def test_an_unnamed_group_is_refused_at_construction(self, kind):
        """Measured before the fix: a zone group with no `name` column constructed fine.

        It then raised `KeyError: 'name'` from `zone_names` -- at a call site with no idea why.
        Parametrised over `LOCATIONS` so a new kind cannot skip this check.
        """
        unnamed = _group(kind, named=False)
        with pytest.raises(ValueError, match="(?i)name"):
            _only(kind, group=unnamed)

    @pytest.mark.parametrize("kind", LOCATIONS)
    def test_the_refusal_names_the_kind(self, kind):
        """A caller with three groups needs to know which one is unnamed."""
        unnamed = _group(kind, named=False)
        with pytest.raises(ValueError, match=kind):
            _only(kind, group=unnamed)

    @pytest.mark.parametrize("kind", LOCATIONS)
    def test_a_named_group_is_accepted(self, kind):
        """The check must not refuse the normal case."""
        assert _only(kind) is not None


class TestEveryKindParticipatesInTheCrsAgreement:
    """M2: `_resolve_crs` ran on two kinds, so a zone CRS was neither adopted nor checked."""

    @pytest.mark.parametrize("kind", LOCATIONS)
    def test_a_single_groups_crs_is_adopted(self, kind):
        """Measured before the fix: a zone-only dataset reported `epsg = None`.

        Its group plainly carried EPSG:3857, so the dataset silently had no CRS -- and
        `to_crs` on it would then have had nothing to reproject from.
        """
        dataset = _only(kind, group=_group(kind, crs=3857))
        assert dataset.epsg == 3857, (kind, dataset.epsg)

    @pytest.mark.parametrize("kind", LOCATIONS)
    def test_a_disagreeing_group_is_refused(self, kind):
        """A file has one CRS; two groups out of it cannot legitimately differ.

        Before the fix a 3857 zone group alongside 4326 stations was ACCEPTED, and `bounds` then
        returned a box mixing the two -- measured as `[0.0, 0.0, 2.0, 51.0]`, which is a
        coordinate space that does not exist.
        """
        if kind == STATION:
            pytest.skip("the station group is the one being disagreed with")
        groups = dict.fromkeys(LOCATIONS)
        groups[STATION] = _group(STATION, crs=4326)
        groups[kind] = _group(kind, crs=3857)
        variable = SamplingVariable(
            name="v", location=STATION, shape=(3, 2), _data=np.zeros((3, 2))
        )
        with pytest.raises(ValueError, match="(?i)crs"):
            SamplingDataset(
                stations=groups[STATION],
                cross_sections=groups[CROSS_SECTION],
                zones=groups[ZONE],
                variables={"v": variable},
                axis=SeriesAxis(values=np.arange(3.0)),
            )

    @pytest.mark.parametrize("kind", LOCATIONS)
    def test_matching_crss_are_accepted(self, kind):
        """Agreement is the normal case and must not be refused."""
        groups = dict.fromkeys(LOCATIONS)
        groups[STATION] = _group(STATION, crs=3857)
        groups[kind] = _group(kind, crs=3857)
        variable = SamplingVariable(
            name="v", location=STATION, shape=(3, 2), _data=np.zeros((3, 2))
        )
        dataset = SamplingDataset(
            stations=groups[STATION],
            cross_sections=groups[CROSS_SECTION],
            zones=groups[ZONE],
            variables={"v": variable},
            axis=SeriesAxis(values=np.arange(3.0)),
        )
        assert dataset.epsg == 3857, dataset.epsg

    def test_bounds_never_mixes_coordinate_spaces(self):
        """The observable consequence of M2, pinned directly.

        With the CRS agreement enforced across all three groups, `bounds` can only union boxes
        that are already in one space.
        """
        groups = dict.fromkeys(LOCATIONS)
        groups[STATION] = _group(STATION, crs=4326)
        groups[ZONE] = _group(ZONE, crs=4326)
        variable = SamplingVariable(
            name="v", location=STATION, shape=(3, 2), _data=np.zeros((3, 2))
        )
        dataset = SamplingDataset(
            stations=groups[STATION],
            cross_sections=None,
            zones=groups[ZONE],
            variables={"v": variable},
            axis=SeriesAxis(values=np.arange(3.0)),
        )
        minx, miny, maxx, maxy = dataset.bounds
        assert maxy < 90.0, f"a 4326 box cannot exceed 90 degrees: {dataset.bounds}"
        assert maxx < 180.0, dataset.bounds
