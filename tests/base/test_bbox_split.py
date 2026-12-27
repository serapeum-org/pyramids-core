"""The two seam splitters in `pyramids.base._bbox` share one longitude rule."""

from __future__ import annotations

import math

import pytest

from pyramids.base._bbox import split_antimeridian, split_lon_interval
from pyramids.dataset._stac import _lon_overlaps

pytestmark = pytest.mark.core

#: `(west, east)` and the non-wrapping segments it covers, eastern segment first.
LON_CASES = [
    pytest.param(10.0, 20.0, [(10.0, 20.0)], id="wholly-east"),
    pytest.param(-20.0, -10.0, [(-20.0, -10.0)], id="wholly-west"),
    pytest.param(-10.0, 10.0, [(-10.0, 10.0)], id="straddles-greenwich"),
    pytest.param(170.0, -170.0, [(170.0, 180.0), (-180.0, -170.0)], id="crossing"),
    pytest.param(170.0, 180.0, [(170.0, 180.0)], id="touches-plus-180"),
    pytest.param(-180.0, -170.0, [(-180.0, -170.0)], id="touches-minus-180"),
    pytest.param(180.0, -170.0, [(180.0, 180.0), (-180.0, -170.0)], id="from-plus-180"),
    pytest.param(170.0, -180.0, [(170.0, 180.0), (-180.0, -180.0)], id="to-minus-180"),
    pytest.param(180.0, 180.0, [(180.0, 180.0)], id="zero-width-plus-180"),
    pytest.param(-180.0, -180.0, [(-180.0, -180.0)], id="zero-width-minus-180"),
    pytest.param(-180.0, 180.0, [(-180.0, 180.0)], id="full-globe"),
    pytest.param(170.0, 190.0, [(170.0, 190.0)], id="0-360-not-a-crossing"),
]


@pytest.mark.parametrize(("west", "east", "segments"), LON_CASES)
def test_split_lon_interval(west, east, segments):
    """The eastern segment comes first, and a non-crossing interval stays one segment."""
    assert split_lon_interval(west, east) == segments


@pytest.mark.parametrize(("west", "east", "segments"), LON_CASES)
def test_split_antimeridian_uses_the_same_longitudes(west, east, segments):
    """The bbox splitter returns the same segments, each carrying the box's latitudes."""
    halves = split_antimeridian((west, -5.0, east, 5.0))
    assert halves == [(w, -5.0, e, 5.0) for w, e in segments]


def test_a_nan_edge_is_read_as_a_crossing_by_both():
    """`nan <= x` is false, so both splitters answer two segments for a NaN edge."""
    segments = split_lon_interval(math.nan, 10.0)
    halves = split_antimeridian((math.nan, 0.0, 10.0, 1.0))
    assert len(segments) == len(halves) == 2
    assert math.isnan(segments[0][0])
    assert math.isnan(halves[0][0])
    assert segments[1] == (halves[1][0], halves[1][2]) == (-180.0, 10.0)


def test_the_stac_overlap_test_wraps_at_the_shared_seam():
    """Two wrapping boxes that only meet west of the seam still overlap."""
    assert _lon_overlaps(170.0, -170.0, -175.0, -172.0)
    assert not _lon_overlaps(170.0, -170.0, -169.0, 169.0)
