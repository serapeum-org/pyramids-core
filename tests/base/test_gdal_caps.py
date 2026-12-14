"""Tests for the bundled-GDAL capability layer (``pyramids.base._gdal_caps``).

pyramids vendors its own GDAL, so these predicates answer questions about the
GDAL in *this* wheel. The tests therefore assert the helpers agree with the
running GDAL rather than hard-coding a version the suite cannot know.
"""

from __future__ import annotations

import pytest
from osgeo import gdal

from pyramids.base import _gdal_caps

pytestmark = pytest.mark.core


def test_gdal_version_num_matches_the_running_gdal():
    """``gdal_version_num`` is exactly GDAL's own ``VERSION_NUM`` integer."""
    assert _gdal_caps.gdal_version_num() == int(gdal.VersionInfo("VERSION_NUM"))


def test_at_least_is_a_monotonic_integer_comparison():
    """``at_least`` brackets the running version from both sides."""
    running = _gdal_caps.gdal_version_num()
    assert _gdal_caps.at_least(running) is True
    assert _gdal_caps.at_least(running - 1) is True
    assert _gdal_caps.at_least(running + 1) is False


def test_supports_zarr_v3_strings_tracks_the_3_13_floor():
    """The Zarr v3 string capability is exactly ``bundled GDAL >= 3.13.0``."""
    expected = _gdal_caps.gdal_version_num() >= 3_130_000
    assert _gdal_caps.supports_zarr_v3_strings() is expected
