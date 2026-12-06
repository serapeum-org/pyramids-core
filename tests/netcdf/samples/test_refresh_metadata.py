"""NC-5: ``NetCDFBase.get_all_metadata`` -> ``refresh_metadata``.

The new name says what differs from the cached ``metadata`` property (an uncached re-read),
and it now also stores the fresh result as the cached value. The old name keeps working as a
``DeprecationWarning``-emitting alias.
"""

from __future__ import annotations

import pytest

from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core

_SAMPLE = "cf__7v__1d3-2d3-3d1__y-asc.nc"


def test_refresh_metadata_refreshes_the_cache(sample):
    nc = NetCDFBase.read_file(sample(_SAMPLE))
    fresh = nc.refresh_metadata()
    # refresh_metadata stores its result as the cached value, so .metadata returns it.
    assert nc.metadata is fresh


def test_get_all_metadata_warns_and_matches(sample):
    nc = NetCDFBase.read_file(sample(_SAMPLE))
    with pytest.warns(DeprecationWarning, match="refresh_metadata"):
        legacy = nc.get_all_metadata()
    assert legacy.variables.keys() == nc.refresh_metadata().variables.keys()


def test_get_all_metadata_alias_also_refreshes_the_cache(sample):
    nc = NetCDFBase.read_file(sample(_SAMPLE))
    with pytest.warns(DeprecationWarning, match="refresh_metadata"):
        legacy = nc.get_all_metadata()
    # The alias forwards to refresh_metadata, so it inherits the cache write -- it is NOT a
    # non-mutating peek. .metadata returns the object the alias produced.
    assert nc.metadata is legacy
