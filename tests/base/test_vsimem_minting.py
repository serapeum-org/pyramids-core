"""The hand-minted `/vsimem` sites now register for the exit sweep (#2016).

`mint_vsimem` mints a path and tracks it for the exit sweep in one call; three sites bypassed it and
minted by hand, so what they minted was never registered and could leak for the life of the process.
These pin that the two reachable minters now go through it.
"""

from __future__ import annotations

import pyramids.base._artifacts as artifacts
from pyramids.base._io import new_vsimem_path
from pyramids.feature._ogr import _new_vsimem_path


class TestVsimemPathsAreRegistered:
    """A path these mint is in the sweep registry, and `unregister_vsimem` removes it."""

    def test_io_new_vsimem_path_is_registered(self):
        path = new_vsimem_path(".tif")
        try:
            assert path.startswith("/vsimem/") and path.endswith(".tif"), path
            assert path in artifacts._VSIMEM_PATHS, (
                f"{path} was not registered for the sweep"
            )
        finally:
            artifacts.unregister_vsimem(path)
        assert path not in artifacts._VSIMEM_PATHS, "unregister did not remove it"

    def test_ogr_new_vsimem_path_is_registered(self):
        path = _new_vsimem_path()
        try:
            assert path.endswith(".geojson"), path
            assert path in artifacts._VSIMEM_PATHS, (
                f"{path} was not registered for the sweep"
            )
        finally:
            artifacts.unregister_vsimem(path)
