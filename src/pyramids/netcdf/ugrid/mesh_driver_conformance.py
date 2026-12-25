"""A reusable conformance kit for `pyramids.mesh_drivers` plugins (#2017).

A distribution that registers an unstructured-mesh driver runs these checks against its driver in
its own test suite -- under any runner, since the kit raises plain `AssertionError`. It verifies
the same contract `pyramids.netcdf.ugrid._drivers` enforces at discovery (so a driver that conforms
here is never silently skipped at runtime), plus the behavioural promise static validation cannot
see: `can_open` is callable, returns a `bool`, and never raises on a hostile input.

The mesh hook is the one seam that **caches instances** -- it constructs each registered driver at
discovery (`construct=True`) and keeps the instance. So this kit validates the driver the same way,
with `construct=False`: it does not probe the no-arg `read()` the class-caching raster/vector kits
require, because a mesh driver exposes `read_mesh` / `read_data` (per its declared capabilities),
not a single `read`. Pass either the driver class or an already-built instance -- the shared
validator reads the contract attributes and methods the same way on either.

Usage in a plugin's tests::

    from pyramids.netcdf.ugrid.mesh_driver_conformance import assert_mesh_driver_conforms
    from my_plugin import FvcomMeshDriver

    def test_driver_conforms():
        assert_mesh_driver_conforms(FvcomMeshDriver())
"""

from __future__ import annotations

from typing import Any

from pyramids.base._driver_discovery import assert_driver_conforms, check_driver
from pyramids.netcdf.ugrid._drivers import _validate

__all__ = ["check_mesh_driver", "assert_mesh_driver_conforms"]


def check_mesh_driver(driver: Any) -> list[str]:
    """Return every way a mesh driver departs from the contract.

    Args:
        driver: The driver to check -- the class, or an already-constructed instance (the mesh hook
            caches instances, so either is accepted).

    Returns:
        A list of human-readable problems; empty when the driver conforms. The first entry, if any,
        is the static-claims problem discovery itself would reject on.
    """
    return check_driver(driver, validate=_validate, construct=False)


def assert_mesh_driver_conforms(driver: Any) -> None:
    """Raise `AssertionError` when a mesh driver violates the contract.

    Args:
        driver: The driver to check (the class or an already-constructed instance).

    Raises:
        AssertionError: The driver departs from the contract; the message lists every problem.
    """
    assert_driver_conforms(driver, validate=_validate, kind="mesh", construct=False)
