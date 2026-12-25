"""A reusable conformance kit for `pyramids.mesh_drivers` plugins (#2017).

A distribution that registers an unstructured-mesh driver runs these checks against its driver in
its own test suite -- under any runner, since the kit raises plain `AssertionError`. It verifies
the same contract `pyramids.netcdf.ugrid._drivers` enforces at discovery (so a driver that conforms
here is never silently skipped at runtime), plus the behavioural promise static validation cannot
see: `can_open` is callable, returns a `bool`, and never raises on a hostile input.

The mesh hook is the one driver hook that keeps **instances** rather than classes, so this kit checks
a constructed driver. Pass the class, which is constructed as discovery would, or an instance. Unlike
the raster and vector kits it does not require a `read` method: a driver that only supplies data for
an existing mesh declares `needs_mesh` and has `read_data` instead.

Usage in a plugin's tests::

    from pyramids.netcdf.ugrid.mesh_driver_conformance import assert_mesh_driver_conforms
    from my_plugin import FvcomMeshDriver

    def test_driver_conforms():
        assert_mesh_driver_conforms(FvcomMeshDriver())
"""

from __future__ import annotations

from typing import Any

from pyramids.base._driver_discovery import check_driver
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
    problems: list[str] = []
    built = driver
    if isinstance(driver, type):
        try:
            built = driver()
        except Exception as error:  # noqa: BLE001 - a plugin may fail in any way at all
            problems.append(f"cannot be constructed with no arguments: {error!r}")
    if not problems:
        problems = check_driver(built, validate=_validate, construct=False)
    return problems


def assert_mesh_driver_conforms(driver: Any) -> None:
    """Raise `AssertionError` when a mesh driver violates the contract.

    Args:
        driver: The driver to check (the class or an already-constructed instance).

    Raises:
        AssertionError: The driver departs from the contract; the message lists every problem.
    """
    problems = check_mesh_driver(driver)
    if problems:
        raise AssertionError(
            "mesh driver does not conform to pyramids.mesh_drivers:\n- "
            + "\n- ".join(problems)
        )
