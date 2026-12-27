"""Conformance kit for `pyramids.mesh_drivers` plugins.

A distribution that registers an unstructured-mesh driver runs these checks against its driver in
its own test suite, under any runner, since the kit raises plain `AssertionError`. It checks the
contract `pyramids.netcdf.ugrid._drivers` enforces at discovery, and one thing discovery does not
check: that `can_open` returns a `bool` and never raises.

Discovery constructs the driver class with no arguments and keeps the instance. Pass the class, so
that the kit checks this step too; an instance is also accepted. A `read` method is required only of
a driver that declares `read_mesh`. One that declares `needs_mesh`, because it only supplies data
for an existing mesh, needs `read_data` instead.

A driver that conforms can still be skipped on a user's machine: without a warning when its `extra`
is not installed, and with one when another driver already has its name.

Usage in a plugin's tests:

```python
from pyramids.netcdf.ugrid.mesh_driver_conformance import assert_mesh_driver_conforms
from my_plugin import FvcomMeshDriver

def test_driver_conforms():
    assert_mesh_driver_conforms(FvcomMeshDriver)
```
"""

from __future__ import annotations

from typing import Any

from pyramids.base._driver_discovery import check_driver
from pyramids.netcdf.ugrid._drivers import _validate

__all__ = ["check_mesh_driver", "assert_mesh_driver_conforms"]


def check_mesh_driver(driver: Any) -> list[str]:
    """Return every way a mesh driver departs from the contract.

    Args:
        driver: The driver class, or an instance of it. Only the class shows whether discovery can
            construct the driver.

    Returns:
        A list of human-readable problems; empty when the driver conforms. The problem discovery
        would skip the driver for comes first, when there is one.

    Examples:
        - A driver that supplies data for an existing mesh needs `read_data`, not `read`:
            ```python
            >>> from pyramids.netcdf.ugrid.mesh_driver_conformance import check_mesh_driver
            >>> class SmsData:
            ...     name, long_name, api_version = "sms-dat", "SMS data", 1
            ...     suffixes, capabilities = (".dat",), frozenset({"needs_mesh"})
            ...     def can_open(self, path): return str(path).endswith(".dat")
            ...     def mesh_names(self, path): return []
            ...     def read_data(self, path, dataset, *, lazy=True): return {}
            >>> check_mesh_driver(SmsData)
            []

            ```
        - One that declares `read_mesh` must have `read`:
            ```python
            >>> from pyramids.netcdf.ugrid.mesh_driver_conformance import check_mesh_driver
            >>> class Mesh2dm:
            ...     name, long_name, api_version = "2dm", "SMS mesh", 1
            ...     suffixes, capabilities = (".2dm",), frozenset({"read_mesh"})
            ...     def can_open(self, path): return str(path).endswith(".2dm")
            ...     def mesh_names(self, path): return ["mesh2d"]
            >>> check_mesh_driver(Mesh2dm)
            ["does not implement ['read'], which its capabilities ['read_mesh'] promise"]

            ```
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
