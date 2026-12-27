"""Conformance kit for `pyramids.gdal_plugin_path` registrations.

This seam registers a directory of compiled GDAL drivers, not an object. When pyramids cannot
resolve a registration it skips it without a warning, so a companion distribution runs this kit to
find out. The kit resolves the entry-point value the way pyramids does: it locates the named module
without importing it, although Python does import the parent packages of a dotted name.

Usage in a companion's tests:

```python
from pyramids.base.gdal_plugin_conformance import assert_gdal_plugin_path_conforms

def test_registration_resolves():
    assert_gdal_plugin_path_conforms("pyramids_parquet")
```
"""

from __future__ import annotations

from typing import Any

from pyramids.base._driver_discovery import PLUGIN_CONTRACTS
from pyramids.base._gdal_plugins import (
    DEFAULT_PLUGIN_SUBDIR,
    _contained,
    _entry_point_dir,
    _module_dir,
)

__all__ = ["assert_gdal_plugin_path_conforms", "check_gdal_plugin_path"]


def check_gdal_plugin_path(value: Any) -> list[str]:
    """Return why an entry-point value does not resolve to a plugin directory.

    Args:
        value: The entry-point value, `<module>` or `<module>:<relative-subdir>`.

    Returns:
        A list with the one problem found; empty when the value resolves to a directory.

    Examples:
        - A module that is not installed:
            ```python
            >>> from pyramids.base.gdal_plugin_conformance import check_gdal_plugin_path
            >>> check_gdal_plugin_path("no_such_companion_xyz")
            ["module 'no_such_companion_xyz' cannot be located"]

            ```
        - A subdirectory that leaves its own package is refused:
            ```python
            >>> from pyramids.base.gdal_plugin_conformance import check_gdal_plugin_path
            >>> check_gdal_plugin_path("json:../../etc")
            ["subdirectory '../../etc' is not inside the package"]

            ```
    """
    problems: list[str] = []
    if not isinstance(value, str):
        problems.append(f"the entry-point value must be a string, got {value!r}")
    elif _entry_point_dir(value) is None:
        module_name, _, subdir = value.partition(":")
        module_name = module_name.strip()
        subdir = subdir.strip() or DEFAULT_PLUGIN_SUBDIR
        base = _module_dir(module_name) if module_name else None
        if base is None:
            problems.append(f"module {module_name!r} cannot be located")
        elif _contained(base, subdir) is None:
            problems.append(f"subdirectory {subdir!r} is not inside the package")
        else:
            problems.append(f"the package has no {subdir!r} directory")
    return problems


def assert_gdal_plugin_path_conforms(value: Any) -> None:
    """Raise when an entry-point value does not resolve to a plugin directory.

    Args:
        value: The entry-point value, `<module>` or `<module>:<relative-subdir>`.

    Raises:
        AssertionError: The value does not resolve; the message says why.
    """
    problems = check_gdal_plugin_path(value)
    if problems:
        group = PLUGIN_CONTRACTS["gdal_plugin_path"].group
        raise AssertionError(
            f"registration does not conform to {group}:\n- " + "\n- ".join(problems)
        )
