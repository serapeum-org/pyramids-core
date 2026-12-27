"""Conformance kit for `pyramids.sampling_drivers` plugins.

A distribution that registers a sampling driver runs these checks against its driver class in its
own test suite, under any runner, since the kit raises plain `AssertionError`. It checks the contract
`pyramids.feature._sampling_drivers` enforces at discovery, and what discovery does not check: that
`can_open` returns a `bool` and never raises, and that the class builds with no arguments into an
object with a callable `read`.

A driver that conforms can still be skipped on a user's machine: without a warning when its `extra`
is not installed, and with one when another driver already has its name.

Usage in a plugin's tests:

```python
from pyramids.feature.sampling_driver_conformance import assert_sampling_driver_conforms
from my_plugin import Delft3DSamplingDriver

def test_driver_conforms():
    assert_sampling_driver_conforms(Delft3DSamplingDriver)
```
"""

from __future__ import annotations

from typing import Any

from pyramids.base._driver_discovery import assert_driver_conforms, check_driver
from pyramids.feature._sampling_drivers import _validate

__all__ = ["check_sampling_driver", "assert_sampling_driver_conforms"]


def check_sampling_driver(driver: Any) -> list[str]:
    """Return every way a sampling driver class departs from the contract.

    Args:
        driver: The driver class to check (the class itself, not an instance).

    Returns:
        A list of human-readable problems; empty when the driver conforms. The problem discovery
        would skip the driver for comes first, when there is one.

    Examples:
        - A well-formed sampling driver class has no problems:
            ```python
            >>> from pyramids.feature.sampling_driver_conformance import check_sampling_driver
            >>> class Stub:
            ...     name, long_name, api_version = "delft3d", "Delft3D-FM", 1
            ...     suffixes, schemes = (".nc",), ()
            ...     capabilities, extra = frozenset({"read"}), None
            ...     @classmethod
            ...     def can_open(cls, source): return str(source).endswith(".nc")
            ...     def read(self, source, **kw): ...
            >>> check_sampling_driver(Stub)
            []

            ```
    """
    return check_driver(driver, validate=_validate)


def assert_sampling_driver_conforms(driver: Any) -> None:
    """Raise `AssertionError` when a sampling driver class violates the contract.

    Args:
        driver: The driver class to check.

    Raises:
        AssertionError: The driver departs from the contract; the message lists every problem.
    """
    assert_driver_conforms(driver, validate=_validate, kind="sampling")
