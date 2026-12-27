"""Conformance kits for `pyramids.compute_backend` and `pyramids.gpu_backend` plugins.

A distribution that registers a backend runs these checks in its own test suite, under any runner,
since the kit raises plain `AssertionError`. Each check applies the rules core applies when it loads
a backend and first uses it: a class or a factory function is called, the result must have every
member of the seam's protocol, and its `api_version` must be at least the one recorded in the seam's
`PluginContract`. The GPU check also calls `is_available()`, which must not raise.

The optional operations (`focal_gpu` for a GPU backend, the raster operations for a compute backend)
are not required. Core looks each one up when it is needed, so a backend without them still
conforms.

Usage in a plugin's tests:

```python
from pyramids.base.backend_conformance import assert_gpu_backend_conforms
from my_plugin import CudaBackend

def test_backend_conforms():
    assert_gpu_backend_conforms(CudaBackend)
```
"""

from __future__ import annotations

import inspect
from typing import Any

from pyramids.base._compute_backend import ComputeBackend, protocol_members
from pyramids.base._driver_discovery import PLUGIN_CONTRACTS, PluginContract
from pyramids.base._gpu_backend import GpuBackend

__all__ = [
    "assert_compute_backend_conforms",
    "assert_gpu_backend_conforms",
    "check_compute_backend",
    "check_gpu_backend",
]


def _build(backend: Any) -> tuple[Any, list[str]]:
    """Resolve what an entry point loads to the backend object, as discovery does.

    Args:
        backend: The backend, its class, or a factory function returning it.

    Returns:
        The backend object and the problems found while building it.
    """
    problems: list[str] = []
    built = backend
    if isinstance(backend, type) or inspect.isroutine(backend):
        try:
            built = backend()
        except Exception as error:  # noqa: BLE001 - a plugin may fail in any way at all
            problems.append(f"cannot be constructed with no arguments: {error!r}")
    return built, problems


def _check_handshake(
    backend: Any, contract: PluginContract, protocol: type
) -> list[str]:
    """Check a built backend against its protocol and the recorded version policy.

    Args:
        backend: The backend object.
        contract: The seam's descriptor.
        protocol: The protocol the backend must implement.

    Returns:
        One message per problem; empty when the backend conforms.
    """
    problems: list[str] = []
    missing = sorted(
        name for name in protocol_members(protocol) if not hasattr(backend, name)
    )
    if missing:
        problems.append(
            f"does not implement {protocol.__name__} (missing: {', '.join(missing)})"
        )
    declared = getattr(backend, "api_version", None)
    needed = contract.required_api_version
    # `bool` subclasses `int`; core rejects `api_version = True` too.
    if not isinstance(declared, int) or isinstance(declared, bool) or declared < needed:
        problems.append(f"declares api_version {declared!r}; core needs >= {needed}")
    return problems


def _raise_on(problems: list[str], contract: PluginContract) -> None:
    """Raise `AssertionError` listing every problem, or do nothing when there are none."""
    if problems:
        raise AssertionError(
            f"backend does not conform to {contract.group}:\n- " + "\n- ".join(problems)
        )


def check_compute_backend(backend: Any) -> list[str]:
    """Return every way a compute backend departs from the contract.

    Args:
        backend: What the entry point loads: the backend, its class, or a factory function.

    Returns:
        One message per problem; empty when the backend conforms.

    Examples:
        - An object that implements nothing is reported on both counts:
            ```python
            >>> from pyramids.base.backend_conformance import check_compute_backend
            >>> problems = check_compute_backend(object())
            >>> len(problems)
            2
            >>> problems[1]
            'declares api_version None; core needs >= 2'

            ```
    """
    built, problems = _build(backend)
    if not problems:
        problems = _check_handshake(
            built, PLUGIN_CONTRACTS["compute_backend"], ComputeBackend
        )
    return problems


def assert_compute_backend_conforms(backend: Any) -> None:
    """Raise when a compute backend departs from the contract.

    Args:
        backend: What the entry point loads: the backend, its class, or a factory function.

    Raises:
        AssertionError: The backend does not conform; the message lists every problem.
    """
    _raise_on(check_compute_backend(backend), PLUGIN_CONTRACTS["compute_backend"])


def check_gpu_backend(backend: Any) -> list[str]:
    """Return every way a GPU backend departs from the contract.

    Args:
        backend: What the entry point loads: the backend, its class, or a factory function.

    Returns:
        One message per problem; empty when the backend conforms. A backend that reports no usable
        GPU still conforms, so the check runs on a machine without one.

    Examples:
        - A backend with a version and an availability probe conforms:
            ```python
            >>> from pyramids.base.backend_conformance import check_gpu_backend
            >>> class Backend:
            ...     api_version = 1
            ...     def is_available(self): return False
            >>> check_gpu_backend(Backend)
            []

            ```
        - One whose probe raises would never be used, so it is reported:
            ```python
            >>> from pyramids.base.backend_conformance import check_gpu_backend
            >>> class Broken:
            ...     api_version = 1
            ...     def is_available(self): raise OSError("no driver")
            >>> check_gpu_backend(Broken)
            ["is_available() raised OSError('no driver')"]

            ```
    """
    built, problems = _build(backend)
    if not problems:
        problems = _check_handshake(built, PLUGIN_CONTRACTS["gpu_backend"], GpuBackend)
    if not problems:
        try:
            built.is_available()
        except Exception as error:  # noqa: BLE001 - the probe may fail on a broken GPU runtime
            problems.append(f"is_available() raised {error!r}")
    return problems


def assert_gpu_backend_conforms(backend: Any) -> None:
    """Raise when a GPU backend departs from the contract.

    Args:
        backend: What the entry point loads: the backend, its class, or a factory function.

    Raises:
        AssertionError: The backend does not conform; the message lists every problem.
    """
    _raise_on(check_gpu_backend(backend), PLUGIN_CONTRACTS["gpu_backend"])
