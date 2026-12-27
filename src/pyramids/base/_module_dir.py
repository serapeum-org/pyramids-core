"""The `__dir__` of a module that forwards names through a PEP 562 `__getattr__`."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


def lazy_dir(namespace: Mapping[str, Any], names: Iterable[str]) -> list[str]:
    """List a module's own members together with the names it forwards.

    A name served by `__getattr__` is not in the module's namespace, so the default `dir()` and
    completion leave it out. A module's `__dir__` replaces that default, so it has to list the
    module's own members as well.

    Args:
        namespace: The module's `globals()`.
        names: The names its `__getattr__` forwards.

    Returns:
        list[str]: Every name, sorted and without duplicates.

    Examples:
        >>> from pyramids.base._module_dir import lazy_dir
        >>> lazy_dir({"__name__": "demo", "read": len}, {"LazyThing", "read"})
        ['LazyThing', '__name__', 'read']
    """
    return sorted({*namespace, *names})
