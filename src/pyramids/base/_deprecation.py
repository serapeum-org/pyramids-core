"""Rename a method's argument or a module's attribute without breaking code that uses the old name."""

from __future__ import annotations

import functools
import sys
import warnings
from collections.abc import Callable
from typing import Any, TypeVar, cast

_Method = TypeVar("_Method", bound=Callable[..., Any])


def renamed_arguments(removed_in: str, **renames: str) -> Callable[[_Method], _Method]:
    """Decorate a method so a call using an argument's old name still works, with a warning.

    The method declares only the new names, so its signature stays the one to read and copy. Only
    keyword use needs translating: a positional argument never named itself.

    Args:
        removed_in: The version that drops the old names, for the message.
        **renames: Each old name, mapped to the new one.

    Returns:
        Callable: The method decorator.

    Examples:
        >>> import warnings
        >>> from pyramids.base._deprecation import renamed_arguments
        >>> class Scale:
        ...     @renamed_arguments("1.0.0", by="factor")
        ...     def apply(self, factor):
        ...         return factor * 2
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     Scale().apply(by=3)
        6
        >>> str(caught[0].message)
        '`apply(by=...)` is deprecated and will be removed in 1.0.0; use `factor=`.'
    """

    def decorator(method: _Method) -> _Method:
        @functools.wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            for old, new in renames.items():
                if old not in kwargs:
                    continue
                if new in kwargs:
                    raise TypeError(
                        f"{method.__name__}() got both `{new}` and its old name `{old}`."
                    )
                warnings.warn(
                    f"`{method.__name__}({old}=...)` is deprecated and will be removed in "
                    f"{removed_in}; use `{new}=`.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                kwargs[new] = kwargs.pop(old)
            return method(self, *args, **kwargs)

        return cast(_Method, wrapper)

    return decorator


def renamed_module_attributes(
    module: str,
    removed_in: str,
    fallback: Callable[[str], Any] | None = None,
    **renames: str,
) -> Callable[[str], Any]:
    """Build a module `__getattr__` that serves renamed attributes, with a warning.

    Assign the result to the module's `__getattr__`. Do not call it from another `__getattr__`: the
    warning blames the line that calls this function, so the wrapper would be blamed instead of the
    line that used the old name. The test suite relies on that line, because it turns a
    `DeprecationWarning` blamed on pyramids' own code into an error.

    Args:
        module: The module's `__name__`.
        removed_in: The version that drops the old names, for the message.
        fallback: Resolves any other name the module forwards. It must raise `AttributeError` for a
            name it does not know.
        **renames: Each old name, mapped to the new one. Give the new name's dotted path when users
            should import it from somewhere else. Its last part must be an attribute of `module`.

    Returns:
        Callable: The function to assign to `__getattr__`.

    Examples:
        >>> import sys, types, warnings
        >>> from pyramids.base._deprecation import renamed_module_attributes
        >>> demo = types.ModuleType("demo")
        >>> demo.New = int
        >>> demo.__getattr__ = renamed_module_attributes("demo", "1.0.0", Old="New")
        >>> sys.modules["demo"] = demo
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     demo.Old("3")
        3
        >>> print(caught[0].message)
        demo.Old is renamed to New; import New instead. Old will be removed in 1.0.0 (see the migration guide).
        >>> del sys.modules["demo"]
    """

    def __getattr__(name: str) -> Any:
        new = renames.get(name)
        if new is None:
            if fallback is not None:
                return fallback(name)
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        warnings.warn(
            f"{module}.{name} is renamed to {new}; import {new} instead. {name} will be removed in "
            f"{removed_in} (see the migration guide).",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(sys.modules[module], new.rpartition(".")[2])

    return __getattr__
