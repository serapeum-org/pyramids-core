"""One way to rename a method's argument without breaking the calls that use the old name."""

from __future__ import annotations

import functools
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
