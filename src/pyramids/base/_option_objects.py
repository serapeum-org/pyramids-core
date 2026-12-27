"""Accept a group of related options as separate keywords or as one object.

Several public functions take the same keywords in the same combination. Each such
group has a frozen dataclass, and the functions accept the object next to the
separate keywords. :func:`resolve_options` turns either form into the object, so the
code behind a function only ever sees that.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, TypeVar

_Group = TypeVar("_Group")


def resolve_options(
    given: _Group | None,
    group: type[_Group],
    keyword: str,
    *,
    prefix: str = "",
    **separate: Any,
) -> _Group:
    """Return the options of one group, whichever way the caller passed them.

    A separate keyword counts as passed when it differs from the default of its field,
    because that is all a function with ordinary defaults can tell. Passing a default
    explicitly next to the object is therefore allowed, and changes nothing.

    Args:
        given: The object, or `None` when the caller passed none.
        group: The dataclass of the group. Every field that `separate` names needs a
            default.
        keyword: The name of the parameter that takes the object, for the message.
        prefix: Prefix that separate keywords may have and the fields do not, such as
            `"asset_"` for a keyword `asset_key` and a field `key`.
        **separate: The separate keywords and their values.

    Returns:
        `given` itself, or an object built from the separate keywords.

    Raises:
        ValueError: Both forms were used.

    Examples:
        - Build the object from separate keywords, or pass one through:
            ```python
            >>> from dataclasses import dataclass
            >>> from pyramids.base._option_objects import resolve_options
            >>> @dataclass(frozen=True)
            ... class Page:
            ...     limit: int | None = None
            >>> resolve_options(None, Page, "page", limit=10)
            Page(limit=10)
            >>> resolve_options(Page(5), Page, "page", limit=None)
            Page(limit=5)

            ```
        - Using both forms is refused:
            ```python
            >>> resolve_options(Page(5), Page, "page", limit=10)
            Traceback (most recent call last):
                ...
            ValueError: pass page= or the separate keywords, not both; got limit= as well.

            ```
    """
    values = {name.removeprefix(prefix): value for name, value in separate.items()}
    if given is None:
        resolved = group(**values)
    else:
        defaults = {field.name: field.default for field in fields(group)}  # type: ignore[arg-type]
        passed = [
            f"{name}="
            for name, value in separate.items()
            if not _is_default(value, defaults[name.removeprefix(prefix)])
        ]
        if passed:
            raise ValueError(
                f"pass {keyword}= or the separate keywords, not both; got "
                f"{', '.join(passed)} as well."
            )
        resolved = given
    return resolved


def _is_default(value: Any, default: Any) -> bool:
    """Whether a keyword was left at its default.

    A `None` default is compared by identity only, because the value can be an array,
    whose `==` gives an array instead of an answer.
    """
    return value is default or (default is not None and bool(value == default))
