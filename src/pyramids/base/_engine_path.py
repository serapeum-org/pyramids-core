"""Reach an operation by its dotted path, such as `"spatial.crop"`.

A pipeline step, a stack-wide operation of a `DatasetCollection` and a container-wide operation
of a NetCDF all know the operation they run by name. The name is the path to the engine that owns
it, because `Dataset` has no methods of its own for these.

Both functions are module-level on purpose. A dask graph pickles its callable **by reference**, and
a bound engine method cannot go in its place: an engine pickles as a placeholder without methods
(`_Engine.__reduce__`), so the graph would fail on a worker under the `processes` and `distributed`
schedulers while passing under the threaded default (#1698).
"""

from __future__ import annotations

import difflib
from collections.abc import Callable
from typing import Any


def _accessors(owner: Any) -> list[str]:
    """The public accessors of an object: the properties that return an engine.

    An engine class is private, so an accessor is a public property annotated with a private class.
    Only pyramids' own count: a `FeatureCollection` inherits `loc` and `iloc` from pandas, which are
    spelled the same way.
    """
    cls = type(owner)
    return [
        name
        for name in dir(cls)
        if not name.startswith("_")
        and isinstance(member := getattr(cls, name, None), property)
        and str(getattr(member.fget, "__module__", "")).startswith("pyramids.")
        and str(
            getattr(member.fget, "__annotations__", {}).get("return", "")
        ).startswith("_")
    ]


def _no_such_operation(owner: Any, path: str, parent: str, part: str, at: Any) -> str:
    """Say which part of a path is wrong, and what there is instead."""
    accessors = _accessors(owner)
    holder = f"`{parent}`" if parent else "it"
    options = [name for name in dir(at) if not name.startswith("_")]
    close = difflib.get_close_matches(part, options, n=1)
    message = (
        f"{type(owner).__name__} has no operation {path!r}: {holder} has no {part!r}."
    )
    if close:
        message += f" Did you mean {close[0]!r}?"
    if accessors:
        message += (
            f" The accessors of {type(owner).__name__} are {', '.join(accessors)}."
        )
    return message


def resolve_operation(owner: Any, path: str) -> Callable[..., Any]:
    """Find the operation a dotted path leads to.

    Args:
        owner: The object the path starts from: a `Dataset`, a NetCDF, a `FeatureCollection`.
        path: The path, `"spatial.crop"`, or a plain method name, `"plot"`.

    Returns:
        Callable[..., Any]: The bound operation.

    Raises:
        AttributeError: The path leads nowhere. The message names the part that is wrong, the
            closest name there is, and the accessors of `owner`.
        TypeError: The path ends at something that cannot be called, such as an accessor.

    Examples:
        - A path reads like the call it stands for:
            ```python
            >>> import numpy as np
            >>> from pyramids.base._engine_path import resolve_operation
            >>> from pyramids.dataset import Dataset, GeoReference
            >>> dataset = Dataset.from_array(
            ...     np.ones((2, 3), dtype="float32"),
            ...     geo_ref=GeoReference(top_left_corner=(0, 2), cell_size=1.0, epsg=4326),
            ... )
            >>> resolve_operation(dataset, "analysis.count_domain_cells")()
            6

            ```
        - A misspelled one is explained:
            ```python
            >>> import numpy as np
            >>> from pyramids.base._engine_path import resolve_operation
            >>> from pyramids.dataset import Dataset, GeoReference
            >>> dataset = Dataset.from_array(
            ...     np.ones((2, 3), dtype="float32"),
            ...     geo_ref=GeoReference(top_left_corner=(0, 2), cell_size=1.0, epsg=4326),
            ... )
            >>> try:
            ...     resolve_operation(dataset, "spatial.corp")
            ... except AttributeError as error:
            ...     print(str(error).split(" The accessors")[0])
            Dataset has no operation 'spatial.corp': `spatial` has no 'corp'. Did you mean 'crop'?

            ```
    """
    reached: Any = owner
    parent = ""
    for part in path.split("."):
        try:
            found = getattr(reached, part)
        except AttributeError:
            if hasattr(type(reached), part):
                # The name exists, and the code behind it failed. That is the error to see.
                raise
            raise AttributeError(
                _no_such_operation(owner, path, parent, part, reached)
            ) from None
        reached, parent = found, f"{parent}.{part}" if parent else part
    if not callable(reached):
        raise TypeError(
            f"{path!r} of {type(owner).__name__} is not an operation: it is a "
            f"{type(reached).__name__}, which cannot be called."
        )
    operation: Callable[..., Any] = reached
    return operation


def call_operation(owner: Any, path: str, /, *args: Any, **kwargs: Any) -> Any:
    """Find the operation a dotted path leads to, and call it.

    This is the form to put in a dask graph. `owner` and `path` are positional only, so an
    operation may have an option of either name, as `crop(path=...)` does.

    Args:
        owner: The object the path starts from.
        path: The path, as :func:`resolve_operation` reads it.
        *args: Positional arguments of the operation.
        **kwargs: Keyword arguments of the operation.

    Returns:
        Any: What the operation returns.

    Raises:
        AttributeError: The path leads nowhere.
        TypeError: The path ends at something that cannot be called.

    Examples:
        - The arguments go to the operation:
            ```python
            >>> import numpy as np
            >>> from pyramids.base._engine_path import call_operation
            >>> from pyramids.dataset import Dataset, GeoReference
            >>> dataset = Dataset.from_array(
            ...     np.ones((2, 3), dtype="float32"),
            ...     geo_ref=GeoReference(top_left_corner=(0, 2), cell_size=1.0, epsg=4326),
            ... )
            >>> call_operation(dataset, "io.read_array", band=0).shape
            (2, 3)

            ```

    See Also:
        resolve_operation: The lookup alone.
    """
    return resolve_operation(owner, path)(*args, **kwargs)
