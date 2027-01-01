"""Guard: an argument that means the same in many methods has the same default in all of them.

`skipna` skips the gaps, and `decimals` is the number of decimals to round to. A changed default changes
the answer of every call that leaves the argument out, and the other tests pass the argument.
"""

import importlib
import inspect
import pkgutil
from collections.abc import Callable, Iterator

import pytest

import pyramids

pytestmark = pytest.mark.core

DEFAULTS = {"skipna": True, "decimals": 0}
# `polygonize(decimals=None)` rounds only when it is asked to.
EXCEPT = {"polygonize"}


def _public_methods() -> Iterator[tuple[str, Callable]]:
    """Every public method of the package with its full name, without the vendored packages."""
    for info in pkgutil.walk_packages(pyramids.__path__, "pyramids."):
        if "_vendor" in info.name or info.name.endswith("__main__"):
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError:
            # The module needs an optional package that this environment does not have.
            continue
        for cls in vars(module).values():
            if inspect.isclass(cls) and cls.__module__ == info.name:
                for name, member in vars(cls).items():
                    if inspect.isfunction(member) and not name.startswith("_"):
                        yield f"{info.name}.{cls.__name__}.{name}", member


def test_the_shared_arguments_keep_their_default():
    """`skipna` is on and `decimals` is 0 in every public method that offers them."""
    offered = {
        f"{name}({argument})": parameter.default
        for name, method in _public_methods()
        for argument, parameter in inspect.signature(method).parameters.items()
        if argument in DEFAULTS
        and parameter.default is not inspect.Parameter.empty
        and method.__name__ not in EXCEPT
    }
    other = {
        name: default
        for name, default in offered.items()
        if default is not DEFAULTS[name.rsplit("(", 1)[1][:-1]]
    }
    assert len(offered) > 20, f"only {len(offered)} methods found: {sorted(offered)}"
    assert not other, f"another default than everywhere else: {other}"
