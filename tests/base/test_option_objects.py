"""`resolve_options` takes a group of options as separate keywords or as one object, not both."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from pyramids.base._option_objects import resolve_options

pytestmark = pytest.mark.core


@dataclass(frozen=True)
class _Group:
    """A group with one default of each kind that matters to the comparison."""

    box: object = None
    name: str = "data"
    roles: tuple[str, ...] = ("data",)
    flag: bool = False


def test_separate_keywords_build_the_group():
    """Without an object, the keywords become one."""
    built = resolve_options(None, _Group, "group", box=(0, 1), flag=True)
    assert built == _Group(box=(0, 1), flag=True)


def test_nothing_given_is_the_default_group():
    """The all-defaults call gives the all-defaults object."""
    defaults = {"box": None, "name": "data", "roles": ("data",), "flag": False}
    assert resolve_options(None, _Group, "group", **defaults) == _Group()


def test_the_object_is_returned_as_it_is():
    """Keywords left at their defaults do not get in the way of the object."""
    given = _Group(name="other")
    defaults = {"box": None, "name": "data", "roles": ("data",), "flag": False}
    assert resolve_options(given, _Group, "group", **defaults) is given


@pytest.mark.parametrize(
    "separate",
    [{"box": np.zeros(4)}, {"name": "b"}, {"roles": ["thumbnail"]}, {"flag": True}],
    ids=lambda separate: next(iter(separate)),
)
def test_both_forms_are_refused(separate):
    """Neither form wins silently, and the message names the keyword at fault."""
    name = next(iter(separate))
    given = _Group()
    with pytest.raises(ValueError, match=f"group= or .* not both; got {name}="):
        resolve_options(given, _Group, "group", **separate)
