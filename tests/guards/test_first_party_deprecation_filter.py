r"""Guard: the config filter that fails the suite on a deprecation pyramids raises at itself.

`pyproject.toml` declares `filterwarnings = ['error::DeprecationWarning:pyramids\..*']` — that one
entry and no other, which `TestNothingWeakensItInConfig` below pins — so a
`DeprecationWarning` attributed to a module inside `pyramids` is an error. That catches the library
calling its own deprecated members, which downstream reads as
`site-packages/pyramids/...: DeprecationWarning` that no consumer can act on (#1698).

The filter's failure mode is **silence**: narrow the module pattern and it simply stops matching,
every test still passes, and the guard is gone without a trace. Two things can cause that, and
these tests pin both:

* the module pattern being narrowed to one subtree, so leaks elsewhere stop being caught;
* a second, broader entry being appended, which would disable it for the whole suite.

The module field is matched with `re.match`, so it is a *prefix* test -- `pyramids` and
`pyramids\..*` behave identically, and both catch a leak from any submodule (verified by running
a known leak under each). What does not work is scoping it to a subtree such as
`pyramids\.dataset\.engines\.spatial`, which silently stops matching everything else.

The filter's *behaviour* needs no test here — it is in force while this suite runs, so the
hundreds of tests that call deprecated members on purpose, and the five that carry
`@pytest.mark.filterwarnings("default::DeprecationWarning")` because they legitimately drive
pyramids into its own deprecation, are its continuous proof. If config filters stopped applying,
or marks stopped overriding them, those modules would fail immediately.

What these checks do NOT cover, since they read configuration rather than run it:

* `-o filterwarnings=` would turn the rule off for a run with every assertion here still passing.
  The two `src` doctest sweeps (the `static` CI job and the `doctest` pre-commit hook) carried
  that override until #1757 migrated the shipped examples and removed it, so those sweeps now
  inherit the rule and a docstring example reaching for a deprecated member fails them.
* no test module carries a blanket `@pytest.mark.filterwarnings("ignore::DeprecationWarning")`
  any more, so that hole is closed. This bullet used to name three; 0.90.0 deleted two of them
  with the members they tested -- `tests/dataset/spatial/test_warped_view.py` and
  `tests/dataset/io/test_create_empty.py` (#1645) -- and the surviving half of the latter,
  `tests/dataset/io/test_empty_like.py`, needs no ignore because nothing it calls warns. The
  third, `tests/netcdf/samples/test_inherited_constructors.py`, never carried one: it is marked
  `pytestmark = pytest.mark.core` and nothing else, on this branch and on `main` alike, so that
  entry was wrong when it was written.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"
# Modules that have actually produced a first-party leak, from #1698's migration and from this
# branch's own findings: the facades, the processing runner, and the analysis engine.
_LEAK_MODULES = (
    "pyramids.dataset.dataset",
    "pyramids.netcdf.netcdf",
    "pyramids.dataset.engines.analysis",
    "pyramids.processing.runner",
)


def _filters() -> list[str]:
    """The `filterwarnings` entries declared in `pyproject.toml`.

    Returns:
        list[str]: The raw filter strings, in declaration order.
    """
    config = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    return config["tool"]["pytest"]["ini_options"]["filterwarnings"]


def _module_pattern(entry: str) -> str:
    """The module field of a `filterwarnings` entry.

    Args:
        entry: An `action:message:category:module:lineno` filter string.

    Returns:
        str: The module field, or `""` when the entry omits it.
    """
    parts = entry.split(":")
    return parts[3] if len(parts) > 3 else ""


class TestTheFirstPartyFilterIsDeclaredAndMatchesSubmodules:
    """The error entry must match anything inside the package, not just `pyramids`."""

    def test_an_error_entry_targets_the_package(self):
        """`pyproject.toml` declares exactly one `error::DeprecationWarning` entry for pyramids."""
        entries = [
            entry
            for entry in _filters()
            if entry.startswith("error::DeprecationWarning:pyramids")
        ]
        assert len(entries) == 1, (
            f"expected one error::DeprecationWarning entry scoped to pyramids, got {entries}"
        )

    def test_its_module_pattern_covers_the_whole_package(self):
        """The pattern must match every module that has actually leaked, not one subtree.

        Test scenario:
            Scoping the module field to a subtree — `pyramids.dataset.engines.spatial`, say —
            still looks like a working filter and still errors on that one subtree, while every
            other leak site stops being checked. Each module below has produced a real
            first-party leak, so the pattern has to reach all of them.
        """
        entry = next(
            e for e in _filters() if e.startswith("error::DeprecationWarning:pyramids")
        )
        pattern = re.compile(_module_pattern(entry))
        missed = [module for module in _LEAK_MODULES if not pattern.match(module)]
        assert not missed, (
            f"the module pattern {_module_pattern(entry)!r} no longer matches {missed}, "
            "so leaks from those modules would stop being caught"
        )


class TestNothingWeakensItInConfig:
    """A second, broader entry would silently undo the first."""

    def test_it_is_the_only_deprecation_entry(self):
        """`filterwarnings` holds exactly the one pyramids error entry.

        Test scenario:
            Later entries win, so adding e.g. `default::DeprecationWarning` after it would
            disable the guard for the whole suite while leaving the error entry visibly in
            place. Per-test opt-outs belong on the test, as a `filterwarnings` mark, where they
            are scoped and reviewable -- not here.
        """
        entries = _filters()
        assert entries == [r"error::DeprecationWarning:pyramids\..*"], (
            f"expected exactly the one pyramids error entry, got {entries}. A per-test opt-out "
            "belongs on the test as a filterwarnings mark, not in the global list."
        )
