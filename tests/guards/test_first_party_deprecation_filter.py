r"""Unit tests for the first-party deprecation filter installed in ``tests/conftest.py``.

The filter turns a ``DeprecationWarning`` attributed to a module inside ``pyramids`` into an
error, so that a flat-facade call left in the library's own ``src/`` fails here rather than
surfacing in a consumer's suite as ``site-packages/pyramids/...`` that nobody downstream can
act on (#1698).

Its failure mode is **silence**: if the module pattern stops matching, the filter simply never
fires, every test still passes, and the guard is gone without a trace. These tests pin the two
properties that make it work, and the pytest limitation that forces its shape — so that
"simplifying" it into a ``filterwarnings`` ini entry fails loudly instead of quietly doing
nothing.
"""

from __future__ import annotations

import re
import sys
import textwrap
import tomllib
import warnings
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_FILTER_MODULE = r"libunderfilter\..*"


def _build_package(tmp_path: Path) -> None:
    """Write a two-module package: a facade that warns, and an internal caller of it.

    The facade warns with ``stacklevel=2`` exactly as pyramids' deprecated members do, so the
    warning is attributed to whoever called it rather than to the facade itself. That is the
    property the filter keys on.

    Args:
        tmp_path: pytest temp dir; becomes the package's parent on ``sys.path``.
    """
    package = tmp_path / "libunderfilter"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "facade.py").write_text(
        textwrap.dedent(
            """
            import warnings


            def flat():
                warnings.warn("flat is deprecated", DeprecationWarning, stacklevel=2)
            """
        ),
        encoding="utf-8",
    )
    (package / "internal.py").write_text(
        textwrap.dedent(
            """
            from libunderfilter.facade import flat


            def leak():
                flat()
            """
        ),
        encoding="utf-8",
    )


@pytest.fixture
def package(tmp_path, monkeypatch):
    """Import the throwaway package fresh and drop it from `sys.modules` afterwards.

    Args:
        tmp_path: pytest temp dir.
        monkeypatch: used to extend `sys.path` for the duration of the test.

    Returns:
        tuple: the package's `internal` and `facade` modules.
    """
    _build_package(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [n for n in sys.modules if n.startswith("libunderfilter")]:
        del sys.modules[name]
    import libunderfilter.facade as facade
    import libunderfilter.internal as internal

    yield internal, facade
    for name in [n for n in sys.modules if n.startswith("libunderfilter")]:
        del sys.modules[name]


class TestTheFilterDiscriminatesByAttributedModule:
    """The filter must catch the library's own leaks without touching deliberate test calls."""

    def test_a_leak_from_inside_the_package_is_an_error(self, package):
        """A call made *by* the package to its own deprecated member raises.

        Test scenario:
            `internal.leak()` calls the facade, so the `stacklevel=2` warning is attributed to
            `libunderfilter.internal` and the filter's module pattern matches. This is the
            shape of a flat-API call left in pyramids' `src/`.
        """
        internal, _ = package
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.filterwarnings(
                "error", category=DeprecationWarning, module=_FILTER_MODULE
            )
            with pytest.raises(DeprecationWarning, match="flat is deprecated"):
                internal.leak()

    def test_a_deliberate_call_from_a_test_is_not_an_error(self, package):
        """Calling the deprecated member from the test itself only warns.

        Test scenario:
            The suite has hundreds of tests that exercise the deprecated surface on purpose.
            Those are attributed to their own test module, which the pattern does not match, so
            they must keep working without a per-test `filterwarnings` mark.
        """
        _, facade = package
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            warnings.filterwarnings(
                "error", category=DeprecationWarning, module=_FILTER_MODULE
            )
            facade.flat()
        assert len(records) == 1, f"expected exactly one warning, got {len(records)}"
        assert issubclass(records[0].category, DeprecationWarning), (
            f"expected a DeprecationWarning, got {records[0].category}"
        )


class TestWhyItCannotBeAFilterwarningsEntry:
    """Pin the pytest limitation that dictates the filter's shape."""

    def test_setoption_anchors_the_module_field_so_a_prefix_cannot_match(self):
        """`warnings._setoption` escapes and `\\Z`-anchors the module, killing any prefix.

        Test scenario:
            This is what a `filterwarnings` ini entry or a `pytest.mark.filterwarnings` is
            parsed through. Feeding it `pyramids` produces a filter whose module regex matches
            only the exact string `pyramids`, never `pyramids.dataset...`, so such an entry can
            never express "anything inside the package" and would silently never fire. The
            conftest hook calls `warnings.filterwarnings` directly to keep the field a real
            regex; if this behaviour ever changes, the hook can be simplified away.
        """
        with warnings.catch_warnings():
            warnings.resetwarnings()
            warnings._setoption("error::DeprecationWarning:pyramids")
            module_pattern = warnings.filters[0][3]
        assert module_pattern.match("pyramids"), (
            "the exact module name should match, else the test's premise is wrong"
        )
        assert not module_pattern.match("pyramids.dataset.engines.analysis"), (
            "a submodule must NOT match - that is why the ini form cannot be used; "
            f"pattern was {module_pattern.pattern!r}"
        )

    def test_a_direct_filterwarnings_call_does_match_a_prefix(self):
        """The form the conftest hook uses keeps the module field a real regex."""
        with warnings.catch_warnings():
            warnings.resetwarnings()
            warnings.filterwarnings(
                "error", category=DeprecationWarning, module=r"pyramids\..*"
            )
            module_pattern = warnings.filters[0][3]
        assert module_pattern.match("pyramids.dataset.engines.analysis"), (
            f"a submodule must match, pattern was {module_pattern.pattern!r}"
        )


class TestTheFilterIsActuallyInstalled:
    """The hook exists and names the package - a rename must not silently disarm it."""

    def test_conftest_installs_a_prefix_matching_first_party_filter(self):
        """`tests/conftest.py` holds the hookwrapper and a prefix pattern for `pyramids`.

        Test scenario:
            Read as text rather than imported, so this stays a cheap structural assertion that
            fails if the hook is deleted or its pattern narrowed to a single module.
        """
        conftest = (Path(__file__).parents[1] / "conftest.py").read_text(
            encoding="utf-8"
        )
        assert "def pytest_runtest_call(" in conftest, (
            "the first-party-leak hookwrapper is gone from tests/conftest.py"
        )
        pattern = re.search(r'_FIRST_PARTY_MODULE = r"([^"]+)"', conftest)
        assert pattern is not None, "_FIRST_PARTY_MODULE is no longer defined"
        compiled = re.compile(pattern.group(1))
        assert compiled.match("pyramids.dataset.engines.analysis"), (
            f"the pattern no longer matches a pyramids submodule: {pattern.group(1)!r}"
        )


class TestTheOptOutStaysWiredUp:
    """The exemption marker must exist in all three places or it silently stops working."""

    def test_the_marker_is_honoured_registered_and_used(self):
        """`allow_first_party_deprecation` is in the hook, in pyproject, and on the doctest runner.

        Test scenario:
            The opt-out spans three files, and a rename in any one of them fails open or fails
            noisy in a confusing way: drop it from the hook and the doctest runner breaks; drop
            it from pyproject and pytest warns about an unknown mark; drop it from the runner
            and `_Spatial.warped_view`'s example trips the filter. Checked as text so this stays
            a cheap structural assertion.
        """
        marker = "allow_first_party_deprecation"
        tests_root = Path(__file__).parents[1]
        conftest = (tests_root / "conftest.py").read_text(encoding="utf-8")
        assert marker in conftest, f"the hook no longer honours {marker!r}"

        pyproject = tests_root.parent / "pyproject.toml"
        config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        registered = config["tool"]["pytest"]["ini_options"]["markers"]
        assert any(entry.startswith(f"{marker}:") for entry in registered), (
            f"{marker!r} is not registered in pyproject.toml markers"
        )

        runner = (tests_root / "guards" / "test_runnable_doctests.py").read_text(
            encoding="utf-8"
        )
        assert f"@pytest.mark.{marker}" in runner, (
            f"the doctest runner no longer carries {marker!r}, so warped_view's example will trip"
        )
