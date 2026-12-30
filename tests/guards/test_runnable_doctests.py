"""Lock the runnable docstring examples so they cannot silently rot.

These modules' docstring `>>>` examples run offline today; this test re-runs them
in CI so a future edit that breaks an example is caught. Examples that need
external data are marked ``# doctest: +SKIP`` in the source and are skipped here.

To add a module: confirm ``pytest --doctest-modules <path>`` passes, then list it.
"""

import doctest
import importlib
import os

import pytest

DOCTEST_MODULES = [
    "pyramids.dataset._seam",
    "pyramids.dataset.engines.spatial",
    "pyramids.dataset.engines.vectorize",
    "pyramids.base.crs",
    "pyramids.base.config",
    "pyramids.io.sniff",
    "pyramids._resource",
    "pyramids.lazy_support",
    "pyramids.base._compute_backend",
    "pyramids.base._bootstrap",
    # Not a `pyramids.*` module: both repo doctest sweeps are scoped to `src`
    # (lint.yml and .pre-commit-config.yaml both hardcode `--doctest-modules src`), so
    # without this line the examples on `extras_skip_marks` would run nowhere and rot.
    "tests._marks",
]


@pytest.fixture(autouse=True)
def _restore_path():
    """Snapshot and restore PATH around each doctest run — a forward-looking guard.

    No doctest in ``DOCTEST_MODULES`` currently mutates ``os.environ['PATH']`` at runtime
    (the config-bootstrap examples that touch the environment are all ``# doctest: +SKIP``).
    This snapshot is kept as a safety net: if a future runnable example prepends to PATH, a
    failure before its restore line cannot then leak the mutation into the rest of the session.
    """
    original = os.environ.get("PATH", "")
    yield
    os.environ["PATH"] = original


# `doctest.testmod` runs the examples inside *this* test, so their warnings are attributed to the
# module under test, where pyproject's `error::DeprecationWarning:pyramids\..*` filter would turn
# them into failures. `_Spatial.warped_view` is in DOCTEST_MODULES and legitimately warns: it is a
# deprecated *feature*, so its own docstring cannot demonstrate it without the notice.
@pytest.mark.parametrize(
    "module_name",
    [
        # Only this module needs the downgrade: `_Spatial.warped_view` is a deprecated feature,
        # so its own examples cannot run without the notice. Blanketing every module would stop
        # the rule catching a leak in the others' examples. (Phrased without a count so it does
        # not go stale each time DOCTEST_MODULES grows.)
        pytest.param(
            name,
            marks=pytest.mark.filterwarnings("default::DeprecationWarning")
            if name == "pyramids.dataset.engines.spatial"
            else (),
        )
        for name in DOCTEST_MODULES
    ],
)
def test_module_doctests(module_name: str) -> None:
    module = importlib.import_module(module_name)
    result = doctest.testmod(
        module,
        verbose=False,
        optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE,
    )
    assert result.failed == 0, f"{module_name}: {result.failed} doctest failure(s)"
