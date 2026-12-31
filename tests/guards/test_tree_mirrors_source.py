"""Guard meta-test: the test tree keeps mirroring ``src/pyramids`` and stays collectable.

Locks in the structural cleanup (every ``src/pyramids`` package has a test home, no
uncategorised ``test_*.py`` floating at the ``tests/`` root, no file that *looks* like a test
but cannot be collected). A test that silently drops out of collection — a hyphenated name
that ``python_files = test_*.py`` never matches, or a stray repro at the root nobody runs —
is the same invisible-coverage failure the extras-marker guard defends against, one directory
level up.

Dependency-free (``pathlib`` only), so it runs in the bare-wheel ``-m core`` job.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src" / "pyramids"
_TESTS = _REPO / "tests"

# src/pyramids packages whose tests deliberately live somewhere other than tests/<name>/.
# Empty today — every immediate source package has its own tests/<name>/ directory. A future
# exception must be listed here *with a reason*, never granted by loosening the assertion, so
# the mirror stays auditable.
_TESTS_HOME_EXCEPTIONS: dict[str, str] = {}

# Files allowed to sit directly at the tests/ root: shared helpers (underscore-prefixed),
# the pytest bootstrap, and the HTTP mock. Anything matching test_*.py at the root is a
# mis-placed test and must move into the mirroring subdirectory.
_ALLOWED_ROOT_FILES = {
    "__init__.py",
    "conftest.py",
    # Cross-cutting like `_marks.py`: wired from tests/conftest.py and traces the extras gates
    # for the whole tree, so it has no single owning subdir.
    "_extras_tracer.py",
    "_marks.py",
    # Registered in tests/conftest.py, and looks after tests/data for the whole tree.
    "_sidecars.py",
    # Used by tests/conftest.py and by docs/examples/conftest.py, which is outside this tree.
    "_environment.py",
    "_notebook_ports.py",
    "_skip_guard.py",
    "_helpers.py",
    "_driver_discovery_fixtures.py",
    "http_mock.py",
}


# tests/ directories that deliberately mirror no src/pyramids package, each with the reason it
# exists. The reverse assertion below is an allow-list rather than a loosened rule so a NEW
# non-mirroring directory has to be justified here instead of appearing unnoticed -- which is how
# tests/old/, tests/bug/, tests/binaries/ and tests/netcdf_samples/ survived the #1456 cleanup that
# reported them gone.
_TESTS_ONLY_DIRS: dict[str, str] = {
    "benchmarks": "pytest-benchmark suite, gated by its own marker (test_benchmark_suite_is_gated)",
    "cli": "covers src/pyramids/cli*.py, which are modules at the package root, not a subpackage",
    "config": "covers the shipped YAML config, which is data rather than a source package",
    "data": "fixture tree (rasters, vectors, NetCDFs), not test modules",
    "e2e": "cross-package end-to-end tests, selected by the e2e marker",
    "guards": "structural meta-tests like this one, which mirror no single source package",
}


def _source_packages() -> list[str]:
    """Immediate ``src/pyramids`` subpackages (a directory carrying ``__init__.py``)."""
    return sorted(
        child.name
        for child in _SRC.iterdir()
        if child.is_dir() and (child / "__init__.py").exists()
    )


def test_every_source_package_has_a_tests_directory():
    """Each ``src/pyramids/<pkg>/`` must have a mirroring ``tests/<pkg>/`` (or a listed exception)."""
    missing = [
        pkg
        for pkg in _source_packages()
        if pkg not in _TESTS_HOME_EXCEPTIONS and not (_TESTS / pkg).is_dir()
    ]
    assert not missing, (
        f"these src/pyramids packages have no mirroring tests/<pkg>/ directory: {missing}. "
        f"Add the directory (the tree mirrors the source), or record the package in "
        f"_TESTS_HOME_EXCEPTIONS with a reason if its tests genuinely live elsewhere."
    )


def test_no_stray_test_file_at_the_tests_root():
    """No ``test_*.py`` may sit at the tests/ root; every test lives in a mirroring subdir."""
    stray = sorted(p.name for p in _TESTS.glob("test_*.py"))
    assert not stray, (
        f"these test files sit at the tests/ root instead of a subdirectory mirroring the "
        f"source: {stray}. Move each into the tests/<area>/ that matches the module it covers."
    )


def test_no_unexpected_python_file_at_the_tests_root():
    """The tests/ root holds only shared helpers + conftest, never a loose module."""
    unexpected = sorted(
        p.name for p in _TESTS.glob("*.py") if p.name not in _ALLOWED_ROOT_FILES
    )
    assert not unexpected, (
        f"unexpected Python file(s) at the tests/ root: {unexpected}. Shared helpers belong in "
        f"the subdir that uses them; if a new cross-cutting helper is truly root-level, add it to "
        f"_ALLOWED_ROOT_FILES."
    )


def test_no_hyphenated_python_file_is_silently_uncollectable():
    """A hyphenated .py filename never matches ``test_*.py`` — it would be a test that never runs.

    Scoped to directories that actually hold test modules: the ``tests/data/`` fixture tree (its
    ``.py`` files are data/sample inputs, never collected as tests) and ``__pycache__`` are excluded,
    so a hyphenated data file is not mistaken for a lost test.
    """
    hyphenated = sorted(
        str(p.relative_to(_REPO))
        for p in _TESTS.rglob("*-*.py")
        if p.relative_to(_TESTS).parts[0] != "data" and "__pycache__" not in p.parts
    )
    assert not hyphenated, (
        f"these .py files under tests/ carry a hyphen, so pytest's `test_*.py` pattern cannot "
        f"collect them — a hyphenated repro or helper that silently never runs: {hyphenated}. "
        f"Rename with underscores (and give it a `test_` prefix if it is meant to be collected)."
    )


def test_ugrid_tests_mirror_the_nested_source_package():
    """UGRID source is src/pyramids/netcdf/ugrid/, so its tests live under tests/netcdf/ugrid/."""
    assert (_TESTS / "netcdf" / "ugrid").is_dir(), (
        "tests/netcdf/ugrid/ is missing — the UGRID tests must mirror src/pyramids/netcdf/ugrid/."
    )
    assert not (_TESTS / "ugrid").is_dir(), (
        "tests/ugrid/ exists again — the UGRID tests belong under tests/netcdf/ugrid/ to mirror "
        "src/pyramids/netcdf/ugrid/, not at the top level."
    )


def test_no_tests_directory_mirrors_nothing():
    """Every `tests/<dir>/` must mirror a source package or be a listed tests-only directory.

    The forward assertion above (src -> tests) cannot see an orphan in the other direction, so a
    directory left behind by a cleanup stays invisible -- to this guard *and* to `git status`,
    because an empty directory is untracked by definition and `.gitignore`'s blanket `*.xml`
    hides stale GDAL sidecars. #1456 ticked "tests/bug/ gone" in its Definition of Done while
    `tests/bug/` survived with five ignored `.aux.xml` orphans in it; PR #1443 had removed only
    its *tracked* content.

    This fires in a long-lived working copy rather than in CI, which is the point: CI clones fresh,
    so CI is exactly where the cruft is invisible. Nothing here is tracked, so the fix is a plain
    `rm -r`, not a `git rm`.
    """
    mirrored = set(_source_packages())
    orphans = sorted(
        child.name
        for child in _TESTS.iterdir()
        if child.is_dir()
        and child.name != "__pycache__"
        and child.name not in mirrored
        and child.name not in _TESTS_ONLY_DIRS
    )
    assert not orphans, (
        f"these tests/ directories mirror no src/pyramids package and are not listed in "
        f"_TESTS_ONLY_DIRS: {orphans}. If one is leftover cruft, delete it "
        f"(`rm -r {' '.join('tests/' + name for name in orphans)}`); if it is a deliberate "
        f"tests-only directory, add it to _TESTS_ONLY_DIRS with the reason it exists."
    )
