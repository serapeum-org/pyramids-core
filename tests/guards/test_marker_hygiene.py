"""Guards on how the tests reach an optional dependency: a marker decides, never the import (#2026).

pytest imports every module under `tests/` while it collects, and looks at the markers only afterwards.
Two forms of import go wrong there:

* an unguarded `import xarray` at module scope stops the whole run where the package is absent, whatever
  marker the module carries (#638, #645);
* `pytest.importorskip` skips instead, but `-m` cannot see it. At module scope it also drops every test in
  the file, including the ones that need nothing, and it hid two broken tests that no CI job ran.

The form to use is a guarded import, plus the marker of the extra on the tests that need it:

    try:
        import xarray as xr
    except ImportError:  # the `interop` marker skips the tests that need it
        xr = None


    @pytest.mark.interop
    def test_uses_xarray(): ...

`tests/conftest.py` turns the marker into a skip where the extra is not installed (`tests/_marks.py`).

These are static checks of the source, so they run in the extras-free jobs too.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_TESTS_ROOT = Path(__file__).parents[1]

# Top-level module names of the optional dependencies pyramids gates behind extras.
_OPTIONAL_DEPS = {
    "dask",
    "dask_geopandas",
    "distributed",
    "zarr",
    "xarray",
    "kerchunk",
    "h5py",
    "h5netcdf",
    "netCDF4",
    # NB: cftime is intentionally absent — it is a hard `[project]` dependency
    # (production `pyramids.netcdf.utils` imports it unguarded), always present.
    "fsspec",
    "s3fs",
    "pyarrow",
    "cleopatra",
    # Both arrive only with cleopatra.
    "matplotlib",
    "PIL",
    "pyramids_lazy",
    "pystac",
    "pystac_client",
    "stac_asset",
}

_FILES = sorted(_TESTS_ROOT.rglob("*.py"))


def _unguarded_imports(tree: ast.Module) -> list[str]:
    """Optional dependencies a module imports at its top level, outside any `try`.

    Args:
        tree: The parsed module.

    Returns:
        Their top-level names, sorted, each one once.
    """
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add((node.module or "").split(".")[0])
    return sorted(found & _OPTIONAL_DEPS)


def _importorskip_lines(tree: ast.Module) -> list[int]:
    """Lines that reach `importorskip`, as `pytest.importorskip` or by importing the name.

    Args:
        tree: The parsed module.

    Returns:
        The line numbers, sorted. Strings and comments do not count.
    """
    lines: list[int] = []
    for node in ast.walk(tree):
        by_attribute = isinstance(node, ast.Attribute) and node.attr == "importorskip"
        by_import = isinstance(node, ast.ImportFrom) and any(
            alias.name == "importorskip" for alias in node.names
        )
        if by_attribute or by_import:
            lines.append(node.lineno)
    return sorted(lines)


@pytest.mark.parametrize(
    "path", _FILES, ids=lambda path: path.relative_to(_TESTS_ROOT).as_posix()
)
def test_optional_dependencies_are_gated_by_a_marker(path: Path):
    """A file guards its optional imports, and never calls `importorskip`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(_TESTS_ROOT).as_posix()

    unguarded = _unguarded_imports(tree)
    assert not unguarded, (
        f"{rel} imports {unguarded} at module scope without a guard. pytest imports every file while it "
        f"collects, so this stops the whole run where the package is absent, whatever marker the file "
        f"carries. Put the import in `try: ... except ImportError:`, and the marker of the extra on the "
        f"tests that need it."
    )
    calls = _importorskip_lines(tree)
    assert not calls, (
        f"{rel} uses `importorskip` on line(s) {calls}. `-m` cannot select such a test, and no job "
        f"notices when it never runs. Guard the import with `try: ... except ImportError:`, and put the "
        f"marker of the extra (`tests/_marks.py::EXTRA_MARKERS`) on the tests that need it."
    )


@pytest.mark.parametrize(
    "source, unguarded, calls",
    [
        ("import xarray as xr", ["xarray"], []),
        ("import matplotlib.pyplot as plt", ["matplotlib"], []),
        ("from pyarrow import parquet\nimport dask", ["dask", "pyarrow"], []),
        ("import cftime\nimport numpy as np\nfrom . import helpers", [], []),
        ("try:\n    import xarray\nexcept ImportError:\n    xarray = None", [], []),
        ("def test_x():\n    import xarray", [], []),
        ("import pytest\nxr = pytest.importorskip('xarray')", [], [2]),
        ("def test_x():\n    pytest.importorskip('xarray')", [], [2]),
        ("from pytest import importorskip as need\nneed('xarray')", [], [1]),
        ("skip = pytest.importorskip", [], [1]),
        ("text = 'pytest.importorskip'  # pytest.importorskip", [], []),
    ],
)
def test_the_checks_tell_the_forms_apart(
    source: str, unguarded: list[str], calls: list[int]
):
    """Each form is reported by the check meant for it, and the guarded forms by neither."""
    tree = ast.parse(source)
    assert _unguarded_imports(tree) == unguarded
    assert _importorskip_lines(tree) == calls
