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

from tests._extras_tracer import PACKAGE_MARKERS

pytestmark = pytest.mark.core

_TESTS_ROOT = Path(__file__).parents[1]

# Top-level module names of the optional dependencies pyramids gates behind extras.
_OPTIONAL_DEPS = {
    "dask",
    "dask_geopandas",
    "distributed",
    # A dependency of dask, and of nothing else here.
    "cloudpickle",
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

# Package -> the marker of the extra that installs it.
_MARKERS = {
    **PACKAGE_MARKERS,
    "PIL": "plot",
    "pyramids_lazy": "lazy",
    "cloudpickle": "lazy",
}

_FILES = sorted(_TESTS_ROOT.rglob("*.py"))

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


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


def _guarded_names(tree: ast.Module) -> dict[str, str]:
    """Names a guarded import binds at module scope, which are `None` where the package is absent.

    Args:
        tree: The parsed module.

    Returns:
        Each name with the marker of its package. A package that no marker gates is left out.
    """
    names: dict[str, str] = {}
    for block in (node for node in tree.body if isinstance(node, ast.Try)):
        for node in block.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    module = getattr(node, "module", None) or alias.name
                    marker = _MARKERS.get(module.split(".")[0])
                    if marker is not None:
                        names[alias.asname or alias.name.split(".")[0]] = marker
    return names


def _names_used(function: ast.AST) -> set[str]:
    """Names a function mentions: variables, members of `self`, and parameters, which may be fixtures."""
    used: set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.arg):
            used.add(node.arg)
        elif isinstance(node, ast.Attribute) and ast.unparse(node.value) == "self":
            used.add(node.attr)
    return used


def _is_gated(decorators: list[ast.expr], marker: str) -> bool:
    """Whether the decorators carry `marker`, or `benchmark`, whose files are kept out of the extras jobs."""
    names = {
        node.attr
        for decorator in decorators
        for node in ast.walk(decorator)
        if isinstance(node, ast.Attribute)
    }
    return bool(names & {marker, "benchmark"})


def _ungated_tests(tree: ast.Module) -> list[str]:
    """Tests that use the name of a guarded import and do not carry the marker of its package.

    A helper or a fixture of the same file is followed, one from another file is not.

    Args:
        tree: The parsed module.

    Returns:
        One entry for each test and marker, such as `test_x needs plot`.
    """
    guarded = _guarded_names(tree)
    helpers = {
        node.name: _names_used(node)
        for node in ast.walk(tree)
        if isinstance(node, _FUNCTIONS) and not node.name.startswith("test")
    }
    module_marks = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "pytestmark"
    ]
    found: list[str] = []
    pending = [(node, module_marks) for node in tree.body]
    while pending:
        node, outer = pending.pop()
        if isinstance(node, ast.ClassDef):
            pending += [(child, outer + node.decorator_list) for child in node.body]
        elif isinstance(node, _FUNCTIONS) and node.name.startswith("test"):
            used, queue = set(), [_names_used(node)]
            while queue:
                new = queue.pop() - used
                used |= new
                queue += [helpers[name] for name in new & helpers.keys()]
            found += [
                f"{node.name} needs {marker}"
                for marker in {guarded[name] for name in used & guarded.keys()}
                if not _is_gated(outer + node.decorator_list, marker)
            ]
    return sorted(found)


@pytest.mark.parametrize(
    "path", _FILES, ids=lambda path: path.relative_to(_TESTS_ROOT).as_posix()
)
def test_optional_dependencies_are_gated_by_a_marker(path: Path):
    """A file guards its optional imports, marks the tests that use them, and never calls `importorskip`."""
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
    ungated = _ungated_tests(tree)
    assert not ungated, (
        f"{rel} has tests that use an optional package without its marker: {ungated}. The guarded import "
        f"leaves the name as `None` where the package is absent, so they pass on a pull request and fail in "
        f"the extras-free wheel jobs after the merge. Add the marker."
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


_GUARDED = "try:\n    import xarray as xr\nexcept ImportError:\n    xr = None\n"


@pytest.mark.parametrize(
    "source, ungated",
    [
        ("def test_x():\n    xr.Dataset()", ["test_x needs interop"]),
        ("def test_x():\n    assert 1", []),
        ("@pytest.mark.interop\ndef test_x():\n    xr.Dataset()", []),
        (
            "@pytest.mark.plot\ndef test_x():\n    xr.Dataset()",
            ["test_x needs interop"],
        ),
        (
            "@requires_interop\ndef test_x():\n    xr.Dataset()",
            ["test_x needs interop"],
        ),
        ("@pytest.mark.benchmark\ndef test_x():\n    xr.Dataset()", []),
        (
            "@pytest.mark.skipif(xr is None, reason='')\ndef test_x():\n    xr.Dataset()",
            ["test_x needs interop"],
        ),
        ("pytestmark = pytest.mark.interop\ndef test_x():\n    xr.Dataset()", []),
        (
            "pytestmark = [pytest.mark.core]\ndef test_x():\n    xr.Dataset()",
            ["test_x needs interop"],
        ),
        (
            "@pytest.mark.interop\nclass TestX:\n    def test_x(self):\n        xr.Dataset()",
            [],
        ),
        (
            "class TestX:\n    def _make(self):\n        return xr.Dataset()\n"
            "    def test_x(self):\n        self._make()",
            ["test_x needs interop"],
        ),
        (
            "def _make():\n    return xr.Dataset()\n@pytest.fixture\ndef cube():\n    return _make()\n"
            "def test_x(cube):\n    assert cube",
            ["test_x needs interop"],
        ),
    ],
)
def test_a_use_of_a_guarded_name_needs_the_marker(source: str, ungated: list[str]):
    """A test is reported when it reaches the name without the marker, through helpers and fixtures too.

    A skip of its own does not count: `-m` cannot see it, so no job has to run the test.
    """
    assert _ungated_tests(ast.parse(_GUARDED + source)) == ungated


@pytest.mark.parametrize(
    "statement, names",
    [
        ("import matplotlib.pyplot as plt", {"plt": "plot"}),
        ("import pyarrow", {"pyarrow": "parquet"}),
        ("from PIL import Image", {"Image": "plot"}),
        ("import cloudpickle", {"cloudpickle": "lazy"}),
        (
            "from pyramids_lazy.netcdf import array as lazy_array",
            {"lazy_array": "lazy"},
        ),
        ("import numpy as np", {}),
        ("import kerchunk", {}),
    ],
)
def test_a_guarded_name_maps_to_the_marker_of_its_package(
    statement: str, names: dict[str, str]
):
    """The name is the one the file uses, and a package without a marker is left out."""
    source = f"try:\n    {statement}\nexcept ImportError:\n    pass"
    assert _guarded_names(ast.parse(source)) == names
