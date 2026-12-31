"""Guard meta-test: an import inside a function breaks an import cycle, and says which one.

Imports belong at the top of a module. A name that is imported inside a function is looked up on every
call, is missing from the module's namespace, and hides what the module depends on. #2111 counted 126
of them. Two reasons are good ones, and each has its own form:

* **A cycle.** The other module imports this one while it loads, so an import at the top would find it
  half loaded. The import stays in the function, with a comment that names both modules.
* **An optional dependency.** It goes through `pyramids.base._optional_deps`: `require_optional(...,
  return_module=True)` or an `import_<package>` helper. Both return the module, and raise the install
  hint when it is missing. No import statement is needed, so none is allowed.

`_CYCLE_BREAKERS` lists the imports of the first kind. A new one fails until it is added here, and one
that is gone fails until it is removed, so the list cannot fall behind. The cycle itself is checked as
well: a comment may outlive the cycle it describes, and four of them had.

The modules are read as syntax trees and never imported, so this needs only the standard library and
pytest and runs in the bare-wheel `-m core` job.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_SRC = Path(__file__).resolve().parents[2] / "src"

# Module -> function -> the module it imports, all without the leading `pyramids.`.
_CYCLE_BREAKERS: dict[str, dict[str, str]] = {
    "base._io": {
        "MemoryFile.open": "dataset",
    },
    "dataset._plot_helpers": {
        "mesh_render": "netcdf.ugrid.plot",
    },
    "dataset._seam": {
        "_stitch_lon_halves": "dataset.dataset",
    },
    "dataset._stac": {
        "from_point": "stac.search",
        "from_stac": "dataset.collection",
    },
    "dataset._subdataset": {
        "SubDataset.open": "dataset.dataset",
    },
    "dataset.cog.facade": {
        "_array_to_dataset": "dataset.dataset",
        "_normalize_to_dataset": "dataset.dataset",
    },
    "dataset.collection": {
        "DatasetCollection.to_netcdf": "netcdf._cube_netcdf_writer",
    },
    "dataset.engines._read_strategies": {
        "EagerRead.read": "dataset.engines.io",
    },
    "dataset.engines.analysis": {
        "_Analysis.footprint": "dataset.dataset",
    },
    "dataset.engines.bands": {
        "_Bands.convert_units": "dataset.dataset",
        "_Bands.select": "dataset.dataset",
    },
    "dataset.engines.io": {
        "_IO._overview_dataset_from_array": "dataset.dataset",
        "_IO._overview_dataset_from_file": "dataset.dataset",
        "_IO.to_stac_item": "dataset._stac",
    },
    "dataset.ops._geobox_zarr": {
        "write_geobox": "netcdf.cf",
    },
    "dataset.ops._zonal": {
        "_label_geometries": "dataset",
        "zonal_stats": "dataset",
    },
    "feature._analysis": {
        "interpolate_to_raster": "dataset",
    },
    "netcdf._plot": {
        "NetCDFPlot._flat_band_index": "netcdf.engines.selection",
    },
    "netcdf.dict_io": {
        "cube_from_dict": "netcdf.netcdf",
    },
    "netcdf.engines._along_dim": {
        "_reduces_as_a_variable": "netcdf.netcdf",
    },
    "netcdf.netcdf": {
        "NetCDFBase._engine": "netcdf.engines._on_a_store",
    },
    "netcdf.engines.selection": {
        "_Selection.subset": "netcdf.netcdf",
        "_rewrapped": "netcdf.netcdf",
        "_rewrapped_container": "netcdf.netcdf",
    },
    "netcdf.engines.variables": {
        "_create_extra_dimensions": "netcdf.netcdf",
        "_create_netcdf_from_array": "netcdf.netcdf",
        "_names_to_copy": "netcdf.netcdf",
        "_refuse_unresolved_source": "netcdf.netcdf",
        "_source_time_attrs": "netcdf.netcdf",
        "from_array": "netcdf.netcdf",
    },
    "netcdf.ugrid.dataset": {
        "MeshDataset._resolve_write_network": "netcdf.ugrid.mesh1d",
        "MeshDataset._write_ugrid_netcdf": "netcdf.ugrid.mesh1d",
        "MeshDataset.from_mesh1d": "netcdf.ugrid.mesh1d",
        "_read_mesh": "netcdf.ugrid.mesh1d",
    },
    "netcdf.ugrid.engines.spatial": {
        "_MeshSpatial._reproject_mesh": "netcdf.ugrid.mesh1d",
        "_MeshSpatial._reproject_network": "netcdf.ugrid.branches",
    },
    "netcdf.ugrid.io": {
        "parse_network1d": "netcdf.ugrid.branches",
    },
    "netcdf.ugrid.mesh": {
        "Mesh2d.boundary_vertex_mask": "netcdf.ugrid.graph",
        "Mesh2d.laplacian_smooth": "netcdf.ugrid.graph",
        "Mesh2d.neighbour_lists": "netcdf.ugrid.graph",
    },
}


@dataclass
class _Module:
    """One module of the package: its tree, its comments, and what it imports while it loads."""

    name: str
    is_package: bool
    tree: ast.Module
    comments: dict[int, str]
    loads: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class _InlineImport:
    """An import statement inside a function."""

    module: str
    function: str
    target: str
    line: int
    comment: str

    def __str__(self) -> str:
        """Where the import is, for a failure message."""
        return f"{self.module}:{self.line} `{self.function}` imports `{self.target}`"


def _parents(name: str) -> list[str]:
    """The packages that are loaded before the module `name`."""
    parts = name.split(".")
    return [".".join(parts[:count]) for count in range(1, len(parts))]


def _targets(
    module: _Module, node: ast.Import | ast.ImportFrom, known: set[str]
) -> list[str]:
    """The modules that an import statement names, `from package import submodule` included."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    base = node.module or ""
    if node.level:
        parts = module.name.split(".")
        keep = len(parts) - node.level + module.is_package
        base = ".".join([*parts[:keep], *([node.module] if node.module else [])])
    names = [f"{base}.{alias.name}" for alias in node.names]
    return sorted({name if name in known else base for name in names})


def _imports_while_loading(body: list[ast.stmt]) -> list[ast.Import | ast.ImportFrom]:
    """The import statements that run when a module loads, so not those for type checkers."""
    found: list[ast.Import | ast.ImportFrom] = []
    for node in body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.append(node)
        elif isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
            found += _imports_while_loading(node.orelse)
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for block in ("body", "orelse", "finalbody", "handlers"):
                found += _imports_while_loading(getattr(node, block, []))
    return found


def _read_package(source_root: Path) -> dict[str, _Module]:
    """Read every module under `source_root/pyramids`, the vendored ones excepted."""
    modules: dict[str, _Module] = {}
    for path in sorted((source_root / "pyramids").rglob("*.py")):
        parts = path.relative_to(source_root).with_suffix("").parts
        if "_vendor" in parts:
            continue
        is_package = parts[-1] == "__init__"
        name = ".".join(parts[:-1] if is_package else parts)
        text = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        comments = {
            token.start[0]: token.string
            for token in tokens
            if token.type == tokenize.COMMENT
        }
        modules[name] = _Module(name, is_package, ast.parse(text), comments)
    for module in modules.values():
        for node in _imports_while_loading(module.tree.body):
            module.loads.update(_targets(module, node, set(modules)))
    return modules


def _comment_at(module: _Module, node: ast.stmt) -> str:
    """The comment lines right above a statement, and the comments on its own lines."""
    above: list[str] = []
    line = node.lineno - 1
    while line in module.comments:
        above.insert(0, module.comments[line])
        line -= 1
    own = range(node.lineno, (node.end_lineno or node.lineno) + 1)
    return " ".join([*above, *(module.comments.get(number, "") for number in own)])


def _inline_imports(modules: dict[str, _Module]) -> list[_InlineImport]:
    """Every import statement inside a function, one entry for each module it names."""
    found: list[_InlineImport] = []

    def visit(
        module: _Module, node: ast.AST, scope: tuple[str, ...], inside: bool
    ) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.Import, ast.ImportFrom)) and inside:
                found.extend(
                    _InlineImport(
                        module.name,
                        ".".join(scope),
                        target,
                        child.lineno,
                        _comment_at(module, child),
                    )
                    for target in _targets(module, child, set(modules))
                )
            is_function = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            named = is_function or isinstance(child, ast.ClassDef)
            visit(
                module,
                child,
                (*scope, child.name) if named else scope,  # type: ignore[attr-defined]
                inside or is_function,
            )

    for module in modules.values():
        visit(module, module.tree, (), False)
    return found


def _loads(modules: dict[str, _Module], target: str, importer: str) -> bool:
    """Whether loading `target` leads back to `importer`, through imports at the top of modules.

    The packages that both are in are left out: they are being loaded already when either one starts.
    """
    seen = set(_parents(importer)) & set(_parents(target))
    waiting = [target, *_parents(target)]
    while waiting:
        name = waiting.pop()
        if name in seen or name not in modules:
            continue
        seen.add(name)
        for loaded in modules[name].loads:
            waiting += [loaded, *_parents(loaded)]
    return importer in seen


def _is_own(name: str) -> bool:
    """Whether a module is one of this package's."""
    return name.split(".")[0] == "pyramids"


def _from_elsewhere(modules: dict[str, _Module]) -> list[str]:
    """The inline imports of other packages, which are never allowed."""
    return [str(item) for item in _inline_imports(modules) if not _is_own(item.target)]


def _own(modules: dict[str, _Module]) -> list[_InlineImport]:
    """The inline imports of this package's own modules."""
    return [item for item in _inline_imports(modules) if _is_own(item.target)]


def _without_a_cycle(modules: dict[str, _Module]) -> list[str]:
    """The inline imports that would work at the top of their module."""
    return [
        str(item)
        for item in _own(modules)
        if not _loads(modules, item.target, item.module)
    ]


def _badly_explained(modules: dict[str, _Module]) -> list[str]:
    """The inline imports whose comment does not name a cycle and both modules in it.

    A module is named by the last part of its name, and the one the comment is in may also be called
    "this module".
    """
    bad: list[str] = []
    for item in _own(modules):
        here, there = (
            rf"(?<![A-Za-z0-9]){re.escape(name.rsplit('.', 1)[-1])}(?![A-Za-z0-9])"
            for name in (item.module, item.target)
        )
        wanted = (r"cycle|circular", there, rf"this module|{here}")
        if not all(re.search(part, item.comment, re.IGNORECASE) for part in wanted):
            bad.append(f"{item}, with the comment {item.comment!r}")
    return bad


@cache
def _package() -> dict[str, _Module]:
    """The modules of `src/pyramids`."""
    return _read_package(_SRC)


def test_another_package_is_never_imported_inside_a_function():
    """An optional dependency goes through the helper, and a required one is imported at the top."""
    found = _from_elsewhere(_package())
    assert not found, (
        f"{len(found)} imports of another package inside a function: {found}. Import a required "
        "dependency at the top of the module. For an optional one call `require_optional(..., "
        "return_module=True)` or an `import_<package>` helper of `pyramids.base._optional_deps`, "
        "which return the module or raise the install hint."
    )


def test_the_inline_imports_are_the_recorded_ones():
    """A new inline import is refused, and an entry goes when its import does."""
    found = {(item.module, item.function, item.target) for item in _own(_package())}
    recorded = {
        (f"pyramids.{module}", function, f"pyramids.{target}")
        for module, functions in _CYCLE_BREAKERS.items()
        for function, target in functions.items()
    }
    new, gone = sorted(found - recorded), sorted(recorded - found)
    assert not new, (
        f"{len(new)} new imports inside a function: {new}. Move each to the top of its module. If that "
        "closes an import cycle, keep it, name both modules in a comment above it, and add it to "
        "`_CYCLE_BREAKERS`."
    )
    assert not gone, (
        f"remove from `_CYCLE_BREAKERS`, as they are not in the source any more: {gone}"
    )


def test_every_inline_import_breaks_a_cycle_that_exists():
    """The import could not be at the top, which is the only reason to have it in a function."""
    found = _without_a_cycle(_package())
    assert not found, (
        f"{len(found)} imports are inside a function without a cycle to break: {found}. Move each to "
        "the top of its module."
    )


def test_every_inline_import_names_its_cycle():
    """The reader learns from the comment why the import is not at the top."""
    found = _badly_explained(_package())
    assert not found, (
        f"{len(found)} imports inside a function do not say which cycle they break: {found}. Write "
        "the word `cycle` and the names of both modules in a comment right above the import."
    )


def _write(root: Path, files: dict[str, str]) -> dict[str, _Module]:
    """Write a small `pyramids` package and read it back."""
    for name, text in {"__init__.py": "", **files}.items():
        path = root / "pyramids" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return _read_package(root)


class TestTheChecksCanFail:
    """Each check, on a small package that breaks its rule."""

    @pytest.mark.parametrize(
        "statement",
        ["import dask", "import dask.array as da", "from dask import array"],
    )
    def test_another_package(self, tmp_path, statement):
        """An import statement for another package is found in a method, and in a nested function."""
        modules = _write(
            tmp_path,
            {
                "a.py": f"import os\n\nclass A:\n    def f(self):\n        {statement}\n",
                "b.py": f"def f():\n    def g():\n        try:\n            {statement}\n"
                "        except ImportError:\n            pass\n",
            },
        )
        assert [(item.module, item.function) for item in _inline_imports(modules)] == [
            ("pyramids.a", "A.f"),
            ("pyramids.b", "f.g"),
        ]
        assert len(_from_elsewhere(modules)) == 2

    @pytest.mark.parametrize(
        "other, is_cycle",
        [
            ("from pyramids.a import f\n", True),
            ("from pyramids import a\n", True),
            ("from . import a\n", True),
            ("from .a import f\n", True),
            ("import pyramids.a\n", True),
            (
                "try:\n    from pyramids.a import f\nexcept ImportError:\n    f = 0\n",
                True,
            ),
            ("from pyramids.c import x\n", True),
            ("import os\n", False),
            ("def g():\n    from pyramids.a import f\n", False),
            (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n    from pyramids.a import f\n",
                False,
            ),
        ],
    )
    def test_a_cycle(self, tmp_path, other, is_cycle):
        """Only an import that runs while the other module loads makes a cycle, also through a third."""
        modules = _write(
            tmp_path,
            {
                "a.py": "def f():\n    from pyramids.b import g\n",
                "b.py": other,
                "c.py": "from pyramids.a import f\nx = f\n",
            },
        )
        found = [item for item in _without_a_cycle(modules) if "pyramids.a:" in item]
        assert found == (
            [] if is_cycle else ["pyramids.a:2 `f` imports `pyramids.b`"]
        ), "the cycle was judged wrongly"

    def test_a_cycle_through_the_package_of_the_other_module(self, tmp_path):
        """Loading a module loads its package first, and that can lead back as well."""
        modules = _write(
            tmp_path,
            {
                "a.py": "def f():\n    from pyramids.sub.b import g\n",
                "sub/__init__.py": "from pyramids.a import f\n",
                "sub/b.py": "g = 1\n",
            },
        )
        assert not _without_a_cycle(modules)

    @pytest.mark.parametrize(
        "comment, is_good",
        [
            ("# Breaks the a <-> b cycle.", True),
            ("# Local import: `b` imports this module, which is a\n    # cycle.", True),
            ("# Circular import: b.py imports a.py.", True),
            ("", False),
            ("# Local import.", False),
            ("# `b` imports this module.", False),
            ("# Breaks an import cycle.", False),
            ("# Breaks the a <-> c cycle.", False),
            ("# Breaks the b <-> c cycle.", False),
            ("# Breaks the a <-> b cycle.\n    x = 1", False),
        ],
    )
    def test_the_comment(self, tmp_path, comment, is_good):
        """The comment has the word cycle and both names, and stands right above the import."""
        source = f"def f():\n    {comment}\n    from pyramids.b import g\n"
        modules = _write(
            tmp_path, {"a.py": source, "b.py": "from pyramids.a import f\n"}
        )
        assert bool(_badly_explained(modules)) is not is_good
