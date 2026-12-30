"""Guard: the docs and the texts of the package name only members that its classes have (#2135).

The flat methods of `Dataset` were removed in 0.90.0, and the README went on to show `src.read_array()`.
A page is not run, so nothing failed. This reads the pages, the notebooks, and the messages, docstrings and
comments of the package as text, and looks each name up on its class.

It sees a member after the name of a class, such as `Dataset.io`, after a variable that a page uses for a
raster, such as `ds`, and after a call that returns one, such as `Dataset.read_file(path)`. It also sees the
member of an accessor, such as `ds.io.read_array`. In a class diagram it reads the members that a class is
given, and in the docstring of a class the members it links to with a `:meth:` role. It does not see a member
of any other variable, or a name on its own, such as `crop`. The docstrings and comments of the tests are not
read.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import io
import json
import re
import tokenize
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from pyramids.dataset import Dataset, DatasetCollection, GeoReference
from pyramids.dataset.abstract_dataset import RasterBase
from pyramids.feature import FeatureCollection, SamplingDataset
from pyramids.netcdf import MeshDataset, NetCDF, NetCDFBase, Variable

pytestmark = pytest.mark.core

_ROOT = Path(__file__).resolve().parents[2]
_GEO_REF = GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326)
_CLASSES = {
    cls.__name__: cls
    for cls in (
        Dataset,
        DatasetCollection,
        FeatureCollection,
        SamplingDataset,
        MeshDataset,
        NetCDF,
        NetCDFBase,
        Variable,
        RasterBase,
    )
}
_MEMBER = r"\.([a-z]\w*)(?:\.([a-z]\w*))?"
_OF_A_CLASS = re.compile(
    rf"(?<![\w./])(?:pyramids\.(?:\w+\.)*)?({'|'.join(_CLASSES)}){_MEMBER}"
)
_OF_A_CALL = re.compile(
    rf"(?<![\w./])(Dataset\.(?:read_file|from_\w+)\([^()]*\)){_MEMBER}"
)
# `dem.tif` is a file.
_OF_A_VARIABLE = re.compile(
    rf"(?<![\w./\\\"'])(ds|src|dem|nir|byte_ds)(?!\.tif\b){_MEMBER}"
)
# `class engines_IO {` opens the members of `IO`.
_CLASS_IN_A_DIAGRAM = re.compile(r"class (?:\w+_)?(\w+)\s*\{")
# The role `:meth:`, with `crop` or `spatial.crop` in it, in the docstring of a class.
_LINK_IN_A_CLASS = re.compile(r":meth:`~?([a-z]\w*)(?:\.([a-z]\w*))?(?:\([^`]*\))?`")
# These tell what the API was.
_HISTORY = ("docs/change-log.md", "docs/migration.md", "docs/adr/")


@cache
def _engines(cls: type) -> dict[str, type]:
    """The engines of a raster, a cube or a mesh, by the accessor that returns each."""
    owner: Dataset | MeshDataset | None = None
    if issubclass(cls, NetCDFBase):
        owner = NetCDF.from_array(
            np.zeros((2, 2, 2), dtype="float32"), geo_ref=_GEO_REF, variable_name="a"
        )
    elif issubclass(cls, Dataset):
        owner = Dataset.from_array(np.zeros((2, 2), dtype="float32"), geo_ref=_GEO_REF)
    elif cls is MeshDataset:
        owner = MeshDataset.from_arrays(
            np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([[0, 1, 2]])
        )
    # An accessor is a property that returns a private class, such as `_IO`.
    return {
        name: type(getattr(owner, name))
        for name, member in inspect.getmembers_static(type(owner))
        if isinstance(member, property)
        and str(member.fget.__annotations__.get("return")).startswith("_")
    }


def _has(cls: type, member: str) -> bool:
    """Whether a class has a member, or any that starts with it for a name such as `focal_*`."""
    return hasattr(cls, member) or (
        member.endswith("_") and any(name.startswith(member) for name in dir(cls))
    )


def _missing(line: str, variable: type | None) -> list[str]:
    """The names in a line that their class does not have.

    Args:
        line: The text to read.
        variable: The class that a variable such as `ds` stands for, or `None` to skip them.
    """
    found = [
        (owner, _CLASSES[owner], *rest) for owner, *rest in _OF_A_CLASS.findall(line)
    ]
    found += [(owner, Dataset, *rest) for owner, *rest in _OF_A_CALL.findall(line)]
    if variable is not None:
        found += [
            (owner, variable, *rest) for owner, *rest in _OF_A_VARIABLE.findall(line)
        ]
    wrong = []
    for owner, cls, member, of_engine in found:
        engine = _engines(cls).get(member)
        if not _has(cls, member):
            wrong.append(f"{owner}.{member}")
        elif engine is not None and of_engine and not _has(engine, of_engine):
            wrong.append(f"{owner}.{member}.{of_engine}")
    return wrong


def _variable(path: str) -> type | None:
    """The class that a variable such as `ds` stands for in a file, or `None` if that differs."""
    variable: type | None = Dataset
    if "/ugrid/" in path:
        variable = MeshDataset
    elif "/netcdf/" in path:
        # A labelled dataset of another library in some of these files.
        variable = None
    return variable


def _pages() -> Iterator[tuple[str, type | None, list[str]]]:
    """Every page as its path, the class that `ds` stands for on it, and its lines."""
    docs = _ROOT / "docs"
    for page in [
        _ROOT / "README.md",
        *sorted(docs.rglob("*.md")),
        *sorted(docs.rglob("*.ipynb")),
    ]:
        path = page.relative_to(_ROOT).as_posix()
        if path.startswith(_HISTORY) or ".ipynb_checkpoints" in path:
            continue
        text = page.read_text(encoding="utf-8")
        if page.suffix == ".ipynb":
            cells = json.loads(text)["cells"]
            text = "\n".join("".join(cell["source"]) for cell in cells)
        yield path, _variable(path), text.splitlines()


def _members_in_diagrams() -> Iterator[tuple[str, type, str]]:
    """Every member that a class diagram gives to a class, with the page it is on."""
    classes = _CLASSES | {
        cls.__name__.strip("_"): cls for cls in _engines(Dataset).values()
    }
    for path, _, lines in _pages():
        owner: type | None = None
        for line in map(str.strip, lines):
            opened = _CLASS_IN_A_DIAGRAM.match(line)
            if opened:
                owner = classes.get(opened[1])
            elif line == "}":
                owner = None
            elif owner is not None and line.startswith("+"):
                for part in re.split(r"\s[·/]\s", line[1:]):
                    # `+list~str~ files`, `+crop(mask) Dataset` and `+mesh : Mesh2d`.
                    name = re.sub(r"~.*~|\(.*$|\s:\s.*$", "", part).split()[-1]
                    yield path, owner, name


@cache
def _sources() -> dict[str, tuple[str, ast.Module]]:
    """Each module of the package as its path, with its text and its tree."""
    sources = {}
    for source in sorted((_ROOT / "src" / "pyramids").rglob("*.py")):
        text = source.read_text(encoding="utf-8")
        sources[source.relative_to(_ROOT).as_posix()] = (text, ast.parse(text))
    return sources


def _strings(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """Every line of every string in a tree, docstrings included, with its number."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield from enumerate(node.value.splitlines(), node.lineno)


def _texts() -> Iterator[tuple[str, type | None, str]]:
    """Every line of a string or a comment in the package, with its place and the class of `ds`."""
    for path, (text, tree) in _sources().items():
        comments = [
            (token.start[0], token.string)
            for token in tokenize.generate_tokens(io.StringIO(text).readline)
            if token.type == tokenize.COMMENT
        ]
        for number, line in [*_strings(tree), *comments]:
            yield f"{path}:{number}", _variable(path), line


def _links_in_classes() -> Iterator[tuple[str, type, str, str]]:
    """Every member that a docstring in a class links to without naming a class."""
    for path, (text, tree) in _sources().items():
        if ":meth:`" not in text or path.endswith("__main__.py"):
            continue
        name = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
        module = importlib.import_module(name.removesuffix(".__init__"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for number, line in _strings(node):
                    for member, of_engine in _LINK_IN_A_CLASS.findall(line):
                        cls = getattr(module, node.name)
                        yield f"{path}:{number}", cls, member, of_engine


def test_the_pages_name_real_members():
    """A reader who copies a call from the README, the docs or a notebook can run it."""
    wrong = [
        f"{path}: {name} in {line.strip()[:80]!r}"
        for path, variable, lines in _pages()
        for line in lines
        for name in _missing(line, variable)
    ]
    assert not wrong, f"{len(wrong)} names do not exist:\n" + "\n".join(wrong)


def test_the_diagrams_give_a_class_its_own_members():
    """A class diagram shows what a class has, not what it had."""
    members = list(_members_in_diagrams())
    wrong = [
        f"{path}: {cls.__name__}.{name}"
        for path, cls, name in members
        if not _has(cls, name)
    ]
    assert {cls.__name__ for _, cls, _ in members} >= {"Dataset", "MeshDataset", "_IO"}
    assert not wrong, f"{len(wrong)} members do not exist:\n" + "\n".join(wrong)


def test_the_package_names_real_members():
    """A message, a docstring or a comment sends its reader to a method that is there."""
    wrong = [
        f"{place}: {name}"
        for place, variable, line in _texts()
        for name in _missing(line, variable)
        # The docstring of `register_dataset_accessor` adds this one.
        if name != "ds.quicklook"
    ]
    assert not wrong, f"{len(wrong)} names do not exist:\n" + "\n".join(wrong)


def test_a_class_links_to_its_own_members():
    """A `:meth:` role in the docstring of a class is to a method that the class has."""
    links = list(_links_in_classes())
    wrong = [
        f"{place}: {member}{'.' * bool(of_engine)}{of_engine} of {cls.__name__}"
        for place, cls, member, of_engine in links
        if not _has(cls, member)
        or (of_engine and not _has(_engines(cls).get(member, cls), of_engine))
    ]
    assert len(links) > 500
    assert not wrong, f"{len(wrong)} links lead nowhere:\n" + "\n".join(wrong)


def test_the_method_page_of_a_mesh_lists_every_member():
    """The method reference of `MeshDataset` has each public member once, and no other."""
    page = _ROOT / "docs" / "reference" / "netcdf" / "ugrid" / "api-methods.md"
    rows = re.findall(
        r"^\| `(?:mesh|MeshDataset)\.([\w.]+)", page.read_text(encoding="utf-8"), re.M
    )
    engines = _engines(MeshDataset)
    members = [name for name in dir(MeshDataset) if name not in engines]
    members += [f"{name}.{part}" for name, cls in engines.items() for part in dir(cls)]
    public = [name for name in members if not name.rpartition(".")[2].startswith("_")]
    assert sorted(rows) == sorted(public)


def test_the_recipes_run(tmp_path, monkeypatch):
    """Each block of the recipes page works on the sample files that it names."""
    page = (_ROOT / "docs" / "how-to" / "recipes.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", page, re.DOTALL)
    monkeypatch.chdir(tmp_path)
    for block in blocks:
        exec(block.replace("examples/data", (_ROOT / "examples/data").as_posix()), {})
    assert len(blocks) == 5
    assert {path.name for path in tmp_path.iterdir()} == {"dem.asc", "dem_cropped.tif"}


@pytest.mark.parametrize(
    "line, variable, expected",
    [
        ("arr = src.read_array(band=0)", Dataset, ["src.read_array"]),
        ("Write it with `Dataset.to_file`.", None, ["Dataset.to_file"]),
        ("`ds.io.read_array()` and `Dataset.read_file(p)`", Dataset, []),
        ("ds.io.crop(mask)", Dataset, ["ds.io.crop"]),
        ("`Dataset.analysis.focal_*`, `Dataset.epsg.real`", None, []),
        (
            'Dataset.read_file("a.tif").read_array(chunks=(1, 2))',
            None,
            ['Dataset.read_file("a.tif").read_array'],
        ),
        ('Dataset.read_file("a.tif").io.read_array()', None, []),
        ("ds.mesh.n_face", MeshDataset, []),
        ("ds.mesh.n_face", Dataset, ["ds.mesh"]),
        ("`ds.io.to_file` and `ds.io.isel`", MeshDataset, ["ds.io.isel"]),
        (
            "NetCDFBase.variables.set, NetCDF.selection.set",
            None,
            ["NetCDF.selection.set"],
        ),
        ("<pyramids.dataset.Dataset.crop>", None, ["Dataset.crop"]),
        ('Dataset.read_file("dem.zip!dem.tif")', Dataset, []),
        ("xarray.Dataset.to_zarr and docs/ds.to_file", Dataset, []),
    ],
)
def test_the_reader_of_a_line(line, variable, expected):
    """It finds a missing member of a class and of a variable, and skips what is neither."""
    assert _missing(line, variable) == expected
