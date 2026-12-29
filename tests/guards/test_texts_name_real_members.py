"""Guard: the docs and the messages of the package name only members that its classes have (#2135).

The flat methods of `Dataset` were removed in 0.90.0, and the README went on to show `src.read_array()`.
A page is not run, so nothing failed. This reads the pages, the notebooks and the messages as text, and
looks each name up on its class.

It sees a member after the name of a class, such as `Dataset.io`, after a variable that a page uses for a
raster, such as `ds`, and after a call that returns one, such as `Dataset.read_file(path)`. Of a raster it
also sees the member of an engine, such as `ds.io.read_array`. It does not see a member of any other
variable. Docstrings and comments are not read.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from pyramids.dataset import Dataset, DatasetCollection, GeoReference
from pyramids.feature import FeatureCollection, SamplingDataset
from pyramids.netcdf import MeshDataset, NetCDF, NetCDFBase, Variable

pytestmark = pytest.mark.core

_ROOT = Path(__file__).resolve().parents[2]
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
    )
}
_MEMBER = r"\.([a-z]\w*)(?:\.([a-z]\w*))?"
_OF_A_CLASS = re.compile(rf"(?<![\w./])({'|'.join(_CLASSES)}){_MEMBER}")
_OF_A_CALL = re.compile(
    rf"(?<![\w./])(Dataset\.(?:read_file|from_\w+)\([^()]*\)){_MEMBER}"
)
# `dem.tif` is a file.
_OF_A_VARIABLE = re.compile(
    rf"(?<![\w./\\\"'])(ds|src|dem|nir|byte_ds)(?!\.tif\b){_MEMBER}"
)
# These tell what the API was.
_HISTORY = ("docs/change-log.md", "docs/migration.md", "docs/adr/")


@cache
def _engines() -> dict[str, type]:
    """The engines of a raster, by the accessor that returns each."""
    raster = Dataset.from_array(
        np.zeros((2, 2), dtype="float32"),
        geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
    )
    engines = {
        name: type(getattr(raster, name))
        for name in dir(Dataset)
        if isinstance(getattr(Dataset, name), property) and not name.startswith("_")
    }
    return {
        name: cls
        for name, cls in engines.items()
        if cls.__module__.startswith("pyramids.dataset.engines")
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
        engine = _engines().get(member) if cls is Dataset else None
        if not _has(cls, member):
            wrong.append(f"{owner}.{member}")
        elif engine is not None and of_engine and not _has(engine, of_engine):
            wrong.append(f"{owner}.{member}.{of_engine}")
    return wrong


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
        variable: type | None = Dataset
        if "/ugrid/" in path:
            variable = MeshDataset
        elif "/netcdf/" in path:
            # A labelled dataset of another library on some of these pages.
            variable = None
        yield path, variable, text.splitlines()


def _messages() -> Iterator[tuple[str, str]]:
    """Every string in the package that is not a docstring, with its place."""
    for source in sorted((_ROOT / "src" / "pyramids").rglob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        nodes = list(ast.walk(tree))
        docstrings = {id(node.value) for node in nodes if isinstance(node, ast.Expr)}
        for node in nodes:
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
            ):
                yield (
                    f"{source.relative_to(_ROOT).as_posix()}:{node.lineno}",
                    node.value,
                )


def test_the_pages_name_real_members():
    """A reader who copies a call from the README, the docs or a notebook can run it."""
    wrong = [
        f"{path}: {name} in {line.strip()[:80]!r}"
        for path, variable, lines in _pages()
        for line in lines
        for name in _missing(line, variable)
    ]
    assert not wrong, f"{len(wrong)} names do not exist:\n" + "\n".join(wrong)


def test_the_messages_name_real_members():
    """An error or a warning sends its reader to a method that is there."""
    wrong = [
        f"{place}: {name}"
        for place, text in _messages()
        for name in _missing(text, Dataset)
    ]
    assert not wrong, f"{len(wrong)} names do not exist:\n" + "\n".join(wrong)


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
        ('Dataset.read_file("dem.zip!dem.tif")', Dataset, []),
        ("xarray.Dataset.to_zarr and docs/ds.to_file", Dataset, []),
    ],
)
def test_the_reader_of_a_line(line, variable, expected):
    """It finds a missing member of a class and of a variable, and skips what is neither."""
    assert _missing(line, variable) == expected
