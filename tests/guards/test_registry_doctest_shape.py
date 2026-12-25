"""No doctest expects a plugin registry to be empty.

What a registry holds depends on which plugins are installed, so an example showing `{}` passes on
a clean checkout and fails as soon as one registers. The scan reads source only: it gives the same
answer with and without plugins.
"""

from __future__ import annotations

import ast
import doctest
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_SRC = Path(__file__).resolve().parents[2] / "src" / "pyramids"

# The getter of each of the nine seams, and how it prints when nothing is installed.
_EMPTY = {
    "raster_drivers": "{}",
    "vector_drivers": "{}",
    "sampling_drivers": "{}",
    "mesh_drivers": "{}",
    "compute_backends": "{}",
    "plot_backends": "{}",
    "gpu_backends": "{}",
    "companion_plugin_dirs": "()",
    "discover_plugins": "[]",
}
_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _offenders(source: str) -> list[int]:
    """Return the lines of doctests that call a registry getter and expect it to be empty."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        docstring = (
            ast.get_docstring(node, clean=False)
            if isinstance(node, _DOCUMENTED)
            else None
        )
        for example in doctest.DocTestParser().get_examples(docstring or ""):
            expected = example.want.strip().splitlines()[:1]
            called = {
                getattr(call.func, "attr", getattr(call.func, "id", None))
                for call in ast.walk(ast.parse(example.source))
                if isinstance(call, ast.Call)
            }
            if expected and expected[0] in {_EMPTY[n] for n in called & set(_EMPTY)}:
                lines.append(node.body[0].lineno + example.lineno)
    return sorted(lines)


@pytest.mark.parametrize("getter", _EMPTY)
def test_the_scan_finds_an_empty_expectation(getter):
    source = f'def f():\n    """Doc.\n\n    >>> m.{getter}()\n    {_EMPTY[getter]}\n    """\n'
    assert _offenders(source) == [4]


def test_the_scan_ignores_other_empty_results():
    source = '"""Doc.\n\n>>> signer.gdal_env()\n{}\n>>> d = raster_drivers()\n"""\n'
    assert _offenders(source) == []


def test_no_doctest_expects_an_empty_registry():
    offenders = [
        f"{path.relative_to(_SRC).as_posix()}:{line}"
        for path in sorted(_SRC.rglob("*.py"))
        for line in _offenders(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, (
        f"these examples break once a plugin is installed: {offenders}"
    )
