"""Guard: no registry-getter doctest asserts an empty registry.

A ``*_drivers()`` / ``*_backends()`` docstring example whose expected output is a bare ``{}`` or
``[]`` passes only where no plugin happens to be installed, and fails the instant a sibling plugin
(``pyramids-lazy``, ``-cuda``, ``-mesh``, ``-citymodels``) registers into that entry-point group --
turning the lint / pre-commit doctest pass red in a job that has nothing to do with the change under
test (#1962).

The fix is to assert the registry's *shape* (``isinstance(..., dict)`` plus a per-item check), not
its emptiness, keeping the "a bare install registers nothing" claim in the surrounding prose -- the
pattern already applied at ``base/_compute_backend.py`` and ``base/_gpu_backend.py``. This guard
fails the moment any bare-emptiness assertion is reinstated and, because it reads the source text
rather than importing and running it, is itself independent of which plugins are installed.
"""

from __future__ import annotations

import ast
import doctest
import re
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src" / "pyramids"

# A bare registry getter: a ``*_drivers()`` or ``*_backends()`` call with no arguments. The
# argument-taking lookups (``drivers_for_suffix(".tif") -> []``, ``drivers_for_scheme(...)``) are
# excluded by construction -- their examples stub ``_CACHE`` first, so their ``[]`` output is already
# plugin-independent and must not be flagged.
_BARE_REGISTRY_GETTER = re.compile(r"(?:_drivers|_backends)\(\s*\)\s*$")
_EMPTY_WANTS = {"{}", "[]"}


def _docstrings(path: Path) -> list[str]:
    """Every module/class/function docstring in the file, unmodified."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                found.append(doc)
    return found


def _offending_examples() -> list[str]:
    """Registry-getter doctests across ``src/pyramids`` whose expected output is a bare ``{}``/``[]``."""
    parser = doctest.DocTestParser()
    hits: list[str] = []
    for path in sorted(_SRC.rglob("*.py")):
        for doc in _docstrings(path):
            for example in parser.get_examples(doc):
                source = example.source.strip()
                if (
                    example.want.strip() in _EMPTY_WANTS
                    and _BARE_REGISTRY_GETTER.search(source)
                ):
                    rel = path.relative_to(_SRC.parent.parent).as_posix()
                    hits.append(f"{rel}: >>> {source}  -> {example.want.strip()}")
    return hits


def test_no_registry_getter_asserts_empty_registry() -> None:
    """Every ``*_drivers()``/``*_backends()`` doctest pins the registry's shape, never a bare ``{}``/``[]``."""
    offenders = _offending_examples()
    assert offenders == [], (
        "registry-getter doctests assert an empty registry (plugin-dependent, see #1962); assert "
        "the shape (isinstance + per-item check) instead:\n" + "\n".join(offenders)
    )
