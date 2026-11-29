"""Guard: the supported-CPython set is declared once and never drifts across CI.

The source of truth is the pyproject ``[tool.pixi.environments]`` ``py3NN`` environments. Every
other place that must list the same set is checked against it here:

* the ``[tool.cibuildwheel]`` ``build`` table, and
* each CI workflow matrix line tagged with a trailing ``# python-matrix`` comment
  (``tests.yml``, ``pip-audit.yml``, ``pure-wheel-test.yml``).

Adding or dropping a Python in one place and forgetting another is the recurring footgun this
test exists to stop: without it a Python silently stops being built or tested. The fix when this
fails is to make every listed location agree with the pyproject ``py3NN`` set.

Single-version matrices (e.g. a ``["3.13"]`` smoke leg) are intentionally NOT tagged, so they are
left alone.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_MARKER = "# python-matrix"
_MINOR = re.compile(r"(?:py3|cp3|3\.)(\d{2})")
_EXPECTED_MARKED_FILES = {"tests.yml", "pip-audit.yml", "pure-wheel-test.yml"}


def _minors(text: str) -> set[int]:
    """Return the CPython minor versions mentioned in ``text`` (e.g. ``py311``/``3.11`` -> 11)."""
    return {int(m) for m in _MINOR.findall(text)}


def _pyproject() -> dict:
    return tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _source_minors() -> set[int]:
    """The supported set: pyproject pixi ``py3NN`` environment names."""
    envs = _pyproject()["tool"]["pixi"]["environments"]
    return {int(name[3:]) for name in envs if re.fullmatch(r"py3\d{2}", name)}


def _marked_lines() -> list[tuple[str, int, set[int]]]:
    """Every ``# python-matrix``-tagged workflow line as (relpath, lineno, minor-set)."""
    out: list[tuple[str, int, set[int]]] = []
    for wf in sorted((_ROOT / ".github" / "workflows").glob("*.yml")):
        for lineno, line in enumerate(wf.read_text(encoding="utf-8").splitlines(), 1):
            if _MARKER in line:
                rel = wf.relative_to(_ROOT).as_posix()
                out.append((rel, lineno, _minors(line.split(_MARKER)[0])))
    return out


def test_source_is_nonempty() -> None:
    """The pyproject pixi py3NN environments define a non-empty supported set."""
    assert _source_minors(), "no py3NN pixi environments found in pyproject.toml"


def test_cibuildwheel_build_matches_source() -> None:
    """The cibuildwheel build table lists exactly the pyproject-declared CPythons."""
    build = _pyproject()["tool"]["cibuildwheel"]["build"]
    got = {int(m.group(1)) for b in build if (m := re.match(r"cp3(\d{2})", b))}
    assert got == _source_minors(), (
        f"cibuildwheel build {sorted(got)} != pixi envs {sorted(_source_minors())}"
    )


def test_expected_workflow_matrices_are_tagged() -> None:
    """The known full-set CI matrices still carry their # python-matrix marker."""
    marked_files = {rel.split("/")[-1] for rel, _, _ in _marked_lines()}
    missing = _EXPECTED_MARKED_FILES - marked_files
    assert not missing, f"missing # python-matrix marker in: {sorted(missing)}"


def test_tagged_matrices_match_source() -> None:
    """Every # python-matrix-tagged CI line lists exactly the pyproject-declared CPythons."""
    source = _source_minors()
    drift = [
        f"{rel}:{lineno} lists {sorted(got)}"
        for rel, lineno, got in _marked_lines()
        if got != source
    ]
    assert not drift, "python matrix drift vs pixi envs {src}:\n  {rows}".format(
        src=sorted(source), rows="\n  ".join(drift)
    )
