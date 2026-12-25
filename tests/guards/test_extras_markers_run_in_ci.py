"""Guard: every extras marker is executed by at least one CI job (no marker runs nowhere).

This is the check that would have caught the ``stac`` suite running in zero CI jobs: an extras
marker that has tests but no CI job that selects it in an environment that installs its dependency
**skips silently in every run** — green, folded into the skip count, undiscovered for months. This
guard turns that into a loud, same-PR failure. See ``docs/how-to/testing.md`` for the mechanism.

Dependency-free (``re`` + ``tomllib`` only) so it runs in the bare-wheel ``-m core`` job too.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest

from tests._marks import EXTRA_MARKERS

pytestmark = pytest.mark.core

_REPO = Path(__file__).resolve().parents[2]
_WORKFLOW = _REPO / ".github" / "workflows" / "tests.yml"
_PYPROJECT = _REPO / "pyproject.toml"

# Markers executed by the main-package job rather than the extras-package matrix:
#  - "lazy": the py3XX matrix envs carry the `lazy` feature and the main pytest step does not
#    exclude lazy, so lazy-marked tests run there for real;
#  - "interop" / "plot": run by the dedicated `interop-tests` / `plot` steps of the main-package job;
#  - "zarr": every zarr-marked test also carries `interop`, so the `interop-tests` step selects it,
#    and the py3XX envs carry the `lazy` feature whose `[tool.pixi.feature.lazy.dependencies]`
#    declares `zarr = ">=3"` -- so those tests run with zarr really installed, not skipped.
# Each entry is validated against the live config by test_main_package_marker_allowlist_is_not_stale.
_MAIN_PACKAGE_MARKERS = {"lazy", "interop", "plot", "zarr"}


def _workflow_text() -> str:
    return _WORKFLOW.read_text(encoding="utf-8")


def _extras_targets() -> list[dict[str, str]]:
    """Parse the extras-package matrix targets into ``{name, env, paths, markexpr, strict}`` dicts.

    Dependency-free line parse scoped to the ``extras-package:`` job block (targets are block-style
    YAML). Only a lowercase ``- name:`` line starts a target, so the job's step names ("Set up
    Python", "Run ... tests") are not mistaken for targets.
    """
    block = re.search(
        # End the region at the next key indented <= 2 spaces (a sibling job header like
        # `  another-job:`, or a column-0 top-level key) or EOF — not only at column 0, so a job
        # added after extras-package cannot bleed into the parsed region.
        r"^  extras-package:.*?(?=^\s{0,2}\S|\Z)",
        _workflow_text(),
        re.MULTILINE | re.DOTALL,
    )
    region = block.group(0) if block else _workflow_text()
    targets: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in region.splitlines():
        name = re.match(r"\s*- name:\s*([a-z][a-z0-9_]*)\s*$", line)
        if name:
            current = {"name": name.group(1)}
            targets.append(current)
            continue
        if current is not None:
            for key in ("env", "paths", "markexpr", "strict"):
                field = re.match(rf'\s*{key}:\s*"?([^"\n]*)"?\s*$', line)
                if field:
                    current[key] = field.group(1).strip()
    return targets


def _markexpr_markers(markexpr: str) -> set[str]:
    """Marker tokens a ``markexpr`` selects positively (drops the boolean operators)."""
    return {
        tok
        for tok in re.findall(r"[a-z_]+", markexpr)
        if tok not in {"not", "and", "or"}
    }


def _mark_name(node: ast.expr) -> str | None:
    """Return ``<name>`` for a ``pytest.mark.<name>`` (or ``...(...)``) node, else ``None``."""
    if isinstance(node, ast.Call):
        node = node.func
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "mark"
    ):
        return node.attr
    return None


def _file_markers(path: Path) -> set[str]:
    """Marker names applied in ``path`` as real decorators or a ``pytestmark`` assignment.

    Uses ``ast`` (like ``test_marker_hygiene``) so a ``pytest.mark.<name>`` that appears only in a
    comment, docstring, or string literal is not miscounted as an active marker.
    """
    names: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for decorator in node.decorator_list:
                name = _mark_name(decorator)
                if name:
                    names.add(name)
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "pytestmark"
            for target in node.targets
        ):
            value = node.value
            elts = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
            names.update(name for name in map(_mark_name, elts) if name)
    return names


def _markers_under(paths: str) -> set[str]:
    """Extras markers carried by test files under a target's ``paths`` (what the job runs)."""
    found: set[str] = set()
    for part in paths.split():
        root = _REPO / part
        for file in [root] if root.is_file() else root.rglob("test_*.py"):
            found |= _file_markers(file)
    return found & set(EXTRA_MARKERS)


def _markers_run_in_ci() -> set[str]:
    """Extras markers a CI job actually SELECTS — via markexpr, or a test under the target's path."""
    covered = set(_MAIN_PACKAGE_MARKERS)
    for target in _extras_targets():
        covered |= _markexpr_markers(target.get("markexpr", ""))
        if target.get("paths"):
            covered |= _markers_under(target["paths"])
    return covered


def test_every_extras_marker_is_run_by_a_ci_job():
    """Each registered extras marker must be *selected* by some CI job, not silently skipped."""
    missing = set(EXTRA_MARKERS) - _markers_run_in_ci()
    assert not missing, (
        f"these extras markers run in NO CI job: {sorted(missing)}. A marker with tests but no job "
        f"that selects them skips silently in every run (what happened to `stac`). Extend an "
        f"extras-package target in .github/workflows/tests.yml so the marker is selected — via "
        f"`markexpr`, or a `paths` that contains the marker's tests — or, if it runs in the "
        f"main-package job, add it to _MAIN_PACKAGE_MARKERS with a justification. A target merely "
        f"*named* after the marker no longer counts; the job must select it. See docs/how-to/testing.md."
    )


def test_main_package_marker_allowlist_is_not_stale():
    """The _MAIN_PACKAGE_MARKERS allow-list must still match how the workflow/envs are wired."""
    text = _workflow_text()
    assert "interop" in text, (
        "the main-package job no longer references interop; _MAIN_PACKAGE_MARKERS is stale"
    )
    assert "plot" in text, (
        "the main-package job no longer references plot; _MAIN_PACKAGE_MARKERS is stale"
    )
    envs = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["tool"]["pixi"][
        "environments"
    ]
    py_envs = [name for name in envs if re.fullmatch(r"py3\d+", name)]
    assert py_envs, "no py3XX pixi environments found to carry the lazy feature"
    for name in py_envs:
        features = (
            envs[name].get("features", []) if isinstance(envs[name], dict) else []
        )
        assert "lazy" in features, (
            f"env {name} no longer carries the `lazy` feature; `lazy` main-matrix coverage is stale"
        )

    # `zarr` rides on the same feature: the allow-list entry is only honest while that feature
    # still installs zarr, otherwise zarr-marked tests skip silently in every main-package run --
    # the `stac` failure this module exists to prevent.
    lazy_deps = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["tool"]["pixi"][
        "feature"
    ]["lazy"]["dependencies"]
    assert "zarr" in lazy_deps, (
        "the `lazy` pixi feature no longer declares zarr, so zarr-marked tests would skip "
        "silently in the main-package job; `zarr` in _MAIN_PACKAGE_MARKERS is stale"
    )


# The gate that keeps the win-64 `pixi-*` caches unwritten. Asserted as a substring rather than an
# exact line so the expression may be reformatted, but not weakened to cache on every runner.
_WINDOWS_CACHE_GATE = "startsWith(matrix.os, 'windows')"


def _job_block(job: str) -> str:
    """The ``tests.yml`` block for `job`, from its key to the next top-level job key."""
    text = _workflow_text()
    start = re.search(rf"^  {re.escape(job)}:$", text, re.M)
    assert start, f"job `{job}` not found in .github/workflows/tests.yml"
    rest = text[start.end() :]
    nxt = re.search(r"^  [A-Za-z0-9_-]+:$", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


def test_matrix_jobs_do_not_cache_pixi_envs_on_windows():
    """The matrix jobs must not cache pixi envs on Windows, so the wheel caches fit (#1795)."""
    for job in ("main-package", "extras-package"):
        block = _job_block(job)
        assert _WINDOWS_CACHE_GATE in block, (
            f"the {job} job must gate its pixi cache on the runner (`{_WINDOWS_CACHE_GATE}`). "
            f"Caching pixi envs on Windows refills the win-64 family — 9 entries, 4.130 GiB of a "
            f"10 GB repository quota — which evicts every srcbuild-*/vcpkg-* wheel download cache, "
            f"so each wheel build re-fetches its pinned tarballs and one upstream 5xx breaks the "
            f"release (#1795). Gate it, do not drop other cache sites: entries are keyed on "
            f"(lock digest, arch, environments digest), so a site sharing an env+arch frees nothing."
        )
        assert not re.search(r"^\s*cache: true\s*$", block, re.M), (
            f"the {job} job has a bare `cache: true`, which caches pixi envs on every runner "
            f"including Windows and reopens #1795. Gate it on the runner instead."
        )
