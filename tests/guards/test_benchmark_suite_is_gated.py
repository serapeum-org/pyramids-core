"""Guard: the benchmark suite stays under ``tests/`` and stays gated by its marker.

The suite used to live at the repo root, outside ``testpaths = ["tests"]``, and
``.github/workflows/benchmarks.yml`` was the only workflow that named it. Nothing a pull request
collected could reach it, so when #1838 removed the deprecated flat API across 246 files it
migrated every caller under ``tests/`` and left the benchmark suite calling methods that no longer
exist -- green on every PR check, broken on every post-merge run for a month (#1865).

#1865 moved it to ``tests/benchmarks/`` so a sweep of the test tree reaches it, and replaced the
path-based exclusion with a marker-based one. That swap is only safe while BOTH halves hold: the
suite must declare the marker, and every selector that collects the whole tree must deselect it.
Lose the first half and 39 timing runs join every pull request; lose the second and the same thing
happens from the other direction. Neither failure is visible locally -- the first shows up as a
slow PR job, the second as a slow PR job -- so they are asserted here.

These are CI/packaging facts with no importable unit, so this file is assertions rather than a test
module, in the style of ``test_workflow_policy.py``: each case fails if the change is reverted.

**What this does NOT assert.** It does not statically sweep ``tests/benchmarks/`` for use of the
removed flat API. ``test_no_flat_api_in_src.py`` records why that cannot work: the same method name
is canonical on an engine and deprecated on ``Dataset`` (``_IO.read_array`` against
``Dataset.read_array``), so resolving the receiver's class is required and AST-only prototypes
returned 124 and 651 candidates, nearly all of them correct code. The evidence that the suite calls
a live API is the suite running green, which ``benchmarks.yml`` does post-merge.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest
import yaml

# Pure text/AST/TOML inspection of committed config -- no osgeo, no built wheel -- so this belongs
# in the `core` selection alongside the other CI-wiring guards.
pytestmark = pytest.mark.core

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BENCH_DIR = _REPO_ROOT / "tests" / "benchmarks"
_LEGACY_BENCH_DIR = _REPO_ROOT / "benchmarks"
_PYPROJECT = _REPO_ROOT / "pyproject.toml"
_TESTS_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "tests.yml"
_PRE_COMMIT = _REPO_ROOT / ".pre-commit-config.yaml"

# The selector that collects the whole tree in pull-request CI is identified by this fragment
# rather than by line number, so the assertion survives the file being reordered.
_WHOLE_TREE_MARKER = "--ignore=tests/netcdf"


def _declared_markers(path: Path) -> set[str]:
    """Marker names in a module's ``pytestmark``, accepting the bare and the list forms.

    ``pytest.mark.benchmark`` and ``pytest.mark.filterwarnings(...)`` both appear, so a bare
    ``Attribute`` and a ``Call`` wrapping one each resolve to the marker's name. Overlaps slightly
    with ``test_marker_hygiene._module_markers``; kept local so this guard has no import edge onto
    another test module.
    """
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            continue
        items = (
            node.value.elts
            if isinstance(node.value, (ast.List, ast.Tuple))
            else [node.value]
        )
        for item in items:
            attr = item.func if isinstance(item, ast.Call) else item
            if isinstance(attr, ast.Attribute):
                names.add(attr.attr)
    return names


def _pixi_tasks() -> dict[str, str]:
    """The pixi task table, task name -> command string."""
    manifest = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    tasks = manifest["tool"]["pixi"]["tasks"]
    return {
        name: body["cmd"] if isinstance(body, dict) else body
        for name, body in tasks.items()
    }


def test_the_suite_lives_under_tests_and_not_at_the_repo_root():
    """``tests/benchmarks/`` holds the suite; the old repo-root ``benchmarks/`` is gone.

    Test scenario:
        The whole point of #1865 is that the suite sits inside ``testpaths``. A revert that puts it
        back at the root restores the blind spot that let #1838 break it unnoticed, and a partial
        revert that leaves both directories would collect the modules twice.
    """
    modules = sorted(p.name for p in _BENCH_DIR.glob("test_*.py"))

    assert modules, (
        f"no test_*.py under {_BENCH_DIR.relative_to(_REPO_ROOT)}. The benchmark suite must "
        f"live inside `testpaths = [\"tests\"]` so a sweep of the test tree reaches it -- that is "
        f"what #1865 fixed; moving it back out restores the blind spot that hid the #1838 breakage "
        f"for a month."
    )
    assert not _LEGACY_BENCH_DIR.is_dir(), (
        f"the repo-root `benchmarks/` directory is back alongside "
        f"{_BENCH_DIR.relative_to(_REPO_ROOT)}. Keep one home for the suite: modules in both places "
        f"are collected twice, and the root copy is outside `testpaths` where nothing reaches it "
        f"(#1865)."
    )


def test_every_benchmark_module_declares_the_benchmark_marker():
    """Each ``tests/benchmarks/test_bench_*.py`` carries ``pytest.mark.benchmark``.

    Test scenario:
        The marker is the only thing keeping 39 timing runs out of pull-request CI now that the
        path no longer does it. A module added without it is selected by every whole-tree run, and
        the symptom -- a slower PR job -- is one nobody traces back to a missing marker.
    """
    # `test_*.py`, not `test_bench_*.py`: pytest's default `python_files` decides what is collected
    # and this repo does not override it, so a module under this directory named anything else is
    # collected by the pull-request suite just the same. Narrowing the glob to the current naming
    # habit would leave the guard green on the one case it exists to catch.
    unmarked = sorted(
        p.name
        for p in _BENCH_DIR.glob("test_*.py")
        if "benchmark" not in _declared_markers(p)
    )

    assert not unmarked, (
        f"these benchmark modules do not declare the `benchmark` marker: {unmarked}. Add "
        f"`pytestmark = pytest.mark.benchmark` at module level (append it to the existing list if "
        f"the module already declares one, as test_bench_netcdf.py does). Without it the module "
        f"runs in every pull request, because the suite is now gated by the marker and not by its "
        f"path (#1865)."
    )


def test_the_marker_is_registered():
    """``benchmark`` is registered in ``[tool.pytest.ini_options] markers``.

    Test scenario:
        The name is shared with pytest-benchmark's own ``@pytest.mark.benchmark(group=...)``, so
        the suite selects correctly even unregistered -- but an unregistered marker fails under
        ``--strict-markers``, and the registration is where the deselection contract is written
        down for anyone reading the config.
    """
    manifest = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    markers = manifest["tool"]["pytest"]["ini_options"]["markers"]

    assert any(m.split(":")[0].strip() == "benchmark" for m in markers), (
        "the `benchmark` marker is not registered in [tool.pytest.ini_options] markers. Add it: it "
        "is what `-m \"not benchmark\"` deselects on, and an unregistered marker fails under "
        "--strict-markers (#1865)."
    )


@pytest.mark.parametrize("task", ["main", "test-all", "test-fast"])
def test_the_whole_tree_pixi_tasks_deselect_it(task: str):
    """The pixi tasks that collect the whole tree pass ``not benchmark``.

    Args:
        task: Name of the pixi task whose selector must exclude the suite.

    Test scenario:
        `main` and `test-all` both collect all of `tests/`, so each would now pick up the 39 timing
        runs. The other tasks select positively (`plot`, `interop`) or name a path, so they cannot
        reach the directory and are deliberately not asserted here.
    """
    cmd = _pixi_tasks()[task]

    assert "not benchmark" in cmd, (
        f"the `{task}` pixi task collects the whole test tree but does not deselect the benchmark "
        f"suite, so it now runs 39 timing runs as part of an ordinary test run. Add "
        f"`not benchmark` to its `-m` expression (#1865). Current command: {cmd}"
    )


def test_a_pull_request_still_executes_the_suite_once():
    """tests.yml carries a `benchmark_smoke` target that runs the suite with timing disabled.

    Test scenario:
        Deselecting the suite everywhere leaves a gap this directory's whole history is about: a pull
        request would never EXECUTE these bodies, which is how #1838 removed an API they called and
        left them broken for a month with every check green. Collection does not close that gap --
        pytest imports a module to collect it but never runs a body, and the breakage was an
        `AttributeError` inside the bodies. Only running them catches it, which is what this target
        does with `--benchmark-disable`: one call per body, no calibration.
    """
    parsed = yaml.safe_load(_TESTS_WORKFLOW.read_text(encoding="utf-8"))
    targets = parsed["jobs"]["extras-package"]["strategy"]["matrix"]["target"]
    smoke = [t for t in targets if t.get("name") == "benchmark_smoke"]

    assert smoke, (
        "tests.yml's extras-package matrix has no `benchmark_smoke` target. Without it no pull "
        "request executes the benchmark suite -- the suite is deselected from every ordinary run by "
        "the `benchmark` marker, so a removed API it calls would again surface only after the merge "
        "(#1865). Restore the target rather than relying on collection, which never runs a body."
    )
    for target in smoke:
        assert target.get("markexpr") == "benchmark", (
            f"`benchmark_smoke` must select the suite with `-m benchmark`, not "
            f"{target.get('markexpr')!r} (#1865)."
        )
        assert "--benchmark-disable" in str(target.get("strict", "")), (
            f"`benchmark_smoke` must pass `--benchmark-disable`, or it pays full pytest-benchmark "
            f"calibration on every pull request instead of calling each body once -- measured 75s "
            f"against 10.5s. Its flags are {target.get('strict')!r} (#1865)."
        )
        assert target.get("env") == "e2e", (
            f"`benchmark_smoke` must run in the `e2e` env: three benchmarks measure the lazy/dask "
            f"path and need the pyramids-lazy backend, which no other core env installs (#1834). "
            f"It names {target.get('env')!r} (#1865)."
        )


def test_the_pull_request_test_matrix_deselects_it():
    """tests.yml's whole-tree step passes ``not benchmark``.

    Test scenario:
        This is the one CI selector that collects all of `tests/` -- every other one is positive
        (`core`, `plot`, `parquet`, `e2e`, `interop`, `live or vfs`) or path-scoped. Benchmarks are
        deliberately not pull-request work: they publish history to gh-pages and measure nothing
        reliable on a shared runner.
    """
    parsed = yaml.safe_load(_TESTS_WORKFLOW.read_text(encoding="utf-8"))
    steps = [
        step
        for job in parsed["jobs"].values()
        for step in (job.get("steps") or [])
        if _WHOLE_TREE_MARKER in str(step.get("run", ""))
    ]

    assert steps, (
        f"no step in tests.yml runs pytest with `{_WHOLE_TREE_MARKER}`. That step is the one which "
        f"collects the whole test tree; if it was renamed or restructured, point this guard at its "
        f"replacement rather than deleting the assertion (#1865)."
    )
    for step in steps:
        assert "not benchmark" in step["run"], (
            f"tests.yml's whole-tree pytest step does not deselect the benchmark suite, so every "
            f"pull request now runs 39 timing runs. Add `not benchmark` to its `-m` expression "
            f"(#1865). Step: {step.get('name') or step['run'][:80]}"
        )


def test_the_benchmark_task_targets_the_relocated_suite():
    """The ``benchmark`` pixi task selects the suite by path and by marker.

    Test scenario:
        The task is what `benchmarks.yml` runs. After the move it must point at
        `tests/benchmarks`, and it must select `-m benchmark` -- without the marker it would
        collect the directory's modules but pytest-benchmark's `--benchmark-only` would be the only
        thing narrowing the run.
    """
    cmd = _pixi_tasks()["benchmark"]

    assert "tests/benchmarks" in cmd, (
        f"the `benchmark` pixi task does not point at tests/benchmarks, so `benchmarks.yml` -- "
        f"which runs this task -- would collect nothing after the #1865 move. Current command: {cmd}"
    )
    assert "-m benchmark" in cmd, (
        f"the `benchmark` pixi task does not select `-m benchmark`, so it relies on the path alone "
        f"and would silently widen if the directory ever holds a non-benchmark helper test. "
        f"Current command: {cmd}"
    )


def test_the_pre_commit_pytest_hook_deselects_it():
    """The `pytest-check` hook passes `not benchmark`.

    Test scenario:
        The hook sets `pass_filenames: false` and names no path, so it falls back to `testpaths` and
        reaches the suite. It is the maintainer's local commit gate and `lint.yml` SKIPs it, so CI
        never reveals the cost: unlike the parallel `test-fast` task this run is serial, so
        pytest-benchmark is active and every benchmark pays full calibration on every commit.
    """
    config = yaml.safe_load(_PRE_COMMIT.read_text(encoding="utf-8"))
    hooks = [
        hook
        for repo in config["repos"]
        for hook in (repo.get("hooks") or [])
        if hook.get("id") == "pytest-check"
    ]

    assert hooks, (
        "no `pytest-check` hook in .pre-commit-config.yaml. If it was renamed, point this guard at "
        "its replacement rather than dropping the assertion -- a whole-tree pytest hook with "
        "`pass_filenames: false` falls back to `testpaths` and collects the benchmark suite (#1865)."
    )
    for hook in hooks:
        assert "not benchmark" in str(hook.get("entry", "")), (
            f"the `pytest-check` pre-commit hook does not deselect the benchmark suite, so every "
            f"commit that runs the hooks pays for 39 timing runs. Add `not benchmark` to its `-m` "
            f"expression (#1865). Entry: {hook.get('entry')}"
        )
