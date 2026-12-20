"""Import-cost benchmarks: keep `import pyramids` cheap, and attribute it when it is not.

`import pyramids` runs `Config()` at module scope, which initialises GDAL and registers every
driver, and it imports `osgeo` transitively before that. A top-level import added anywhere in that
chain is paid by *every* consumer on *every* process start -- a CLI, a test session, a serverless
invocation -- so it is worth a regression guard of its own.

Two things make this module unlike the rest of the suite:

* **Each round needs a fresh interpreter.** An import is cached in `sys.modules` after the first
  one, so timing it in-process measures the first round and then nothing. Every round therefore
  shells out to a new interpreter, and `benchmark.pedantic` is used to keep the round count low
  (a process start is not free).
* **A baseline round is measured too.** Because the timing includes interpreter startup, the bare
  `python -c "pass"` cost is benchmarked alongside the real imports. The signal is the *delta*:
  if `import pyramids` and the baseline both rise, the runner got slower; if only the import rises,
  the package did.

The three benchmarks share the `import` group so a run prints them together and the delta is
readable directly off the comparison table.

A note for anyone running this locally and seeing minutes rather than milliseconds: that is a
machine problem, not a package one. The Windows loader can stall for hundreds of seconds resolving
the `_gdal` extension's DLL closure (~0.1s of CPU against ~450s of wall), while the same import
takes ~0.2s on every CI runner. `ci/measure-import-time.py` reports wall against CPU precisely so
the two can be told apart; this module only tracks the healthy-path cost over time.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

# Module-level marker so the whole file is deselected by the PR suite's `-m "not benchmark"`.
# Every test below also carries pytest-benchmark's own `@pytest.mark.benchmark(group=...)`, which
# would select on the same name -- this line is what keeps the gate honest if a future benchmark
# is added without a group, and tests/guards/test_benchmark_suite_is_marked.py enforces it.
pytestmark = pytest.mark.benchmark

ROUNDS = 3
"""Fresh interpreters per benchmark. Deliberately small: each round pays a full process start."""


def _run_source(source: str) -> None:
    """Execute `source` in a fresh interpreter, failing the benchmark if it does not exit cleanly.

    Args:
        source: Python source for `python -c`, e.g. `"import pyramids"`.

    Raises:
        AssertionError: If the child exits non-zero, with its stderr tail for diagnosis.
    """
    completed = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"`{source}` failed rc={completed.returncode}: {completed.stderr[-400:]}"
    )


def _time_source(benchmark, source: str) -> None:
    """Benchmark a fresh-interpreter run of `source` over `ROUNDS` rounds.

    Args:
        benchmark: pytest-benchmark's fixture.
        source: Python source for `python -c`.
    """
    benchmark.pedantic(
        _run_source, args=(source,), rounds=ROUNDS, iterations=1, warmup_rounds=0
    )


@pytest.mark.benchmark(group="import")
def test_interpreter_startup_baseline(benchmark):
    """Bare interpreter startup, the baseline the two import benchmarks are read against."""
    _time_source(benchmark, "pass")


@pytest.mark.benchmark(group="import")
def test_import_osgeo(benchmark):
    """`import osgeo` -- the GDAL bindings pyramids imports transitively, measured on its own."""
    _time_source(benchmark, "import osgeo")


@pytest.mark.benchmark(group="import")
def test_import_pyramids(benchmark):
    """`import pyramids` end to end, including the module-scope `Config()` driver registration."""
    _time_source(benchmark, "import pyramids")
