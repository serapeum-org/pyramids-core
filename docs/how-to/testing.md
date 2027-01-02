# Testing in CI

This page describes how the pyramids test suite is sliced in CI, which optional
dependencies each slice exercises, and how to reproduce any CI job locally.

## One picture

```
              ┌────────────────────────────────────────────────────┐
              │              .github/workflows/tests.yml           │
              ├──────────────────────┬─────────────────────────────┤
              │   main-package       │   extras-package            │
              │                      │                             │
              │   one job for each   │   one job for each          │
              │   OS × py-version    │   OS × extra                │
              │                      │                             │
              │   env: py311 … py315 │   env: dev / e2e /          │
              │                      │        parquet / bare       │
              │   suite: full repo   │                             │
              │                      │                             │
              │   gate: cov ≥ 88%    │   suite: one sub-dir        │
              │                      │   gate: cov ≥ 0 %           │
              └──────────────────────┴─────────────────────────────┘
```

Everything converges on Codecov; Codecov merges every upload for a given commit
SHA and shows the combined coverage on the dashboard.

Every test step runs in parallel, on every system, with `-n auto --dist loadfile`: one worker for each core, and
all the tests of one file on the same worker. A test may therefore not depend on a test in another file, nor change a
file that others read.

`tests/_environment.py` keeps the cloud credentials of the person who runs the tests out of them, those in the
environment and those in `~/.aws`, and switches the network of PROJ off. It also applies to the example notebooks,
through `docs/examples/conftest.py`. A datum shift is then computed without the grids that PROJ can download, so allow
for a metre or so when a test compares one with a number.

A pull request runs Linux with every Python, and Windows with the oldest and the newest. `main` runs every Python on
Linux, Windows and macOS. When a job fails on `main`, or runs out of time, the workflow opens an issue, or adds
a comment to the open one. Three scheduled workflows do the same for a scheduled run: the weekly live tests
(`live-tests.yml`), the weekly ICU pin check (`icu-pin-check.yml`) and the daily cache prune (`prune-caches.yml`).
Each has its own issue title, and they share the script in `report-failure.yml`. The weekly `pip-audit.yml` opens no
issue.

## The optional-dependency groups

pyramids ships a minimal core plus five opt-in extras declared in
[`pyproject.toml`](https://github.com/serapeum-org/pyramids-core/blob/main/pyproject.toml) under
`[project.optional-dependencies]`. Each extra turns on a feature family:

| Extra | Headline dep(s) | Turns on |
| --- | --- | --- |
| `viz` | `cleopatra` | Plotting helpers, basemaps |
| `parquet` | `pyarrow` | Eager GeoParquet I/O. Lazy `LazyFeatureCollection` needs `pyramids-lazy[parquet]` |

The lazy backend is **not** an extra either: `pyramids-lazy` is a plugin, installed by name. It is
declared in the dev-only `lazy` dependency-group so the `dev` / CI environments install it for
core's backend-gated tests, which the same-named pixi feature maps to.

The labeled-array interop is **not** an extra: pyramids is GDAL-backed, so that library is a
peer for the `to_xarray` / `from_xarray` methods only — `pip install xarray`
directly. It is still wired as a pixi *feature* (`[tool.pixi.feature.interop]`) so the
`dev` / CI environments have it to exercise those code paths.

End-users install exactly what they need:

```bash
pip install "pyramids-lazy"                # lazy raster + NetCDF + kerchunk (the backend)
pip install "pyramids-core[parquet]"       # eager GeoParquet (pyarrow)
pip install "pyramids-lazy[parquet]"       # lazy vector / GeoParquet (dask-geopandas)
```

## The pixi environments

Each extras group has a dedicated pixi env with the same name as the extra
(minus the `pyramids-core[…]` wrapping). The envs share `solve-group = "default"`
so incremental solves stay cheap (~8–15 s when adding one extra on top of `dev`).

| Pixi env | What it contains |
| --- | --- |
| `dev` | Core + `viz` + `interop` + `lazy`. The "everything except heavy natives" env. |
| `lazy` | `dev` + the Dask/Zarr lazy stack and the HDF5-linking bits from conda-forge (kerchunk, h5py — pinned to hdf5 1.14). |
| `parquet` | `dev` + `[parquet]` + `pyramids-lazy[parquet]` (PyPI wheels). Runs eager and lazy GeoParquet tests. |
| `py311` / `py312` / `py313` / `py314` | Same as `dev`, pinned Python. What `main-package` CI uses. |
| `docs` | Everything needed to build the MkDocs site and execute its notebooks, incl. pyramids-lazy. |
| `notebook` | Jupyter + viz only. Used to validate the example notebooks. |

Why some deps are duplicated between `[project.optional-dependencies]` and
`[tool.pixi.feature.*.dependencies]`: the PyPI extra controls what `pip install`
pulls in, while the pixi feature controls what conda-forge resolves for local
development. They coincide in name but they serve different audiences. We only
duplicate a dep between the two blocks when conda-forge needs a different pin
than PyPI — for example the lazy feature pins `hdf5 = "1.14.*"` and a
specific `netcdf4` build string so the HDF5 shared library matches
`libgdal-netcdf` on Windows. See [ADR-HDF5](../adr/) (or the inline comment in
`pyproject.toml`) for the full story.

## What tests run where

| Where in `tests/` | Requires | Main-package CI | Extras-package CI | Local env |
| --- | --- | --- | --- | --- |
| `tests/base/` | core | ✅ | — | `dev` |
| `tests/config/` | core | ✅ | — | `dev` |
| `tests/dataset/` (excl. sub-dirs below) | core | ✅ | — | `dev` |
| `tests/dataset/cog/` | core | ✅ | — | `dev` |
| `tests/dataset/ops/` (excl. lazy sub-dir) | core + parts of `lazy` | ✅ | — | `dev` |
| `tests/dataset/ops/lazy/` | `lazy` | ✅ | — | `dev` |
| `tests/dataset/collection/` | `lazy` (+ kerchunk seam, auto-skip) | ✅ | — | `dev` |
| `tests/dataset/ops/test_zonal_stats.py` | core | ✅ | — | `dev` |
| `tests/dataset/stac/test_stac.py` | core (duck-typed, no pystac dep) | ✅ | — | `dev` |
| `tests/feature/` (excl. `lazy/`) | core + `parquet` (some) | ✅ | — | `dev` |
| `tests/netcdf/` (excl. `lazy/`) | `interop` | ✅ (interop-tests step) | — | `dev` |
| `tests/netcdf/ugrid/` | `interop` | ✅ | — | `dev` |

The dask-vector and NetCDF-lazy suites (`tests/feature/lazy/`, `tests/netcdf/lazy/`) moved to the
`pyramids-lazy` repository with the op bodies and run in that repository's CI.

"Skips" in the main-package column means the tests are tagged or guarded so
they self-skip when the extra's headline dep is missing. They *run* fully
(no skip) in the corresponding extras-package job.

## No silent skips

A skipped test is invisible: it folds into "N skipped", CI stays green, and a whole marker can run
in no job for months unnoticed — which is exactly what happened to the `stac` suite. It was tagged
`core`, and the tests needing the real `pystac-client` were installed in no CI test env: the
mock-client tests still ran in the main job, but the **real-dependency** coverage skipped in every
job while reading as passing. Four mechanisms make that impossible:

1. **Marker-routing.** Every extras marker runs in a CI job whose environment installs its
   dependency (the `extras-package` matrix in `.github/workflows/tests.yml`), so the tests
   *execute* rather than skip. `parquet` runs via `pytest -m parquet` in the `parquet` env; the
   whole `stac` suite runs in the `dev` env (which carries `pystac-client`); `lazy` / `interop` /
   `plot` run in the main-package job.
2. **`--strict-extra-skips`.** The per-extra jobs whose env carries every dependency their selected
   tests need pass this `pytest` flag (defined in `tests/conftest.py`). It turns any skip whose
   reason says a dependency is "not installed" into a hard failure — so a mis-routed or mis-marked
   test that would silently skip in the job that *owns* its dependency makes CI red instead. It is
   a CLI flag (never an env var, per the marker-only convention) and is off by default, so ordinary
   and local runs still skip cleanly on a partial install.
3. **A coverage guard.** `tests/guards/test_extras_markers_run_in_ci.py` asserts that every
   registered extras marker (`tests/_marks.py::EXTRA_MARKERS`) is run by some CI job. Add a marker
   with no job and the guard fails that PR — the check that would have caught `stac` on day one.
4. **The extras-gate tracer.** The first three catch a *marked* test that runs nowhere. The
   remaining hole is the opposite one: a test that needs an extra but declares **no** marker. It
   passes the main job, whose selector only *excludes* markers, and is then picked up by the
   extras-free wheel legs, whose selector names `core` *positively* — so it fails after merge, not
   on the pull request. `tests/_extras_tracer.py` wraps `require_optional` (the one helper every
   `import_<package>` guard delegates to), records which test was running when a gate fired, and
   fails the run naming each test that lacks the matching marker:

   ```text
   ============================= extras-gate tracer ==============================
     tests/cli/test_x.py::test_writes_png  ->  add @pytest.mark.plot
   ```

   It watches the *call*, so it follows indirection a source scan cannot — a test driving the CLI
   names the capability only in a string literal. A test that trips a gate on purpose, to assert the
   missing-dependency error, declares `@pytest.mark.core_only` and is exempt; so are `benchmark`
   tests, which no `core` leg selects. The tracer reports but never adds a marker and never skips.

**Genuinely-absent native capabilities** — ones no Python package can supply — use `xfail`, not
`skip`, so they stay visible. The OGR Parquet vector driver (`libgdal-arrow-parquet`) is the
current example: `tests/feature/test_tile_strategy.py::TestRowGroupParquet` is
`xfail(strict, condition="driver absent")`. It runs, is reported as *xfailed* (not hidden in the
skip count), and flips to a failure the moment the driver loads — forcing the stale exception out.
Tracked in #457.

## Running each slice locally

### Full suite in the minimal dev env

```bash
pixi run -e dev main                 # "main" task: pytest -m 'not plot and not interop'
pixi run -e dev plot                 # plot tests only
pixi run -e dev interop-tests        # interop-marker tests only
pixi run -e dev test-all             # everything in one go
```

Add `-n auto --dist loadfile` to any of these to run it in parallel, as CI does.

### Each extras env, scoped to the directory CI runs there

```bash
pixi run -e lazy    pytest -vvv tests/dataset/ops/lazy
pixi run -e parquet pytest -vvv -m "parquet and not live" --strict-extra-skips
pixi run -e dev     pytest -vvv tests/stac tests/dataset/stac --strict-extra-skips
```

These mirror the `extras-package` matrix entries. `--strict-extra-skips` is how the `parquet` and
`stac` jobs fail on a missing-dependency skip (see "No silent skips"); run them with the flag to
reproduce CI exactly. If these pass locally and `dev` passes too, CI should be green.

The example notebooks that need the pyramids-lazy backend are skipped by the `notebooks` task and run
by the `lazy_notebooks` matrix entry instead. To run one of them:

```bash
pixi run -e e2e pytest --nbval --nbval-lax docs/examples/dask/overview.ipynb
```

### First-time install

```bash
pixi install -e dev
# Opt in to the extras you need to hack on:
pixi install -e lazy
pixi install -e parquet
```

Each extras env reuses the `default` solve group, so adding one on top of an
existing `dev` install is 8–15 s per env (not a full re-solve).

## Markers

Every optional-dependency group has a registered pytest marker of the same name
(underscored where the extra uses a hyphen — pytest markers must be valid Python
identifiers):

| Marker | Maps to extra |
| --- | --- |
| `@pytest.mark.plot` | `viz` (plotting / basemap tests) |
| `@pytest.mark.lazy` | `lazy` |
| `@pytest.mark.interop` | the interop peer dep (pixi feature, not an extra) |
| `@pytest.mark.netcdf_lazy` | `lazy` (kerchunk + h5py) |
| `@pytest.mark.parquet` | `parquet` |
| `@pytest.mark.stac` | `stac` |
| `@pytest.mark.zarr` | zarr alone (narrower than `lazy`, which also needs dask) |

`tests/conftest.py` runs a `pytest_collection_modifyitems` hook that, for each
test tagged with one of these markers, auto-applies the matching
`pytest.mark.skipif` when the extra's headline dep isn't importable. This means
a test author writes:

```python
@pytest.mark.netcdf_lazy
def test_kerchunk_roundtrip(tmp_path):
    ...
```

and it runs wherever `[lazy]` is installed (the `lazy` env, and `dev` —
`lazy` now ships kerchunk + h5py), auto-skipping only where those are
absent. No manual `skipif` is required.

A test file that needs the optional package itself imports it with a guard, because pytest imports every file
before it looks at the markers:

```python
try:
    import xarray as xr
except ImportError:  # the `interop` marker skips the tests that need it
    xr = None


@pytest.mark.interop
def test_uses_xarray(): ...
```

Put the marker on the tests or classes that need the package, not on the whole file, so the others still run
without it. Do not use `pytest.importorskip`: `-m` cannot select such a test, and no job notices when it never
runs. `tests/guards/test_marker_hygiene.py` fails on it, and on an import without a guard.

The hook applies the `requires_<extra>` decorators of `tests/_marks.py`. Do not put one on a test in place of the
marker, because `-m` cannot see it. Use one in addition to the marker for a narrower need, such as
`requires_dask_dataframe`. The benchmarks carry `requires_interop` alone, so that `-m interop` does not start them.
(The `parquet_lazy` marker was retired from core when the lazy vector tests moved to `pyramids-lazy`; it lives there
now.)

### Filtering

```bash
pytest -m netcdf_lazy                           # only netcdf-lazy-tagged tests
pytest -m "not (viz or lazy or interop or ...)"  # drop every extras-gated test
pytest -m "netcdf_lazy and not slow"            # compose with other markers
```

## Fixtures and their GDAL sidecars

GDAL keeps some things about a raster in a second file, `<raster>.aux.xml`: a colour table or an attribute table that
the format cannot hold, but also statistics it computed while a test read the raster.

- If your test opens a fixture for writing, or adds overviews to it, copy it to `tmp_path` first. Other tests read the
  same file, maybe at the same moment.
- If your fixture needs its sidecar, commit both. git shows a new sidecar under `tests/data` as untracked. All other
  `*.xml` files in the repository are ignored.
- You do not have to clean up what the tests generate. `tests/_sidecars.py` removes the sidecars that a run added.
- `tests/guards/test_fixture_sidecars.py` fails when a tracked raster has a sidecar that git does not track. Either it
  was forgotten, or a run was killed before it could clean up, or another run has not finished yet. If no run is left,
  list the files, and delete them if none is yours:

```bash
git clean -n -- "tests/data/*.aux.xml"   # list
git clean -f -- "tests/data/*.aux.xml"   # delete
```

## The options of the command line

`tests/cli/cli_options.txt` lists every option of every command, and whether it is required or its default.
`tests/cli/test_cli_options.py` compares it with the parser. When you add or change an option, the test fails and names
the lines that differ. Put them in the file if the change is intended.

## Coverage

The `main-package` job enforces a **88 % line + branch gate** (`--cov-fail-under=88`
in `.github/workflows/tests.yml`). The `extras-package` jobs pass
`--cov-fail-under=0` because each one is intentionally narrow-scope and its
partial coverage would tank the gate on its own. Both job types upload their
`coverage.xml` to Codecov; Codecov merges them by commit SHA and reports one
combined number on the PR.

If you want a merged number gated in CI itself (rather than relying on
Codecov's dashboard), see the follow-up notes in the PR that added the
extras-package matrix — adding a `coverage-combine` job that downloads each
job's `.coverage` artifact, runs `coverage combine`, and enforces a single
`--fail-under` against the merged total is the standard pattern.

## Benchmarks

The micro-benchmark suite lives in `tests/benchmarks/` (eight `test_bench_*.py` modules) and runs via
the `benchmark` pixi task:

```bash
pixi run -e e2e benchmark            # pytest tests/benchmarks -m benchmark --benchmark-only …
```

Use `e2e`, not `dev`: three of these benchmarks measure the lazy/dask path, and `e2e` is the only core
test environment that installs the pyramids-lazy backend (#1834).

The suite sits **inside** `testpaths = ["tests"]` so a sweep of the test tree reaches it — it used to
live at the repo root, outside that tree, and spent a month calling an API that #1838 had deleted
because no pull request ever collected it (#1865). What keeps it out of ordinary runs is the
**marker**, not the path: every module declares `pytestmark = pytest.mark.benchmark`, and every
selector that collects the whole tree passes `-m "not benchmark"` — the `main`, `test-all` and
`test-fast` tasks, the pull-request test matrix, and the `pytest-check` pre-commit hook. The rule
to remember when adding one: a pytest invocation with no path argument falls back to `testpaths`
and therefore reaches the benchmark suite.

A pull request does still **execute** the suite once, through the `benchmark_smoke` target in
`tests.yml`'s extras matrix: `-m benchmark --benchmark-disable`, which calls each body exactly
once with no calibration rounds (10.5s against 75s for a real timing run, in the `e2e` env the
three lazy benchmarks need). That target exists because deselecting the suite everywhere would
otherwise leave the gap this whole arrangement is about: #1838 removed an API the benchmarks
called and the breakage surfaced only after the merge. Collection does not close that gap --
pytest imports a module in order to collect it but never runs a body, and the breakage was an
`AttributeError` raised inside the bodies. Its timings are meaningless by construction and are
never published; `benchmarks.yml` remains the only thing that measures and publishes.

Benchmarks are **not** a build gate — shared GitHub runners are too noisy to compare absolute milliseconds
commit-to-commit. The `benchmarks.yml` workflow — every merge to `main`, again after a release, plus
`workflow_dispatch` — runs the suite on ubuntu, windows and macOS (one chart series per OS),
uploads the raw `--benchmark-json` as a 90-day artifact, and feeds
[`github-action-benchmark`](https://github.com/benchmark-action/github-action-benchmark), which appends each run to
a history on `gh-pages` and publishes a trend chart:

**<https://serapeum-org.github.io/pyramids-core/bench/>**

A run that regresses ≥ 1.5× past the baseline posts a commit comment that @-mentions the maintainer; it never fails
the run. Compare two local runs with `pytest-benchmark compare`.

## Troubleshooting

### "Required test coverage of 88 % not reached"

Either real regression, or a test suite failure that dropped some lines out of
the numerator. Look at the failure list above the coverage summary — every
failed test contributes zero coverage. Fix the failures first, then re-check.

### "import file mismatch: imported module 'test_read' has this `__file__`"

Two test files share a basename across different directories, and the dirs are
missing `__init__.py`. Pytest's prepend import mode can't disambiguate.
Every directory under `tests/` needs an `__init__.py`; check that the new dir
has one.

### "DLL load failed while importing defs" (h5py / netcdf4 on Windows)

HDF5 ABI skew — something pulled in a second HDF5 shared library that doesn't
match the one `libgdal-netcdf` links against. In the `lazy` env the fix
is a pinned `hdf5 = "1.14.*"` and an `h5py < 3.16` pin in
`[tool.pixi.feature.lazy.dependencies]`. If you see this error in a
different context, run `pixi list -e <env> | grep -iE "hdf5|h5py|netcdf4"` and
check every row has the same major.minor HDF5 version.

### "plugin gdal_HDF5.so is not available"

The `GDAL_DRIVER_PATH` env variable points at a directory that doesn't exist
— usually a leak from a test that set a fake path and didn't restore. If you
see `/fake/conda/prefix/...` in the error, the culprit is
`tests/config/test_config.py::TestConfigMock`; that class snapshots and
restores the env in `setUp`/`tearDown` so the fake path can't outlive a
single test.

### "backend must be 'pandas' or 'dask', got '…'"

A reader call used a backend name that isn't supported. `FeatureCollection.read_file`
and `read_parquet` both accept `backend="pandas"` (the eager default) or
`backend="dask"` (requires the `parquet` extra).
