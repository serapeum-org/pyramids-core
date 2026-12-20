# Performance benchmarks

Micro-benchmarks for the hot raster/vector paths, built on
[`pytest-benchmark`](https://pytest-benchmark.readthedocs.io/). They answer *"did this change make
operation X slower?"* — regression detection, not profiling. For *"why is X slow"* reach for a
profiler (`pyinstrument`, `scalene`) instead.

This directory sits **inside `testpaths = ["tests"]`** so that a sweep of the test tree reaches it —
it used to live at the repo root, outside that tree, and spent a month calling an API that #1838 had
deleted because no pull request ever collected it (#1865). What keeps it out of your normal test
runtime is the **marker**, not the path: every module declares `pytestmark = pytest.mark.benchmark`,
and every selector that collects the whole tree passes `-m "not benchmark"`: the `main`,
`test-all` and `test-fast` tasks, the pull-request test matrix, and the `pytest-check`
pre-commit hook. Anything that invokes pytest with no path falls back to `testpaths` and so
needs the exclusion.
A bare `pytest` with no `-m` DOES now collect and run all 39 — the exclusion lives in the
selectors above, not in the directory. That is the trade the move made: the suite is reachable
from a sweep of the test tree, which is the point, so anything new that collects the tree has
to opt out of it explicitly.

Use the `e2e` environment, not `dev`: three benchmarks measure the lazy/dask path, which needs the
pyramids-lazy backend, and `e2e` is the only core environment that installs it (#1834).

## Running

```bash
# the whole suite, with a compact stats table
pixi run -e e2e benchmark

# equivalently / with options
pixi run -e e2e pytest tests/benchmarks -m benchmark --benchmark-only

# one module or one group
pixi run -e e2e pytest tests/benchmarks/test_bench_spatial.py
pixi run -e e2e pytest tests/benchmarks -m benchmark --benchmark-only -k reproject
```

## Catching a regression

```bash
# save a baseline on the branch you trust
pixi run -e e2e pytest tests/benchmarks -m benchmark --benchmark-autosave

# on a change, compare and fail if mean regresses >10%
pixi run -e e2e pytest tests/benchmarks -m benchmark --benchmark-compare --benchmark-compare-fail=mean:10%
```

Saved runs live under `.benchmarks/` (git-ignored).

## What is covered

One module per subsystem (a list, not a table, so every line stays within the repo's 120-char limit):

- **`test_bench_raster_io.py`** — `from_array`; `read_array` (full / bbox / `out_shape`); `read_file`; GeoTIFF
  write; COG write; and COG decimated reads (`read_part` / `preview` / `point` / `read_tile`) vs a full read.
- **`test_bench_spatial.py`** — `spatial.crop`, `spatial.to_crs` (→ Web Mercator),
  `spatial.resample`, `spatial.align`, and `spatial.to_crs(..., multithread=True)` (lazy windowed
  read — the path the removed `warped_view` delegated to, which is why
  `test_warped_view_windowed_read` keeps its name).
- **`test_bench_vectorize.py`** — `to_polygons`, `contour`, `sieve`, `proximity`.
- **`test_bench_collection.py`** — `DatasetCollection`: `from_dataset`, `mean` (temporal reduction),
  `apply`, `to_file(driver="cog")` (the replacement for the removed `to_cog_stack`), `merge`
  (mosaic).
- **`test_bench_netcdf.py`** — NetCDF multidim `read_array` **eager vs lazy (dask)**, `isel`, `sel`, `subset`.
- **`test_bench_feature.py`** — `FeatureCollection.fishnet`, rasterize (`Dataset.from_features`),
  `with_centroid`, `geodesic_area`.
- **`test_bench_memory.py`** — asserts the lazy/dask read stays **memory-bounded** via a deterministic
  structural check (dask array, > 1 partition, largest chunk ≪ full array) plus a lazy-equals-eager correctness
  check.
- **`test_bench_import.py`** — the cost of `import pyramids` and of `import osgeo`, each in a **fresh
  interpreter**, against a bare `python -c "pass"` baseline. Guards the module-scope `Config()` driver
  registration and catches a heavy top-level import, which every consumer pays on every process start.

Every operation named in the tracking issue's hot-path table is covered. The COG and NetCDF read groups keep
the full-resolution / eager read alongside the decimated / lazy one in the same comparison group, so a run shows
the partial-read win directly.

## Methodology notes (so the numbers mean something)

- **GDAL cache is pinned** (`GDAL_CACHEMAX` = 256 MB) for the session in `conftest.py`, so results do not
  drift with the ambient block-cache size.
- **Data is synthetic**, built from a fixed seed at a representative size (2048×2048 float32 ≈ 16 MB), not the
  tiny committed test fixtures (too small to measure) and not a committed multi-GB raster (repo bloat). The COG
  fixture writes a tiled raster with overviews so decimated reads can be served from a coarse level; the NetCDF
  fixture is a synthetic `(time, lat, lon)` cube written through `NetCDF.from_xarray` (pyramids' own GDAL
  multidim writer — no `netCDF4` / `h5netcdf` backend needed).
- Read benchmarks reuse a **session-scoped** dataset, i.e. a **warm** GDAL block cache — a consistent regime.
  If you need cold-cache numbers, read a fresh file per round instead.
- **Import benchmarks shell out, and that is deliberate.** An import is cached in `sys.modules` after the
  first one, so timing it in-process measures round 1 and then nothing. `test_bench_import.py` therefore runs
  each round in a new interpreter via `benchmark.pedantic`, with a low round count because a process start is
  not free. The timing includes interpreter startup, which is why the bare-startup baseline is benchmarked in
  the same group: read the **delta**, not the absolute. Both rising means the runner slowed down; only the
  import rising means the package did.
- **Minutes instead of milliseconds from an import benchmark is a machine problem, not a package one.** The
  Windows loader can stall for hundreds of seconds resolving the `_gdal` extension's DLL closure — measured at
  ~450s wall against ~0.1s CPU on one local box, versus ~0.2s on every CI runner. Use
  `ci/measure-import-time.py`, which reports wall against CPU and so separates *waiting* from *computing*,
  before concluding anything about pyramids.
- Cloud/COG reads are **network-bound**: measure bytes transferred / range-request count (GDAL `/vsicurl/`
  stats), not wall-clock, and keep them behind the `live` marker — not added here.

## CI

Shared CI runners are too noisy to gate a build on absolute milliseconds, so these do **not** run in the normal
test matrix. Instead, `.github/workflows/benchmarks.yml` runs the suite on **every merge to `main`** (chained
off `bundle-pypi-wheels`, which triggers on `push: branches: [main]`), again after a release, and on
`workflow_dispatch`; it uploads the raw `--benchmark-json` plus the `.benchmarks/` autosave as a 90-day
artifact. It runs on **all three runner OSes** (ubuntu-latest, windows-latest, macos-15), each with its own
chart series — `github-action-benchmark` keys its history by `name`, so the legs pass
`name: Benchmarks (<os>)` to keep three machines' timings off one line; a single shared series would make
both the trend and the 150% alert meaningless. The legs run with `max-parallel: 1` because each pushes the
history to the same `gh-pages` branch and concurrent pushes to one ref would collide.

A second job, `import-timing`, runs `ci/measure-import-time.py` on the same three OSes. It feeds no chart:
it reports wall clock **against CPU**, which is what separates a loader or filesystem stall (wall with no
CPU) from a real code regression. The charted import numbers come from `test_bench_import.py` in the suite
above. That gives a
history to track and a baseline to compare a branch against locally (see "Catching a regression" above) without
failing a PR on timing noise. (A deterministic, instruction-counted route — CodSpeed — was considered; it was
deferred because it needs an extra dev dependency and the CodSpeed GitHub app enabled on the repo.)
