# Wheel Build Flow

How `bundle-pypi-wheels.yml` produces platform wheels and how pip clients pick
the right one.

Two build models coexist in the pipeline:

- **Linux (glibc + musl): from-source.** The whole native stack (GDAL, PROJ, GEOS,
  HDF5, netCDF, and ~20 codec/support libraries) is compiled inside the
  cibuildwheel container from SHA256-pinned source tarballs
  (`ci/source-build/config.sh`), so the
  wheel tags at the build image's own floor — `manylinux_2_28` / `musllinux_1_2`.
- **macOS / Windows: conda-extract.** Prebuilt conda-forge binaries are extracted
  into a prefix (`ci/setup-gdal-from-pixi.{sh,ps1}`) and bundled by
  delocate / delvewheel, unchanged from the original pipeline.

## What gets built per release

`bundle-pypi-wheels.yml` produces **39 published platform wheels + 1 sdist** per
release:

| Platform | Architecture                         | Python versions              | Wheels |
|----------|--------------------------------------|------------------------------|--------|
| Linux    | x86_64 (`manylinux_2_28`)            | 3.11, 3.12, 3.13, 3.14, 3.15 | 5      |
| Linux    | aarch64 (`manylinux_2_28`)           | 3.11, 3.12, 3.13, 3.14, 3.15 | 5      |
| Linux    | x86_64 (`musllinux_1_2`, Alpine)     | 3.11, 3.12, 3.13, 3.14, 3.15 | 5      |
| Linux    | aarch64 (`musllinux_1_2`, Alpine)    | 3.11, 3.12, 3.13, 3.14, 3.15 | 5      |
| macOS    | arm64 (Apple Silicon, `macosx_11_0`) | 3.11, 3.12, 3.13, 3.14, 3.15 | 5      |
| macOS    | x86_64 (Intel, cross-compiled)       | 3.11, 3.12, 3.13, 3.14, 3.15 | 5      |
| Windows  | AMD64 (x64)                          | 3.11, 3.12, 3.13, 3.14, 3.15 | 5      |
| Windows  | ARM64 (`win_arm64`, vcpkg build)     | 3.12, 3.13, 3.14, 3.15       | 4      |
| (any)    | sdist                                | —                            | 1      |

**Total published: 39 wheels + 1 sdist.** Two families are **self-bundling** —
they vendor dependencies that publish no wheel for their platform:

- `build-musl-wheels`: `musllinux_1_2` x86_64 + aarch64 (cp311–cp315). pyogrio
  ships no musllinux wheels (and geopandas hard-requires it), so — like the
  win_arm64 wheel — each musl wheel **vendors the vector stack** (shapely +
  pyogrio + geopandas) into `pyramids/_vendor/`, plus **`cftime`** (which ships
  no musllinux-**aarch64** wheel), and drops those deps from the built wheel's
  metadata (`ci/strip-vendored-deps-from-wheel.py`, since no PEP 508 marker
  distinguishes musl from glibc). So `pip install pyramids-core` resolves on
  Alpine with **no external pyogrio/cftime** — `verify-alpine` proves it on both
  arches before anything publishes (#333). Storage note: these 10 fat wheels per
  release count against PyPI's 10 GB project cap.

The `win_arm64` wheels (`build-winarm64-wheels`, cp312–cp315; numpy/scipy ship
no cp311 arm64 wheels) are built from source via vcpkg. GDAL comes from the
vcpkg port (currently 3.12.4, trailing the 3.13.3 the other wheels ship);
like Linux, no HDF4. Because shapely and pyogrio publish no win_arm64 wheels
on PyPI, the platform markers in `[project.dependencies]` skip them (and
geopandas) there, and each wheel **vendors the vector stack** — shapely,
geopandas, and pyogrio, built from sdist against the same vcpkg prefix —
under `pyramids/_vendor/` (see `ci/install-and-vendor-osgeo.py`). The
vendoring and the markers both go away once upstream ships win_arm64 wheels.

The macOS x86_64 wheels are cross-compiled on a `macos-14` (arm64)
runner via Rosetta + ARCHFLAGS — GitHub's `macos-13` (Intel) runner
queue is unusable in practice (jobs sit queued for hours), so we
dropped that runner and use cibuildwheel's cross-compile path
instead.

Linux aarch64 wheels build natively on GitHub's
`ubuntu-24.04-arm` runner (no emulation), so build time is comparable
to x86_64 rather than the 8–10× hit you'd get under QEMU.

## Wheel filenames

Each wheel is tagged with its compatibility info:

```
pyramids_core-0.40.0-cp311-cp311-manylinux_2_28_x86_64.whl     # Linux x86_64 3.11
pyramids_core-0.40.0-cp312-cp312-manylinux_2_28_x86_64.whl     # Linux x86_64 3.12
pyramids_core-0.40.0-cp313-cp313-manylinux_2_28_x86_64.whl     # Linux x86_64 3.13
pyramids_core-0.40.0-cp314-cp314-manylinux_2_28_x86_64.whl     # Linux x86_64 3.14
pyramids_core-0.40.0-cp315-cp315-manylinux_2_28_x86_64.whl     # Linux x86_64 3.15
pyramids_core-0.40.0-cp311-cp311-manylinux_2_28_aarch64.whl    # Linux aarch64 3.11
pyramids_core-0.40.0-cp312-cp312-manylinux_2_28_aarch64.whl    # Linux aarch64 3.12
pyramids_core-0.40.0-cp313-cp313-manylinux_2_28_aarch64.whl    # Linux aarch64 3.13
pyramids_core-0.40.0-cp314-cp314-manylinux_2_28_aarch64.whl    # Linux aarch64 3.14
pyramids_core-0.40.0-cp315-cp315-manylinux_2_28_aarch64.whl    # Linux aarch64 3.15
pyramids_core-0.40.0-cp311-cp311-macosx_11_0_arm64.whl         # macOS arm64 3.11
pyramids_core-0.40.0-cp311-cp311-macosx_11_0_x86_64.whl        # macOS x86_64 3.11
...
pyramids_core-0.40.0-cp314-cp314-win_amd64.whl                 # Windows x64 3.14
pyramids_core-0.40.0-cp315-cp315-win_amd64.whl                 # Windows x64 3.15
pyramids_core-0.40.0-cp312-cp312-win_arm64.whl                 # Windows ARM64 3.12
pyramids_core-0.40.0.tar.gz                                    # sdist
```

The compatibility tag (e.g. `cp312-cp312-manylinux_2_28_x86_64`) tells
pip exactly which Python ABI + OS + architecture this wheel was built
for.

## Platform coverage status

Last reviewed: 2026-07-04 (after the from-source Linux switch, #332, and the
musl wheels graduating to published, #333).

### What the wheels cover today

Users on the rows below get a **native, ready-to-import wheel** from
PyPI — no compiler, no system GDAL, no conda required:

| OS / arch | Compatibility tag | Distros / versions that match |
|---|---|---|
| Linux x86_64, glibc ≥ 2.28 | `manylinux_2_28_x86_64` | Ubuntu 20.04+, Debian 11+, RHEL 8+, AL2023, Fedora 38+ |
| Linux aarch64, glibc ≥ 2.28 | `manylinux_2_28_aarch64` | Graviton / Ampere / RPi 4+ on the same floors |
| Linux x86_64, musl | `musllinux_1_2_x86_64` | Alpine 3.x and other musl distros (distroless-musl, Void-musl) |
| Linux aarch64, musl | `musllinux_1_2_aarch64` | Alpine on ARM (Graviton, RPi, Apple-Silicon containers) |
| macOS arm64, ≥ 11.0 | `macosx_11_0_arm64` | M1 / M2 / M3 / M4 Macs on macOS 11+ |
| macOS x86_64, ≥ 11.0 | `macosx_11_0_x86_64` | Intel Macs on macOS 11+ (cross-compiled — see note) |
| Windows AMD64 | `win_amd64` | Windows 10+ on x64 hardware |
| Windows ARM64 | `win_arm64` | Windows 11 on ARM64 (Snapdragon X, Volterra, VMs on Apple Silicon) |

All platform wheels exist for Python **3.11, 3.12, 3.13, 3.14, and 3.15**,
except `win_arm64`, which ships **3.12–3.15** (numpy/scipy publish no
cp311 ARM64 wheels).

> **macOS x86_64 caveat**: the wheel is cross-compiled on the
> `macos-14` (arm64) runner because GitHub's `macos-13` (Intel) queue
> sits idle for hours. The separate `verify-macos-x86_64` job installs
> and imports it under Rosetta 2 on every shipped CPython, so CI does
> exercise it. On Python 3.15 that job runs on `macos-15`: pyproj ships
> its only cp315 Intel wheel as `macosx_15_0_x86_64`, so macOS 11–14
> Intel cannot resolve the dependency closure on 3.15 — use Python 3.14
> or conda-forge below macOS 15.

> **Feature difference**: the from-source Linux and Windows ARM64 wheels do
> not include the HDF4 driver (the conda-extract macOS and Windows x64 wheels
> do). HDF4 is a legacy format with heavy build baggage; see
> `docs/installation.md`.

### What the wheels DON'T cover

Users on these rows fall back to the **sdist** (which then needs system
GDAL ≥ 3.10 + a C/C++ compiler at install time — usually painful) or
the **conda-forge install path**:

| OS / arch | Why no wheel | Recommended install path | Tracking |
|---|---|---|---|
| Linux glibc < 2.28 (RHEL 7, Ubuntu 18.04, …) | below the manylinux_2_28 image floor | conda-forge | intentional |
| Free-threaded CPython (`cp31Nt`) | GDAL's PyPI sdist ships SWIG 4.2.0 (< 4.4 → no nogil) | use a GIL build | #683 |
| Python 3.10 or earlier | excluded by `requires-python = ">= 3.11"` | upgrade Python, or pin `< 0.20` | intentional |
| Python 3.16+ (future) | not yet released by CPython | n/a until released | — |
| PyPy | `skip = ["*pp*"]`; GDAL bindings target CPython | use CPython | intentional |

### Why the Linux floor is 2.28 (history)

The original Linux pipeline extracted conda-forge's GDAL, which is compiled
with GCC 13 — its `libstdc++.so.6` needs `GLIBCXX_3.4.32`, forcing a
`manylinux_2_39` tag (glibc ≥ 2.39: Ubuntu 24.04+, Debian 13+, RHEL 10+ only).
Bundling the GCC-13 C++ runtime to lower the tag was investigated and rejected:
the dual-`libstdc++` ODR collision with pyproj/shapely's native libs segfaults
at runtime (full investigation in #332).

The fix — shipped 2026-07 — is the **from-source model**: compile the entire
stack inside the `manylinux_2_28` image with its own toolchain, so libgdal
links the baseline libstdc++ and bundles none. That is exactly the
same approach rasterio and fiona use; `ci/source-build/config.sh` owns the
recipe. The cost is ownership of ~25 dependency version
pins; the win is covering Ubuntu 20.04/22.04, Debian 11/12, RHEL 8/9, and
Amazon Linux 2023 with a ~30 MB wheel (vs ~47 MB under conda-extract).

### Coverage roadmap (not committed)

| Gap                               | Issue | Status                 | Notes                                                           |
|-----------------------------------|-------|------------------------|-----------------------------------------------------------------|
| Lower glibc floor (< 2.39)        | #332  | **shipped**            | from-source `manylinux_2_28` wheels (this pipeline)             |
| musllinux (Alpine)                | #333  | **shipped**            | self-contained (vendors vector stack + cftime) |
| Windows ARM64                     | #334  | **shipped**            | vcpkg build; vector stack vendored |
| Python 3.15                       | #335  | **shipped**            | cp315 wheels + py315 tests.yml leg (h5py 3.16 on hdf5 1.14.6) |
| Free-threaded (`cp314t`)          | #683  | pending upstream       | GDAL sdist ships SWIG 4.2.0 (< 4.4, no nogil); #683 |

## Why separate wheels per OS / arch / Python version?

### Per OS / architecture — native libraries differ

Each wheel bundles **the GDAL shared library compiled for that
specific platform**:

- **Linux wheels** contain `libgdal-<hash>.so.38`, `libproj-<hash>.so.25`,
  `libgeos-<hash>.so.3.14`, etc.
- **macOS wheels** contain `libgdal-<hash>.36.dylib`,
  `libproj-<hash>.25.dylib`, etc.
- **Windows wheels** contain `gdal-<hash>.dll`, `proj-<hash>.dll`, etc.,
  plus the GDAL driver plugin DLLs (`gdal_netCDF.dll`, `gdal_HDF*.dll`)
  and their transitive deps (`netcdf.dll`, `hdf5.dll`, …) bundled by
  `delvewheel --analyze-existing`.

A `.so` won't load on macOS, a `.dylib` won't load on Windows. Each
platform needs its own native library bundle.

### Per Python version — SWIG bindings are ABI-specific

The GDAL Python SWIG bindings (`_gdal.so`, `_ogr.so`, `_osr.so`, etc.)
are compiled per-Python-version. `cp311`'s
`_gdal.cpython-311-x86_64-linux-gnu.so` won't load in cp312 — different
Python C API ABI.

## CI build flow

```
.github/workflows/bundle-pypi-wheels.yml
│
├── build-sdist (1 job, ubuntu-latest)
│   └── python -m build --sdist → pyramids_core-X.Y.Z.tar.gz
│
├── build-linux-wheels (2 jobs in matrix: x86_64 + aarch64, builds 5 wheels each)
│   ├── For arch == x86_64 → runs on ubuntu-latest
│   ├── For arch == aarch64 → runs on ubuntu-24.04-arm (native ARM runner; no QEMU)
│   ├── actions/cache restores .srcbuild-cache (gzip'd tar of the compiled
│   │   stack, keyed on config.sh + build-gdal-stack.sh + arch). SKIPPED on
│   │   release (workflow_run) builds — published wheels always cold-build
│   │   from the pinned sources.
│   └── cibuildwheel (manylinux_2_28 image):
│       ├── CIBW_BEFORE_ALL (once per job):
│       │   bash ci/source-build/build-gdal-stack.sh
│       │   → compiles the full stack from SHA256-pinned tarballs
│       │     (ci/source-build/config.sh) into /usr/local
│       │   → collects each dep's LICENSE/COPYING into
│       │     share/pyramids-bundled-licenses/ (gated for completeness)
│       │   → writes ${BUILD_PREFIX}/GDAL_VERSION, stages the CA bundle
│       │   → driver-presence gate (required OGR + raster drivers)
│       ├── For each of cp311, cp312, cp313, cp314, cp315:
│       │   ├── CIBW_BEFORE_BUILD (per Python version):
│       │   │   python ci/install-and-vendor-osgeo.py
│       │   │   → pip install GDAL==X.Y.Z against the built libgdal
│       │   │   → vendors osgeo/ + osgeo_utils/ → src/pyramids/_vendor/
│       │   │   → vendors GDAL_DATA + PROJ_DATA → src/pyramids/_data/
│       │   │   → vendors the collected licenses → src/pyramids/_licenses/
│       │   ├── CIBW_BUILD:
│       │   │   pip wheel . → pyramids_core-X.Y.Z-cp3NN-cp3NN-linux_<arch>.whl
│       │   └── CIBW_REPAIR_WHEEL_COMMAND:
│       │       auditwheel repair --plat manylinux_2_28_<arch>
│       │       (bundles libgdal.so + transitive deps, patches RPATH)
│       └── upload-artifact: wheels-linux-<arch> (one artifact per arch)
│
├── build-musl-wheels (2 jobs: x86_64 + aarch64, musllinux_1_2 image)
│   └── same before-all/config.sh flow with musl deltas (apk prereqs,
│       no HAVE_PREAD64 for sqlite); before-build ALSO vendors the vector
│       stack (shapely + pyogrio + geopandas) + cftime into _vendor/ like
│       win_arm64 (cftime has no musllinux-aarch64 wheel); repair --plat
│       musllinux_1_2_<arch>; then ci/strip-vendored-deps-from-wheel.py drops
│       geopandas/Shapely/cftime from the wheel metadata (no PEP 508 marker
│       distinguishes musl from glibc), so the wheel is self-contained;
│       artifacts named wheels-musl-<arch> so the release job gathers them
│       (see Publishing).
│
├── build-macos-wheels (2 jobs in matrix: arm64 + x86_64, both on macos-14)
│   ├── CIBW_BEFORE_ALL: ci/setup-gdal-from-pixi.sh (conda-extract)
│   │   → on macOS this script additionally installs symlinks for
│   │     clang/clang++/otool/install_name_tool/codesign/lipo/strip/...
│   │     into /usr/local/bin pointing at the real Xcode toolchain
│   │     binaries. macos-14 runners SIGKILL xcodebuild on every
│   │     /usr/bin/<tool> invocation (the xcrun dispatch), so the
│   │     symlinks let PATH lookups resolve to working binaries
│   │     directly. clang/clang++ are wrapper scripts that ALSO export
│   │     SDKROOT + DEVELOPER_DIR before exec'ing the real binary so
│   │     the toolchain clang can find system headers.
│   ├── For arch == arm64: native build via pixi --frozen
│   ├── For arch == x86_64: cross-compile path
│   │   → ci/setup-gdal-from-pixi.sh delegates to
│   │     ci/setup-gdal-micromamba.sh (pixi can't install for a
│   │     non-host platform; micromamba natively supports
│   │     --platform osx-64). Re-solves the same dep range pin
│   │     declared in [tool.pixi.feature.wheel-build.dependencies].
│   │   → cibuildwheel sets ARCHFLAGS=-arch x86_64 and runs the
│   │     build venv under Rosetta.
│   ├── CIBW_REPAIR_WHEEL_COMMAND uses delocate-wheel
│   │   (macOS equivalent of auditwheel — patches @loader_path)
│   └── upload-artifact: wheels-macos-arm64 / wheels-macos-x86_64
│
├── build-windows-wheels (1 job, windows-2022, builds 5 wheels)
│   └── cibuildwheel:
│       ├── CIBW_BEFORE_ALL: powershell -File ci/setup-gdal-from-pixi.ps1
│       │   → installs pixi → extracts Library/bin DLLs → C:/gdal-prefix
│       │   → writes ${BuildPrefix}/GDAL_VERSION (parsed from
│       │     conda-meta/gdal-X.Y.Z-*.json — Windows conda-forge gdal
│       │     doesn't ship a usable gdal-config)
│       ├── For each of cp311, cp312, cp313, cp314, cp315: same vendor + build steps
│       └── CIBW_REPAIR_WHEEL_COMMAND uses
│           `delvewheel repair --analyze-existing`
│           → bundles _gdal.pyd's direct deps AND the GDAL plugin
│             DLLs' transitive deps (netcdf.dll, hdf5.dll, ...) into
│             pyramids_core.libs/, patches PE import tables.
│       └── upload-artifact: wheels-windows-AMD64
│
├── build-winarm64-wheels (1 job, windows-11-arm, builds 4 wheels)
│   └── cibuildwheel (cp312–cp315; no cp311 — see CIBW_BUILD comment):
│       ├── CIBW_BEFORE_ALL: powershell -File ci/setup-gdal-from-vcpkg.ps1
│       │   → bootstraps vcpkg at the pinned baseline, builds GDAL 3.12.4
│       │     + PROJ/GEOS/... from the manifest (ci/vcpkg.json), mirrors
│       │     the Library/ layout, collects port licenses, writes
│       │     GDAL_VERSION (cache skipped on workflow_run, like Linux)
│       ├── For each Python: same vendor + build steps, PLUS
│       │   install-and-vendor-osgeo.py vendors the vector stack
│       │   (shapely + geopandas + pyogrio, hash-pinned, built from
│       │   sdist) into src/pyramids/_vendor/ — win_arm64 and musl
│       │   (the two platforms with no upstream vector wheels)
│       └── CIBW_REPAIR_WHEEL_COMMAND: one delvewheel repair
│           --analyze-existing pass owns ALL DLLs, including the
│           vendored .pyds' GEOS/GDAL imports (one shared copy)
│       └── upload-artifact: wheels-winarm64
│
├── verify-debian12 / verify-rocky9 (full hermetic suite on glibc 2.36 / 2.34
│   containers — distros the old 2_39 wheel could never install on) and
│   verify-alpine (2 cells: x86_64 + aarch64, native — checkout on the glibc
│   host, then install + verify inside python:3.12-alpine via `docker run`,
│   since JS actions can't run in an arm64 musl container). Installs ONLY the
│   self-contained wheel (--only-binary=:all:, no external pyogrio) and runs
│   the full core suite. All run with --security-opt seccomp=unconfined (the
│   netCDF driver needs userfaultfd for /vsizip reads — see
│   docs/troubleshooting.md).
│
├── verify-winarm64 (4 cells: 3.12/3.13/3.14/3.15 on windows-11-arm) —
│   plain `pip install <wheel>` (markers resolving, the real user
│   path), then ci/verify-wheel.py against the bare closure BEFORE
│   test deps land; the 3.12 cell also runs the hermetic core suite.
│
└── release (workflow_run only; needs EVERY build + test + verify job —
    a red verify anywhere blocks the publish)
    → gathers {sdist,wheels-*} artifacts, asserts the exact composition
      (1 sdist + 5 wheels x 7 platforms + 4 win_arm64, musllinux
      included), attaches everything to the GitHub release, and
      publishes to PyPI.
```

After all build jobs finish, `test-wheels` runs a 20-cell matrix
(4 OSes × 5 Python versions) installing each wheel in a clean Python
env and running `pytest -m core`. The 4 OSes are
`ubuntu-latest` (x86_64), `ubuntu-24.04-arm` (aarch64), `macos-14`
(arm64), and `windows-2022` (AMD64). macOS x86_64 testing is skipped —
the wheel is cross-compiled on an arm64 host so we can't install it
on the same runner (the separate `verify-macos-x86_64` job covers it
under Rosetta), and GitHub's macos-13 queue is unusable.

`test-wheels-musl` is the Alpine arm of the same idea: a 10-cell matrix
(2 arches × 5 Python versions) that installs each shipped `musllinux_1_2`
wheel inside a `python:<ver>-alpine` container and runs the same core
suite. It is a separate job because `test-wheels` installs natively via
`actions/setup-python`, which ships no musl build — a musl wheel can only
be installed in an Alpine container. Both gate the release.

The matrix uses `os` as a real axis (`os: [ubuntu-latest,
ubuntu-24.04-arm, macos-14, windows-2022]`) and `include:` adds per-OS
properties (`arch`, `artifact`, `wheel-tag`). An earlier
`include`-only shape silently collapsed all combos to Windows-only
jobs, which masked real test failures.

Wheels are installed with `pip install --no-deps <wheel>` and the
remaining runtime deps (geopandas, numpy, pandas, …) are installed
explicitly. Without `--no-deps`, pip would try to satisfy the
`GDAL >=3.10.0,<4` line in pyramids' `[project.dependencies]` from
PyPI — which has no Windows wheels for GDAL, so it would force a
from-source GDAL compile inside the test runner. The platform wheel
vendors GDAL's Python bindings under `pyramids/_vendor/osgeo/`, so no
PyPI GDAL is needed at runtime.

## How pip picks the right wheel for users

When a user runs `pip install pyramids-core`, pip:

1. Asks PyPI for the available files for the package (sdist + all wheels)
2. Filters by the user's platform tags
   - Linux: looks for `manylinux_X_Y_*` ≤ their glibc, or `manylinux2014`,
     etc.
   - macOS: looks for `macosx_X_Y_*` ≤ their OS version
   - Windows: looks for `win_amd64`
3. Filters by their Python version
   - `cp311` for Python 3.11, `cp312` for 3.12, etc.
4. Downloads the single matching wheel (~30 MB Linux, up to ~60 MB Windows)
5. Falls back to the sdist if no wheel matches (which then requires
   system GDAL to be installed for `pip install` to succeed)

Examples:

| User environment | What pip picks / what happens |
|------------------|-------------------------------|
| Ubuntu 22.04 (x86_64, glibc 2.35) + Python 3.12 | `cp312-cp312-manylinux_2_28_x86_64` wheel |
| Debian 12 (glibc 2.36) + Python 3.13 | `cp313-cp313-manylinux_2_28_x86_64` wheel |
| RHEL 9 / Amazon Linux 2023 (glibc 2.34) | `manylinux_2_28_x86_64` wheel for their Python |
| Graviton (aarch64) + Ubuntu 24.04 + Python 3.13 | `cp313-cp313-manylinux_2_28_aarch64` wheel |
| Raspberry Pi 5 + 64-bit Ubuntu 24.04 + Python 3.12 | `cp312-cp312-manylinux_2_28_aarch64` wheel |
| M2 Mac + Python 3.13 | `cp313-cp313-macosx_11_0_arm64` wheel |
| Intel Mac + Python 3.13 | `cp313-cp313-macosx_11_0_x86_64` wheel (cross-compiled) |
| Windows 11 (x64) + Python 3.11 | `cp311-cp311-win_amd64` wheel |
| RHEL 7 (glibc 2.17) | no wheel matches → sdist fails without system GDAL → use conda-forge |
| Alpine Linux (musl) | no published wheel yet (#333) → use conda-forge |
| Windows 11 ARM64 + Python 3.13 | `cp313-cp313-win_arm64` wheel (native; vendored vector stack) |
| Windows 11 ARM64 + Python 3.11 | no wheel (numpy/scipy ship no cp311 arm64) → use Python 3.12+ |
| Python 3.10 | excluded by `requires-python = ">= 3.11"` — upgrade, or pin `< 0.20` |

## CI timing

On GitHub-hosted runners (jobs parallel where possible):

| Job                                                    | Duration                        |
|--------------------------------------------------------|---------------------------------|
| `build-sdist`                                          | ~2 min                          |
| `build-linux-wheels` (cold: full stack compile)        | ~60 min (5 wheels)              |
| `build-linux-wheels` (warm: stack restored from cache) | ~15 min (5 wheels)              |
| `build-musl-wheels` (same cold/warm split as glibc)    | ~60 / ~15 min                   |
| `build-macos-wheels` (arm64, native)                   | ~6 min (5 wheels)               |
| `build-macos-wheels` (x86_64, cross-compiled)          | ~7 min (5 wheels)               |
| `build-windows-wheels`                                 | ~12 min (5 wheels)              |
| `build-winarm64-wheels` (cold: full vcpkg compile)     | ~75 min (4 wheels)              |
| `build-winarm64-wheels` (warm: vcpkg cache restored)   | ~9 min (4 wheels)               |
| `test-wheels` matrix (20 jobs)                         | ~3 min (parallel, after builds) |
| `test-wheels-musl` matrix (10 jobs, Alpine containers) | ~5 min (parallel, after builds) |
| `verify-debian12` / `verify-rocky9` (full suite)       | ~8 min each                     |
| `verify-alpine` (full core suite, both arches)         | ~8 min                          |
| `verify-winarm64` (4 cells; full core suite on 3.12)   | ~1–6 min                        |

Release builds are always cold on Linux and Windows ARM64 (both cache
steps are skipped on `workflow_run` so published binaries never come
from a cache), so budget ~80 min wall-clock for a release; branch
iterations with a warm cache complete in ~20 min.

Each step has an explicit `timeout-minutes` cap plus pytest's own
`--timeout=60 --timeout-method=thread` so a hung test fails fast on the
runner that can least afford to babysit (Windows).

## Publishing

Publishing lives in `bundle-pypi-wheels.yml`'s own `release` job: it fires on
`workflow_run` after the `github-release` workflow (commitizen tag) completes,
gathers the `{sdist,wheels-*}` artifacts (musl included, as `wheels-musl-*`),
asserts the exact release composition before uploading,
attaches everything to the GitHub release, and publishes to PyPI. On `push` /
`workflow_dispatch` runs the job is skipped — those runs only build + test.

`.github/workflows/pypi-release.yml` is an **emergency, sdist-only** manual
fallback for when the wheel pipeline is broken and conda-forge needs a new
tarball; do not use it for normal releases.

## Local builds

You can replicate any single OS's wheel build locally if you have
Docker (for Linux) or the host OS (for macOS / Windows):

```bash
# Linux x86_64 (Docker; can run from any host OS). Cold-compiles the
# whole native stack inside the container (~45-60 min first run;
# .srcbuild-cache/ makes reruns fast).
pip install cibuildwheel
cibuildwheel --only cp312-manylinux_x86_64

# musl wheel (same stack, Alpine image)
cibuildwheel --only cp312-musllinux_x86_64

# Linux aarch64 — runs natively on an ARM host (e.g. an M-series Mac,
# AWS Graviton dev box, or Raspberry Pi). On an x86 host, this would
# need QEMU emulation (~8–10× slower than native ARM).
cibuildwheel --only cp312-manylinux_aarch64

# macOS (must run on macOS)
cibuildwheel --only cp312-macosx_arm64
cibuildwheel --only cp312-macosx_x86_64   # cross-compile from arm64

# Windows (must run on Windows)
cibuildwheel --only cp312-win_amd64

# Windows ARM64 (must run on a NATIVE ARM64 Windows host — the
# vendored vector stack is compiled with the build interpreter, so
# install-and-vendor-osgeo.py hard-fails a cross-build from x64)
cibuildwheel --only cp312-win_arm64
```

## File map

| File                                               | Role                                                                                   |
|----------------------------------------------------|----------------------------------------------------------------------------------------|
| `.github/workflows/bundle-pypi-wheels.yml`         | The full pipeline (build + test + verify + publish)                                    |
| `.github/workflows/pypi-release.yml`               | Emergency sdist-only PyPI fallback                                                     |
| `ci/source-build/config.sh`                        | Linux: pinned dependency table (version + SHA256 + URL) + per-dep build recipes        |
| `ci/source-build/build-gdal-stack.sh`              | Linux before-all: prereqs, cache, license collection, driver/license gates             |
| `ci/vcpkg.json`                                    | win_arm64: pinned vcpkg manifest (curated gdal feature set, fixed builtin-baseline)    |
| `ci/setup-gdal-from-vcpkg.ps1`                     | win_arm64 before-all: baseline checkout, vcpkg install, Library/ staging, licenses     |
| `ci/setup-gdal-from-pixi.sh`                       | macOS native: pixi install, extract conda-forge binaries, toolchain shims              |
| `ci/setup-gdal-micromamba.sh`                      | macOS cross-compile: install micromamba and resolve target-platform env                |
| `ci/setup-gdal-from-pixi.ps1`                      | Windows: PowerShell version of the pixi setup                                          |
| `ci/install-and-vendor-osgeo.py`                   | Per-Python: build GDAL SWIG bindings + vendor osgeo + data + licenses                  |
| `ci/verify-wheel.py`                               | Post-install: GDAL version, drivers, JP2, TLS        |
| `ci/native-stack-baseline.toml`                    | The native stack every wheel must report            |
| `ci/native_stack_baseline.py`                      | Reads + validates that baseline (shared)            |
| `ci/check-bundled-stack.py`                        | Every repair step: bundled HDF5/PROJ/GEOS vs baseline |
| `ci/gdal-pin.py`                                   | Prints the conda pins (`--locked` reads pixi.lock)   |
| `ci/check-wheel-size.sh`                           | Enforces the `WHEEL_SIZE_BUDGET_MB` ceiling per built wheel                            |
| `pyproject.toml` `[tool.cibuildwheel.*]`           | cibuildwheel config per OS                                                             |
| `pyproject.toml` `[tool.pixi.feature.wheel-build]` | Pixi env with GDAL native deps (conda-extract model only)                              |
| `setup.py`                                         | `BinaryDistribution` override to force platform-specific wheel                         |
| `src/pyramids/__init__.py`                         | Runtime bootstrap: loads vendored osgeo + prepends `pyramids_core.libs` to Windows PATH |
| `bundle-pypi-wheels.yml` `env:`                    | `PIXI_VERSION` / `MICROMAMBA_VERSION` pins consumed by `ci/setup-gdal-*`               |

## Toolchain version pinning

`PIXI_VERSION` (currently `0.68.1`) and `MICROMAMBA_VERSION` (currently
`2.6.1`) are pinned in the `env:` block of
`.github/workflows/bundle-pypi-wheels.yml`. The
`ci/setup-gdal-from-pixi.{sh,ps1}` and `ci/setup-gdal-micromamba.sh` scripts
read them and fetch that exact release with an authenticated
`gh release download`. Neither upstream installer is used, for two different
reasons: `pixi.sh/install.{sh,ps1}` downloads the release anonymously and drew
HTTP 429 from the shared Actions-runner IP pool (#1552, PR #1551), while
`micro.mamba.pm` was dropped because its bytes could not be verified at all —
it served a tarball straight into `tar`, and that redirector plus its S3
backing store is a second thing to trust (#1553).

**A version alone does not pin what gets executed.** A release asset is
mutable: it can be deleted and re-uploaded under the same `v<version>` tag
with different bytes. So each script also carries a per-version SHA256 table
and verifies the download before running it (#1553):

| Script | Table | Asset fetched |
|---|---|---|
| `ci/setup-gdal-from-pixi.sh` | `_pixi_sha256()` | `pixi-{aarch64,x86_64}-apple-darwin.tar.gz` |
| `ci/setup-gdal-from-pixi.ps1` | `$PixiSha256` | `pixi-x86_64-pc-windows-msvc.zip` |
| `ci/setup-gdal-micromamba.sh` | `_micromamba_sha256()` + `_micromamba_release_tag()` | `micromamba-<platform>` |

pixi is fetched as the **archive**, not the bare binary, because prefix-dev
publishes a `sha256` for `pixi-<target>.tar.gz`/`.zip` and none for the bare
`pixi-<target>` asset — the archive is the only form with an upstream digest to
check against. micromamba needs no such swap: its release publishes a
`.sha256` for the bare binary itself. Its release tag is pinned per version
too, because the build suffix does not track the version (`2.6.1` → `2.6.1-0`,
`2.6.2` → `2.6.2-1`).

**The Windows `before-all` scripts must use .NET calls, not `Get-FileHash` or
`Expand-Archive`.** `bundle-pypi-wheels.yml` runs its steps in pwsh 7, and
cibuildwheel's `before-all` spawns `powershell -File ci/setup-gdal-from-pixi.ps1`
(AMD64) or `ci/setup-gdal-from-vcpkg.ps1` (win_arm64) — Windows PowerShell 5.1 —
which inherits pwsh's `PSModulePath`, where PowerShell 7's module root precedes
Windows PowerShell's. The hazard therefore belongs to the 5.1 child, not to one
script, and applies to both. Most of each script is unaffected: all 16 commands
the pixi script uses — `Write-Host`, `Test-Path`, `Copy-Item`, `Add-Type` and the
rest — resolve as compiled `Cmdlet`s out of the 5.1 engine's own path. Two
commands are not, and they fail differently:

- `Get-FileHash` does not resolve at all: *"The term 'Get-FileHash' is not
  recognized"*.
- `Expand-Archive` resolves — PowerShell 7 ships it as a **script function** —
  and then fails inside itself: *"Cannot find an overload for
  ExtractToDirectory and the argument count: 3"*. With `-Force` that function
  calls `ZipFile::ExtractToDirectory(source, destination, <bool overwrite>)`,
  and .NET Framework 4.x has no overload taking a bool there — its only
  3-argument form takes a `System.Text.Encoding`, so the bool never binds and
  the engine reports no 3-argument overload at all. Measured: 5.1 offers exactly
  `(string, string)` and `(string, string, Encoding)`; pwsh 7 offers 8 overloads,
  including the `bool overwriteFiles` one.

So `Get-Command` is not a sufficient check — it reports `Expand-Archive` as
present. `CommandType` does not settle it either: both banned commands report
`Function` even on a healthy 5.1, so `Function` does not imply broken. The
discriminator is where the command resolves from,
`(Get-Command x).Module.ModuleBase` — under
`c:\program files\powershell\7\Modules` it is PowerShell 7's implementation on a
5.1 engine and is suspect; under `C:\Windows\System32\WindowsPowerShell\v1.0` it
is 5.1's own and is safe. The pixi script therefore hashes via
`[System.Security.Cryptography.SHA256]` and unzips via
`[System.IO.Compression.ZipFile]::ExtractToDirectory` with the 2-argument
overload into a fresh directory, and a guard pins both choices.

Both defects cost the 0.86.0 release, one after the other, because
`build-windows-wheels` is excluded from the `pull_request` arm — the only things
that exercise this script are a push and a release run. `build-winarm64-wheels`
carries the same exclusion, so `ci/setup-gdal-from-vcpkg.ps1` is equally
invisible to PR CI. It calls neither command today; the guard in
`tests/guards/test_toolchain_pins.py` reads both scripts so that it cannot start.

`tests/guards/test_toolchain_pins.py` asserts the pinned version has a digest
for each of pixi's three assets and for every `HOST_PLATFORM` the micromamba
script can resolve — the micromamba list is read out of the script, pixi's
three are named in the test — so a half-finished bump fails in the unit suite
rather than 30 minutes into a macOS leg.

Only macOS and Windows consume these pins now: their cibuildwheel runs
`before-all` on the host and inherits the env directly. The Linux builds
compile from source inside the container and don't use pixi at all — their
"toolchain pin" is the set of `*_VERSION` + `*_SHA256` variables in
`ci/source-build/config.sh`.

For local development, install the same pixi version with:

```bash
PIXI_VERSION="0.68.1" curl -fsSL https://pixi.sh/install.sh | bash
```

To bump pixi: edit `PIXI_VERSION` in `bundle-pypi-wheels.yml` **and**
`icu-pin-check.yml` (which mirrors both pins to reproduce the real build),
then add the new digests to `_pixi_sha256()` and `$PixiSha256`, taking them
from the `sha256.sum` asset of the matching
[pixi release](https://github.com/prefix-dev/pixi/releases). The scripts
refuse an unpinned version before fetching anything and print the exact line
to add, so a forgotten digest fails loudly instead of running unverified
bytes. Bumping micromamba is the same, plus its release tag: digests come from
the `micromamba-<platform>.sha256` assets of the matching
[micromamba release](https://github.com/mamba-org/micromamba-releases/releases).

`pixi lock` produces different lock-file headers across versions (0.63 emits
`pypi-prerelease-mode: ...`, 0.68 prefers the v7 lock format), so coordinating
the bump in one place avoids "why does my lock diff have 35 k of churn?"
surprises.

## How this workflow is checked: standard tooling vs. bespoke guards

Two layers check `bundle-pypi-wheels.yml` (and the other workflows), and the split matters when you add a
guard — put a check in the wrong layer and it is either redundant or unenforced.

**Standard tooling** runs in pre-commit and CI and owns everything expressible as a single-file or
per-step property:

- **actionlint** — type-checks `${{ }}` expressions.
- **zizmor** (`.pre-commit-config.yaml`, adopted in #1805) — security audits: `artipacked`
  (a checkout that keeps its credential when nothing pushes), `unpinned-uses` (any `uses:` on a non-SHA
  ref), `template-injection`, and more.
- **check-github-workflows** (check-jsonschema, added in #1809) — structural JSON-schema validation, so a
  misspelled or misplaced key fails before anything runs.
- **CodeQL** — the `actions/*` queries, including `missing-workflow-permissions` (a job with no
  `permissions:` block) and `cache-poisoning` (a job holding both an untrusted checkout and a cache write).

**Bespoke guards** (`tests/guards/`) hold only the **cross-file and domain invariants no standard tool can
express** — the ones that need to read several files, or the workflow and a script together, or assert a
property specific to this pipeline. For this workflow those live in `tests/guards/test_native_stack_parity.py`
(the native-stack checkers are wired into CI, every cache key is both seeded and consumed, the vcpkg
`installed` key hashes the overlay ports, dot-prefixed upload paths opt into hidden files, no cache is written
from an untrusted event, and the baseline agrees with every pin it restates) and
`tests/guards/test_toolchain_pins.py` (every pinned toolchain version carries a digest for each asset/platform
the setup scripts can resolve).

#1806 (PR #1809) retired the guard assertions that standard tooling now genuinely subsumes, to avoid checking
the same property twice:

| Retired guard assertion | Subsumed by |
|---|---|
| every `uses:` is a full SHA, not a mutable ref | zizmor `unpinned-uses` (strict superset — all actions, flagged High) |
| every non-pushing checkout sets `persist-credentials: false` | zizmor `artipacked` |
| every job in this workflow declares its own `permissions:` | CodeQL `actions/missing-workflow-permissions` |

One guard that *looks* subsumed was **kept**: `test_the_deploy_jobs_keep_their_credential`
(`test_workflow_policy.py`) asserts the **inverse** of `artipacked` — a job that pushes must *keep* its
credential. zizmor is blind to that mistake (a pushing job that wrongly drops its credential looks clean to
`artipacked` while its push silently breaks — the #1805 C1 defect), so no standard tool covers it.

## Pitfalls worth remembering

These are surprises we hit while stabilizing the pipeline (preserved
so the next person doesn't have to rediscover them):

- **cibuildwheel's `environment` option uses REPLACE semantics**, not
  table-merge, across platform overrides. A top-level
  `[tool.cibuildwheel.environment]` is ignored as soon as
  `[tool.cibuildwheel.<platform>.environment]` exists for the same
  platform. Shared env vars must be duplicated per platform.
- **GDAL 3.13's netCDF driver needs Linux userfaultfd** to read `.nc` files
  through non-`/vsimem` VSI paths (`/vsizip/`, `/vsitar/`). Docker's default
  seccomp profile blocks the syscall, so those reads fail in containers unless
  run with `--security-opt seccomp=unconfined` (which the verify jobs do). Same
  behavior under both build models — it's a GDAL property, not a build defect.
- **musl (Alpine) removed the LFS64 aliases** (musl 1.2.4+): sqlite must NOT be
  built with `-DHAVE_PREAD64` there — config.sh applies those defines on glibc
  only. c-blosc's benchmark also fails to link on musl; its build turns
  `BUILD_BENCHMARKS`/`BUILD_TESTS`/`BUILD_FUZZERS` off.
- **actions/cache is a 10 GB pool per repo**: several generations of ~1 GB
  uncompressed stack tars evicted each other; the tars are gzipped and keyed on
  the build scripts' hash + GDAL version + libc flavor + arch.

  The pool is now **over-subscribed by live state, not by cruft**, and that is
  why `srcbuild-*` keeps disappearing. Measured 2026-12-08 19:30 UTC: 23 live
  `pixi-*` entries held **9.02 GiB** — one entry per declared environment (13
  of them) per arch CI builds on, every one carrying the current `pixi.lock`
  digest — beside 0.46 GiB of `vcpkg-*`, `pre-commit-*` and `jupyter-cache-*`
  and the ~0.62 GiB the five `srcbuild-*` entries need (distfiles plus the
  glibc/musl stacks for each arch). 9.02 + 0.62 + 0.46 overruns the pool, and
  the usage API agrees it is at the ceiling: 11,002,142,009 bytes live. That
  figure is past both 10 GB and 10 GiB, but it does not settle which unit the
  limit uses — the docs say "10 GB" and also that "GitHub will save the new
  cache but will begin evicting caches until the total size is less than the
  repository limit", so a pool briefly above its own cap is expected behaviour,
  not evidence about the unit. Only four `srcbuild-*` entries were still
  resident, at 0.51 GiB — `srcbuild-musl-aarch64`
  had already been evicted. LRU picks them because every `tests.yml` run keeps
  touching the `pixi-*` entries and only a release touches the `srcbuild-*`
  ones. Keeping both resident needs *less to be cached* or a larger quota;
  pruning cannot create room that live entries are occupying. `tests.yml` now
  takes the first route for the largest family: since #1795 its two matrix jobs
  skip the pixi cache on Windows, so the nine `win-64` entries — 4.130 GiB, the
  largest per-entry of any platform — are no longer written or refreshed and age
  out, which makes *them* the LRU victims rather than `srcbuild-*`. The counts above
  climb as the matrix fills in — re-measure with
  `gh api repos/serapeum-org/pyramids-core/actions/caches?per_page=100` rather
  than trusting them.

  `prune-caches.yml` runs `ci/prune-pixi-caches.py` daily and collects
  `pixi-*` entries from **superseded** lock generations only — a dry run frees
  0 bytes while no generation has been superseded, which is the state it was
  written in. Read its key shape before changing it: the cache key is
  `pixi-<lock digest><arch>-<environments digest>`, so the lock digest is the
  **prefix**, with no separator before the arch, and the trailing segment is the
  environment set. Grouping on the trailing segment treats all 13 environments
  of a platform as redundant copies and deletes the live ones — replayed
  against the live inventory, that first rule selected 17 of the 23 entries,
  6.80 GiB, every one of them current.

- **The build jobs never write a cache** (#1717): they only
  `actions/cache/restore`. Each uploads its payload as a `cacheseed-*` artifact
  and two dedicated jobs, `seed-linux-caches` and `seed-windows-caches`, do the
  `actions/cache/save`. Those two check out with no `ref:` and run only on
  `push` to the default branch.

  The reason is CodeQL's `actions/cache-poisoning` rule. It matches a job that
  contains *both* an untrusted checkout and a cache-writing step, identifies the
  write by `uses:` alone (`actions/cache` or `actions/cache/save`;
  `actions/cache/restore` is not one) and never reads the step's `if` — so no
  condition on a save can clear it. The untrusted half is
  `needs.resolve-ref.outputs.ref`: on `workflow_dispatch` that is the
  caller-chosen `inputs.branch`, while the run sits in the default branch's
  cache scope. Moving the write out is the only fix that keeps that input.

  Two consequences worth knowing:

  - **A key-rotating PR cold-builds every push.** The stack caches carry no
    `restore-keys`, so a PR that edits `ci/source-build/config.sh` or
    `build-gdal-stack.sh` rotates the key, restores nothing, and pays the cold
    ~60 min on both Linux legs on *every* push to that PR. PRs that leave those
    scripts alone still restore `main`'s entry and run warm. A prefix fallback
    would remove the cost but would let a stack built from different pins be
    restored, so it is deliberately absent.
  - **Releases no longer seed the distfile and vcpkg-download caches.** Those
    saves used to run on `workflow_run` too, as outage insurance for the ~26
    tarballs from ~30 hosts. The seeding jobs are `push`-only, so a release now
    consumes those caches without refreshing them; the keys are refreshed by the
    next push to `main` instead.
- **Single-host upstreams time out**: tukaani.org (xz) went dark mid-burn-in;
  xz is fetched from its GitHub release mirror (SHA256-verified either way).
- **macos-14 runners SIGKILL xcodebuild** regardless of which Xcode is
  selected. `xcrun -f <tool>` and `/usr/bin/<tool>` shims that
  dispatch through xcodebuild always fail. The
  `/usr/local/bin/clang*` wrappers + plain symlinks for the other
  toolchain binaries are the workaround.
- **`os.add_dll_directory` is process-local** on Windows. Multiprocessing
  `spawn` workers don't inherit it. The vendored `osgeo/__init__.py`
  is patched to call `os.add_dll_directory` itself, so spawn workers
  that import osgeo before pyramids still resolve `gdal.dll`.
- **GDAL's native plugin loader uses raw `LoadLibrary`** which doesn't
  honor `os.add_dll_directory` (no `LOAD_LIBRARY_SEARCH_USER_DIRS`
  flag). The runtime bootstrap prepends `pyramids_core.libs` to `PATH`
  so the GDAL plugin DLLs' transitive deps are findable via the
  legacy DLL search order.
- **numpy 2.x macosx_14_0_arm64 wheel** uses Accelerate ILP64 symbols
  not present on macos-14 runners; pip picks it by default for
  cibuildwheel's framework Python. The arm64 build forces the
  `macosx_11_0_arm64` numpy wheel via `pip download --platform`.
- **pip on Windows can't build GDAL from source** (no compiler, no
  GDAL headers). The wheel-test job installs with `--no-deps` and
  installs the runtime deps separately so pip doesn't try to resolve
  the `GDAL >=3.10.0` line at install time.
