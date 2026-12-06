#!/bin/bash
#
# Install the wheel-build environment via micromamba for a cross-platform
# target. Used by ci/setup-gdal-from-pixi.sh when cibuildwheel builds for
# a target arch different from the host (currently: macos-15 / arm64 host
# producing an osx-64 wheel because GitHub's macos-13 Intel runner queue
# is unusable in practice).
#
# Why not pixi: pixi installs envs for the host arch only — there's no
# --platform flag on `pixi install`. micromamba ships a single static
# binary that supports `--platform osx-64` natively.
#
# Why micromamba re-solves: pixi.lock has osx-64 entries (we added the
# platform), but pixi can't materialize them on an osx-arm64 host, so
# micromamba solves from conda-forge against the range pins declared in
# [tool.pixi.feature.gdal.dependencies].
#
# A range does not pin a solve, though, and that shipped a real defect:
# re-resolving `gdal >=3.13.3,<3.13.4` here picked the newest matching
# build (np2py315..._12), which links proj 9.9.0 and geos 3.15.0, while
# every platform installed from pixi.lock got the _1 build with proj
# 9.8.1 and geos 3.14.1. One release therefore shipped two different
# native stacks under one version number, and only the osx-64 wheel was
# affected -- the divergence ci/check-bundled-stack.py caught (#1632).
#
# So the three libraries the baseline asserts -- proj, geos, hdf5 -- are
# pinned to exactly what pixi.lock resolves for this environment and
# platform, read by ci/gdal-pin.py --locked. The gdal family keeps its
# range: with proj and geos pinned the solver is steered to the matching
# gdal build anyway, verified by a cross-platform dry-run solve for
# osx-64.
#
# Inputs (must be exported by caller):
#   BUILD_PREFIX     destination for the micromamba binary
#   PIXI_ENV         path where the env will be created (kept as
#                    .pixi/envs/wheel-build/ so downstream extraction
#                    logic is identical to the pixi branch)
#   TARGET_PLATFORM  conda subdir for the wheel's target (currently only
#                    "osx-64" is reached — the cross-compile target
#                    for the macos-15 / arm64 host)
#
# Also requires an AUTHENTICATED `gh` (GH_TOKEN, or `gh auth login`) to fetch
# micromamba from its GitHub release. The `curl` this replaced needed nothing,
# so a by-hand run that used to work will now fail at the download without it.
set -euo pipefail

: "${BUILD_PREFIX:?BUILD_PREFIX must be set}"
: "${PIXI_ENV:?PIXI_ENV must be set}"
: "${TARGET_PLATFORM:?TARGET_PLATFORM must be set}"

echo "=== setup-gdal-micromamba.sh ==="
echo "BUILD_PREFIX=${BUILD_PREFIX}"
echo "PIXI_ENV=${PIXI_ENV}"
echo "TARGET_PLATFORM=${TARGET_PLATFORM}"

# Pick the micromamba binary for the host arch (separate from the
# TARGET_PLATFORM we're installing packages for).
case "$(uname -s)/$(uname -m)" in
    Darwin/arm64)      HOST_PLATFORM="osx-arm64" ;;
    Darwin/x86_64)     HOST_PLATFORM="osx-64" ;;
    Linux/x86_64)      HOST_PLATFORM="linux-64" ;;
    Linux/aarch64)     HOST_PLATFORM="linux-aarch64" ;;
    *) echo "ERROR: unsupported host $(uname -s)/$(uname -m)" >&2; exit 1 ;;
esac

# Pin micromamba version via the MICROMAMBA_VERSION env var (set in
# bundle-pypi-wheels.yml's env block; this script only runs on the macOS
# cross-compile path, where cibuildwheel runs before-all on the host
# and inherits it). The previous `…/latest` endpoint was a rolling
# target — a new micromamba release with a regressed `--platform osx-64`
# would have silently broken CI.
# The binary is fetched from the mamba-org/micromamba-releases GitHub release and
# SHA256-verified before it is executed (#1553). It used to come from
# `https://micro.mamba.pm/api/micromamba/<platform>/<version>` piped straight into
# `tar`, which could not be verified at all: the bytes never landed on disk, and that
# redirector plus its S3 backing store could serve a tampered tarball under a pinned
# version. The release publishes a `.sha256` for each bare binary, so the digest below
# is upstream's, not one computed from whatever we happened to download first.
#
# Release tags carry a build suffix that does not track the version (`2.6.1-0`,
# `2.6.2-1`), so the tag is pinned per version alongside the digests rather than
# derived from MICROMAMBA_VERSION.
: "${MICROMAMBA_VERSION:?MICROMAMBA_VERSION not set}"

# Pinned release tag + per-platform SHA256 of the bare micromamba binaries, from the
# `micromamba-<platform>.sha256` assets of the matching release. A MICROMAMBA_VERSION
# bump with no entry here fails loudly below instead of silently executing an
# unverified binary.
_micromamba_release_tag() {
    case "$1" in
        2.6.1) echo "2.6.1-0" ;;
        *) echo "" ;;
    esac
}

# The linux-* digests are deliberate even though CI never reaches them: the
# HOST_PLATFORM case above resolves them, so a developer running this script on
# Linux by hand would otherwise hit the hard "no pinned SHA256" exit. Keeping
# them costs two extra lookups per version bump and keeps every resolvable
# platform verifiable rather than only the ones CI happens to use.
_micromamba_sha256() {
    case "$1" in
        2.6.1/osx-64)        echo "8aa0325e846976aa909e65bb5a32ed184af252cc0aaa8f0043026315ab17b952" ;;
        2.6.1/osx-arm64)     echo "04d0b473b0153715df02819a9b2f8262b799f4cb47aa08576bb9ed051ea3e165" ;;
        2.6.1/linux-64)      echo "f41326be18726f0575f7481cc4d039b2bbe7923ef070c4a5946e65f0e8ff907d" ;;
        2.6.1/linux-aarch64) echo "cbdf10e2ae6d230ae57e88f58f5bef4ec8f65ed1a1d6c3074233c3cf1b1b9eb8" ;;
        *) echo "" ;;
    esac
}

MAMBA_BIN="${BUILD_PREFIX}/bin/micromamba"
mkdir -p "${BUILD_PREFIX}/bin"

MAMBA_TAG="$(_micromamba_release_tag "${MICROMAMBA_VERSION}")"
MAMBA_SHA="$(_micromamba_sha256 "${MICROMAMBA_VERSION}/${HOST_PLATFORM}")"
if [ -z "${MAMBA_TAG}" ] || [ -z "${MAMBA_SHA}" ]; then
    echo "ERROR: no pinned release tag / SHA256 for micromamba ${MICROMAMBA_VERSION} on ${HOST_PLATFORM}." >&2
    echo "  Add them to _micromamba_release_tag() / _micromamba_sha256() in" >&2
    echo "  ci/setup-gdal-micromamba.sh, taking each digest from the micromamba-<platform>.sha256" >&2
    echo "  assets of https://github.com/mamba-org/micromamba-releases/releases" >&2
    exit 1
fi

MAMBA_ASSET="micromamba-${HOST_PLATFORM}"
MAMBA_DLDIR="${BUILD_PREFIX}/bin/.micromamba-download"
rm -rf "${MAMBA_DLDIR}"
mkdir -p "${MAMBA_DLDIR}"
# Authenticated, like the pixi download in the calling script: an anonymous release
# download from the shared Actions-runner IP pool gets HTTP 429 (#1552, PR #1551).
# Retried three times with the same backoff as the pixi fetch: this runs on the
# 30-minute x86_64 cross-compile, where a single transient blip would red the leg.
mamba_installed=0
for attempt in 1 2 3; do
    echo "--- Installing micromamba ${MICROMAMBA_VERSION} for ${HOST_PLATFORM}" \
        "(${MAMBA_TAG}, attempt ${attempt}) ---"
    if gh release download "${MAMBA_TAG}" --repo mamba-org/micromamba-releases \
        --pattern "${MAMBA_ASSET}" --dir "${MAMBA_DLDIR}" --clobber \
        && [ -f "${MAMBA_DLDIR}/${MAMBA_ASSET}" ]; then
        mamba_installed=1
        break
    fi
    [ "${attempt}" -lt 3 ] && sleep $(( attempt * 10 ))
done
if [ "${mamba_installed}" != 1 ]; then
    echo "ERROR: micromamba download failed after 3 attempts (ensure gh is authenticated via" >&2
    echo "  GH_TOKEN or 'gh auth login', and that ${MAMBA_TAG} ships ${MAMBA_ASSET})" >&2
    exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    MAMBA_GOT="$(sha256sum "${MAMBA_DLDIR}/${MAMBA_ASSET}" | awk '{print $1}')"
else
    MAMBA_GOT="$(shasum -a 256 "${MAMBA_DLDIR}/${MAMBA_ASSET}" | awk '{print $1}')"
fi
if [ "${MAMBA_GOT}" != "${MAMBA_SHA}" ]; then
    echo "ERROR: micromamba ${MAMBA_ASSET} SHA256 mismatch -- refusing to execute it." >&2
    echo "  expected ${MAMBA_SHA}" >&2
    echo "  actual   ${MAMBA_GOT}" >&2
    exit 1
fi
echo "micromamba ${MAMBA_ASSET} SHA256 verified"

mv -f "${MAMBA_DLDIR}/${MAMBA_ASSET}" "${MAMBA_BIN}"
rm -rf "${MAMBA_DLDIR}"
chmod +x "${MAMBA_BIN}"
"${MAMBA_BIN}" --version

# MAMBA_ROOT_PREFIX is where micromamba stashes its package cache.
# Use a BUILD_PREFIX-local dir rather than $HOME/micromamba-root so a
# developer running this script locally doesn't end up with a stray
# ~/micromamba-root. The CI runner is ephemeral so location doesn't
# matter there.
export MAMBA_ROOT_PREFIX="${BUILD_PREFIX}/micromamba-root"
mkdir -p "${MAMBA_ROOT_PREFIX}"
# Remove ${PIXI_ENV} cleanly — micromamba 2.x's `create -p` creates
# the prefix dir itself and refuses if the path already exists as a
# non-conda directory ("Non-conda folder exists at prefix"). Do NOT
# pre-mkdir.
rm -rf "${PIXI_ENV}"

# All the wheel-build GDAL pins live once in pyproject.toml — the gdal-family libs
# (gdal + libgdal-netcdf/hdf4/grib/jp2openjpeg) in [tool.pixi.feature.gdal.dependencies],
# build-only swig in [tool.pixi.feature.wheel-build.dependencies]. ci/gdal-pin.py is the
# single reader of those tables; calling it here keeps this cross-compile branch from
# re-encoding (or drifting from) the pins. The subprocess emits one spec per requested
# name, newline-separated, mapped onto the bash vars via `read`. micromamba accepts a
# conda match-spec concatenated as ``<name><spec>`` (e.g. ``gdal>=3.13,<3.14``).
GDAL_PIN="$(cd "$(dirname "$0")" && pwd)/gdal-pin.py"
if [[ ! -f "${GDAL_PIN}" ]]; then
    echo "ERROR: gdal-pin.py not found at ${GDAL_PIN}" >&2
    exit 1
fi

{ read -r GDAL_SPEC; read -r LIBGDAL_NETCDF_SPEC; \
        read -r LIBGDAL_HDF4_SPEC; read -r LIBGDAL_GRIB_SPEC; \
    read -r LIBGDAL_JP2_SPEC; read -r SWIG_SPEC; } \
    < <(python3 "${GDAL_PIN}" gdal libgdal-netcdf libgdal-hdf4 libgdal-grib libgdal-jp2openjpeg swig)

# The baseline-asserted libraries are pinned to the locked solve rather than a range, so this
# branch materializes the same native stack as every lock-installed platform. gdal-pin.py raises
# if any name is absent from pixi.lock for this environment/platform, so a typo cannot quietly
# drop a pin and hand the choice back to the solver.
{ read -r PROJ_SPEC; read -r GEOS_SPEC; read -r HDF5_SPEC; } \
    < <(python3 "${GDAL_PIN}" --locked --platform "${TARGET_PLATFORM}" proj geos hdf5)

# Assert the invariant rather than leave it to `set -e` firing on `read`'s EOF status, which is all
# that protected this before and is stated nowhere in the code. Two harmless-looking rewrites would
# reopen #1632 by leaving a spec empty -- piping through `head`, or adding `|| true` -- and an extra
# line on the producer's stdout would shift all three assignments by one. Any of those used to
# surface far from its cause, in micromamba's spec parser; the loop below stops the build here
# instead, naming the spec that is not an exact `==<version>` pin from pixi.lock.
for spec_name in PROJ_SPEC GEOS_SPEC HDF5_SPEC; do
    spec_value="${!spec_name}"
    case "${spec_value}" in
        ==*) ;;
        *)
            echo "ERROR: ${spec_name}='${spec_value}' is not an exact pin from pixi.lock." >&2
            echo "       ci/gdal-pin.py --locked must emit one '==<version>' line per package;" >&2
            echo "       without it this build would install an unpinned native stack (#1632)." >&2
            exit 1
            ;;
    esac
done

echo "--- Wheel-build pins (from pyproject.toml) ---"
echo "  gdal${GDAL_SPEC}"
echo "  libgdal-netcdf${LIBGDAL_NETCDF_SPEC}"
echo "  libgdal-hdf4${LIBGDAL_HDF4_SPEC}"
echo "  libgdal-grib${LIBGDAL_GRIB_SPEC}"
echo "  libgdal-jp2openjpeg${LIBGDAL_JP2_SPEC}"
echo "  swig${SWIG_SPEC}"
echo "--- Native-stack pins (from pixi.lock, ${TARGET_PLATFORM}) ---"
echo "  proj${PROJ_SPEC}"
echo "  geos${GEOS_SPEC}"
echo "  hdf5${HDF5_SPEC}"

echo "--- Creating ${TARGET_PLATFORM} env at ${PIXI_ENV} ---"
"${MAMBA_BIN}" create -p "${PIXI_ENV}" \
    --platform "${TARGET_PLATFORM}" \
    -c conda-forge \
    -y \
    "gdal${GDAL_SPEC}" \
    "libgdal-netcdf${LIBGDAL_NETCDF_SPEC}" \
    "libgdal-hdf4${LIBGDAL_HDF4_SPEC}" \
    "libgdal-grib${LIBGDAL_GRIB_SPEC}" \
    "libgdal-jp2openjpeg${LIBGDAL_JP2_SPEC}" \
    "swig${SWIG_SPEC}" \
    "proj${PROJ_SPEC}" \
    "geos${GEOS_SPEC}" \
    "hdf5${HDF5_SPEC}"

echo "=== setup-gdal-micromamba.sh complete ==="
