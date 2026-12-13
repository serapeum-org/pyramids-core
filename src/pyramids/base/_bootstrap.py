"""Runtime vendor bootstrap for the pyramids platform wheel.

When `pyramids` is installed from a platform wheel,
`pyramids/_vendor/osgeo/` ships GDAL's Python SWIG bindings and
`pyramids/_data/` ships GDAL_DATA + PROJ_DATA.
`activate_vendored_osgeo(pkg_dir)` injects `_vendor/` into `sys.path`
and configures the env vars + Windows DLL directories that the bundled
GDAL needs. It is called once from `pyramids/__init__.py` BEFORE any
`from osgeo import ...` anywhere downstream — `pyramids.base._configure`
does that import at module load and would fail without the bootstrap.

The bootstrap is a no-op on editable / dev installs that don't have
`_vendor/` populated (the normal `pixi shell -e dev` setup) and skips
with a warning if the vendored `_gdal.<EXT>` doesn't match the
current Python ABI (defensive against stale leftover dirs from a
prior local cibuildwheel run).

Lives under `pyramids/base/` (not at the package root) so internal
infrastructure modules are grouped together. `pkg_dir` is passed
explicitly by the caller (resolved via `pyramids.__path__`) rather
than derived from `__file__`, so this module can move anywhere within
the package without the vendor-dir resolution breaking.
"""

from __future__ import annotations

import os
import sys
import sysconfig
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# Captured at import time, BEFORE pyramids puts its vendored osgeo on sys.path and before
# any `from osgeo import ...` runs downstream: `pyramids/__init__.py` imports this module
# above those imports. If `osgeo` is already in `sys.modules` here, a host application
# (QGIS being the motivating case) loaded its own GDAL first, and pyramids must not clobber
# the host's process-global GDAL environment. See `gdal_env_is_host_managed` and #1588.
_HOST_GDAL_PRELOADED = "osgeo" in sys.modules

# Captured alongside the preload flag: whether a host or a conda activation had already configured
# GDAL's driver/data environment before pyramids loaded. Auto-detection requires BOTH signals --
# `osgeo` in sys.modules alone is too coarse (a plain standalone `import osgeo` sets it), so it is
# paired with evidence that a host configured GDAL itself. Only the GDAL driver/data vars count:
# PROJ_LIB / PROJ_DATA are orthogonal (a standalone user sets them for pyproj, which must not read as
# a host), and membership (`in os.environ`, not truthiness) so an explicit empty value still counts
# as "the host set this". Without this pairing a non-activated-conda or osgeo-first user would be
# read as a host, skip discovery, and lose the netCDF / HDF5 / GRIB plugins -- see #1588 review
# H1/L1/L2/L3.
_HOST_GDAL_ENV_PRESENT = any(
    var in os.environ for var in ("GDAL_DRIVER_PATH", "GDAL_DATA")
)


def host_gdal_preloaded() -> bool:
    """Whether a host application's GDAL (`osgeo`) was imported before pyramids.

    Captured once at this module's import, which `pyramids/__init__.py` runs before its own
    `from osgeo import ...`. `True` means pyramids is embedded in a process that already owns
    GDAL -- QGIS is the motivating case (#1588).

    Returns:
        bool: `True` when `osgeo` was already imported before pyramids loaded.

    Examples:
        - A plain standalone import has no host GDAL to defer to:
            ```python
            >>> from pyramids.base._bootstrap import host_gdal_preloaded
            >>> host_gdal_preloaded()  # doctest: +SKIP
            False

            ```
    """
    return _HOST_GDAL_PRELOADED


def gdal_env_is_host_managed() -> bool:
    """Whether pyramids must leave the process-global GDAL environment to a host.

    When `True`, pyramids does not set or overwrite `GDAL_DRIVER_PATH`, `GDAL_DATA`,
    `PROJ_LIB` / `PROJ_DATA` or `PATH` and does not activate its vendored GDAL tree -- it leaves
    those environment variables to whatever host already set them (#1588). On Linux it also
    declines the global-symbol promotion and its pre-import (see `promotion_is_wanted`), both of
    which are process-global GDAL changes of the same kind. Resolution, highest precedence first:

    - `PYRAMIDS_MANAGE_GDAL_ENV` -- `0` / `false` / `no` / `off` forces host-managed; `1` / `true`
      / `yes` / `on` forces pyramids-managed; any other value (empty, whitespace, a typo) is
      ignored and falls through to auto-detection rather than silently clobbering the host.
    - auto-detection -- host-managed only when a host both imported `osgeo` before pyramids
      (`host_gdal_preloaded`) AND had already configured GDAL's driver/data env (`GDAL_DRIVER_PATH`
      or `GDAL_DATA` set). Requiring the configured env as well as the import avoids misreading a
      bare standalone `import osgeo` as a host and dropping plugin discovery. Auto-detection is
      best-effort; an embedder should set `PYRAMIDS_MANAGE_GDAL_ENV=0` for a guarantee.

    `PYRAMIDS_KEEP_GDAL_ENV` is deliberately not consulted here: it only re-ranks the composed
    `GDAL_DRIVER_PATH` so an inherited value leads, which is orthogonal to leaving the whole
    GDAL environment untouched.

    Returns:
        bool: `True` when pyramids should leave the GDAL environment variables to the host.

    Examples:
        - A standalone process manages its own GDAL env by default:
            ```python
            >>> from pyramids.base._bootstrap import gdal_env_is_host_managed
            >>> gdal_env_is_host_managed()  # doctest: +SKIP
            False

            ```
    """
    override = os.environ.get("PYRAMIDS_MANAGE_GDAL_ENV", "").strip().lower()
    if override in ("0", "false", "no", "off"):
        return True
    if override in ("1", "true", "yes", "on"):
        return False
    return _HOST_GDAL_PRELOADED and _HOST_GDAL_ENV_PRESENT


# Module-level handle from `os.add_dll_directory()` on Windows.
# add_dll_directory returns a context-manager-style handle; if the
# handle gets garbage-collected the directory falls off the DLL
# search path mid-process. Anchor it at module scope so the bootstrap
# module's lifetime (= the Python process's lifetime) keeps the
# directory registered.
_DLL_HANDLE = None


def _configure_gdal_data_env(data_dir: Path) -> None:
    """Point GDAL / PROJ / libcurl at the wheel's bundled data directories.

    ``GDAL_DATA`` / ``PROJ_DATA`` / ``PROJ_LIB`` and the CA bundle use
    ``setdefault`` so a user/system override wins; ``GDAL_DRIVER_PATH`` is
    forced to the bundled plugins dir (they are ABI-locked to the bundled
    libgdal) unless ``PYRAMIDS_KEEP_GDAL_ENV=1``.
    """
    gdal_data = data_dir / "gdal_data"
    proj_data = data_dir / "proj_data"
    gdal_plugins = data_dir / "gdalplugins"
    ca_bundle = data_dir / "ssl" / "cacert.pem"
    if gdal_data.is_dir():
        os.environ.setdefault("GDAL_DATA", str(gdal_data))
    if proj_data.is_dir():
        os.environ.setdefault("PROJ_DATA", str(proj_data))
        os.environ.setdefault("PROJ_LIB", str(proj_data))
    if gdal_plugins.is_dir():
        # GDAL_DRIVER_PATH points at compiled driver plugins (gdal_netCDF.so,
        # gdal_HDF5.so, gdal_GRIB.so, ...) ABI-locked to the exact bundled
        # libgdal build, so it is FORCED to the bundled dir rather than
        # setdefault'd — a foreign (e.g. conda-activated) GDAL_DRIVER_PATH is
        # never safe for the bundled libgdal (issue #465). Power users can set
        # PYRAMIDS_KEEP_GDAL_ENV=1 to restore "inherited value wins".
        #
        # This is the EARLY value, covering the window before `from osgeo import …`
        # runs. It is not the last word: `Config.initialize_gdal` recomposes the
        # final path from the bundled dir + any companion plugin dirs + a discovered
        # conda/system dir (see `pyramids.base._gdal_plugins`) and writes it once,
        # before `gdal.AllRegister()` actually loads the plugins.
        # A host-managed process never reaches here: activate_vendored_osgeo returns before
        # calling this helper when gdal_env_is_host_managed() (#1588). So the only choice left
        # is the #465 force vs. the PYRAMIDS_KEEP_GDAL_ENV opt-out.
        if os.environ.get("PYRAMIDS_KEEP_GDAL_ENV") == "1":
            os.environ.setdefault("GDAL_DRIVER_PATH", str(gdal_plugins))
        else:
            os.environ["GDAL_DRIVER_PATH"] = str(gdal_plugins)
    if ca_bundle.is_file():
        # The bundled libcurl bakes its CA path to the wheel-build prefix,
        # absent in the consuming env, so /vsicurl HTTPS fails with "error
        # adding trust anchors". Re-point GDAL / PROJ / libcurl at the vendored
        # cacert.pem; setdefault keeps any user override authoritative (#412).
        ca_str = str(ca_bundle)
        os.environ.setdefault("GDAL_HTTP_CAINFO", ca_str)
        os.environ.setdefault("PROJ_CURL_CA_BUNDLE", ca_str)
        os.environ.setdefault("CURL_CA_BUNDLE", ca_str)
        os.environ.setdefault("SSL_CERT_FILE", ca_str)


def _register_windows_dll_dirs(pkg_dir: Path) -> None:  # pragma: no cover
    """Register the wheel's native DLL directory on Windows.

    delvewheel places DLLs at ``<site-packages>/pyramids_core.libs/``; this is a
    safety net for that layout and the older ``pyramids/.libs/`` convention. The
    dir is also prepended to ``PATH`` because GDAL's native plugin loader uses
    raw ``LoadLibrary`` (no ``SEARCH_USER_DIRS``), which ignores
    ``add_dll_directory``. The handle is anchored at module scope so the
    directory stays registered for the process lifetime.
    """
    # os.add_dll_directory exists only on Windows. The sole call site already guards on
    # sys.platform, but repeat it here so mypy (run on Linux in CI) narrows sys.platform
    # and stops flagging the attribute as undefined.
    if sys.platform != "win32":
        return
    global _DLL_HANDLE
    for candidate in (pkg_dir / ".libs", pkg_dir.parent / "pyramids_core.libs"):
        if candidate.is_dir():
            _DLL_HANDLE = os.add_dll_directory(str(candidate))
            candidate_str = str(candidate)
            path = os.environ.get("PATH", "")
            if candidate_str not in path.split(os.pathsep):
                os.environ["PATH"] = candidate_str + os.pathsep + path
            break


@contextmanager
def _dlopen_with_global_symbols() -> Iterator[bool]:
    """Add `RTLD_GLOBAL` to the interpreter's dlopen flags for the duration of the block.

    Yields:
        bool: `True` when the flags were widened, `False` when the platform exposes no dlopen
            flags to set, so callers can report whether promotion happened. The sole caller,
            `import_osgeo_with_global_symbols`, opens the block only once `promotion_is_wanted`
            has confirmed Linux, so in pyramids the `False` arm is only reached with the accessors
            faked away.
    """
    getter = getattr(sys, "getdlopenflags", None)
    setter = getattr(sys, "setdlopenflags", None)
    rtld_global = getattr(os, "RTLD_GLOBAL", None)
    if getter is None or setter is None or rtld_global is None:
        yield False
        return
    previous = getter()
    setter(previous | rtld_global)
    try:
        yield True
    finally:
        # Restore rather than leave the process widened: every later C-extension import would
        # otherwise publish its symbols globally too.
        setter(previous)


def promotion_is_wanted() -> bool:
    """Whether this process should widen libgdal's symbol scope at all.

    Three independent reasons to decline, checked in this order:

    - `osgeo` is already imported -- dlopen flags are not retroactive, so there is nothing left
      to promote and a host that loaded GDAL first keeps the visibility it chose.
    - the GDAL environment is host-managed -- widening the scope is a process-global GDAL
      change, which is precisely what `gdal_env_is_host_managed` says to leave alone (#1588).
      Because this gate sits in front of both steps, `PYRAMIDS_MANAGE_GDAL_ENV=0` is also the
      documented way to switch off the promotion and the `_bind_bundled_native_consumers`
      pre-import together, and with them the interposition that pair creates.
    - the platform is not Linux -- the rationale is an ELF one; macOS host-resolves through its
      two-level namespace and Windows PE binds imports by DLL name.

    Returns:
        bool: `True` only when all three allow it, in which case the caller may pre-bind and
            promote.

    Examples:
        - A running pyramids session has already imported `osgeo`, so it always declines:
            ```python
            >>> from pyramids.base._bootstrap import promotion_is_wanted
            >>> promotion_is_wanted()
            False

            ```
        - `import_osgeo_with_global_symbols` reports exactly what this decides, so the two always
          agree -- a declined promotion means nothing was imported or pre-bound:
            ```python
            >>> from pyramids.base._bootstrap import (
            ...     import_osgeo_with_global_symbols,
            ...     promotion_is_wanted,
            ... )
            >>> promotion_is_wanted()
            False
            >>> import_osgeo_with_global_symbols()
            False

            ```

    See Also:
        import_osgeo_with_global_symbols: the sole caller, which performs the promotion when this
            returns `True`.
        gdal_env_is_host_managed: the host-managed check this consults, and its
            `PYRAMIDS_MANAGE_GDAL_ENV` override.
    """
    if "osgeo" in sys.modules:
        wanted = False
    elif gdal_env_is_host_managed():
        wanted = False
    else:
        wanted = sys.platform.startswith("linux")
    return wanted


def _bind_bundled_native_consumers() -> None:
    """Load the deps that bundle their own copy of a library libgdal also links.

    Installed from PyPI, `pyproj`, `shapely` and `pyogrio` ship manylinux wheels that vendor
    their own natives -- libproj (plus pyproj's own `proj.db`), libgeos, and in pyogrio's case a
    whole second `libgdal` (`pyogrio.libs/libgdal-*.so.38.3.12.4`, GDAL 3.12 against core's
    3.13). Alongside a conda-forge libgdal that links conda's copies, that puts two copies of
    each in one process, which is fine while every extension resolves against the copy its own
    `DT_NEEDED` names. (In an all-conda environment they share one copy and there is nothing to
    interpose; the hook is then merely an early import.)

    Widening libgdal's scope breaks that: anything loaded *after* the promotion resolves
    `proj_*` / `GEOS*` / `GDAL*` against libgdal's copies instead of its own bundled ones, and
    pyproj's database path was set on the copy it no longer reaches -- every CRS lookup then
    fails with `proj_create: no database context specified`. pyogrio is the worst case: its
    bundled GDAL is a different minor version from core's, so interposing core's would hand it a
    mismatched ABI rather than a merely different instance. Importing them first makes each bind
    its own library before the global scope widens; already-resolved bindings are not revisited.

    All three resolve on Linux, the only platform this runs on: `pyproj` and `shapely` are
    declared dependencies and `pyogrio` arrives as geopandas' own hard requirement (the conda
    environment declares it directly), while the musllinux wheel vendors shapely + geopandas +
    pyogrio under `_vendor/`, already on `sys.path` from `activate_vendored_osgeo`. An
    `ImportError` here is therefore a broken install, and is left to surface from the normal
    import that follows rather than being masked.

    This list covers the native-bundling packages core brings in itself. A package the *user*
    installs that vendors a library in libgdal's closure -- rasterio and fiona being the obvious
    ones -- and imports it after pyramids is still exposed, because the widened scope outlives
    this hook even though the flag window does not. That exposure is created by the promotion, not
    inherited: without it each wheel resolves against its own natives. `PYRAMIDS_MANAGE_GDAL_ENV=0`
    switches off the promotion and this pre-import together (see `promotion_is_wanted`), and
    importing such a package before pyramids avoids the exposure as well, since bindings already
    resolved are never revisited.
    """
    import pyogrio  # noqa: F401
    import pyproj  # noqa: F401
    import shapely  # noqa: F401


def import_osgeo_with_global_symbols() -> bool:
    """Import `osgeo` so libgdal's symbols land in the process-global namespace (#1813).

    ELF has no flat-namespace fallback and CPython loads `osgeo._gdal` with `RTLD_LOCAL`, so
    libgdal's symbols stay private to that extension. A GDAL driver plugin that drops its
    core-private libgdal `DT_NEEDED` -- which it must, to load in both a pip-wheel and a conda
    layout -- is dlopened *by* libgdal and has to resolve `GDALAllRegister` and friends from the
    global namespace; without this it fails with `undefined symbol: _ZTI8OGRLayer`.

    Call this once from `pyramids/__init__.py`, after `activate_vendored_osgeo` has put
    `_vendor/` on `sys.path` and before anything else imports osgeo. It is a separate call rather
    than part of `activate_vendored_osgeo`, and is made unconditionally rather than off that
    function's result: the promotion is needed in EVERY Linux layout, while
    `activate_vendored_osgeo` returns `False` whenever there is no `_vendor/osgeo/` -- the conda
    layout among them. Conda is therefore why the promotion cannot hang off that return value, not
    the only layout it exists for. Importing any pyramids submodule runs that `__init__`, so the
    bootstrap's own call is the only one that can return `True`; every later call finds `osgeo` in
    `sys.modules` already and reports `False`.

    Scoped to Linux. The rationale above is an ELF one: macOS resolves a plugin built with
    `-undefined dynamic_lookup` against the host through its two-level namespace and needs no
    promotion, and Windows PE binds imports by DLL name, where `RTLD_*` does not exist at all.
    Widening the scope on either would buy nothing and import the interposition risk described in
    `_bind_bundled_native_consumers` for free, so `promotion_is_wanted` declines on both and the
    osgeo import is left to the normal `pyramids.base._configure` one.

    Returns:
        bool: `True` when this call performed the import with the flags widened. `False` whenever
            `promotion_is_wanted` declines, which it does for any of its three reasons: `osgeo`
            was already imported (dlopen flags cannot be applied retroactively, so a host that
            loaded GDAL first keeps whatever visibility it chose -- see #1588), the GDAL
            environment is host-managed (`gdal_env_is_host_managed` -- an embedding host, or
            `PYRAMIDS_MANAGE_GDAL_ENV=0`), or the platform is not Linux. In each of those cases
            nothing is imported or pre-bound here.

    Examples:
        - Once `osgeo` is in `sys.modules` the call is a no-op and reports no promotion -- dlopen
          flags are not retroactive, and any running pyramids session is already in that state:
            ```python
            >>> import sys
            >>> from pyramids.base._bootstrap import import_osgeo_with_global_symbols
            >>> "osgeo" in sys.modules
            True
            >>> import_osgeo_with_global_symbols()
            False

            ```
        - On Linux the effect of the bootstrap's own call is visible after `import pyramids`:
          libgdal's symbols resolve through the process-global handle, which is exactly what a
          plugin dlopened by libgdal has to bind against:
            ```python
            >>> import ctypes
            >>> import pyramids
            >>> hasattr(ctypes.CDLL(None), "GDALAllRegister")  # doctest: +SKIP
            True

            ```

    See Also:
        promotion_is_wanted: the whole decision this delegates to, and its three decline reasons.
        activate_vendored_osgeo: puts `_vendor/` on `sys.path`; must run before this.
        host_gdal_preloaded: whether a host imported `osgeo` first, one case that returns `False`.
    """
    if not promotion_is_wanted():
        return False
    _bind_bundled_native_consumers()
    with _dlopen_with_global_symbols() as promoted:
        # Imported here, not at module scope, for two reasons that are specific to the
        # bootstrap: the import must happen INSIDE the RTLD_GLOBAL window to have any effect,
        # and osgeo is not importable until activate_vendored_osgeo has put `_vendor/` on
        # sys.path -- a module-scope import would break the bootstrap it belongs to.
        from osgeo import gdal  # noqa: F401
    return promoted


def activate_vendored_osgeo(pkg_dir: Path) -> bool:
    """Activate the vendored osgeo if `_vendor/osgeo/` exists + ABI-matches.

    Args:
        pkg_dir: directory of the `pyramids` package (containing
            `_vendor/` and `_data/`). The caller is responsible for
            resolving this — typically ``Path(pyramids.__path__[0])``
            from `pyramids/__init__.py`. No default is provided so the
            resolution stays at the caller and this module never has
            to guess its own location (which would be wrong now that
            it lives under `pyramids/base/`).

    Returns:
        ``True`` if the vendor bootstrap activated (sys.path was
        modified, env vars were set). ``False`` if no `_vendor/`
        directory exists or if its `_gdal.<EXT>` doesn't match the
        current Python ABI.
    """
    vendored_osgeo = pkg_dir / "_vendor" / "osgeo"

    if not vendored_osgeo.is_dir():
        return False

    if gdal_env_is_host_managed():
        # A host already owns GDAL (osgeo was imported before pyramids, or the embedder set
        # PYRAMIDS_MANAGE_GDAL_ENV=0). Use the host's GDAL and leave its process-global env --
        # GDAL_DRIVER_PATH / GDAL_DATA / PROJ_LIB / PATH -- untouched: skip the vendored tree
        # entirely rather than activating it (#1588). The host's already-imported osgeo stays
        # the one `from osgeo import ...` resolves to.
        return False

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    if not (vendored_osgeo / f"_gdal{ext_suffix}").is_file():
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        warnings.warn(
            f"pyramids: ignoring src/pyramids/_vendor/ — no "
            f"_gdal{ext_suffix} found (vendored for a different Python "
            f"ABI). Remove src/pyramids/_vendor and src/pyramids/_data "
            f"to silence this warning, or rebuild for Python {py_ver}.",
            stacklevel=2,
        )
        return False

    vendor_str = str(pkg_dir / "_vendor")
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)

    _configure_gdal_data_env(pkg_dir / "_data")

    if sys.platform == "win32":  # pragma: no cover
        _register_windows_dll_dirs(pkg_dir)

    if os.environ.get("PYRAMIDS_DEBUG_BOOTSTRAP"):  # pragma: no cover
        print(f"[pyramids] vendor dir: {vendor_str}")
        print(f"[pyramids] GDAL_DATA: {os.environ.get('GDAL_DATA')}")
        print(f"[pyramids] PROJ_DATA: {os.environ.get('PROJ_DATA')}")
        print(f"[pyramids] GDAL_HTTP_CAINFO: {os.environ.get('GDAL_HTTP_CAINFO')}")

    return True
