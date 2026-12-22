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

import ctypes
import os
import sys
import sysconfig
import warnings
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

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


# Handles from `os.add_dll_directory()` for companion plugin directories (#1841). Anchored at
# module scope for the same reason as `_DLL_HANDLE`: letting a handle be collected drops the
# directory off the DLL search path mid-process. Companions are a list, so this is a list. The
# handle type is an opaque Windows-only object with no portable annotation, hence `Any`.
_COMPANION_DLL_HANDLES: list[Any] = []

# The companion directories already registered, so a second `Config()` in the same process does
# not take a duplicate handle for a directory that is already on the search path. Kept separate
# from the `%PATH%` membership check below on purpose: the directory may already be on `%PATH%`
# for unrelated reasons (a conda activation), and it still needs its handle the first time.
_COMPANION_DLL_DIRS_REGISTERED: set[str] = set()


def register_companion_dll_dirs(dirs: Iterable[Path]) -> None:
    r"""Put each companion GDAL plugin directory on the Windows DLL search path (#1841).

    GDAL loads a plugin from ``GDAL_DRIVER_PATH`` with a plain ``LoadLibrary``, which resolves
    the plugin's *dependent* DLLs through ``%PATH%`` and the standard search order. When that load
    happens depends on the plugin: an eagerly-loaded one is resolved during
    ``gdal.AllRegister()``, while a deferred plugin (GDAL >= 3.9) registers from metadata first and
    is only fully loaded at its first real use. Registering before ``AllRegister`` is correct for
    either, because it is the earliest point at which the load can occur. Windows has no ``$ORIGIN``/``@loader_path``, so a runtime library
    shipped *beside* the plugin -- the Arrow DLLs next to ``ogr_Parquet.dll``, say -- is invisible
    to that load and it fails with error 126, naming the plugin rather than the dependency it could
    not find.

    Core composes companion directories onto ``GDAL_DRIVER_PATH`` and registers them without
    importing the companion distribution (the #1810 containment), so the companion never gets an
    import-time hook on this path to configure its own search path. Core is therefore the only
    place that can do it, and this is the companion-directory counterpart of what
    :func:`_register_windows_dll_dirs` already does for core's own libs directory.

    The ``%PATH%`` prepend is the half that fixes a GDAL-loaded plugin; the ``add_dll_directory``
    handle is taken for parity with :func:`_register_windows_dll_dirs`, because GDAL's loader does
    not pass ``LOAD_LIBRARY_SEARCH_USER_DIRS`` and so never consults those directories -- a
    ctypes-style load of the same directory does.

    No-ops off Windows, where a plugin's siblings already resolve through ``$ORIGIN`` /
    ``@loader_path``, and when there are no companions at all. Registering the same directory
    again is also a no-op: more than one ``Config`` per process is normal, so a directory already
    registered takes neither a second handle nor a second ``%PATH%`` entry.

    Args:
        dirs: The companion plugin directories, from ``companion_plugin_dirs()``.

    Examples:
        - An install with no companion distribution is left completely alone, on every platform:
            ```python
            >>> import os
            >>> from pyramids.base._bootstrap import register_companion_dll_dirs
            >>> before = os.environ.get("PATH", "")
            >>> register_companion_dll_dirs(()) is None
            True
            >>> os.environ.get("PATH", "") == before
            True

            ```
        - On Windows each directory is prepended, so the plugin's siblings resolve at load:
            ```python
            >>> from pathlib import Path  # doctest: +SKIP
            >>> register_companion_dll_dirs([Path("C:/site-packages/pyramids_lazy/gdalplugins")])  # doctest: +SKIP
            >>> print(os.environ["PATH"].split(os.pathsep)[0])  # doctest: +SKIP
            C:\site-packages\pyramids_lazy\gdalplugins

            ```
    """
    if sys.platform == "win32":
        for directory in dirs:
            candidate = str(directory)
            if candidate in _COMPANION_DLL_DIRS_REGISTERED:
                continue
            _COMPANION_DLL_DIRS_REGISTERED.add(candidate)
            _COMPANION_DLL_HANDLES.append(os.add_dll_directory(candidate))
            path = os.environ.get("PATH", "")
            if candidate not in path.split(os.pathsep):
                os.environ["PATH"] = (
                    candidate + os.pathsep + path if path else candidate
                )


class _DlInfo(ctypes.Structure):
    """`Dl_info` as `dladdr(3)` fills it, for resolving which object defines an address."""

    _fields_ = (
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    )


def _core_native_dirs() -> tuple[PurePosixPath, ...]:
    """Directories this installation keeps its *own* GDAL natives in.

    The two `_register_windows_dll_dirs` iterates: auditwheel and delvewheel place natives beside
    the package in `<site-packages>/pyramids_core.libs/`, and the older convention used
    `pyramids/.libs/`. `pyramids/_vendor/` is **not** among them -- it carries GDAL's SWIG Python
    bindings, while auditwheel repairs the libraries themselves into `pyramids_core.libs/`, so a
    `_vendor` candidate could never match the libgdal this selects.

    Returns:
        tuple[PurePosixPath, ...]: the candidate directories, posix-spelled so they compare
            against the paths read out of `/proc/self/maps` on any host.
    """
    pkg_dir = Path(__file__).resolve().parent.parent
    return (
        PurePosixPath(pkg_dir.parent.as_posix()) / "pyramids_core.libs",
        PurePosixPath(pkg_dir.as_posix()) / ".libs",
    )


def _defining_object(address: int) -> str | None:
    """Absolute path of the shared object that defines `address`, as `dladdr(3)` reports it.

    Args:
        address: an address inside the object, such as the one `dlsym` returned for a function.

    Returns:
        str | None: the path, or `None` when the loader cannot attribute the address or names it
            non-absolutely -- the caller promises an absolute path, and a relative one could not
            be re-opened later by `promote_gdal_symbols`.
    """
    found = None
    info = _DlInfo()
    resolved = ctypes.CDLL(None).dladdr(ctypes.c_void_p(address), ctypes.byref(info))
    if resolved and info.dli_fname:
        name = os.fsdecode(info.dli_fname)
        found = name if name.startswith("/") else None
    return found


def _linked_libgdal_path() -> str | None:
    """Path of the `libgdal` the imported `osgeo._gdal` actually resolves GDAL symbols from.

    This is the only question whose answer is right in *every* layout. `dlsym` on the binding's
    own handle searches that object and its dependencies, so the address it returns for
    `GDALAllRegister` belongs to whichever libgdal that binding links -- vendored wheel, shared
    conda build or source tree alike -- and `dladdr(3)` names the file it came from. Selecting
    by directory or by map order can only ever approximate that.

    Reads `sys.modules` rather than importing `osgeo`: promotion must not be what first drags
    GDAL into a process.

    Returns:
        str | None: the absolute path, or `None` off Linux, when `osgeo._gdal` is not imported,
            or when the platform's loader does not answer.
    """
    found = None
    binding = getattr(sys.modules.get("osgeo._gdal"), "__file__", None)
    if sys.platform.startswith("linux") and binding is not None:
        try:
            handle = ctypes.CDLL(binding, mode=os.RTLD_NOLOAD)
            address = ctypes.cast(handle.GDALAllRegister, ctypes.c_void_p).value
            found = None if address is None else _defining_object(address)
        except (AttributeError, OSError, ValueError):
            found = None
    return found


def _mapped_libgdal_paths() -> list[str]:
    """Every `libgdal` currently mapped into this process, in `/proc/self/maps` order.

    Read from the map rather than guessed from a soname, because the name is exactly what cannot
    be relied on: an auditwheel-repaired wheel carries a content-hashed `libgdal-<hash>.so.*`
    that changes between releases, while conda-forge ships a plain `libgdal.so.<ver>`. The mapped
    path is the same object in both layouts.

    Returns:
        list[str]: the distinct absolute paths; empty on a platform without `/proc/self/maps` or
            when no libgdal is mapped (nothing has imported `osgeo` yet).
    """
    paths: list[str] = []
    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            for line in maps:
                path = line.rstrip("\n").partition(" /")[2]
                if path and PurePosixPath("/" + path).name.startswith("libgdal"):
                    candidate = "/" + path
                    if candidate not in paths:
                        paths.append(candidate)
    except OSError:
        paths = []
    return paths


def _resident_libgdal_path() -> str | None:
    """Absolute path of the `libgdal` whose symbols a core-built plugin has to bind against.

    A process running this stack **can** map more than one libgdal: on a PyPI layout core's own
    sits beside the separate, older copy `pyogrio` vendors into its wheel, and `pyogrio` arrives
    as soon as anything touches the vector path. (A conda layout maps one -- everything links the
    environment's shared build -- which is why step 3 below is still correct there.) Returning
    merely the first one in the map promoted whichever happened to sit lowest in memory, so a
    plugin built against core's GDAL could be handed pyogrio's and fail on a symbol that version
    never exported (#1870).

    Resolution order, narrowest first:

    1. the libgdal `osgeo._gdal` actually links, via `dladdr` -- correct in every layout;
    2. failing that, a mapped libgdal under one of core's own native directories;
    3. failing that, the first mapped libgdal -- a conda layout vendors nothing of its own and
       the single shared `libgdal.so.<ver>` is the right answer.

    Returns:
        str | None: the path, or `None` when no libgdal is mapped or the platform has no
            `/proc/self/maps`.
    """
    found = _linked_libgdal_path()
    if found is None:
        mapped = _mapped_libgdal_paths()
        owned = tuple(f"{directory}/" for directory in _core_native_dirs())
        found = next(
            (path for path in mapped if path.startswith(owned)),
            next(iter(mapped), None),
        )
    return found


def promote_gdal_symbols() -> bool:
    """Publish core's own `libgdal` symbols to the process-global scope (Linux, on demand).

    Which libgdal is promoted matters as much as the promotion itself. A process running this
    stack maps several, so the library is chosen by `_resident_libgdal_path`, which asks the
    loader for the one `osgeo._gdal` is actually bound to -- promoting a sibling package's older
    copy publishes a GDAL that does not export the symbols a core-built plugin needs (#1870).

    A GDAL driver plugin is `dlopen`-ed *by* libgdal. ELF has no flat-namespace fallback and
    CPython loads `osgeo._gdal` with `RTLD_LOCAL`, so libgdal's symbols stay private to that
    extension and a plugin which does not hard-link one specific libgdal cannot resolve
    `GDALAllRegister` -- it fails with `undefined symbol: _ZTI8OGRLayer`. Hard-linking is what
    the plugin must avoid, because the soname differs between a pip-wheel and a conda layout.

    `dlopen(RTLD_NOLOAD | RTLD_GLOBAL)` promotes an object that is already mapped, returning the
    same handle without re-running its constructors, so this does not load a second GDAL.

    **This is deliberately NOT called at `import pyramids`.** Widening the scope makes every
    object loaded *afterwards* resolve `GDAL*` / `proj_*` / `GEOS*` against libgdal's copies
    rather than its own bundled ones, and several PyPI wheels in this stack ship their own
    (`pyproj` a libproj plus `proj.db`, `shapely` a libgeos, `pyogrio` a whole second libgdal of
    a different minor). Promoting during import broke exactly that way: PROJ lost its database
    context and cross-CRS transforms returned `nan`. Called later, it is safe for everything
    already imported -- CPython always adds `RTLD_NOW` when loading an extension, so those
    modules bound their symbols eagerly at load and are never re-bound.

    The caller therefore owns the timing: promote once the packages that matter are loaded and
    immediately before `gdal.AllRegister()` is re-run to pick up a plugin that previously failed
    to load. `pyramids-lazy` is the intended caller, which keeps the cost on processes that
    actually install the plugin.

    Returns:
        bool: `True` when core's libgdal was promoted. `False` on a non-Linux platform (macOS
            host-resolves through its two-level namespace, Windows PE binds by DLL name), when
            `gdal_env_is_host_managed()` defers to a host (#1588), or when no libgdal is mapped.

    Examples:
        - Off Linux, or before anything has imported `osgeo`, it reports that it did nothing:
            ```python
            >>> from pyramids.base._bootstrap import promote_gdal_symbols
            >>> promote_gdal_symbols()  # doctest: +SKIP
            True

            ```

    See Also:
        _resident_libgdal_path: chooses which mapped libgdal this promotes.
        gdal_env_is_host_managed: the #1588 switch that makes this decline.
    """
    promoted = False
    if sys.platform.startswith("linux") and not gdal_env_is_host_managed():
        library = _resident_libgdal_path()
        if library is not None:  # pragma: no cover - see below
            # Not measurable by coverage, and deliberately so: widening the scope inside the
            # pytest process would leave it widened for every later test, which is the exact
            # failure this function's docstring describes. The Linux probes in
            # tests/base/test_bootstrap.py therefore exercise these lines in a SUBPROCESS,
            # where coverage cannot follow them. The decision logic above is covered in-process.
            flags = os.RTLD_NOLOAD | os.RTLD_GLOBAL
            try:
                ctypes.CDLL(library, mode=flags)
            except OSError:
                promoted = False
            else:
                promoted = True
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
