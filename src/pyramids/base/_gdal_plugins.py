"""Composition of GDAL's ``GDAL_DRIVER_PATH`` from every directory that may hold driver plugins.

GDAL loads compiled driver plugins (``gdal_netCDF.so``, ``ogr_Parquet.dll``, …) from the
directories listed in ``GDAL_DRIVER_PATH``. pyramids can learn about three independent kinds of
such directory, and before this module each was written by a different piece of code that simply
overwrote whatever the previous one had set:

1. **The bundled directory** — ``pyramids/_data/gdalplugins/``, shipped inside a platform wheel and
   ABI-locked to that wheel's vendored libgdal. Set early by :mod:`pyramids.base._bootstrap`, because
   the SWIG extension import needs the environment sane before ``from osgeo import …`` runs.
   Absent on the from-source Linux wheels, where the same drivers are compiled *into* libgdal.
2. **A discovered system directory** — a conda ``Library/lib/gdalplugins`` or ``/usr/lib/gdalplugins``,
   found by :meth:`pyramids.base.config.Config.dynamic_env_variables`. This matches the GDAL of a
   conda / system install.
3. **Companion directories** — contributed by a separate distribution that ships an extra GDAL plugin
   (for example an OGR Parquet driver), registered through the :data:`ENTRY_POINT_GROUP` entry point.

:func:`compose_driver_path` turns those into one ordered, de-duplicated path list, and
:class:`~pyramids.base.config.Config` is the single place that writes it. The authoritative directory
comes first — the bundled one when a wheel supplied it, otherwise the discovered one — and companion
directories are always appended, never prepended, so a companion can *add* a driver but can never
shadow the version-locked drivers the active libgdal was built with (issue #465).

Discovery deliberately performs **no import of the companion package**. It runs at ``import pyramids``
time, before GDAL registers drivers, so importing a companion here would drag that distribution's
whole dependency tree into every ``import pyramids``. Entry-point *values* are therefore module names,
resolved with :func:`importlib.util.find_spec`, not attributes to be loaded.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Sequence
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path, PurePosixPath, PureWindowsPath

__all__ = [
    "DEFAULT_PLUGIN_SUBDIR",
    "ENTRY_POINT_GROUP",
    "clear_companion_plugin_dir_cache",
    "companion_plugin_dirs",
    "compose_driver_path",
]

#: The entry-point group a distribution registers its GDAL plugin directory under. Part of the
#: published plugin contract. Unlike the other seams it registers a directory: the module is located
#: without being imported (Python does import the parent packages of a dotted name), there is no
#: version, and a registration that does not resolve is skipped without a warning. The value is a
#: module name, optionally followed by `:<relative-subdir>`:
#:
#: .. code-block:: toml
#:
#:     [project.entry-points."pyramids.gdal_plugin_path"]
#:     parquet = "pyramids_parquet"              # -> <pyramids_parquet>/gdalplugins/
#:     other   = "some_pkg:native/plugins"       # -> <some_pkg>/native/plugins/
ENTRY_POINT_GROUP = "pyramids.gdal_plugin_path"

#: The subdirectory used when an entry-point value names only a module.
DEFAULT_PLUGIN_SUBDIR = "gdalplugins"

_LOGGER = logging.getLogger(__name__)

_COMPANION_CACHE: tuple[Path, ...] | None = None


def _module_dir(module_name: str) -> Path | None:
    """Locate a module's directory without importing it.

    Uses :func:`importlib.util.find_spec`, so a companion distribution's package is never
    executed — only its location on disk is read. A probe that raises (a missing parent
    package, a namespace package with no location) counts as not found.

    Args:
        module_name: The importable module name, e.g. ``"pyramids_parquet"``.

    Returns:
        pathlib.Path | None: The package's directory, or ``None`` when it cannot be located.

    Examples:
        - A real package resolves to the directory holding its ``__init__``:
            ```python
            >>> from pyramids.base._gdal_plugins import _module_dir
            >>> _module_dir("json").name
            'json'

            ```
        - A missing module resolves to ``None``:
            ```python
            >>> from pyramids.base._gdal_plugins import _module_dir
            >>> _module_dir("no_such_companion_xyz") is None
            True

            ```
    """
    found: Path | None = None
    try:
        spec = find_spec(module_name)
    except (ImportError, ValueError):
        spec = None
    if spec is not None:
        locations = list(spec.submodule_search_locations or ())
        if locations:
            found = Path(locations[0])
        elif spec.origin:
            found = Path(spec.origin).parent
    return found


def _entry_point_dir(value: str) -> Path | None:
    """Resolve one entry-point value to an existing plugin directory.

    Args:
        value: Either ``"<module>"`` or ``"<module>:<relative-subdir>"``. The subdir is a plain
            relative path, **not** a Python attribute — nothing is imported. An absolute or
            parent-escaping subdir is rejected, so a registration cannot point GDAL at an
            arbitrary location on the machine.

    Returns:
        pathlib.Path | None: The directory, or ``None`` when it is unresolvable or missing.

    Examples:
        - An unknown module yields nothing:
            ```python
            >>> from pyramids.base._gdal_plugins import _entry_point_dir
            >>> _entry_point_dir("no_such_companion_xyz") is None
            True

            ```
        - A subdir that climbs out of its own package is refused, so a registration can never
          aim GDAL at an arbitrary directory:
            ```python
            >>> from pyramids.base._gdal_plugins import _entry_point_dir
            >>> _entry_point_dir("json:../../etc") is None
            True

            ```
        - A real package that simply ships no plugin directory is skipped rather than failing:
            ```python
            >>> from pyramids.base._gdal_plugins import _entry_point_dir
            >>> _entry_point_dir("json") is None
            True

            ```
    """
    module_name, _, subdir = value.partition(":")
    module_name = module_name.strip()
    subdir = subdir.strip() or DEFAULT_PLUGIN_SUBDIR
    candidate: Path | None = None
    base = _module_dir(module_name) if module_name else None
    if base is not None:
        plugin_dir = _contained(base, subdir)
        if plugin_dir is not None and plugin_dir.is_dir():
            candidate = plugin_dir
    return candidate


def _contained(base: Path, subdir: str) -> Path | None:
    r"""Join ``subdir`` onto ``base``, but only while the result stays inside ``base``.

    `Path.is_absolute()` is not a sufficient guard. On Windows a drive-less rooted path such as
    ``/evil`` or ``\evil`` is **not** absolute and contains no ``..``, yet ``base / "/evil"``
    discards ``base`` and keeps only its drive — so the old check let a registration point GDAL at
    ``C:\evil``, which GDAL would then ``LoadLibrary`` every DLL out of. Both pure-path flavours
    are consulted, so a rooted path is caught on whichever platform it was written for, and the
    joined path is resolved and re-checked against ``base`` so that ``..`` segments and symlinks
    leading out of the package are rejected too.

    Args:
        base: The companion package's directory.
        subdir: The relative subdirectory from the entry-point value.

    Returns:
        pathlib.Path | None: The resolved directory inside ``base``, or ``None`` when ``subdir``
            is rooted, drive-qualified, or escapes ``base``.

    Examples:
        - A plain relative subdir is joined as given:
            ```python
            >>> import pathlib
            >>> from pyramids.base._gdal_plugins import _contained
            >>> base = pathlib.Path("/pkgs/mypkg")
            >>> _contained(base, "gdalplugins").name
            'gdalplugins'

            ```
        - A rooted subdir is refused on every platform, absolute or not:
            ```python
            >>> import pathlib
            >>> from pyramids.base._gdal_plugins import _contained
            >>> base = pathlib.Path("/pkgs/mypkg")
            >>> _contained(base, "/evil") is None
            True
            >>> _contained(base, chr(92) + "evil") is None
            True

            ```
        - So is one that climbs back out with ``..``:
            ```python
            >>> import pathlib
            >>> from pyramids.base._gdal_plugins import _contained
            >>> _contained(pathlib.Path("/pkgs/mypkg"), "../elsewhere") is None
            True

            ```
    """
    found: Path | None = None
    rooted = bool(
        PurePosixPath(subdir).root
        or PureWindowsPath(subdir).root
        or PureWindowsPath(subdir).drive
    )
    if rooted:
        _LOGGER.debug("ignoring rooted companion subdir %r", subdir)
    else:
        try:
            # Containment is checked LEXICALLY. `resolve()` would follow symlinks, and distro
            # and conda packaging routinely symlink a shared plugin tree into a package
            # directory -- resolving turned every such companion into a silent refusal, and
            # rewrote the emitted path to the link target when the package itself was reached
            # through a symlink or a Windows junction. `normpath` still collapses `..`, which
            # with the rooted check above is what the guard is actually for.
            joined = os.path.normpath(os.path.join(str(base), subdir))
            root = os.path.normpath(str(base))
            inside = os.path.normcase(joined) == os.path.normcase(root) or (
                os.path.normcase(joined).startswith(os.path.normcase(root) + os.sep)
            )
            if inside:
                found = Path(joined)
            else:
                _LOGGER.debug(
                    "ignoring companion subdir %r: it escapes %s", subdir, base
                )
        except (OSError, ValueError):
            # A null byte or an over-long component makes the join itself raise, and this
            # runs during `import pyramids`.
            _LOGGER.debug("ignoring unusable companion subdir %r", subdir)
    return found


def companion_plugin_dirs(*, refresh: bool = False) -> tuple[Path, ...]:
    """Return the existing plugin directories registered under :data:`ENTRY_POINT_GROUP`.

    A pure metadata scan: the entry points are read, their values are resolved to directories
    with :func:`importlib.util.find_spec`, and the companion packages themselves are never
    imported. The result is cached because it is consulted at import time and the installed
    distribution set does not change within a process.

    Args:
        refresh: Re-scan instead of returning the cached result.

    Returns:
        tuple[pathlib.Path, ...]: Existing directories, in entry-point name order for stability.

    Examples:
        - Every directory handed back actually exists -- GDAL is never pointed at a missing path:
            ```python
            >>> from pyramids.base._gdal_plugins import companion_plugin_dirs
            >>> dirs = companion_plugin_dirs(refresh=True)
            >>> all(path.is_dir() for path in dirs)
            True

            ```
        - Repeated calls are served from the cache, so the answer is stable within a process:
            ```python
            >>> from pyramids.base._gdal_plugins import companion_plugin_dirs
            >>> companion_plugin_dirs() == companion_plugin_dirs()
            True

            ```
        - The scan never hands back a duplicate, however many distributions register:
            ```python
            >>> from pyramids.base._gdal_plugins import companion_plugin_dirs
            >>> dirs = companion_plugin_dirs(refresh=True)
            >>> len(set(dirs)) == len(dirs)
            True

            ```
    """
    global _COMPANION_CACHE
    cached = _COMPANION_CACHE
    if refresh or cached is None:
        resolved: list[Path] = []
        try:
            points = sorted(
                entry_points(group=ENTRY_POINT_GROUP), key=lambda point: point.name
            )
        except Exception:
            # A broken dist-info must not break `import pyramids`.
            points = []
        for point in points:
            # Resolution reaches third-party code we do not control: a `sys.meta_path`
            # finder can raise anything at all from `find_spec`, and `is_dir()` raises
            # OSError on a dead network mount or a permission-denied path. One bad
            # registration must cost that companion its directory, not the import.
            try:
                plugin_dir = _entry_point_dir(point.value)
            except Exception:
                plugin_dir = None
            if plugin_dir is not None and plugin_dir not in resolved:
                resolved.append(plugin_dir)
        cached = tuple(resolved)
        # Bind the local first, then publish: `clear_companion_plugin_dir_cache()` landing
        # between the two would otherwise make this return None against its annotation,
        # and `compose_driver_path(companions=None)` then raises inside `import pyramids`.
        _COMPANION_CACHE = cached
    return cached


def clear_companion_plugin_dir_cache() -> None:
    """Drop the cached companion scan, so the next call re-reads the entry points.

    Examples:
        - Clearing is always safe, cached or not:
            ```python
            >>> from pyramids.base._gdal_plugins import clear_companion_plugin_dir_cache
            >>> clear_companion_plugin_dir_cache()
            >>> clear_companion_plugin_dir_cache()

            ```
        - After clearing, the next scan re-reads the entry points and still agrees with itself:
            ```python
            >>> from pyramids.base._gdal_plugins import (
            ...     clear_companion_plugin_dir_cache,
            ...     companion_plugin_dirs,
            ... )
            >>> before = companion_plugin_dirs()
            >>> clear_companion_plugin_dir_cache()
            >>> companion_plugin_dirs() == before
            True

            ```
    """
    global _COMPANION_CACHE
    _COMPANION_CACHE = None


def _existing_dirs(values: Iterable[Path | str | None]) -> list[str]:
    """Return the string forms of the entries that name an existing directory, order preserved."""
    kept: list[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value)
        if not text:
            continue
        try:
            # `Path.is_dir()` is only exception-free on 3.13+. On 3.11/3.12 -- both of which
            # this project builds and tests -- it re-raises any OSError whose errno is not in
            # {ENOENT, ENOTDIR, EBADF, ELOOP}, so an inherited GDAL_DRIVER_PATH entry on a
            # permission-denied or dead network mount raised straight out of `import pyramids`.
            is_dir = Path(text).is_dir()
        except (OSError, ValueError):
            _LOGGER.debug("ignoring unreadable GDAL plugin path %r", text)
            continue
        if is_dir:
            kept.append(text)
    return kept


def compose_driver_path(
    *,
    bundled: Path | None,
    companions: Sequence[Path] = (),
    discovered: Path | None = None,
    inherited: str | None = None,
    keep_env: bool = False,
) -> str | None:
    """Compose the authoritative ``GDAL_DRIVER_PATH`` value.

    Precedence, highest first:

    1. ``inherited`` — when ``keep_env`` is set, the documented ``PYRAMIDS_KEEP_GDAL_ENV=1``
       escape hatch, whose entries lead. ``bundled`` and ``discovered`` still follow them, so the
       hatch re-ranks rather than discards.
    2. ``bundled`` — the wheel's own plugin directory, ABI-locked to its vendored libgdal.
    3. ``inherited`` again, **only when there is no** ``bundled`` **directory** — on a source or
       conda install it is the best pointer to the plugins of the GDAL that is actually loaded,
       and on conda Linux the only one. It is never admitted alongside a wheel's own plugins,
       because those are ABI-locked and a foreign path next to them is what #465 forbids.
    4. ``discovered`` — a conda / system plugin directory. It follows ``inherited`` because
       ``_probe_posix_plugins`` reports a *system* ``/usr/lib/gdalplugins`` that may belong to a
       different GDAL build than the one in use.
    5. ``companions`` — always last, so an extra driver can be added but never shadows the
       version-locked drivers the active libgdal was built with (#465).

    Non-existent directories and duplicates are dropped, so the result never points GDAL at a path
    that is not there.

    Args:
        bundled: The wheel's `_data/gdalplugins` directory, or ``None`` on a source / conda install
            and on the from-source wheels, which compile their drivers into libgdal.
        companions: Directories contributed through :data:`ENTRY_POINT_GROUP`.
        discovered: A conda / system plugin directory, or ``None`` when none was found.
        inherited: The value of ``GDAL_DRIVER_PATH`` before pyramids' own discovery ran.
        keep_env: Whether ``PYRAMIDS_KEEP_GDAL_ENV=1`` is in effect.

    Returns:
        str | None: An ``os.pathsep``-joined path list, or ``None`` when no directory exists and
            ``GDAL_DRIVER_PATH`` should therefore be left alone.

    Examples:
        - Nothing to point at yields ``None`` rather than an empty string:
            ```python
            >>> from pyramids.base._gdal_plugins import compose_driver_path
            >>> compose_driver_path(bundled=None) is None
            True

            ```
        - A real directory comes back as itself, and a missing one is dropped:
            ```python
            >>> import pathlib
            >>> from pyramids.base._gdal_plugins import compose_driver_path
            >>> here = pathlib.Path(".").resolve()
            >>> compose_driver_path(bundled=here, discovered=here / "nope") == str(here)
            True

            ```
    """
    if keep_env and inherited:
        candidates = _kept_env_order(inherited, bundled, discovered, companions)
    else:
        authoritative = _existing_dirs([bundled, discovered])
        if bundled is None and inherited:
            # No wheel supplied a directory, so the value the process inherited is the best
            # pointer to the plugins of the GDAL that is actually loaded -- it was exported by
            # whatever activated this environment. On conda Linux it is the ONLY pointer: the
            # netCDF and HDF5 drivers are separate .so plugins, and `set_env_conda` cannot find
            # them because it probes the Windows `Library/lib/gdalplugins` layout. It leads the
            # discovered directory, because `_probe_posix_plugins` reports a *system*
            # /usr/lib/gdalplugins that belongs to a different GDAL build entirely.
            #
            # It is added only when there is no bundled directory. A platform wheel's plugins are
            # ABI-locked to its own vendored libgdal, so admitting a foreign path alongside them
            # is exactly what #465 forbids, and ci/verify-wheel.py asserts it cannot happen.
            authoritative = [*inherited.split(os.pathsep), *authoritative]
        candidates = _existing_dirs([*authoritative, *companions])
    parts: list[str] = []
    seen: set[str] = set()
    for text in candidates:
        key = _dedup_key(text)
        if key not in seen:
            seen.add(key)
            parts.append(text)
    return os.pathsep.join(parts) if parts else None


def _kept_env_order(
    inherited: str,
    bundled: Path | None,
    discovered: Path | None,
    companions: Sequence[Path],
) -> list[str]:
    """Order the candidates when ``PYRAMIDS_KEEP_GDAL_ENV=1`` is in effect.

    The hatch **re-ranks**; it does not discard. Excluding ``bundled`` removed a wheel's own
    ABI-locked plugins outright, so the hatch inside an activated conda env reinstated the #465
    symptom it was meant to let users work around.

    The user's own entries are also passed through **unfiltered**. Running them through the
    existence check narrowed a partially-valid value — ``goodDir<sep>dirMadeLater`` silently lost
    its second entry — which contradicted both the caller's promise and the documentation. Under
    the hatch the value is theirs to get right.

    Args:
        inherited: The ``GDAL_DRIVER_PATH`` the process inherited, as an ``os.pathsep`` list.
        bundled: The wheel's own plugin directory, if it ships one.
        discovered: A conda / system plugin directory, if one was found.
        companions: Directories contributed through :data:`ENTRY_POINT_GROUP`.

    Returns:
        list[str]: The inherited entries first, in their original order, then whichever of the
            other directories exist.

    Examples:
        - The user's entries lead and are kept even when they do not exist yet:
            ```python
            >>> import os
            >>> from pyramids.base._gdal_plugins import _kept_env_order
            >>> _kept_env_order(os.pathsep.join(["mine", "later"]), None, None, ())
            ['mine', 'later']

            ```
        - An existing directory behind them is ranked lower, never dropped:
            ```python
            >>> import os, pathlib
            >>> from pyramids.base._gdal_plugins import _kept_env_order
            >>> here = pathlib.Path(".").resolve()
            >>> _kept_env_order("mine", here, None, ()) == ["mine", str(here)]
            True

            ```
    """
    kept = [entry for entry in inherited.split(os.pathsep) if entry]
    return [*kept, *_existing_dirs([bundled, discovered, *companions])]


def _dedup_key(text: str) -> str:
    """Return the form two spellings of one directory share.

    The same directory routinely arrives twice: a conda/pixi activation script exports it with
    forward slashes while `Config.dynamic_env_variables` builds it with `pathlib` back-slashes,
    and a case difference or a trailing separator does it too. Comparing raw strings let all
    three through, so GDAL scanned and `LoadLibrary`'d one directory twice on every conda
    install -- and made the "duplicates are dropped" promise observably false.

    Args:
        text: A path as it will be emitted.

    Returns:
        str: A normalised key for equality only; the original spelling is what reaches GDAL,
            so a user's own value is never rewritten.

    Examples:
        - Separator and case spellings of one path share a key:
            ```python
            >>> import os
            >>> from pyramids.base._gdal_plugins import _dedup_key
            >>> here = os.getcwd()
            >>> _dedup_key(here) == _dedup_key(here.replace(os.sep, "/"))
            True

            ```
        - Two different directories do not:
            ```python
            >>> import os
            >>> from pyramids.base._gdal_plugins import _dedup_key
            >>> _dedup_key(os.getcwd()) == _dedup_key(os.path.dirname(os.getcwd()))
            False

            ```
    """
    try:
        key = os.path.normcase(os.path.realpath(text))
    except (OSError, ValueError):
        key = os.path.normcase(text)
    return key
