"""Discovery of third-party mesh file-format drivers.

pyramids reads and writes UGRID NetCDF itself. Every other unstructured-mesh format — 2DM,
Selafin, DFSU, XMDF, PLY and the rest — is read by a separate distribution that registers a
driver into the `pyramids.mesh_drivers` entry-point group. This module is the reading side of
that contract: it resolves the group, validates what it finds, and hands the drivers to
:meth:`MeshDataset.read_file`,
:meth:`pyramids.netcdf.ugrid.engines.variables._MeshVariables.attach_data` and
:meth:`pyramids.netcdf.ugrid.engines.io._MeshIO.to_file`.

The dependency runs one way. A plugin imports pyramids' mesh types and builds them; pyramids
never imports the plugin, and knows only the group name. So a bare pyramids install behaves
exactly as it did before this module existed.

Three properties matter enough to state outright, because each is load-bearing:

- **Discovery is lazy and cached.** `importlib.metadata.entry_points` walks every installed
  distribution, so nothing on the UGRID read path triggers it: a `.nc` read, a `/vsi`
  path and a plain :meth:`MeshDataset.info` all short-circuit before reaching here, and a
  guard test asserts the cache stays cold through them. It does run when a caller asks for
  it directly -- a non-NetCDF suffix, an explicit `driver=`, or `info(drivers=True)` --
  and the result is then cached for the life of the process.
- **Every failure is a warning, never an exception.** A plugin that raises on import, declares a
  future API version or collides on a name is skipped. One broken third-party package cannot stop
  a NetCDF file from opening.
- **A broken plugin costs only itself.** Resolving the group imports and constructs *every*
  registered driver at once -- it has to, because a driver's `suffixes` are an attribute of
  the instance and cannot be read without building it. What is contained is the failure, not
  the import: a driver whose module raises (a missing optional dependency, most often) is
  skipped with a warning while every other driver registers normally. Discovery happens on
  the first non-NetCDFBase read, so a pyramids install with no plugins never pays for it.

The dispatch lives here as well: finding the driver for a file, reading through it, and checking
that it returned what its caller asked for.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from pyramids.base._driver_discovery import (
    PLUGIN_CONTRACTS,
    EntryPointRegistry,
)
from pyramids.base._errors import (
    DriverNotExistError,
    NoMeshTopologyError,
    UnsupportedMeshFormatError,
)
from pyramids.netcdf.ugrid.models import MeshVariable

if TYPE_CHECKING:  # pragma: no cover - import cycle, types only
    from pyramids.netcdf.ugrid.branches import Network
    from pyramids.netcdf.ugrid.dataset import MeshDataset
    from pyramids.netcdf.ugrid.mesh1d import Mesh1d
    from pyramids.netcdf.ugrid.mesh1d2d import Mesh1d2d
    from pyramids.netcdf.ugrid.mesh3d import Mesh3d

__all__ = [
    "CAPABILITIES",
    "NETCDF_SUFFIXES",
    "RESERVED_NAMES",
    "ENTRY_POINT_GROUP",
    "MESH_DRIVER_API_VERSION",
    "MeshDriver",
    "NoMeshTopologyError",
    "UnsupportedMeshFormatError",
    "clear_driver_cache",
    "describe_drivers",
    "drivers_for_suffix",
    "mesh_drivers",
    "unsupported_format_message",
]

_HOOK = EntryPointRegistry(PLUGIN_CONTRACTS["mesh_drivers"])

#: The contract version a driver must declare. Bumped only on a breaking change to
#: :class:`MeshDriver`'s members or to the constructors a driver builds. A driver declaring
#: anything else is skipped with a warning, so an old plugin never breaks a pyramids upgrade.
MESH_DRIVER_API_VERSION = _HOOK.contract.required_api_version

#: The entry-point group a plugin registers into. Part of the published contract.
ENTRY_POINT_GROUP = _HOOK.contract.group

#: The suffixes pyramids' own UGRID NetCDF reader claims. A path ending in one of these
#: never reaches the registry, so a NetCDFBase read performs no entry-point discovery.
#:
#: Every user-facing message derives its built-in list from this set rather than restating
#: one: three separate strings advertised `.nc .nc4 .cdf` while dispatch actually accepted
#: five, so a `.netcdf` file read natively and was then described as unsupported.
NETCDF_SUFFIXES = frozenset({".nc", ".nc4", ".nc3", ".cdf", ".netcdf"})

#: Names a plugin may not claim. `ugrid` identifies pyramids' own reader in `info()`
#: listings and in `driver=`, so a plugin taking it would make both ambiguous.
RESERVED_NAMES = _HOOK.contract.reserved_names

#: What a message lists as the installed drivers when there are none.
_NONE_INSTALLED = "none installed"

#: Every capability token a driver may declare. A driver naming anything else is skipped: an
#: unknown token means the plugin was written against a different contract than it claims.
#:
#: Four tokens **gate behaviour**: ``read_mesh`` and ``needs_mesh`` decide which entry point
#: reaches the driver (and exactly one is required), ``write_mesh`` gates
#: :meth:`pyramids.netcdf.ugrid.engines.io._MeshIO.to_file`, and ``write_data`` decides whether a frame-only write warns
#: that variables were dropped. Each also requires the method it promises to exist.
#:
#: The other three are **declarative**: ``read_data``, ``lazy_data`` and ``multi_mesh`` describe
#: the driver for :meth:`MeshDataset.info` and for a reader of the plugin's documentation. They
#: are deliberately not dispatch filters -- ``lazy`` is forwarded to every driver regardless, and
#: ``mesh_names`` asks every driver rather than only multi-mesh ones, because a single-mesh
#: format answering with a one-item list is the right answer rather than an error.
CAPABILITIES = _HOOK.contract.capabilities


class MeshDriver(Protocol):
    """A third-party reader/writer for one mesh file format.

    A driver is a class, not a function, because :meth:`can_open` matters: several of these
    formats share ``.dat``, ``.mesh`` and ``.out``, so a suffix alone cannot identify one. The
    registry instantiates the class with no arguments.

    A driver declares **exactly one** of ``read_mesh`` or ``needs_mesh``. ``read_mesh`` means the
    file carries a topology and :meth:`read` builds it. ``needs_mesh`` means the file carries
    values only — an SMS ``.dat``, an XMDF or an XDMF — and :meth:`read_data` attaches them to a
    mesh the caller already has.

    Attributes:
        name: Short unique identifier, and the value accepted by ``driver=``.
        long_name: Human-readable format name, shown by :meth:`MeshDataset.info`.
        suffixes: Lowercase, dot-prefixed file suffixes this driver claims.
        api_version: Must equal :data:`MESH_DRIVER_API_VERSION`.
        capabilities: A subset of :data:`CAPABILITIES`.
    """

    name: str
    long_name: str
    suffixes: tuple[str, ...]
    api_version: int
    capabilities: frozenset[str]

    def can_open(self, path: str) -> bool:
        """Report whether this driver recognises the file.

        Sniff the content; never trust the suffix alone. Must not raise for any input — an empty
        file, a directory, or a file of another format all answer ``False`` — and must not read
        the whole file.

        Args:
            path: The file to inspect.

        Returns:
            True when :meth:`read` or :meth:`read_data` can handle this file.
        """
        ...  # pragma: no cover - protocol

    def read(
        self,
        path: str,
        *,
        mesh_name: str | None = None,
        lazy: bool = True,
        **options: Any,
    ) -> MeshDataset | Mesh1d:
        """Read a file that carries its own topology.

        Raises for a ``needs_mesh`` format, which has no topology to build a mesh from and is
        reached through :meth:`read_data` instead.

        Args:
            path: The file to read.
            mesh_name: Which topology to read, for a multi-mesh file. ``None`` takes the first.
            lazy: Defer reading variable values until first access.
            **options: Format-specific read settings, passed through by pyramids
                uninterpreted -- the read counterpart of :meth:`write`'s ``**options``
                (issue #1749). A driver opts into the names it documents and ignores the
                rest.

                A driver written before this parameter existed keeps working **at runtime**:
                when the caller supplies no options pyramids splats an empty mapping, which
                passes no keyword at all, so such a ``read`` is called exactly as before. It does **not** still
                satisfy this protocol **statically** -- a driver annotated
                ``MeshDriver`` and checked with mypy reports ``read`` as an incompatible member
                until it accepts ``**options`` (measured; ``read`` is the only member that
                conflicts). Adding ``**options: Any`` to ``read`` resolves it.

        Returns:
            A dataset, or a :class:`Mesh1d` for a file whose topology dimension is 1.
        """
        ...  # pragma: no cover - protocol

    def read_data(
        self, path: str, dataset: MeshDataset, *, lazy: bool = True
    ) -> dict[str, MeshVariable]:
        """Read a results-only file's variables, for a mesh supplied by the caller.

        Required only when ``needs_mesh`` is in :attr:`capabilities`.

        Return **only the variables read from the file**; :meth:`pyramids.netcdf.ugrid.engines.variables._MeshVariables.attach_data`
        merges them onto the mesh. That division is what makes a name the dataset already
        defines an unambiguous collision, and it means a driver cannot drop the dataset's own
        variables by rebuilding the mapping.

        ``dataset`` is passed in so the driver can check the file's declared element count
        against it. That check is the only safeguard there is: nothing in a bare results file
        ties it to the right mesh, so an unchecked attach yields a plausible, wrong result. A
        mismatch is reported by raising :class:`ValueError`.

        Args:
            path: The results file to read.
            dataset: The mesh the values will attach to, for the element-count check.
            lazy: Defer reading variable values until first access.

        Returns:
            The variables read from the file, keyed by name.
        """
        ...  # pragma: no cover - protocol

    def mesh_names(self, path: str) -> list[str]:
        """List the topology names in a file.

        Args:
            path: The file to inspect.

        Returns:
            One name per topology; a single-mesh format returns a one-item list.
        """
        ...  # pragma: no cover - protocol

    def write(self, dataset: MeshDataset, path: str, **options: Any) -> None:
        """Write a dataset in this driver's format.

        Required only when ``write_mesh`` is in :attr:`capabilities`.

        Args:
            dataset: The dataset to write.
            path: The destination file.
            **options: Format-specific settings, passed through by pyramids uninterpreted.
        """
        ...  # pragma: no cover - protocol


#: Resolved drivers, keyed by name. ``None`` until the first miss on the NetCDF path forces
#: discovery; :func:`clear_driver_cache` resets it for tests.
_CACHE: dict[str, MeshDriver] | None = None

#: Guards only the **publish** of the discovered mapping, never the discovery itself.
#:
#: Plugin code must not run while this is held. An earlier version wrapped the whole of
#: discovery, including `entry_point.load()()`, and a plugin that consulted the registry
#: while constructing -- to check whether a companion driver is installed, say -- deadlocked
#: the process: a non-reentrant lock cannot be re-acquired by the thread that holds it, and
#: the hung thread then blocked every later reader too. `RLock` is not the fix either; it
#: would let the nested call recurse into discovery instead.
_PUBLISH_LOCK = _HOOK.publish_lock

#: Per-thread marker that this thread is inside discovery, and the drivers it has resolved
#: so far. A plugin may call `mesh_drivers()` from its own constructor; without this the
#: unlocked discovery would simply re-enter itself and recurse until `RecursionError`, which
#: `_instantiate` then reports as "could not be loaded" -- a defined outcome only by
#: accident, and one that silently drops a plugin for asking a reasonable question. The
#: nested call now answers with what is known so far, which is well-defined and finite.
_IN_PROGRESS = _HOOK.in_progress


def _validate(driver: Any) -> str | None:
    """Check a mesh driver *instance* against the contract; a thin wrapper over the shared core.

    Delegates to :func:`pyramids.base._driver_discovery.validate_driver`, pinning the mesh hook's
    contract: its API version, reserved names, capability tokens, the no-schemes shape (``suffixes``
    alone must be non-empty), the exactly-one-of ``read_mesh`` / ``needs_mesh`` rule, the always-
    required ``can_open`` / ``mesh_names`` methods, and the method each remaining capability
    promises. The mesh hook caches instances, so this validates the constructed driver rather than
    the class, but the shared core reads attributes and methods the same way on either.

    Args:
        driver: The instantiated driver to check.

    Returns:
        A message naming the first problem found, or ``None`` when the driver is usable.
    """
    return _HOOK.validate(driver)


def mesh_drivers() -> dict[str, MeshDriver]:
    """Return the installed mesh drivers, discovered once and cached.

    Discovery walks every installed distribution, so it runs on the first call only. Nothing on
    the UGRID read path calls it: a ``.nc`` read, a ``/vsi`` path and a plain
    :meth:`MeshDataset.info` all short-circuit first. An explicit ``driver=``, a non-NetCDFBase
    suffix or ``info(drivers=True)`` does reach it.

    Returns:
        A copy of the registry: driver instances keyed by :attr:`MeshDriver.name`, in
        discovery order. Mutating it does not affect the registry, though the driver
        instances themselves are shared.

    Examples:
        - Each key is the driver's own declared name:

            ```python
            >>> from pyramids.netcdf.ugrid import _drivers
            >>> class Stub:
            ...     name, long_name, suffixes = "selafin", "Selafin", (".slf",)
            ...     api_version, capabilities = 1, frozenset({"read_mesh"})
            >>> _drivers._CACHE = {"selafin": Stub()}
            >>> sorted(_drivers.mesh_drivers())
            ['selafin']

            ```
        - Mutating the result does not reach the registry, so one caller cannot unregister a
          driver for every other:

            ```python
            >>> from pyramids.netcdf.ugrid import _drivers
            >>> class Stub:
            ...     name, long_name, suffixes = "selafin", "Selafin", (".slf",)
            ...     api_version, capabilities = 1, frozenset({"read_mesh"})
            >>> _drivers._CACHE = {"selafin": Stub()}
            >>> _drivers.mesh_drivers().clear()
            >>> sorted(_drivers.mesh_drivers())
            ['selafin']
            >>> _drivers.clear_driver_cache()

            ```
    """
    global _CACHE  # noqa: PLW0603 - a module-level cache is the point
    partial = getattr(_IN_PROGRESS, "resolved", None)
    if partial is not None:
        # Re-entered from a plugin's own constructor. Answer with the drivers resolved so far
        # rather than recursing: this thread is part-way through building the very mapping
        # being asked for.
        return dict(partial)

    cached = _CACHE
    if cached is None:
        # Discovery runs with NO lock held, because it imports and constructs third-party
        # code. A plugin is free to call back into `mesh_drivers()` from its own constructor;
        # holding a lock across that call deadlocked the process (see `_PUBLISH_LOCK`).
        resolved = _discover()
        with _PUBLISH_LOCK:
            if _CACHE is None:
                _CACHE = resolved
            cached = _CACHE
    # A copy, not the live cache: this function is public and documented, so handing out the
    # registry itself let any caller inject into or clear every other caller's view.
    return dict(cached)


def _discover() -> dict[str, MeshDriver]:
    """Resolve the entry-point group into driver instances.

    Called with no lock held, since it imports and constructs third-party code. Two threads
    arriving together may both run it; only the first result is published, and every caller
    then sees that one mapping -- which is the property that matters, because a driver may
    hold a parsed-format cache that would be halved by handing out two instances.

    Returns:
        The usable drivers, keyed by name, in discovery order.
    """
    return _HOOK.discover(entry_points(group=ENTRY_POINT_GROUP))


def drivers_for_suffix(suffix: str) -> list[MeshDriver]:
    """Return the drivers claiming a file suffix, in discovery order.

    Args:
        suffix: A file suffix, with or without its leading dot, in any case.

    Returns:
        Every driver declaring that suffix, in the order discovery found them. That order
        comes from `importlib.metadata` and therefore from `sys.path`, not from anything a
        plugin can set, so a driver must not rely on being asked first.

    Examples:
        - The three spellings of one suffix all resolve the same way, so a suffix taken
          straight from a user-supplied filename needs no normalising first. Shown against a
          stub registry, since a bare pyramids install has no plugins and would make every
          form equally empty:

            ```python
            >>> from pyramids.netcdf.ugrid import _drivers
            >>> class Stub:
            ...     name, long_name, suffixes = "selafin", "Selafin", (".slf",)
            ...     api_version, capabilities = 1, frozenset({"read_mesh"})
            >>> _drivers._CACHE = {"selafin": Stub()}
            >>> [d.name for d in _drivers.drivers_for_suffix(".slf")]
            ['selafin']
            >>> [d.name for d in _drivers.drivers_for_suffix("SLF")]
            ['selafin']
            >>> _drivers.drivers_for_suffix(".nc")
            []
            >>> _drivers.clear_driver_cache()

            ```
    """
    wanted = suffix.lower()
    if wanted and not wanted.startswith("."):
        wanted = f".{wanted}"
    result = [driver for driver in mesh_drivers().values() if wanted in driver.suffixes]
    return result


def clear_driver_cache() -> None:
    """Discard the discovery cache so the next lookup re-reads the entry points.

    For tests. Production code has no reason to call it: the installed set cannot change inside a
    running process.
    """
    global _CACHE  # noqa: PLW0603 - a module-level cache is the point
    with _PUBLISH_LOCK:
        _CACHE = None


def describe_drivers() -> list[str]:
    """Render one line per installed driver, for :meth:`MeshDataset.info`.

    Returns:
        A line per driver — name, long name, suffixes and capabilities — plus a line for the
        built-in UGRID NetCDF reader, which is not a plugin and so is not in the registry.

    Examples:
        - The listing leads with the built-in reader and adds one line per plugin, so it is
          never empty and :meth:`MeshDataset.info` always has something to show:

            ```python
            >>> from pyramids.netcdf.ugrid import _drivers
            >>> class Stub:
            ...     name, long_name, suffixes = "selafin", "Selafin", (".slf",)
            ...     api_version, capabilities = 1, frozenset({"read_mesh"})
            >>> _drivers._CACHE = {"selafin": Stub()}
            >>> lines = _drivers.describe_drivers()
            >>> lines[0].split()[0]
            'ugrid'
            >>> lines[1].split()[0]
            'selafin'
            >>> _drivers.clear_driver_cache()

            ```
        - Each line names the suffixes that reach that driver, which is what makes the
          listing useful when a file will not open:

            ```python
            >>> from pyramids.netcdf.ugrid._drivers import describe_drivers
            >>> '.nc' in describe_drivers()[0]
            True

            ```
    """
    builtin_suffixes = " ".join(sorted(NETCDF_SUFFIXES))
    # Everything in the vocabulary except `needs_mesh`, which is the one token that is
    # mutually exclusive with `read_mesh`. Derived rather than restated so a new capability
    # cannot leave this listing quietly stale.
    builtin_capabilities = " ".join(sorted(CAPABILITIES - {"needs_mesh"}))
    lines = [
        f"ugrid (built-in)  UGRID NetCDF  {builtin_suffixes}  [{builtin_capabilities}]"
    ]
    for driver in mesh_drivers().values():
        suffixes = " ".join(driver.suffixes)
        capabilities = " ".join(sorted(driver.capabilities))
        lines.append(f"{driver.name}  {driver.long_name}  {suffixes}  [{capabilities}]")
    return lines


def unsupported_format_message(path: str, suffix: str) -> str:
    """Build the error text for a file no installed driver reads.

    Args:
        path: The file that could not be read.
        suffix: Its suffix, as detected.

    Returns:
        A message naming the file, what is installed, and how to install more.
    """
    builtin_suffixes = " ".join(sorted(NETCDF_SUFFIXES))
    installed = mesh_drivers()
    if installed:
        catalogue = ", ".join(
            f"{driver.name} ({' '.join(driver.suffixes)})"
            for driver in installed.values()
        )
    else:
        catalogue = _NONE_INSTALLED
    # Lowercased so one mistake reads the same whichever route reached it: the read path
    # passed the suffix through raw while the attach path had already lowercased it.
    shown = suffix.lower() if suffix else "(no suffix)"
    result = (
        f"No installed driver reads {shown!r} ({path}).\n"
        f"  Built-in reader  : ugrid ({builtin_suffixes})\n"
        f"  Plugin drivers   : {catalogue}\n"
        f"  Install a mesh driver plugin to read 2DM, Selafin, DFSU, XMDF, PLY and more."
    )
    return result


#: The mesh class a driver is required to produce, so `_read_through_driver` types its
#: result precisely instead of widening every caller to `Any`. Bound rather than
#: unconstrained: the shapes a driver may return are a surface mesh (:class:`MeshDataset`),
#: a 1D network (:class:`Mesh1d`), a standalone branch layer (:class:`Network`, #1702) and a
#: coupled 1D2D model (:class:`Mesh1d2d`, #1701); each entry point passes its own.
_MeshObject = TypeVar(
    "_MeshObject", bound="MeshDataset | Mesh1d | Network | Mesh1d2d | Mesh3d"
)


def _unknown_driver_message(driver: str) -> str:
    """Build the error text for a driver name that is not installed.

    One builder rather than the three near-duplicates the dispatch paths each had, which gave
    the same mistake a different message depending on the entry point.

    Args:
        driver: The name the caller asked for.

    Returns:
        A message naming what is installed and how to install more.
    """
    installed = mesh_drivers()
    available = ", ".join(sorted(installed)) or _NONE_INSTALLED
    result = (
        f"No mesh driver named {driver!r} is installed.\n"
        f"  Built-in reader: 'ugrid' (UGRID NetCDF)\n"
        f"  Plugin drivers : {available}\n"
        f"  Install a mesh driver plugin to read 2DM, Selafin, DFSU, XMDF, PLY and more."
    )
    return result


def _sniff(driver: MeshDriver, target: str) -> bool:
    """Ask a driver whether it recognises a file, treating a raising sniff as a veto.

    `can_open` is documented as never raising, but a plugin can still break it — and an
    exception there propagated out of `read_file`, so one broken driver broke reads of every
    other format sharing its suffix.

    Args:
        driver: The driver to ask.
        target: The path to offer it.

    Returns:
        True when the driver claims the file. False when it declines, or when its sniff
        raised — in which case a warning names the driver.
    """
    try:
        claimed = bool(driver.can_open(target))
    except Exception as error:  # noqa: BLE001 - a plugin may fail in any way at all
        warnings.warn(
            f"The {driver.name!r} driver's can_open raised for {target!r} and was treated as "
            f"declining the file: {error!r}",
            RuntimeWarning,
            stacklevel=4,
        )
        claimed = False
    return claimed


def _require_existing_file(path: str | Path) -> None:
    """Raise if a path cannot be opened at all, before any driver is consulted.

    `read_file` has always documented `FileNotFoundError`, but the check lived inside the
    NetCDF reader, so a typo'd filename on a driver path was reported by the dispatch wrapper
    as an unsupported format -- sending the user to install a plugin they already had.

    A directory is deliberately *not* rejected here: Esri TIN is a directory format, so a
    driver must be allowed to claim one. An unclaimed directory is reported as a directory by
    the fallback path instead.

    Args:
        path: The target to check. A GDAL virtual-filesystem name is left to GDAL.

    Raises:
        FileNotFoundError: The path does not exist on disk.
    """
    target = str(path)
    if not target.startswith("/vsi") and not Path(target).exists():
        raise FileNotFoundError(f"File not found: {target}")


def _named_read_driver(driver: str) -> tuple[MeshDriver | None, bool]:
    """Resolve an explicitly requested driver name.

    Args:
        driver: The name the caller asked for.

    Returns:
        `(driver, native)`. `(None, True)` for a reserved name, which means the built-in
        reader; otherwise the named plugin and `False`.

    Raises:
        DriverNotExistError: The name is neither reserved nor installed.
    """
    if driver.strip().lower() in RESERVED_NAMES:
        # `ugrid` identifies the built-in reader -- that is why RESERVED_NAMES stops a plugin
        # taking it. Asking for it by name used to raise DriverNotExistError, telling the user
        # to install a plugin to reach a reader that ships with pyramids.
        result: tuple[MeshDriver | None, bool] = (None, True)
    else:
        installed = mesh_drivers()
        if driver not in installed:
            raise DriverNotExistError(_unknown_driver_message(driver))
        result = (installed[driver], False)
    return result


def _first_claiming_driver(suffix: str, target: str) -> MeshDriver | None:
    """Return the first registered driver claiming `suffix` whose `can_open` accepts `target`.

    `can_open` is what decides between drivers sharing a suffix -- `.dat` and `.mesh` are
    each claimed by more than one format. Shared by :func:`_detected_read_driver` (detection) and
    :func:`_netcdf_fallback_driver` (the NetCDFBase fallback) so the two routes sniff identically and
    cannot drift.

    Args:
        suffix: The lowercased file suffix to match.
        target: The path handed to each candidate's `can_open`.

    Returns:
        The first claiming driver, or `None` when none claims the suffix or accepts the file.
    """
    for candidate in drivers_for_suffix(suffix):
        if _sniff(candidate, target):
            return candidate
    return None


def _detected_read_driver(target: str) -> tuple[MeshDriver | None, bool]:
    """Choose a driver for an OS path by suffix and then by content.

    Args:
        target: The path to resolve, already known not to be a virtual-filesystem name.

    Returns:
        `(driver, native)`. `native` is True only when the suffix is one the built-in
        reader claims, which is what keeps a NetCDFBase read from triggering driver discovery.
    """
    suffix = Path(target).suffix.lower()
    if suffix in NETCDF_SUFFIXES:
        result: tuple[MeshDriver | None, bool] = (None, True)
    else:
        # Only here does detection-time discovery run, and only for a suffix the built-in
        # reader does not claim.
        result = (_first_claiming_driver(suffix, target), False)
    return result


def _netcdf_fallback_driver(
    path: str | Path, driver: str | None, expected: str = "MeshDataset"
) -> MeshDriver | None:
    """Find a driver for a NetCDFBase-suffixed file the built-in reader could not read.

    Consulted **only** after :meth:`MeshDataset._read_ugrid_netcdf` raises
    :class:`NoMeshTopologyError` — a `.nc` that opened but carries no UGRID topology, as a
    3Di or TUFLOW FV result does. A NetCDF suffix otherwise short-circuits ahead of discovery
    (see :func:`_detected_read_driver`), so running discovery here, and nowhere earlier, is
    what lets such a format be dispatched to while a successful UGRID read still pays nothing:
    discovery runs only once the built-in read has already failed.

    The fallback honours the same short-circuits :func:`_resolve_read_driver` applies, so the two
    routes to the built-in reader cannot diverge: an explicit `driver` (including a reserved
    name such as `ugrid`) never falls back, because the caller opted out of detection, and a
    `/vsi` path stays on GDAL, which is where detection keeps it.

    Args:
        path: The file the built-in reader rejected.
        driver: The name the caller passed to the entry point, or `None` to detect. A
            non-`None` value means the caller chose the reader explicitly, so no fallback.
        expected: The class the calling entry point returns, forwarded to
            :func:`_needs_mesh_error` so a `Mesh1d` caller is not sent to an
            `attach_data` that only :class:`MeshDataset` has. Defaults to
            `"MeshDataset"`.

    Returns:
        The first driver claiming the NetCDF suffix whose `can_open` accepts the file, or
        `None` — an explicit `driver`, a `/vsi` path, no NetCDF suffix, or none claims it —
        in which case the caller re-raises the original :class:`NoMeshTopologyError`.

    Raises:
        UnsupportedMeshFormatError: The claiming driver is `needs_mesh`, so it carries
            values but no topology and cannot open the file on its own. Built by
            :func:`_needs_mesh_error`, whose advice depends on `expected`.
    """
    if driver is not None:
        return None
    target = str(path)
    if target.startswith("/vsi"):
        return None
    suffix = Path(target).suffix.lower()
    if suffix not in NETCDF_SUFFIXES:
        return None
    selected = _first_claiming_driver(suffix, target)
    if selected is not None and "needs_mesh" in selected.capabilities:
        # Mirror the detection path: a results-only driver cannot open a file on its own, so
        # refuse it with guidance the calling entry point can actually follow.
        raise _needs_mesh_error(selected, target, expected)
    return selected


def _resolve_read_driver(
    path: str | Path, driver: str | None, expected: str = "MeshDataset"
) -> tuple[MeshDriver | None, bool]:
    """Decide which reader opens a file.

    Implements steps 1-3 of :meth:`MeshDataset.read_file`'s resolution order. The second
    element of the result separates "this is a NetCDF path" from "no driver claimed it", which
    is what lets a genuine NetCDFBase failure report GDAL's error while an unclaimed suffix reports
    the installed drivers instead.

    Args:
        path: The file to read.
        driver: An explicitly requested driver name, or `None` to detect.
        expected: The class the calling entry point returns, forwarded to
            :func:`_needs_mesh_error`. Defaults to `"MeshDataset"`. A
            :class:`Mesh1d` caller reaches this function for every non-NetCDF suffix,
            which is the route the `needs_mesh` formats actually use -- an SMS `.dat`,
            an XMDF or an XDMF -- so without it the advice named an `attach_data` that
            :class:`Mesh1d` does not have.

    Returns:
        `(driver, native)`. `driver` is the driver to use, or `None` for the built-in
        reader. `native` is True when the built-in reader was chosen because the path is a
        NetCDFBase one, and False when it was chosen only because nothing else claimed the file.

    Raises:
        DriverNotExistError: If `driver` names a driver that is not installed.
        UnsupportedMeshFormatError: If the chosen driver needs a mesh supplied, which
            :meth:`pyramids.netcdf.ugrid.engines.variables._MeshVariables.attach_data` does and
            :meth:`read_file` cannot.
    """
    _require_existing_file(path)
    target = str(path)
    if driver is not None:
        selected, native = _named_read_driver(driver)
    elif target.startswith("/vsi"):
        selected, native = None, True
    else:
        selected, native = _detected_read_driver(target)

    if selected is not None and "needs_mesh" in selected.capabilities:
        raise _needs_mesh_error(selected, target, expected)
    return selected, native


def _needs_mesh_error(
    selected: MeshDriver, target: str, expected: str = "MeshDataset"
) -> UnsupportedMeshFormatError:
    """Build the error for a results-only driver asked to read a file on its own.

    A `needs_mesh` driver carries values but no topology, so it cannot open a file by
    itself. Shared by :func:`_resolve_read_driver` (the detection path) and
    :func:`_netcdf_fallback_driver` (the NetCDFBase fallback) so both refuse it with the same
    actionable message rather than letting the driver's own `read` raise whatever it likes.

    Args:
        selected: The driver, named in the message.
        target: The path the caller gave, shown in the suggested `attach_data` call.
        expected: The class the caller asked for. `"MeshDataset"` (the default) gets the
            `attach_data` recipe; a :class:`Mesh1d` caller cannot be given it, because
            `Mesh1d` has no `attach_data`, so it is told that instead of being sent to
            a method that does not exist.

    Returns:
        An :class:`UnsupportedMeshFormatError` whose advice the caller can actually follow.
    """
    if expected != "MeshDataset":
        result = UnsupportedMeshFormatError(
            f"{selected.long_name} files carry values but no mesh, so {target!r} cannot be "
            f"opened on its own -- and {expected} has no attach_data to combine them with a "
            f"topology. Read the mesh this file's values belong to with "
            f"MeshDataset.read_file, then attach them there."
        )
        return result
    return UnsupportedMeshFormatError(
        f"{selected.long_name} files carry values but no mesh, so {target!r} cannot be "
        f"opened on its own. Read the mesh first, then attach these values to it:\n"
        f"    mesh = MeshDataset.read_file('<the mesh file>')\n"
        f"    result = mesh.variables.attach_data({target!r})"
    )


def _read_through_driver(
    driver: MeshDriver,
    path: str | Path,
    mesh_name: str | None,
    expected: type[_MeshObject],
    lazy: bool = True,
    **options: Any,
) -> _MeshObject:
    """Read a file through a third-party driver, attributing any failure to it.

    Args:
        driver: The driver to read with.
        path: The file to read.
        mesh_name: Which topology to read, for a multi-mesh format.
        expected: The class the caller requires, so a driver returning the other mesh type is
            reported rather than handed back.
        lazy: Forwarded to the driver, which honours it when it declares `lazy_data`.
        **options: Format-specific read settings, passed to the driver uninterpreted -- the
            read counterpart of the write path's `**options` (issue #1749).

    Returns:
        Whatever the driver built, once its type has been checked.

    Raises:
        UnsupportedMeshFormatError: If the driver raised, or returned the wrong mesh type.
    """
    try:
        # A driver written before read options existed keeps working without a guard here:
        # splatting an empty mapping passes no keyword at all, so `read(**{})` is the same call
        # as `read()`. An earlier `if options:` branch claimed the opposite -- that an empty
        # mapping would be a TypeError for such a driver -- and was therefore dead (#1749).
        result = driver.read(str(path), mesh_name=mesh_name, lazy=lazy, **options)
    except (UnsupportedMeshFormatError, DriverNotExistError, OSError):
        # An OSError from a driver is a real I/O failure, not a format one. A multi-file
        # format -- FLO-2D, ADCIRC -- opens siblings of its own, and a missing sibling must
        # report as missing rather than as "this format is not supported".
        raise
    except Exception as error:
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver failed to read {str(path)!r}: {error!r}"
        ) from error

    if not isinstance(result, expected):
        produced = type(result).__name__
        # Decided by an isinstance check on what the driver produced, not by matching on a
        # class name: a subclass called `MyMesh1d` would fail an `endswith` test. When the
        # produced type owns a `read_file` -- every contract type (MeshDataset, Mesh1d,
        # Network, Mesh1d2d) does -- name it, so the advice points at the entry that would
        # accept it; the driver is named in the call so this message and the one each entry
        # point raises do not point at each other without naming `driver=`. For an
        # off-contract return with no `read_file` (a driver protocol violation), don't invent
        # a `{produced}.read_file` that does not exist (review N1) -- report the violation.
        if hasattr(type(result), "read_file"):
            advice = f" Read it with {produced}.read_file(path, driver={driver.name!r}) instead."
        else:
            advice = (
                f" The {driver.name!r} driver returned a {produced}, which is not a mesh type "
                f"this reader can hand back -- a driver contract violation."
            )
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver read {str(path)!r} as a {produced}, not a "
            f"{expected.__name__}.{advice}"
        )
    return result


def _no_driver_message(path: str | Path, type_label: str, builtin: str) -> str:
    """The error text for a file no installed driver reads as the thing asked for.

    Every line that tells the caller what to do has to be one they can follow for this file. A
    driver is suggested only if it claims the suffix and can open a file by itself, which a
    `needs_mesh` one cannot. "Install a plugin" is kept for a suffix nobody claims. The pointer
    to :meth:`MeshDataset.read_file` appears for a NetCDF suffix alone, where handing over a
    surface mesh is the likely mistake.

    Args:
        path: The file that could not be read.
        type_label: What it was to be read as, e.g. `"a 1D network"`.
        builtin: Why the built-in reader did not read it, which follows "The built-in UGRID reader".

    Returns:
        str: The message.
    """
    suffix = Path(path).suffix.lower()
    claiming = sorted(
        driver.name
        for driver in drivers_for_suffix(suffix)
        if "needs_mesh" not in driver.capabilities
    )
    # The path is interpolated bare rather than through `!r`: on Windows the repr doubles
    # every separator, which is noisy in a message this long.
    lines = [f"No installed driver reads {path} as {type_label}."]
    if claiming:
        lines.append(f"  Drivers claiming {suffix!r}: {', '.join(claiming)}")
        lines.append(
            f"  None recognised this file. Force one with "
            f"read_file(path, driver='{claiming[0]}') if you know it is the right reader."
        )
    else:
        installed = ", ".join(sorted(mesh_drivers())) or _NONE_INSTALLED
        # "claims" would be false when a `needs_mesh` driver claims the suffix but cannot
        # open a file by itself, which is exactly the case filtered out above.
        lines.append(
            f"  No installed driver opens {suffix!r} on its own. Installed: {installed}"
        )
        lines.append("  Install a mesh driver plugin that reads this format.")
    if suffix in NETCDF_SUFFIXES:
        lines.append(
            f"  If this file holds a surface mesh rather than {type_label}, read it with "
            "MeshDataset.read_file."
        )
    lines.append(f"  The built-in UGRID reader {builtin}")
    return "\n".join(lines)


@contextmanager
def _pointing_at_the_builtin(cls: type, applies: bool) -> Iterator[None]:
    """Add the built-in reader to the error of a plugin that did not read a file.

    A plugin that claims a file is asked first, and can still fail on it or return another type. The
    built-in reader may read that file, and only a caller who knows its name can ask for it.

    Args:
        cls: The class the entry point returns, named in the call.
        applies: Whether there is such a reader for this file and the caller named no driver.

    Raises:
        UnsupportedMeshFormatError: The error of the plugin, with the way out if one applies.
    """
    try:
        yield
    except UnsupportedMeshFormatError as error:
        if not applies:
            raise
        raise UnsupportedMeshFormatError(
            f"{error} pyramids' own reader may read the file: "
            f"{cls.__name__}.read_file(path, driver='ugrid')."
        ) from error


def _read_through_builtin(
    builtin: Callable[[str | Path, str | None], _MeshObject],
    path: str | Path,
    mesh_name: str | None,
    type_label: str,
    named: bool,
    options: dict[str, Any],
) -> _MeshObject:
    """Read a file with the built-in reader, for a type that has one.

    Args:
        builtin: The reader, called with the path and the topology name.
        path: The file to read.
        mesh_name: Which topology to read, or `None` for the first.
        type_label: What the file is read as, for the error message.
        named: Whether the caller asked for this reader. A failure then says nothing of plugins,
            as none was tried.
        options: What the caller passed for a driver. This reader takes none.

    Returns:
        What the reader built.

    Raises:
        UnsupportedMeshFormatError: The reader cannot open the file, or finds nothing in it that
            it can build. Its own reason is part of the message.
        TypeError: `options` were given, and there is no driver to take them.
    """
    try:
        result = builtin(path, mesh_name)
    except (NoMeshTopologyError, RuntimeError) as error:
        if named:
            message = (
                f"The built-in UGRID reader cannot read {path} as {type_label}. {error}"
            )
        else:
            reason = f"did not read it either. {error}"
            message = _no_driver_message(path, type_label, reason)
        raise UnsupportedMeshFormatError(message) from error
    if options:
        raise TypeError(
            f"read_file() got unexpected keyword argument(s) {sorted(options)}; format options "
            f"need a driver, and the built-in UGRID reader handled this file."
        )
    return result


def _read_object_through_driver(
    path: str | Path,
    driver: str | None,
    mesh_name: str | None,
    lazy: bool,
    *,
    cls: type[_MeshObject],
    type_label: str,
    builtin: Callable[[str | Path, str | None], _MeshObject] | None = None,
    **options: Any,
) -> _MeshObject:
    """Resolve a mesh driver and read `path` as a `cls`, for the read entries a driver serves first.

    Shared by :meth:`Mesh1d.read_file`, :meth:`Network.read_file` (#1702),
    :meth:`Mesh1d2d.read_file` (#1701) and :meth:`Mesh3d.read_file`. The last three are
    driver-only: pyramids' built-in UGRID reader builds a :class:`Mesh1d` or a :class:`Mesh2d`, so
    anything else always comes from a plugin. For a :class:`Mesh1d` the built-in reader answers
    when no plugin does (#2099). The plugin stays first there, unlike in
    :meth:`MeshDataset.read_file`: it was the only route, so whoever has one keeps the reader they
    had. A NetCDF suffix short-circuits ahead of driver discovery, so the NetCDF fallback runs
    here at resolution time.

    Args:
        path: The file to read.
        driver: Name of a registered mesh driver to use, or `None` to detect from the
            suffix. A reserved name means the built-in reader, and is refused for a type that
            reader cannot build.
        mesh_name: Which topology to read, for a file declaring more than one.
        lazy: Forwarded to the driver verbatim.
        **options: Format-specific read settings, forwarded to the driver uninterpreted
            (issue #1749).
        cls: The class the entry point returns, carried through as `expected` so a driver
            returning a different mesh type is reported rather than handed back.
        type_label: A human-readable name for the thing being read, for the error messages
            (e.g. `"a standalone Network (1D branch layer)"`).
        builtin: The built-in reader of this type, called with the path and `mesh_name`. `None`
            (the default) for a type that has none.

    Returns:
        The object the reader built. That of a driver is checked for its type.

    Raises:
        FileNotFoundError: The file does not exist.
        IsADirectoryError: `path` is a directory no installed driver claims.
        UnsupportedMeshFormatError: A reserved driver name was given for a type without a built-in
            reader; nothing reads the file; or the driver returned a different mesh type.
        TypeError: `options` were given for a file the built-in reader handled.
    """
    # Before anything about drivers: a path that does not exist is a missing file, whatever
    # reader was named.
    _require_existing_file(path)
    reserved = driver is not None and driver.strip().lower() in RESERVED_NAMES
    if reserved and builtin is None:
        raise UnsupportedMeshFormatError(
            f"{driver!r} is a reserved name for pyramids' own built-in reading, not a "
            f"plugin, and it cannot produce a {cls.__name__}: the built-in UGRID reader "
            f"builds a 1D or a 2D mesh. Read {path} with MeshDataset.read_file to get that "
            f"mesh, or name a plugin driver that reads this file as {type_label}."
        )
    selected, native = _resolve_read_driver(path, driver, cls.__name__)
    if selected is None:
        selected = _netcdf_fallback_driver(path, driver, cls.__name__)
    if selected is not None:
        applies = builtin is not None and native and driver is None
        with _pointing_at_the_builtin(cls, applies):
            result = _read_through_driver(
                selected, path, mesh_name, cls, lazy, **options
            )
    elif Path(path).is_dir():
        raise IsADirectoryError(f"Not a mesh file: {path} is a directory.")
    elif builtin is None:
        reason = f"is not a route to {type_label}: it builds a 1D or a 2D mesh."
        raise UnsupportedMeshFormatError(_no_driver_message(path, type_label, reason))
    elif not native:
        reason = (
            f"is tried on a NetCDF suffix only. If this is a NetCDF file, name that reader: "
            f"{cls.__name__}.read_file(path, driver='ugrid')."
        )
        raise UnsupportedMeshFormatError(_no_driver_message(path, type_label, reason))
    else:
        result = _read_through_builtin(
            builtin, path, mesh_name, type_label, reserved, options
        )
    return result


def _mesh_names_through_driver(driver: MeshDriver, path: str | Path) -> list[str]:
    """Ask a driver for a file's topology names, attributing and checking what comes back.

    `read` and `write` were attributed and type-checked; this call was not, so a driver's
    parser error reached the caller bare and a driver returning a string instead of a list
    would have been iterated into single characters downstream.

    Args:
        driver: The driver to ask.
        path: The file to inspect.

    Returns:
        The topology names the driver reports.

    Raises:
        UnsupportedMeshFormatError: The driver raised, or returned something other than a
            list of strings.
    """
    try:
        names = driver.mesh_names(str(path))
    except (UnsupportedMeshFormatError, DriverNotExistError, OSError):
        raise
    except Exception as error:
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver failed to list the topologies in {str(path)!r}: "
            f"{error!r}"
        ) from error

    if not isinstance(names, (list, tuple)) or not all(
        isinstance(name, str) for name in names
    ):
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver returned {names!r} from mesh_names; expected a "
            f"list of topology names, each a string that read_file(mesh_name=...) accepts."
        )
    # `read_all` keys a dict by these names, so duplicates collapse and a topology is lost
    # without a word. An empty list means the driver claimed the file and then reported
    # nothing in it, which `read_all` would turn into an empty result rather than an error.
    duplicates = sorted({name for name in names if list(names).count(name) > 1})
    if duplicates:
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver reported duplicate topology name(s) {duplicates} "
            f"for {str(path)!r}; read_all keys its result by name, so a duplicate would "
            f"silently drop a topology."
        )
    if not names:
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver claims {str(path)!r} but reported no topologies in "
            f"it. A single-mesh format returns a one-item list."
        )
    return list(names)


def _read_data_through_driver(
    driver: MeshDriver, path: str | Path, dataset: MeshDataset, lazy: bool
) -> dict[str, MeshVariable]:
    """Read a results-only file through a driver and check the shape of what it returns.

    Args:
        driver: The `needs_mesh` driver to read with.
        path: The results file.
        dataset: The mesh the values attach to, passed to the driver for its element-count check.
        lazy: Whether to defer reading the values.

    Returns:
        The variables the driver read, keyed by name.

    Raises:
        UnsupportedMeshFormatError: The driver raised, or returned something other than a
            mapping of name to :class:`MeshVariable`.
    """
    try:
        produced = driver.read_data(str(path), dataset, lazy=lazy)
    except (UnsupportedMeshFormatError, DriverNotExistError, OSError):
        raise
    except ValueError as error:
        # `ValueError` is how a driver reports the element-count mismatch, and burying that
        # behind "the driver failed" would hide the one check standing between the user and a
        # silently wrong dataset. But it is also what a plugin bug raises, so the message is
        # named rather than the whole class waved through: anything mentioning the mesh is
        # passed on verbatim, and the rest is attributed like any other driver failure.
        if "element" in str(error).lower() or "mesh" in str(error).lower():
            raise
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver failed to read {str(path)!r}: {error!r}"
        ) from error
    except Exception as error:
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver failed to read {str(path)!r}: {error!r}"
        ) from error

    _check_variable_mapping(driver, produced)
    return produced


def _check_variable_mapping(driver: MeshDriver, produced: Any) -> None:
    """Reject anything that is not a mapping of variable name to :class:`MeshVariable`.

    Checked at the boundary so a driver written against the old contract -- which returned a
    whole merged dataset -- gets a message naming the expected shape rather than failing deep
    inside the merge.

    Args:
        driver: The driver that produced it, named in the message.
        produced: Whatever `read_data` returned.

    Raises:
        UnsupportedMeshFormatError: It is not a mapping, a key is not a string, or a value is
            not a :class:`MeshVariable`.
    """
    if not isinstance(produced, dict):
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver returned {type(produced).__name__} from read_data; "
            f"expected a mapping of variable name to MeshVariable. A driver returns only the "
            f"variables it read -- attach_data merges them onto the mesh."
        )
    bad_keys = [name for name in produced if not isinstance(name, str)]
    if bad_keys:
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver returned non-string key(s) {bad_keys!r} from "
            f"read_data; each key is a variable name."
        )
    wrong = sorted(
        name for name, value in produced.items() if not isinstance(value, MeshVariable)
    )
    if wrong:
        raise UnsupportedMeshFormatError(
            f"The {driver.name!r} driver returned non-MeshVariable value(s) for {wrong}; "
            f"each value must be a MeshVariable."
        )


def _resolve_attach_driver(path: str | Path, driver: str | None) -> MeshDriver:
    """Pick the driver that attaches a results-only file to an existing mesh.

    Args:
        path: The results file to attach.
        driver: An explicitly requested driver name, or `None` to detect.

    Returns:
        A driver declaring `needs_mesh`.

    Raises:
        DriverNotExistError: If `driver` names a driver that is not installed.
        UnsupportedMeshFormatError: If the named driver does not declare `needs_mesh`, or if
            detection finds none for this suffix.
    """
    target = str(path)
    if driver is not None:
        selected = _named_attach_driver(driver)
    else:
        selected = _detected_attach_driver(target)
    return selected


def _named_attach_driver(driver: str) -> MeshDriver:
    """Resolve an explicitly requested driver for an attach, checking it can do the job.

    Args:
        driver: The name the caller asked for.

    Returns:
        The named driver.

    Raises:
        DriverNotExistError: The name is not installed.
        UnsupportedMeshFormatError: It does not declare `needs_mesh`, so it reads a mesh of
            its own and has nothing to attach.
    """
    installed = mesh_drivers()
    if driver not in installed:
        raise DriverNotExistError(_unknown_driver_message(driver))
    selected = installed[driver]
    if "needs_mesh" not in selected.capabilities:
        can_do = ", ".join(sorted(selected.capabilities))
        raise UnsupportedMeshFormatError(
            f"The {driver!r} driver reads a mesh of its own, so it has nothing to attach; "
            f"it declares: {can_do}. Use MeshDataset.read_file instead."
        )
    return selected


def _detected_attach_driver(target: str) -> MeshDriver:
    """Find a results-only driver that recognises a file.

    Args:
        target: The path to resolve.

    Returns:
        The first `needs_mesh` driver claiming the suffix whose sniff accepts the file.

    Raises:
        UnsupportedMeshFormatError: No installed driver can attach this file.
    """
    suffix = "" if target.startswith("/vsi") else Path(target).suffix.lower()
    # Stop at the first match rather than sniffing every candidate: the read path already
    # works this way, and a sniff is not guaranteed to be free.
    for candidate in drivers_for_suffix(suffix):
        if "needs_mesh" in candidate.capabilities and _sniff(candidate, target):
            return candidate
    raise UnsupportedMeshFormatError(unsupported_format_message(target, suffix))
