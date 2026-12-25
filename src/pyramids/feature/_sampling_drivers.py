"""Discovery for third-party sampling readers (issue #1758).

A reader for a station/cross-section file -- a model history file, a CF ``timeSeries`` NetCDF, a
gauge CSV pair -- registers here and returns a
:class:`~pyramids.feature.series.SamplingDataset`.

**Why its own entry-point group rather than reusing the mesh one.** The obvious shortcut is to
widen :meth:`pyramids.netcdf.ugrid.MeshDriver.read`'s return union and register sampling readers
under ``pyramids.mesh_drivers``. That is not possible here, for two independent reasons:

1. **It would not import.** The mesh registry lives in ``netcdf/ugrid/_drivers.py``. A
   ``read_file`` in ``pyramids.feature`` calling ``mesh_drivers()`` is an upward import into the
   top of the stack, and it closes a cycle: ``pyramids.feature`` ->
   ``pyramids.netcdf.ugrid`` -> ``ugrid.dataset`` -> ``pyramids.feature``. Verified by execution --
   importing ``pyramids.netcdf.ugrid.models`` already pulls ``pyramids.feature`` into
   ``sys.modules``, because ``ugrid/__init__.py`` imports ``ugrid.dataset``, which imports
   ``pyramids.feature``.
2. **A fourth group is cheap.** The repo already runs one registry per domain --
   ``pyramids.raster_drivers`` / :class:`~pyramids.dataset._drivers.RasterDriver`,
   ``pyramids.vector_drivers`` / :class:`~pyramids.feature._drivers.VectorDriver`,
   ``pyramids.mesh_drivers`` / :class:`~pyramids.netcdf.ugrid.MeshDriver` -- all over shared
   machinery in :mod:`pyramids.base._driver_discovery`. So this costs a protocol and a group
   string, not a reimplementation of discovery.

Reusing ``MeshDriver`` would also have made the mesh protocol's return type advertise a type no
mesh driver will ever return, pushing that obligation onto every existing driver implementer.

**Deliberately narrower than the vector hook.** :mod:`pyramids.feature._drivers` also offers
suffix/scheme routing, ``select_driver`` and ``describe_drivers``. Those are omitted until a real
driver needs them: a sampling reader is selected by an explicit ``driver=`` name for now, and
suffix routing on ``.nc`` would collide with the mesh and NetCDF readers -- a genuine design
question that should be answered when there is a driver to answer it for, not guessed at now.
"""

from __future__ import annotations

import threading
from importlib.metadata import entry_points
from typing import Any, Protocol

from pyramids.base._driver_discovery import fill_registry, validate_driver
from pyramids.base._errors import DriverNotExistError

#: Contract version. A driver must declare the same value or it is skipped at discovery, so an
#: API change stops an old plugin loading rather than letting it half-work.
SAMPLING_DRIVER_API_VERSION = 1

#: The entry-point group a sampling reader registers under. Renaming it would break every
#: installed plugin, so it is not changed speculatively.
ENTRY_POINT_GROUP = "pyramids.sampling_drivers"

#: Names no plugin may take, because pyramids itself means something by them.
RESERVED_NAMES: frozenset[str] = frozenset()

#: Capability tokens a driver may claim. ``"read"`` is required -- a sampling driver that cannot
#: read has nothing to contribute.
CAPABILITIES = frozenset({"read", "needs_auth"})


class SamplingDriver(Protocol):
    """A third-party reader for one station/cross-section source.

    A driver is a **class**, and its claims are class attributes read without constructing it, so
    discovery never imports the driver's heavy backend. It is built only when
    :meth:`~pyramids.feature.series.SamplingDataset.read_file` dispatches a read into it.

    Attributes:
        name: Short unique identifier, and the value accepted by ``driver=``.
        long_name: Human-readable source name.
        api_version: Must equal :data:`SAMPLING_DRIVER_API_VERSION`.
        suffixes: Lowercase, dot-prefixed suffixes this driver claims, e.g. ``(".nc",)``. A driver
            must declare at least one suffix or scheme -- one with neither is skipped, since
            nothing could ever route to it.
        schemes: Lowercase URL schemes this driver claims, without ``://``.
        capabilities: A subset of :data:`CAPABILITIES`; must contain ``"read"``.
        extra: Import name of an optional dependency the driver needs, or ``None``. When set and
            not importable, the driver is skipped so its backend is never imported.
    """

    name: str
    long_name: str
    api_version: int
    suffixes: tuple[str, ...]
    schemes: tuple[str, ...]
    capabilities: frozenset[str]
    extra: str | None

    @classmethod
    def can_open(cls, source: Any) -> bool:
        """Report whether this driver recognises ``source``.

        Args:
            source: The path or URL offered.

        Returns:
            bool: ``True`` when this driver can read it.
        """
        ...

    def read(self, path: str, lazy: bool = True, **options: Any) -> Any:
        """Read the source into a :class:`~pyramids.feature.series.SamplingDataset`.

        Args:
            path: The source to read.
            lazy: Whether to defer reading the value tables.
            **options: Format-specific settings, passed through uninterpreted.

        Returns:
            Any: The dataset. Typed loosely to keep this module free of an import of
            ``series``, which imports this one for dispatch.
        """
        ...


_REGISTRY: dict[str, type[SamplingDriver]] | None = None
_PUBLISH_LOCK = threading.Lock()
_IN_PROGRESS = threading.local()


def _validate(driver: Any) -> str | None:
    """Check a sampling driver *class* against the contract.

    A thin wrapper over :func:`pyramids.base._driver_discovery.validate_driver` pinning this
    hook's API version, reserved names and capability tokens -- the same shape the raster, vector
    and mesh hooks use, which is why a fourth group is cheap.

    Args:
        driver: The loaded driver class to check (never constructed).

    Returns:
        str | None: A message naming the first problem found, or ``None`` when usable.
    """
    return validate_driver(
        driver,
        api_version=SAMPLING_DRIVER_API_VERSION,
        reserved_names=RESERVED_NAMES,
        reserved_blurb="built-in sampling reader",
        capabilities=CAPABILITIES,
    )


def _fill(resolved: dict[str, type[SamplingDriver]]) -> None:
    """Load every entry point in the group into ``resolved`` via the shared fill loop.

    Args:
        resolved: The mapping to fill, keyed by driver name in discovery order.
    """
    fill_registry(
        resolved,
        entry_points(group=ENTRY_POINT_GROUP),
        kind="Sampling",
        validate=_validate,
        construct=False,
    )


def _discover() -> dict[str, type[SamplingDriver]]:
    """Resolve the entry-point group into driver classes, keyed by name.

    Runs with no lock held, because it imports third-party code. The thread-local marker lets a
    plugin that re-enters :func:`sampling_drivers` during its own import see the partial mapping
    instead of deadlocking.

    Returns:
        dict[str, type[SamplingDriver]]: The usable driver classes.
    """
    resolved: dict[str, type[SamplingDriver]] = {}
    _IN_PROGRESS.resolved = resolved
    try:
        _fill(resolved)
    finally:
        _IN_PROGRESS.resolved = None
    return resolved


def sampling_drivers() -> dict[str, type[SamplingDriver]]:
    """The installed sampling-driver classes, discovered once and cached.

    Discovery walks every installed distribution, so it runs on the first call only. A bare
    pyramids install registers nothing, so the group is empty, no plugin is imported, and the
    result is an empty mapping.

    Returns:
        dict[str, type[SamplingDriver]]: A **copy** of the registry, keyed by driver name in
        discovery order. Mutating it does not affect the cache.

    Examples:
        - A bare install registers no sampling reader, so the registry is empty; once a plugin is
          present it maps each driver name to its class. Pin the shape rather than the contents,
          which depend on what is installed (an example asserting `{}` fails the moment a plugin
          registers):
            ```python
            >>> from pyramids.feature import _sampling_drivers
            >>> _sampling_drivers.clear_driver_cache()
            >>> drivers = _sampling_drivers.sampling_drivers()
            >>> isinstance(drivers, dict)
            True
            >>> all(isinstance(name, str) for name in drivers)
            True

            ```
    """
    global _REGISTRY
    in_progress = getattr(_IN_PROGRESS, "resolved", None)
    if in_progress is not None:
        return dict(in_progress)
    if _REGISTRY is None:
        resolved = _discover()
        with _PUBLISH_LOCK:
            if _REGISTRY is None:
                _REGISTRY = resolved
    return dict(_REGISTRY)


def resolve_driver(name: str) -> type[SamplingDriver]:
    """The driver class registered under ``name``.

    Args:
        name: The driver's :attr:`SamplingDriver.name`.

    Returns:
        type[SamplingDriver]: The class, unconstructed.

    Raises:
        DriverNotExistError: No driver of that name is installed. The message names what was
            asked for and what is available, because a typo is otherwise unfindable.

    Examples:
        - A bare install registers no sampling reader, so any name is refused by name:
            ```python
            >>> from pyramids.feature import _sampling_drivers
            >>> _sampling_drivers.clear_driver_cache()
            >>> _sampling_drivers.resolve_driver("delft3d-fm")
            Traceback (most recent call last):
                ...
            pyramids.base._errors.DriverNotExistError: no sampling driver named 'delft3d-fm' is...

            ```
    """
    registry = sampling_drivers()
    if name not in registry:
        raise DriverNotExistError(
            f"no sampling driver named {name!r} is installed; available: "
            f"{sorted(registry) or 'none'}. A reader registers under the "
            f"{ENTRY_POINT_GROUP!r} entry-point group."
        )
    return registry[name]


def clear_driver_cache() -> None:
    """Drop the cached registry so the next call rediscovers.

    For tests and for a session that installs a plugin after the first discovery.

    Examples:
        - Clearing is idempotent, and the next lookup rediscovers from scratch -- empty on a bare
          install, a name->class map once a plugin is present, so pin the shape, not the contents:
            ```python
            >>> from pyramids.feature import _sampling_drivers
            >>> _sampling_drivers.clear_driver_cache()
            >>> _sampling_drivers.clear_driver_cache()
            >>> drivers = _sampling_drivers.sampling_drivers()
            >>> isinstance(drivers, dict)
            True
            >>> all(isinstance(name, str) for name in drivers)
            True

            ```
    """
    global _REGISTRY
    with _PUBLISH_LOCK:
        _REGISTRY = None
