"""Runtime plugin seam for the lazy/dask compute backend (plan Phase 1, tracker #4).

pyramids' lazy/dask operations — chunked reads, Zarr/kerchunk I/O, `open_mfdataset`, the
dask-backed `FeatureCollection` — are being prepared for extraction into a separate
``pyramids-lazy`` distribution (see issue #1455). This module is the seam core will dispatch
through once that happens: a single :class:`ComputeBackend` is resolved by, in order,

1. an :mod:`importlib.metadata` entry point in the ``pyramids.compute_backend`` group;
2. an optional import of ``pyramids_lazy`` (whose ``get_compute_backend()`` returns the backend),
   the way :mod:`pyramids.base._plot_backends` falls back to ``digitalearth``;
3. otherwise a branded :class:`~pyramids.base._errors.OptionalPackageDoesNotExist` telling the user
   to install the lazy stack.

It shares the entry-point mechanism with the other plugin seams (caching, publish lock, re-entrancy
guard, first registration wins) but not their contract. A driver declares exactly the version core
speaks and lists its capabilities; a backend declares that version **or newer**, its optional
operations are looked up by name, and a missing backend raises. The rules of every seam are recorded
in `pyramids.base._driver_discovery.PLUGIN_CONTRACTS`. There is one provider in practice
(``pyramids-lazy``), but a third party *could* register its own.

**Status:** the Phase 2 cutover has landed. Core's cube (``NetCDFBase``), vector
(``FeatureCollection``) and Zarr/kerchunk lazy bodies now dispatch through
:func:`require_compute_backend`, and ``pyramids-lazy`` ships the backend that serves them. On a
bare install those operations raise the branded error.

One lazy surface has **not** moved: ``Dataset.read_array(chunks=)`` and ``DatasetCollection.data``
still build their dask arrays inside core (``dataset/engines/io.py``, ``dataset/collection.py``), so
a bare core with dask installed keeps a working lazy raster path that never reaches this seam. See
:class:`ComputeBackend` for the exact split.
"""

from __future__ import annotations

import inspect
import threading
import typing
import warnings
from importlib import import_module
from importlib.metadata import EntryPoint, entry_points
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pyramids.base._driver_discovery import extra_missing
from pyramids.base._errors import OptionalPackageDoesNotExist

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids importing the lazy layer
    from pyramids.base.protocols import ArrayLike

__all__ = [
    "backend_lazy_type",
    "COMPUTE_BACKEND_API_VERSION",
    "ENTRY_POINT_GROUP",
    "ComputeBackend",
    "accepts_keyword",
    "clear_compute_backend_cache",
    "compute_backends",
    "protocol_members",
    "require_backend_method",
    "require_compute_backend",
]

#: The entry-point group a lazy backend registers under. Part of the published contract, whose
#: rules are recorded in `PLUGIN_CONTRACTS["compute_backend"]`.
ENTRY_POINT_GROUP = "pyramids.compute_backend"

#: The contract version core speaks. A backend must declare an ``api_version`` core still supports
#: (``>=`` this value). Bumped only on a breaking change to :class:`ComputeBackend`; a backend
#: declaring an older version is rejected with a clear "upgrade" message rather than an
#: :class:`AttributeError` deep in a lazy call.
#:
#: v2 added the required ``lazy_netcdf_type`` / ``lazy_feature_collection_type`` accessors (the
#: public-class forwarding seam). A v1 backend lacks them, so this bump turns that mismatch into the
#: up-front "upgrade" message instead of a later structural rejection naming individual members.
COMPUTE_BACKEND_API_VERSION = 2

#: The duck-typed raster/compute ops core reaches via :func:`require_backend_method` (the
#: ``Dataset`` lazy surface added in #1590/#1592). They are **additive** capabilities, deliberately
#: not :class:`ComputeBackend` Protocol members, so by policy they do **not** bump
#: :data:`COMPUTE_BACKEND_API_VERSION` -- a backend can pass the handshake and still lack all of
#: them. That is the pyramids-lazy 0.2.0 shape against core's compute seam (#1655). This set lets
#: :func:`require_backend_method` recognise that case and report a *too old* backend naming the
#: missing capability, instead of a bare per-method "upgrade" that reads as unactionable. Mirrors
#: the duck-typed op list in the :class:`ComputeBackend` docstring; they ship as one set (lazy #42).
_REQUIRED_RASTER_COMPUTE_OPS = (
    "read_raster_array_lazy",
    "write_raster_array_lazy",
    "map_blocks_lazy",
    "stack_lazy",
    "from_array_lazy",
    "read_zarr_cube",
    "resolve_dask_op",
    "build_group_reduction",
    "compute",
    "delayed",
    "focal_lazy",
)

#: The import name of the first-party lazy backend, probed as the optional-import fallback (the
#: ``digitalearth`` analogue of the plot-backend seam) when no entry point is registered — e.g. an
#: editable ``pyramids-lazy`` checkout on ``PYTHONPATH`` with no installed metadata.
_FALLBACK_DISTRIBUTION = "pyramids_lazy"


@runtime_checkable
class ComputeBackend(Protocol):
    """The lazy/dask operations core delegates to once the lazy layer is extracted.

    A backend is a single object (not a class discovered per-source like a driver) exposing one
    method per lazy operation plus an :attr:`api_version`. The method set is exactly the forwarders
    Phase 2 moves out of core; signatures mirror today's in-core implementations so the cutover is a
    straight delegation. ``@runtime_checkable`` so :func:`require_compute_backend` can verify the
    object structurally.

    Scope: the contract covers the raster-cube (``NetCDFBase``) and vector (``FeatureCollection``)
    lazy ops, plus the Zarr/kerchunk writers and readers. :func:`protocol_members` returns the
    member names it enforces.

    The ``Dataset`` raster lazy surface is dispatched too, as of #1590: ``read_array(chunks=)``,
    ``map_blocks(chunks=)``, ``DatasetCollection.data`` + its time reductions, the ``compute=False``
    deferrals and the lazy focal filters all route through the backend now, so a bare core carries
    no ``dask`` import. Those raster/compute ops are served by **duck-typed** methods
    (``read_raster_array_lazy``, ``map_blocks_lazy``, ``stack_lazy`` / ``from_array_lazy`` /
    ``read_zarr_cube``, ``resolve_dask_op`` / ``build_group_reduction`` / ``compute``, ``delayed``,
    ``focal_lazy``) reached via ``getattr`` (see ``require_backend_method``) rather than Protocol
    members — the same policy as ``classify_zarr_store``. Because they are additive they do **not**
    bump :data:`COMPUTE_BACKEND_API_VERSION`; a backend that passes the handshake but omits them is
    therefore caught at call time by ``require_backend_method``, which names the missing capability
    and reports the backend as *too old* (#1655) rather than letting an ``AttributeError`` escape.
    Bump the api_version only for a breaking change to the Protocol, never for adding a duck-typed
    op. The op names are kept in :data:`_REQUIRED_RASTER_COMPUTE_OPS`. :meth:`read_array_lazy` itself
    stays the MDArray *variable* reader, reached from the ``NetCDFBase`` read and the xarray/UGRID interop
    readers; the classic-raster read is the separate duck-typed ``read_raster_array_lazy``.

    ``MeshDataset``'s own lazy surface (``open_mfdataset`` / ``to_dask_dataframe`` / ``to_zarr`` /
    ``from_zarr``) is **intentionally not part of this Protocol** — mesh lazy parity is deferred to
    FR-B (issue #1458).

    Those methods are **not** added to this Protocol when they land. This class is
    ``runtime_checkable`` and :func:`_load` drops any backend failing its ``isinstance`` check, so
    a new member here makes every *already-released* plugin fail structurally — losing the whole
    lazy surface, not just the new call, with only a ``RuntimeWarning``. Core cannot require a
    newer plugin either: there is no ``[lazy]`` extra any more, so users install ``pyramids-lazy``
    themselves. A new capability is therefore **probed at the call site** with ``getattr`` and
    raises a branded upgrade error when absent. ``MeshDataset.open_mfdataset``'s ``chunks=`` branch
    is the first instance; ``tests/base/test_compute_backend.py`` pins this Protocol's member set
    so the rule cannot be undone by accident.

    **Probed optional capabilities.** A backend may implement these in addition to the members
    above. They are not part of the Protocol, so omitting one costs nothing but that feature:

    - ``open_mesh_mfdataset(paths, *, chunks, driver, mesh_name, sort, options)`` — the lazy
      multi-file mesh read behind
      :meth:`pyramids.netcdf.ugrid.MeshDataset.open_mfdataset`'s ``chunks=`` (issue #1458).
      ``options`` carries the caller's format-specific read settings as one mapping and is passed
      **only when non-empty**, so a backend predating it keeps working unchanged. Core raises a
      branded error if options are supplied and the method cannot accept them (issue #1749) —
      with the same caveat as ``sort`` below: a ``**kwargs`` catch-all satisfies the check, so a
      backend forwarding that way is handed ``options`` whether or not it understands them. The
      other arguments are passed by
      :meth:`pyramids.netcdf.ugrid.MeshDataset._open_mfdataset_lazy`, ``paths`` positionally and
      the rest by keyword. ``paths`` is a list of concrete paths: core has already expanded any
      glob, rejected an empty set, checked that each file exists, and validated ``driver`` against
      its own mesh-driver registry -- including refusing a results-only (``needs_mesh``) driver,
      as the eager path does -- so a backend need not repeat any of that. ``chunks`` is
      whatever the caller passed, and is never ``None`` nor a falsy value — core rejects both
      before dispatching. ``driver`` and ``mesh_name`` are forwarded verbatim and may be
      ``None``. ``sort`` **is** forwarded and its semantics are required: order the dated files by
      their first time stamp, leave undated files in the slots they were given, and with
      ``sort=False`` preserve the caller's order exactly. A backend applies it to the handles it
      already opened to build its graph, so honouring it costs no extra read; core cannot
      pre-sort, because doing so would mean opening every file eagerly. Because the probe is by
      name, core also checks that the method can *accept* ``sort`` before calling it, so a backend
      predating that argument is refused with a branded
      :class:`~pyramids.base._errors.OptionalPackageDoesNotExist` instead of a bare ``TypeError``
      from the argument binder; a ``**kwargs`` catch-all satisfies the check. The return value is
      the backend's own lazy mesh type; core does not constrain it.
    * ``write_raster_array_lazy(array, target, *, region, lock)`` -- store a lazy array into a
      raster window, backing ``Dataset.io.write_array`` when it is handed a dask-backed array
      (issue #1774; the backend half is pyramids-lazy #79). ``array`` and ``target`` are passed
      positionally, ``region`` and ``lock`` by keyword. ``target`` is a
      :class:`~pyramids.dataset.engines._write_target.WriteTarget` addressing **one band**, so
      ``array`` must be 2-D -- core refuses a 3-D array before dispatching, and the target itself
      refuses a block whose shape does not match its window. ``region`` is a
      ``(row_slice, col_slice)`` pair of **absolute** cell offsets into that band (note the
      singular: ``dask.array.store``'s own parameter is the plural ``regions``, a list). Core has
      already resolved the window from ``top_left_corner``/``window``, rejected one that falls
      outside the raster, and refused a read-only dataset, so a backend need not repeat any of
      that. ``lock`` **must** be held around every block write: core hands the target a
      :class:`~pyramids.base._locks.DummyLock` and passes the real mutex here instead, because a
      GDAL dataset handle is not safe for concurrent writes and
      :class:`~pyramids.base._locks.SerializableLock` wraps a non-reentrant
      :class:`threading.Lock`, so locking in both places on one token would self-deadlock. The
      return value is not constrained; core discards it.

    Attributes:
        api_version: The contract version this backend implements; must be ``>=``
            :data:`COMPUTE_BACKEND_API_VERSION` for core to use it.
    """

    api_version: int

    def lazy_netcdf_type(self) -> type:
        """Return the class ``build_lazy_cube`` produces (backs ``pyramids.netcdf.LazyNetCDF``)."""
        ...  # pragma: no cover - protocol

    def lazy_feature_collection_type(self) -> type:
        """Return the class the lazy vector reads produce.

        Backs ``pyramids.feature.LazyFeatureCollection`` and ``is_lazy_fc``. A **method**, not a
        property or a plain attribute, and that is load-bearing: ``runtime_checkable`` isinstance
        evaluates data members with ``getattr``, so a property here would be executed by the mere
        act of type-checking the backend. Resolving this class needs the backend's vector
        dependency, so that turned a type check into an import error in every environment without
        it -- and core, which treats any backend failure as "skip this backend", then silently fell
        back to eager execution. A method is only checked for presence, so the import happens when
        core actually asks for the class.
        """
        ...  # pragma: no cover - protocol

    def read_array_lazy(
        self, dataset: Any, *, chunks: Any, lock: Any = None, **kwargs: Any
    ) -> ArrayLike:
        """Lazy dask-backed read of an MDArray cube *variable* (``NetCDFBase.read_array(chunks=)``).

        Reached from the ``NetCDFBase`` read path and the xarray/UGRID interop readers.
        ``Dataset.read_array(chunks=)`` reads a classic raster band, not an MDArray variable, so it
        routes through the separate duck-typed ``read_raster_array_lazy`` (see the class docstring),
        **not** this method.
        """
        ...  # pragma: no cover - protocol

    def build_lazy_cube(self, netcdf: Any, chunks: Any) -> Any:
        """Build the lazy cube view for ``NetCDFBase.chunk`` (returns a ``LazyNetCDF``)."""
        ...  # pragma: no cover - protocol

    def to_dask_dataframe(
        self, netcdf: Any, *, variables: Any, dropna: bool, chunks: Any
    ) -> Any:
        """Back ``NetCDFBase.to_dask_dataframe``."""
        ...  # pragma: no cover - protocol

    def to_kerchunk(self, source: Any, output_path: Any, **kwargs: Any) -> dict:
        """Back ``NetCDFBase.to_kerchunk`` (single-file kerchunk manifest)."""
        ...  # pragma: no cover - protocol

    def combine_kerchunk(self, paths: Any, output_path: Any, **kwargs: Any) -> dict:
        """Back ``NetCDFBase.combine_kerchunk`` / ``DatasetCollection.to_kerchunk``."""
        ...  # pragma: no cover - protocol

    def open_mfdataset(self, paths: Any, variable: Any, **kwargs: Any) -> Any:
        """Back ``NetCDFBase.open_mfdataset`` (dask-stacked multi-file read)."""
        ...  # pragma: no cover - protocol

    def write_dataset_to_zarr(self, dataset: Any, store: Any, **kwargs: Any) -> Any:
        """Back ``Dataset.to_zarr``."""
        ...  # pragma: no cover - protocol

    def read_dataset_from_zarr(self, store: Any, **kwargs: Any) -> Any:
        """Back ``Dataset.from_zarr`` (returns a ``Dataset``)."""
        ...  # pragma: no cover - protocol

    def write_collection_to_zarr(
        self, collection: Any, store: Any, **kwargs: Any
    ) -> Any:
        """Back ``DatasetCollection.to_zarr``."""
        ...  # pragma: no cover - protocol

    def read_collection_from_zarr(
        self, collection_cls: Any, store: Any, **kwargs: Any
    ) -> Any:
        """Back ``DatasetCollection.from_zarr`` (returns a ``DatasetCollection``)."""
        ...  # pragma: no cover - protocol

    def read_vector_lazy(self, source: Any, **kwargs: Any) -> Any:
        """Back ``FeatureCollection.read_file(backend="dask")`` (returns a ``LazyFeatureCollection``)."""
        ...  # pragma: no cover - protocol

    def read_vector_parquet_lazy(self, source: Any, **kwargs: Any) -> Any:
        """Back ``FeatureCollection.read_parquet(backend="dask")``."""
        ...  # pragma: no cover - protocol


#: Resolved backend registry, filled lazily by :func:`compute_backends`; reset by
#: :func:`clear_compute_backend_cache` for tests.
_CACHE: dict[str, ComputeBackend] | None = None

#: Guards only the publish of the resolved mapping, never discovery (which imports plugin code).
_PUBLISH_LOCK = threading.Lock()

#: Per-thread marker that this thread is inside discovery, holding the backends resolved so far, so a
#: plugin that re-enters :func:`compute_backends` from its own import sees the partial mapping rather
#: than recursing into a second discovery.
_IN_PROGRESS = threading.local()


def clear_compute_backend_cache() -> None:
    """Reset the discovered-backend cache (for tests that publish in-memory entry points)."""
    global _CACHE  # noqa: PLW0603 - a module-level cache is the point
    with _PUBLISH_LOCK:
        _CACHE = None


def _load(entry_point: EntryPoint) -> ComputeBackend | None:
    """Load one backend object, or warn and skip.

    Args:
        entry_point: The entry point to resolve. Its value may be an already-constructed backend
            object, the backend *class*, or a zero-argument factory *function* returning it (a class
            or a function/routine is called; an already-constructed instance is used as-is).

    Returns:
        The loaded backend, or ``None`` when it could not be loaded or does not conform.
    """
    backend: ComputeBackend | None = None
    try:
        candidate = entry_point.load()
        # A zero-arg factory (the backend *class*, or a function returning the backend) is called to
        # construct it. Gate on "is it a constructor/factory" -- NOT on the structural
        # `isinstance(candidate, ComputeBackend)` check, because a class with class-level `api_version`
        # + methods structurally *is* a ComputeBackend, so that guard would store the class
        # uninstantiated and later bind the first call arg to `self`.
        if isinstance(candidate, type) or inspect.isroutine(candidate):
            candidate = candidate()
    except Exception as error:  # noqa: BLE001 - a plugin may fail in any way at all
        warnings.warn(
            f"Compute backend {entry_point.name!r} ({entry_point.value}) could not be loaded and "
            f"was skipped: {error!r}",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        if isinstance(candidate, ComputeBackend):
            backend = candidate
        else:
            missing = _missing_protocol_members(candidate)
            detail = f" (missing: {', '.join(missing)})" if missing else ""
            warnings.warn(
                f"Compute backend {entry_point.name!r} ({entry_point.value}) does not implement the "
                f"ComputeBackend protocol{detail}; it was skipped. If it targets an older contract, "
                f"upgrade it to one declaring api_version >= {COMPUTE_BACKEND_API_VERSION}.",
                RuntimeWarning,
                stacklevel=2,
            )
    return backend


def protocol_members(protocol: type | None = None) -> frozenset[str]:
    """The member names a ``runtime_checkable`` Protocol's ``isinstance`` actually enforces.

    Derived from typing itself rather than re-implemented, because anything weaker diverges from
    the check it describes: a member contributed by a Protocol *base class*, or declared as a
    ``property`` or ``classmethod``, is enforced by ``isinstance`` but invisible to an
    annotations-plus-``vars`` scan. That divergence matters because the member set is pinned by a
    guard test — a scan that misses a member would let exactly the breakage the guard exists to
    catch slip through.

    Args:
        protocol: The Protocol to inspect. Defaults to :class:`ComputeBackend`.

    Returns:
        The enforced member names.

    Raises:
        TypeError: `protocol` is not a Protocol. Refused here rather than left to typing, which
            raises for this on 3.13+ but on 3.11 would fall through to the scan and return the
            class's own annotations and methods as though they were enforced.

    Examples:
        - The default set is what a backend must expose to pass the structural check: the
          `api_version` data member alongside every method the Protocol declares.
            ```python
            >>> from pyramids.base._compute_backend import protocol_members
            >>> members = protocol_members()
            >>> "api_version" in members
            True
            >>> "read_array_lazy" in members
            True

            ```
        - A probed optional capability is deliberately absent from it. That is what lets an
          already-released backend keep passing the check while core adds the capability.
            ```python
            >>> from pyramids.base._compute_backend import protocol_members
            >>> "open_mesh_mfdataset" in protocol_members()
            False

            ```
        - Any other Protocol can be inspected by passing it explicitly, data members included.
            ```python
            >>> from typing import Protocol
            >>> from pyramids.base._compute_backend import protocol_members
            >>> class Tiny(Protocol):
            ...     api_version: int
            ...     def ping(self) -> None: ...
            >>> sorted(protocol_members(Tiny))
            ['api_version', 'ping']

            ```

    See Also:
        ComputeBackend: The Protocol inspected by default, and the probe policy for capabilities
            kept out of it.
    """
    target = ComputeBackend if protocol is None else protocol
    if not getattr(target, "_is_protocol", False):
        # Refuse uniformly. `get_protocol_members` raises for a non-Protocol on 3.13+, but on
        # 3.11 the call cannot be reached and the scan would quietly return the class's own
        # annotations and methods -- loud on one interpreter, silently wrong on another.
        raise TypeError(f"{target!r} is not a Protocol, so it enforces no members.")
    get_members = getattr(typing, "get_protocol_members", None)
    if get_members is not None:
        members = set(get_members(target))
    elif getattr(target, "__protocol_attrs__", None):
        members = set(getattr(target, "__protocol_attrs__"))  # noqa: B009
    else:
        # Pre-3.12 fallback: own annotations plus declared methods. Weaker, as described above,
        # but only reached on interpreters where typing exposes nothing better.
        members = set(getattr(target, "__annotations__", {}))
        members.update(
            name
            for name, value in vars(target).items()
            if callable(value) and not name.startswith("__")
        )
    return frozenset(members)


def accepts_keyword(func: Any, name: str) -> bool:
    """Whether `func` can be called with the keyword argument `name`.

    Used to check a probed optional capability's *signature*, not just its presence: a backend
    predating an added keyword passes a `getattr` probe and then fails in Python's argument
    binder, which produces a bare `TypeError` instead of a branded, actionable error.

    The question is whether the keyword is *reachable by name*, not whether a parameter of that
    name exists. A `**kwargs` catch-all accepts it without declaring it at all, because that is
    how the first-party backend forwards (`open_mesh_mfdataset(self, paths, **kwargs)`), and a
    check looking only for a declared parameter would reject it. A keyword-only or a
    positional-or-keyword parameter accepts it. A positional-only parameter does **not**: its name
    is in the signature and still cannot be passed by name, so counting it would promise a call
    the argument binder refuses.

    Args:
        func: The callable to inspect.
        name: The keyword argument's name.

    Returns:
        True when the keyword can be passed, or when the signature cannot be determined -- in
            which case the call itself is left to decide, rather than refusing something that may
            well work. `inspect.signature` reports a callable it cannot describe as either
            `TypeError` or `ValueError`, and a member that is not callable at all raises on every
            interpreter; refusing on that basis would report "cannot accept this keyword" about
            something that may well accept it.

    Examples:
        - A `**kwargs` catch-all accepts the keyword without declaring it, which is the shape the
          first-party backend's forwarder uses:
            ```python
            >>> from pyramids.base._compute_backend import accepts_keyword
            >>> def forwarder(paths, **kwargs):
            ...     return kwargs
            >>> accepts_keyword(forwarder, "sort")
            True

            ```
        - Presence is not acceptance. A keyword-only parameter is reachable by name; a
          positional-only one appears in the signature and is not:
            ```python
            >>> import inspect
            >>> from pyramids.base._compute_backend import accepts_keyword
            >>> def keyword_only(paths, *, sort=True):
            ...     return sort
            >>> def positional_only(paths, sort=True, /):
            ...     return sort
            >>> accepts_keyword(keyword_only, "sort")
            True
            >>> "sort" in inspect.signature(positional_only).parameters
            True
            >>> accepts_keyword(positional_only, "sort")
            False

            ```
        - A member whose signature cannot be read is permitted, leaving the verdict to the call
          itself -- the shape a backend exposing the capability as data rather than a method gives:
            ```python
            >>> from pyramids.base._compute_backend import accepts_keyword
            >>> accepts_keyword(object(), "sort")
            True

            ```

    See Also:
        ComputeBackend: The probe-at-the-call-site policy this serves, and the
            `open_mesh_mfdataset` contract whose `sort` argument it guards.
        protocol_members: The complementary check, for the members `isinstance` enforces rather
            than the signature of a probed one.
    """
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        # Builtins and some C extensions expose no signature; do not refuse on that basis.
        accepted = True
    else:
        declared = parameters.get(name)
        accepted = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        ) or (
            declared is not None
            and declared.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        )
    return accepted


def _missing_protocol_members(candidate: object) -> list[str]:
    """Return the :class:`ComputeBackend` members ``candidate`` does not expose, for diagnostics.

    ``runtime_checkable`` isinstance only answers yes/no, so this re-derives which names were absent
    to make the rejection actionable instead of "it was skipped". The names come from
    :func:`protocol_members`, so the diagnostic can never list a member the check does not enforce.
    That set is unordered, so declaration order is not available here and the names are sorted
    alphabetically instead, which keeps the warning text stable across runs.

    Args:
        candidate: The object that failed the structural check.

    Returns:
        The :class:`ComputeBackend` member names missing from ``candidate``, sorted alphabetically.
    """
    return sorted(name for name in protocol_members() if not hasattr(candidate, name))


def _fill(resolved: dict[str, ComputeBackend]) -> None:
    """Load each entry point in the group into ``resolved`` (first-wins on a name collision)."""
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        backend = _load(entry_point)
        if backend is None:
            continue
        if entry_point.name in resolved:
            warnings.warn(
                f"Compute backend {entry_point.name!r} is registered twice; keeping the first and "
                f"skipping {entry_point.value}.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        resolved[entry_point.name] = backend


def _discover() -> dict[str, ComputeBackend]:
    """Resolve the entry-point group into backends, keyed by name, in discovery order."""
    resolved: dict[str, ComputeBackend] = {}
    _IN_PROGRESS.resolved = resolved
    try:
        _fill(resolved)
    finally:
        _IN_PROGRESS.resolved = None
    return resolved


def compute_backends() -> dict[str, ComputeBackend]:
    """Return the installed compute backends, discovered once and cached.

    Returns:
        A copy of the registry: backends keyed by entry-point name, in discovery order. A bare
        pyramids install registers none, so this is ``{}`` and :func:`require_compute_backend` falls
        back to importing ``pyramids_lazy``.

    Examples:
        - The registry maps each installed backend's entry-point name to its object. What it
          holds depends on what is installed — empty on a bare install, `{'lazy': ...}` once
          `pyramids-lazy` is present — so the example pins the shape rather than the contents.
          An example asserting `{}` passes only where no backend happens to be installed, and
          fails the moment one is (as it did once core's own test environments gained the
          plugin):
            ```python
            >>> from pyramids.base import _compute_backend
            >>> _compute_backend.clear_compute_backend_cache()
            >>> backends = _compute_backend.compute_backends()
            >>> isinstance(backends, dict)
            True
            >>> all(isinstance(name, str) for name in backends)
            True

            ```
    """
    global _CACHE  # noqa: PLW0603 - a module-level cache is the point
    partial_map = getattr(_IN_PROGRESS, "resolved", None)
    if partial_map is not None:
        return dict(partial_map)
    cached = _CACHE
    if cached is None:
        resolved = _discover()
        with _PUBLISH_LOCK:
            if _CACHE is None:
                _CACHE = resolved
            cached = _CACHE
    return dict(cached)


def _fallback_backend() -> ComputeBackend | None:
    """Return the first-party ``pyramids_lazy`` backend, or ``None`` when it is not installed.

    Presence is probed with :func:`extra_missing` (``find_spec``, no import), so a bare pyramids
    install never imports ``pyramids_lazy`` — pyramids declares no dependency on it.

    Returns:
        The backend from ``pyramids_lazy.get_compute_backend()``, or ``None`` when absent.

    Raises:
        OptionalPackageDoesNotExist: ``pyramids_lazy`` is installed but too old to expose
            ``get_compute_backend``, or its backend does not implement :class:`ComputeBackend`.
    """
    backend: ComputeBackend | None = None
    if not extra_missing(_FALLBACK_DISTRIBUTION):
        module = import_module(_FALLBACK_DISTRIBUTION)
        factory = getattr(module, "get_compute_backend", None)
        if factory is None:
            raise OptionalPackageDoesNotExist(
                "The installed pyramids-lazy is too old to serve as a compute backend "
                "(no `get_compute_backend`). Upgrade with `pip install -U pyramids-lazy`."
            )
        backend = factory()
        # Enforce the same structural check the entry-point path applies in `_load`, so a malformed
        # first-party backend fails here with a clear message rather than AttributeError-ing deep in
        # a later lazy call.
        if not isinstance(backend, ComputeBackend):
            raise OptionalPackageDoesNotExist(
                "The installed pyramids-lazy returned a backend that does not implement the "
                "ComputeBackend protocol (missing required members). Upgrade with "
                "`pip install -U pyramids-lazy`."
            )
    return backend


def require_compute_backend() -> ComputeBackend:
    """Resolve the one compute backend core should delegate lazy operations to.

    Precedence: the first backend registered in the ``pyramids.compute_backend`` entry-point group;
    else the first-party ``pyramids_lazy`` (optional import — no declared dependency); else a
    branded error. A resolved backend whose ``api_version`` is older than
    :data:`COMPUTE_BACKEND_API_VERSION` is rejected with an "upgrade" message.

    Returns:
        A :class:`ComputeBackend`.

    Raises:
        OptionalPackageDoesNotExist: No backend is registered and ``pyramids_lazy`` is not installed,
            or the resolved backend is too old for this core.

    Examples:
        - A registered backend in the cache is returned:
            ```python
            >>> from pyramids.base import _compute_backend
            >>> class _Fake:
            ...     api_version = _compute_backend.COMPUTE_BACKEND_API_VERSION
            ...     def __getattr__(self, name): return lambda *a, **k: None
            >>> _compute_backend._CACHE = {"pyramids-lazy": _Fake()}
            >>> got = _compute_backend.require_compute_backend()
            >>> got.api_version == _compute_backend.COMPUTE_BACKEND_API_VERSION
            True
            >>> _compute_backend.clear_compute_backend_cache()

            ```
        - With nothing registered and no pyramids-lazy installed, a branded error names the install:
            ```python
            >>> from pyramids.base import _compute_backend
            >>> _compute_backend._CACHE = {}
            >>> _restore = _compute_backend.extra_missing
            >>> _compute_backend.extra_missing = lambda name: True
            >>> try:
            ...     _compute_backend.require_compute_backend()
            ... except Exception as exc:
            ...     print(type(exc).__name__, "pyramids-lazy" in str(exc))
            OptionalPackageDoesNotExist True
            >>> _compute_backend.extra_missing = _restore
            >>> _compute_backend.clear_compute_backend_cache()

            ```
    """
    registered = compute_backends()
    if len(registered) > 1:
        # More than one backend registered under distinct names. Discovery order decides which wins,
        # which is a silent, environment-dependent choice, so say which one is used and which are
        # ignored rather than letting it pass unremarked.
        names = list(registered)
        warnings.warn(
            f"Multiple compute backends are registered ({names}); using {names[0]!r} and ignoring "
            f"the rest. Install only one lazy backend to make this deterministic.",
            RuntimeWarning,
            stacklevel=2,
        )
    backend = next(iter(registered.values())) if registered else _fallback_backend()
    if backend is None:
        raise OptionalPackageDoesNotExist(
            "pyramids' lazy/dask operations require the pyramids-lazy backend, which is not "
            "installed. Install it with `pip install pyramids-lazy`."
        )
    declared = getattr(backend, "api_version", None)
    # `bool` subclasses `int`, so exclude it explicitly: `api_version = True` must not pass as 1.
    if (
        not isinstance(declared, int)
        or isinstance(declared, bool)
        or declared < COMPUTE_BACKEND_API_VERSION
    ):
        raise OptionalPackageDoesNotExist(
            f"The installed lazy backend declares api_version {declared!r}, but this pyramids needs "
            f">= {COMPUTE_BACKEND_API_VERSION}. Upgrade with `pip install -U pyramids-lazy`."
        )
    return backend


def require_backend_method(name: str, operation: str) -> Any:
    """Resolve an additive, duck-typed capability method from the installed compute backend.

    Core's dataset lazy ops (raster ``read_array(chunks=)``, ``map_blocks``, the collection cube and
    its reductions, the ``compute=False`` deferrals, lazy focal filters) are served by backend
    methods added as **additive, duck-typed capabilities** — reached by ``getattr`` rather than
    declared on the ``runtime_checkable`` :class:`ComputeBackend` Protocol — so an already-released
    backend that predates one still passes core's structural ``isinstance`` check (the same policy as
    ``classify_zarr_store`` / ``open_mesh_mfdataset``). This resolves one such method and brands the
    two failure modes: no backend installed (delegated to :func:`require_compute_backend`), or an
    installed backend too old to provide it.

    Args:
        name: The backend method name, e.g. ``"delayed"`` or ``"read_raster_array_lazy"``.
        operation: The user-facing operation needing it, named in the "too old" error.

    Returns:
        The bound backend method, ready to call.

    Raises:
        OptionalPackageDoesNotExist: No compute backend is installed, or the installed backend does
            not provide ``name``. When the backend is also missing other ops in
            :data:`_REQUIRED_RASTER_COMPUTE_OPS` (the pyramids-lazy 0.2.0 shape against core's
            compute seam, #1655) the message reports it as *too old* and names the missing
            capability; a lone gap names just ``name`` and the operation. Both end with the
            ``pip install -U pyramids-lazy`` fix.

    Examples:
        - A backend exposing the method returns it ready to call:
            ```python
            >>> from pyramids.base import _compute_backend
            >>> class _Fake:
            ...     api_version = _compute_backend.COMPUTE_BACKEND_API_VERSION
            ...     def delayed(self, func, *a, **k): return func(*a, **k)
            >>> _compute_backend._CACHE = {"lazy": _Fake()}
            >>> _compute_backend.require_backend_method("delayed", "to_file(compute=False)")(len, "ab")
            2
            >>> _compute_backend.clear_compute_backend_cache()

            ```
        - A backend missing the method raises the branded upgrade error naming the operation:
            ```python
            >>> from pyramids.base import _compute_backend
            >>> class _Old:
            ...     api_version = _compute_backend.COMPUTE_BACKEND_API_VERSION
            >>> _compute_backend._CACHE = {"lazy": _Old()}
            >>> try:
            ...     _compute_backend.require_backend_method("delayed", "to_file(compute=False)")
            ... except Exception as exc:
            ...     print(type(exc).__name__, "upgrade" in str(exc).lower())
            OptionalPackageDoesNotExist True
            >>> _compute_backend.clear_compute_backend_cache()

            ```
    """
    backend = require_compute_backend()
    method = getattr(backend, name, None)
    if not callable(method):
        # The backend passed the api_version handshake but lacks this duck-typed op. These ops are
        # additive and not Protocol members, so the handshake cannot catch their absence (see
        # `_REQUIRED_RASTER_COMPUTE_OPS`). When several are absent the backend is wholesale too old
        # -- the pyramids-lazy 0.2.0 shape against core's compute seam (#1655) -- so say so and name
        # the missing capability rather than emitting a bare "upgrade" that reads as a one-off gap.
        absent = tuple(
            op
            for op in _REQUIRED_RASTER_COMPUTE_OPS
            if not callable(getattr(backend, op, None))
        )
        too_old = (
            f" The installed compute backend is too old: it predates the raster/compute seam this "
            f"pyramids needs (missing: {', '.join(absent)})."
            if len(absent) > 1
            else ""
        )
        raise OptionalPackageDoesNotExist(
            f"{operation} requires a pyramids-lazy backend that provides {name!r}, but the "
            f"installed backend does not.{too_old} Upgrade with `pip install -U pyramids-lazy`."
        )
    return method


def backend_lazy_type(attribute: str, public_name: str) -> type:
    """Resolve a public lazy class from the *installed* backend, whichever one that is.

    Core's public lazy names (``pyramids.netcdf.LazyNetCDF``,
    ``pyramids.feature.LazyFeatureCollection``) are provided by the backend, not by core. Resolving
    them by importing ``pyramids_lazy`` directly would defeat the entry-point seam: a conforming
    third-party backend would be discovered by :func:`require_compute_backend` and then ignored,
    failing with a raw ``ModuleNotFoundError`` naming a distribution the user never installed.

    Args:
        attribute: The backend accessor returning the class (e.g. ``"lazy_netcdf_type"``). Called
            here rather than read, because these are Protocol *methods* -- see
            :meth:`ComputeBackend.lazy_feature_collection_type` for why they must not be
            attributes.
        public_name: The core-public name being resolved, for the error message.

    Returns:
        The class the installed backend publishes under `attribute`.

    Raises:
        OptionalPackageDoesNotExist: No backend is installed (from
            :func:`require_compute_backend`), or the installed backend does not publish
            `attribute`. The second case is normally caught earlier — the attribute is part of the
            Protocol, and ``runtime_checkable`` isinstance does check data members — so this guard
            is the backstop for a backend that bypassed discovery's structural check.
    """
    backend = require_compute_backend()
    accessor = getattr(backend, attribute, None)
    resolved: object
    if isinstance(accessor, type):
        # A backend that publishes the class directly rather than via the accessor. Taken as-is:
        # a class is callable, so calling it would hand back an *instance* and the mistake would
        # be silent.
        resolved = accessor
    elif callable(accessor):
        resolved = accessor()
    else:
        resolved = accessor
    if not isinstance(resolved, type):
        raise OptionalPackageDoesNotExist(
            f"The installed lazy backend ({type(backend).__module__}) does not publish a usable "
            f"`{attribute}` (got {resolved!r}), so `{public_name}` cannot be resolved. Upgrade the "
            f"backend (for the first-party one: `pip install -U pyramids-lazy`)."
        )
    return resolved
