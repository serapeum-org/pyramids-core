"""Runtime plugin seam for an optional GPU compute backend (issue #1767).

GPU acceleration for pyramids is shipped as a separate ``pyramids-cuda`` distribution — a plugin on
its own entry-point group, not inside core and not folded into the lazy backend. This module is the
core-side socket that plugin plugs into: a single :class:`GpuBackend` is resolved by, in order,

1. an :mod:`importlib.metadata` entry point in the ``pyramids.gpu_backend`` group;
2. an optional import of ``pyramids_cuda`` (whose ``get_gpu_backend()`` returns the backend), the way
   :mod:`pyramids.base._compute_backend` falls back to ``pyramids_lazy``;
3. otherwise ``None``.

It deliberately does **not** reuse the ``pyramids.compute_backend`` (lazy) seam: that resolver runs a
``runtime_checkable`` ``isinstance`` check against the full :class:`~pyramids.base._compute_backend.
ComputeBackend` protocol (``read_array_lazy``, ``lazy_netcdf_type``, …) and silently drops any backend
missing those members, so a GPU-only backend implementing just ``focal_gpu`` could not ride it.

**The contract difference that matters.** :func:`require_compute_backend` *raises* when no lazy backend
is installed, because the user explicitly asked for a lazy operation (``chunks=``). GPU offload is the
opposite: an *opportunistic accelerator* the caller falls back from. So :func:`require_gpu_backend` and
:func:`require_gpu_method` return ``None`` — never raise — on absence, a failed api-version handshake,
or a malformed backend. CPU stays the floor; a GPU-less machine (every CI runner) takes the NumPy path
unchanged. All ``cupy``/CUDA kernels live in ``pyramids-cuda``; this module imports neither.
"""

from __future__ import annotations

import inspect
import threading
import warnings
from importlib import import_module
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Protocol, runtime_checkable

from pyramids.base._compute_backend import protocol_members
from pyramids.base._driver_discovery import extra_missing

__all__ = [
    "GPU_BACKEND_API_VERSION",
    "GPU_BACKEND_GROUP",
    "GpuBackend",
    "clear_gpu_backend_cache",
    "gpu_backends",
    "require_gpu_backend",
    "require_gpu_method",
]

#: The entry-point group a GPU backend registers under. Part of the published contract; a sibling of
#: ``pyramids.compute_backend`` / ``pyramids.raster_drivers`` / ``pyramids.plot_backends``.
GPU_BACKEND_GROUP = "pyramids.gpu_backend"

#: The contract version core speaks. A backend must declare an ``api_version`` core still supports
#: (``>=`` this value). This is a brand-new seam, so it starts at 1 — unrelated to the lazy seam's
#: :data:`~pyramids.base._compute_backend.COMPUTE_BACKEND_API_VERSION`. A backend declaring an older
#: or non-integer version is ignored (``require_gpu_backend`` returns ``None``) rather than raising,
#: because GPU offload is optional and the NumPy path is always available.
GPU_BACKEND_API_VERSION = 1

#: The duck-typed GPU ops core reaches via :func:`require_gpu_method`, reached by ``getattr`` rather
#: than declared on the :class:`GpuBackend` Protocol — the same additive-capability policy the lazy
#: seam uses for ``focal_lazy`` and friends. A backend can pass the handshake and still lack one; the
#: caller then falls back to NumPy. ``focal_gpu`` (box_mean / slope) is the first; ``cube_reduce_gpu``
#: — the datacube reductions ``mann_kendall`` / ``sens_slope`` / ``harmonic``, dispatched by an ``op``
#: tag like ``focal_gpu`` — joins it as those kernels are benchmarked and built.
_REQUIRED_GPU_OPS = ("focal_gpu",)

#: The import name of the first-party GPU backend, probed as the optional-import fallback (the
#: ``pyramids_lazy`` analogue of the compute seam) when no entry point is registered — e.g. an
#: editable ``pyramids-cuda`` checkout on ``PYTHONPATH`` with no installed metadata.
_FALLBACK_DISTRIBUTION = "pyramids_cuda"


@runtime_checkable
class GpuBackend(Protocol):
    """A GPU compute backend core may opportunistically offload array kernels to.

    Deliberately thin: it declares only :attr:`api_version` and :meth:`is_available`. The actual GPU
    operations (``focal_gpu`` for box_mean / slope, and ``cube_reduce_gpu`` for the datacube
    reductions mann_kendall / sens_slope / harmonic — each dispatched by an ``op`` tag)
    are **duck-typed additive capabilities** reached by ``getattr`` (see :func:`require_gpu_method`),
    never Protocol members — exactly the policy the lazy seam uses for its raster/compute ops. Keeping
    them out of the structural check means an already-released backend that predates a new op still
    passes ``isinstance`` and keeps serving the ops it does have, instead of being dropped wholesale.
    The op names are kept in :data:`_REQUIRED_GPU_OPS`.

    Attributes:
        api_version: The contract version this backend implements; must be ``>=``
            :data:`GPU_BACKEND_API_VERSION` for core to use it.
    """

    api_version: int

    def is_available(self) -> bool:
        """Whether a usable GPU + runtime is present on this machine right now."""
        ...  # pragma: no cover - protocol


#: Resolved backend registry, filled lazily by :func:`gpu_backends`; reset by
#: :func:`clear_gpu_backend_cache` for tests.
_CACHE: dict[str, GpuBackend] | None = None

#: Guards only the publish of the resolved mapping, never discovery (which imports plugin code).
_PUBLISH_LOCK = threading.Lock()

#: Per-thread marker that this thread is inside discovery, holding the backends resolved so far, so a
#: plugin that re-enters :func:`gpu_backends` from its own import sees the partial mapping rather than
#: recursing into a second discovery.
_IN_PROGRESS = threading.local()


def clear_gpu_backend_cache() -> None:
    """Reset the discovered-backend cache (for tests that publish in-memory entry points)."""
    global _CACHE  # noqa: PLW0603 - a module-level cache is the point
    with _PUBLISH_LOCK:
        _CACHE = None


def _missing_protocol_members(candidate: object) -> list[str]:
    """Return the :class:`GpuBackend` members ``candidate`` does not expose, for diagnostics.

    ``runtime_checkable`` isinstance only answers yes/no, so this re-derives which names were absent to
    make the warning actionable. The names come from
    :func:`~pyramids.base._compute_backend.protocol_members`, so it can never list a member the check
    does not enforce; sorted alphabetically to keep the warning text stable across runs.

    Args:
        candidate: The object that failed the structural check.

    Returns:
        The :class:`GpuBackend` member names missing from ``candidate``, sorted alphabetically.
    """
    return sorted(
        name for name in protocol_members(GpuBackend) if not hasattr(candidate, name)
    )


def _load(entry_point: EntryPoint) -> GpuBackend | None:
    """Load one backend object, or warn and skip.

    Args:
        entry_point: The entry point to resolve. Its value may be an already-constructed backend
            object, the backend *class*, or a zero-argument factory *function* returning it (a class
            or a function/routine is called; an already-constructed instance is used as-is).

    Returns:
        The loaded backend, or ``None`` when it could not be loaded or does not conform.
    """
    backend: GpuBackend | None = None
    try:
        candidate = entry_point.load()
        # A zero-arg factory (the backend class, or a function returning it) is called to construct
        # it. Gate on "is it a constructor/factory", NOT on isinstance(candidate, GpuBackend): a
        # class with class-level api_version + is_available structurally *is* a GpuBackend, so that
        # guard would store the class uninstantiated and later bind the first call arg to self.
        if isinstance(candidate, type) or inspect.isroutine(candidate):
            candidate = candidate()
    except Exception as error:  # noqa: BLE001 - a plugin may fail in any way at all
        warnings.warn(
            f"GPU backend {entry_point.name!r} ({entry_point.value}) could not be loaded and was "
            f"skipped: {error!r}",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        if isinstance(candidate, GpuBackend):
            backend = candidate
        else:
            missing = _missing_protocol_members(candidate)
            detail = f" (missing: {', '.join(missing)})" if missing else ""
            warnings.warn(
                f"GPU backend {entry_point.name!r} ({entry_point.value}) does not implement the "
                f"GpuBackend protocol{detail}; it was skipped. If it targets an older contract, "
                f"upgrade it to one declaring api_version >= {GPU_BACKEND_API_VERSION}.",
                RuntimeWarning,
                stacklevel=2,
            )
    return backend


def _fill(resolved: dict[str, GpuBackend]) -> None:
    """Load each entry point in the group into ``resolved`` (first-wins on a name collision)."""
    for entry_point in entry_points(group=GPU_BACKEND_GROUP):
        backend = _load(entry_point)
        if backend is None:
            continue
        if entry_point.name in resolved:
            warnings.warn(
                f"GPU backend {entry_point.name!r} is registered twice; keeping the first and "
                f"skipping {entry_point.value}.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        resolved[entry_point.name] = backend


def _discover() -> dict[str, GpuBackend]:
    """Resolve the entry-point group into backends, keyed by name, in discovery order."""
    resolved: dict[str, GpuBackend] = {}
    _IN_PROGRESS.resolved = resolved
    try:
        _fill(resolved)
    finally:
        _IN_PROGRESS.resolved = None
    return resolved


def gpu_backends() -> dict[str, GpuBackend]:
    """Return the installed GPU backends, discovered once and cached.

    Returns:
        A copy of the registry: backends keyed by entry-point name, in discovery order. A bare
        pyramids install (and every GPU-less CI runner) registers none, so this is ``{}`` and
        :func:`require_gpu_backend` falls back to importing ``pyramids_cuda`` — also usually absent.

    Examples:
        - The registry is a name→backend mapping; its contents depend on what is installed, so the
          example pins the shape rather than the members:
            ```python
            >>> from pyramids.base import _gpu_backend
            >>> _gpu_backend.clear_gpu_backend_cache()
            >>> backends = _gpu_backend.gpu_backends()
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


def _fallback_backend() -> GpuBackend | None:
    """Return the first-party ``pyramids_cuda`` backend, or ``None`` when it is absent or unusable.

    Presence is probed with :func:`extra_missing` (``find_spec``, no import), so a bare pyramids
    install never imports ``pyramids_cuda`` — pyramids declares no dependency on it. Unlike the lazy
    seam's fallback, every unusable state degrades to a ``RuntimeWarning`` + ``None`` rather than an
    exception: GPU offload is optional, so an unusable backend takes the NumPy path instead of breaking
    the call. That covers a backend too old to expose ``get_gpu_backend``, a malformed one that does not
    implement :class:`GpuBackend`, **and** one that raises while being imported or constructed — the
    ordinary failure of a GPU library initialising on a machine with no usable device.

    Returns:
        The backend from ``pyramids_cuda.get_gpu_backend()``, or ``None`` when it is absent, too old,
        malformed, or fails at import/construction.
    """
    if extra_missing(_FALLBACK_DISTRIBUTION):
        return None
    try:
        module = import_module(_FALLBACK_DISTRIBUTION)
        factory = getattr(module, "get_gpu_backend", None)
        if factory is None:
            warnings.warn(
                "The installed pyramids-cuda is too old to serve as a GPU backend (no "
                "`get_gpu_backend`); ignoring it and running on the CPU. Upgrade with "
                "`pip install -U pyramids-cuda`.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        backend = factory()
    except Exception as error:  # noqa: BLE001 - a GPU plugin may fail any way at import/init
        warnings.warn(
            f"The installed pyramids-cuda could not be loaded and was ignored; running on the CPU "
            f"({error!r}). Reinstall or upgrade with `pip install -U pyramids-cuda`.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if not isinstance(backend, GpuBackend):
        warnings.warn(
            "The installed pyramids-cuda returned a backend that does not implement the GpuBackend "
            "protocol; ignoring it and running on the CPU. Upgrade with `pip install -U "
            "pyramids-cuda`.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return backend


def require_gpu_backend() -> GpuBackend | None:
    """Resolve the GPU backend core may offload to, or ``None`` when none is usable.

    Precedence: the first backend registered in the ``pyramids.gpu_backend`` entry-point group; else
    the first-party ``pyramids_cuda`` (optional import — no declared dependency); else ``None``. A
    resolved backend whose ``api_version`` is absent, not an ``int``, or older than
    :data:`GPU_BACKEND_API_VERSION` is rejected and ``None`` is returned. A backend that clears the
    handshake but reports :meth:`GpuBackend.is_available` is ``False`` — the plugin is installed but no
    usable GPU/runtime is present right now, e.g. a GPU-less CI runner — is also resolved to ``None`` so
    the caller runs on the CPU; a backend whose ``is_available`` itself raises degrades the same way.

    Unlike :func:`~pyramids.base._compute_backend.require_compute_backend`, this **never raises**. GPU
    offload is an opportunistic accelerator the caller falls back from, so "no usable backend" is the
    ordinary GPU-less case (every CI runner), answered with ``None`` and a NumPy path — not an error.

    Returns:
        A usable :class:`GpuBackend`, or ``None``.

    Examples:
        - A registered backend that clears the handshake is returned:
            ```python
            >>> from pyramids.base import _gpu_backend
            >>> class _Fake:
            ...     api_version = _gpu_backend.GPU_BACKEND_API_VERSION
            ...     def is_available(self): return True
            >>> _gpu_backend._CACHE = {"cuda": _Fake()}
            >>> _gpu_backend.require_gpu_backend() is not None
            True
            >>> _gpu_backend.clear_gpu_backend_cache()

            ```
        - Nothing registered and no pyramids-cuda installed resolves to ``None``, not an error:
            ```python
            >>> from pyramids.base import _gpu_backend
            >>> _gpu_backend._CACHE = {}
            >>> _restore = _gpu_backend.extra_missing
            >>> _gpu_backend.extra_missing = lambda name: True
            >>> _gpu_backend.require_gpu_backend() is None
            True
            >>> _gpu_backend.extra_missing = _restore
            >>> _gpu_backend.clear_gpu_backend_cache()

            ```
    """
    registered = gpu_backends()
    if len(registered) > 1:
        # More than one backend registered under distinct names. Discovery order decides which wins,
        # a silent, environment-dependent choice, so name the one used and those ignored.
        names = list(registered)
        warnings.warn(
            f"Multiple GPU backends are registered ({names}); using {names[0]!r} and ignoring the "
            f"rest. Install only one GPU backend to make this deterministic.",
            RuntimeWarning,
            stacklevel=2,
        )
    backend = next(iter(registered.values())) if registered else _fallback_backend()
    if backend is None:
        return None
    declared = getattr(backend, "api_version", None)
    # `bool` subclasses `int`, so exclude it explicitly: `api_version = True` must not pass as 1.
    if (
        not isinstance(declared, int)
        or isinstance(declared, bool)
        or declared < GPU_BACKEND_API_VERSION
    ):
        warnings.warn(
            f"The installed GPU backend declares api_version {declared!r}, but this pyramids needs "
            f">= {GPU_BACKEND_API_VERSION}; ignoring it and running on the CPU. Upgrade with "
            f"`pip install -U pyramids-cuda`.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    try:
        available = backend.is_available()
    except Exception as error:  # noqa: BLE001 - the probe may itself fail on a broken GPU runtime
        warnings.warn(
            f"The installed GPU backend's is_available() raised ({error!r}); ignoring it and running "
            f"on the CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if not available:
        # Installed but no usable GPU/runtime right now (e.g. a GPU-less CI runner with the plugin
        # present). An ordinary opportunistic miss, not an error, so fall back to the CPU silently.
        return None
    return backend


def require_gpu_method(name: str, operation: str) -> Any | None:
    """Resolve an additive, duck-typed GPU capability method, or ``None`` to fall back to NumPy.

    The GPU ops (:data:`_REQUIRED_GPU_OPS`) are reached by ``getattr`` rather than declared on the
    :class:`GpuBackend` Protocol, so an already-released backend that predates one still passes the
    structural check. This resolves one such method from the installed backend.

    Args:
        name: The backend method name, e.g. ``"focal_gpu"``.
        operation: The user-facing operation needing it, named in the one-off upgrade warning emitted
            when a backend is present but too old to provide ``name``.

    Returns:
        The bound backend method ready to call, or ``None`` when no GPU backend is usable (the common
        GPU-less case, answered silently) or the installed backend does not provide ``name`` (answered
        with a ``RuntimeWarning`` naming ``operation``, since installing a backend signals intent).

    Examples:
        - A backend exposing the method returns it ready to call:
            ```python
            >>> from pyramids.base import _gpu_backend
            >>> class _Fake:
            ...     api_version = _gpu_backend.GPU_BACKEND_API_VERSION
            ...     def is_available(self): return True
            ...     def focal_gpu(self, arr, op, radius): return arr
            >>> _gpu_backend._CACHE = {"cuda": _Fake()}
            >>> _gpu_backend.require_gpu_method("focal_gpu", "focal box_mean")("x", "box_mean", 1)
            'x'
            >>> _gpu_backend.clear_gpu_backend_cache()

            ```
        - No backend installed resolves to ``None`` so the caller runs on the CPU:
            ```python
            >>> from pyramids.base import _gpu_backend
            >>> _gpu_backend._CACHE = {}
            >>> _restore = _gpu_backend.extra_missing
            >>> _gpu_backend.extra_missing = lambda name: True
            >>> _gpu_backend.require_gpu_method("focal_gpu", "focal box_mean") is None
            True
            >>> _gpu_backend.extra_missing = _restore
            >>> _gpu_backend.clear_gpu_backend_cache()

            ```
    """
    backend = require_gpu_backend()
    if backend is None:
        return None
    method = getattr(backend, name, None)
    if not callable(method):
        warnings.warn(
            f"{operation} can use a GPU, but the installed GPU backend does not provide {name!r}; "
            f"running on the CPU. Upgrade with `pip install -U pyramids-cuda`.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return method
