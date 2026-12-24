"""Accumulating CF ``history`` provenance for written NetCDF cubes.

CF readers that see a ``Conventions`` tag expect a companion ``history`` global
attribute — a newest-last, timestamped log of the processing steps that produced
the file (the ``NCO`` / ``CDO`` / xarray de-facto lineage standard). This module
provides :class:`CFHistoryMixin`, which the CF-writing classes
(:class:`pyramids.netcdf.NetCDFBase` and
:class:`pyramids.dataset.collection.DatasetCollection`) inherit so a chain of
mutating operations records itself and is stamped onto the written file.

The chain is the single source of truth: it is seeded from an input file's own
``history`` on read, every mutating operation appends one line, and both NetCDFBase
write seams emit it. An operation that records nothing, such as ``isel``, hands the
chain on as it found it. A value set by hand through
:meth:`pyramids.netcdf.NetCDFBase.set_global_attribute` overrides the chain rather
than being duplicated by it. Raster / GeoTIFF ``history`` is out of scope — the
mixin lives only on the two classes that write CF NetCDFBase.

:class:`pyramids.netcdf.ugrid.MeshDataset` records its operations too, without the mixin:
its derivations carry the global attributes along, so the ``history`` attribute itself is
the chain. It meets :class:`RecordsHistory`, which is all :func:`stamps_history` asks for.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol, TypeVar, cast, runtime_checkable

#: The decorated method, returned with its own type so callers keep its signature.
_Method = TypeVar("_Method", bound=Callable[..., Any])


def _utc_stamp() -> str:
    """Return the current UTC time as a fixed ISO-8601 ``Z`` stamp (second precision)."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def history_as_text(value: Any) -> str | None:
    """Normalise a root ``history`` attribute to a verbatim seed string.

    The value is preserved **verbatim** — whitespace, indentation and blank lines
    intact — so a round-trip rewrites exactly what it read; only the enclosing
    container type is normalised. A CF string-vector attribute (GDAL hands it back
    as a list) is joined with newlines into the one multi-line string CF expects.

    Args:
        value: The value read from a file's root ``history`` attribute — a string,
            a list of strings (a CF string vector), or ``None``.

    Returns:
        str | None: The verbatim history text, or ``None`` when absent or blank,
        so a file without history seeds no chain.

    Examples:
        - A multi-line string is kept exactly, blank lines and indentation intact:
            ```python
            >>> nl = chr(10)
            >>> history_as_text("step one" + nl + nl + "  indented").splitlines()
            ['step one', '', '  indented']

            ```
        - A CF string-vector (a list) is joined with newlines into one string:
            ```python
            >>> history_as_text(["ncks -d time,0 in.nc out.nc", "regridded"]).splitlines()
            ['ncks -d time,0 in.nc out.nc', 'regridded']

            ```
        - An absent or all-blank value seeds no chain:
            ```python
            >>> history_as_text(None) is None
            True
            >>> history_as_text("     ") is None
            True

            ```
    """
    if value is None:
        return None
    text = (
        "\n".join(str(v) for v in value)
        if isinstance(value, (list, tuple))
        else str(value)
    )
    return text if text.strip() else None


@runtime_checkable
class RecordsHistory(Protocol):
    """An object :func:`stamps_history` can add a line to."""

    def _inherit_cf_history(self, parent: Any) -> None:
        """Replace this object's history with ``parent``'s."""

    def _stamp_history(self, action: str) -> None:
        """Append one timestamped line for ``action``."""


class CFHistoryMixin:
    """Accumulate a CF ``history`` provenance chain across mutating operations.

    A host class calls :meth:`_init_cf_history` in its ``__init__`` (seeding from
    an input file's ``history`` where one exists), every mutating operation
    appends a line through :meth:`_stamp_history` (or the :func:`stamps_history`
    decorator), and a writer reads :meth:`_history_to_write` to decide what to
    stamp onto the file. The class is cooperative — it keeps all of its state
    under ``_cf_history*`` names and never defines ``__init__`` — so it mixes into
    classes that already have their own initialisers.
    """

    _cf_history: list[str]
    _cf_history_seed: str | None
    _cf_history_override: str | None
    #: How many lines were stamped before the override was set: it stands in for those.
    _cf_history_override_at: int = 0
    #: Whether the chain was handed on from another object, and is not this store's own.
    _cf_history_inherited: bool = False

    def _init_cf_history(self, seed: str | None = None) -> None:
        """Initialise the chain, optionally seeding it from an input file's history.

        The seed is kept verbatim and never counts as a session step, so a
        no-op round-trip rewrites exactly what it read; mutating ops append below
        it.

        Args:
            seed: The verbatim ``history`` text read from an input file (via
                :func:`history_as_text`), or ``None`` for a fresh, empty chain.
        """
        self._cf_history = []
        self._cf_history_seed = seed
        self._cf_history_override = None

    def _combined_history(self) -> str | None:
        """The verbatim seed with this session's stamped lines appended below it.

        A hand-set override takes the place of the seed and of the lines stamped before it.
        """
        seed: str | None = getattr(self, "_cf_history_seed", None)
        lines: list[str] = getattr(self, "_cf_history", []) or []
        override: str | None = getattr(self, "_cf_history_override", None)
        if override is not None:
            seed, lines = override, lines[self._cf_history_override_at :]
        if seed and lines:
            return seed + "\n" + "\n".join(lines)
        if lines:
            return "\n".join(lines)
        return seed or None

    def _ensure_cf_history_seeded(self) -> None:
        """Hook: seed the chain from a backing file on first use.

        The default is a no-op (a host with no file — e.g. a freshly built
        collection — starts empty). A host that reads a ``history`` attribute from
        a file overrides this to populate the chain lazily, exactly once, before
        anything reads it, so the read value is never lost to a later operation.
        """

    def _stamp_history(self, action: str) -> None:
        """Append one timestamped provenance line for ``action`` to the chain.

        The line is ``"<ISO-8601 UTC>: <action>"``, e.g.
        ``"2020-01-01T00:00:00Z: align(method='nearest')"``. The timestamp is a
        fixed second-precision UTC ``Z`` stamp — there is no configurable format.

        Args:
            action: A short description of the operation, conventionally
                ``"name(arg=value, ...)"``.
        """
        if getattr(self, "_cf_history", None) is None:
            self._init_cf_history()
        self._ensure_cf_history_seeded()
        self._cf_history.append(f"{_utc_stamp()}: {action}")

    def _inherit_cf_history(self, parent: CFHistoryMixin) -> None:
        """Copy ``parent``'s chain (and manual override) onto this fresh result.

        A mutating operation that returns a new object gets that object's chain
        pre-seeded from the receiver it was derived from, so the provenance
        carries forward instead of restarting.

        Args:
            parent: The object the operation was called on.
        """
        parent._ensure_cf_history_seeded()
        self._cf_history = list(getattr(parent, "_cf_history", []) or [])
        self._cf_history_seed = getattr(parent, "_cf_history_seed", None)
        self._cf_history_override = getattr(parent, "_cf_history_override", None)
        self._cf_history_override_at = parent._cf_history_override_at
        # The result's chain is now authoritative (it carries the parent's seed and
        # lines); mark it seeded so writing it never re-reads its own backing file.
        self._cf_history_seeded = True
        self._cf_history_inherited = True

    def _drop_cf_history(self) -> None:
        """Clear all CF-history state so a deleted ``history`` is not resurrected on write.

        Resets the verbatim seed, the stamped lines and any override, and marks the
        chain seeded so it is not lazily re-read from the (now-deleted) backing
        attribute. Called when ``history`` is deleted via
        :meth:`pyramids.netcdf.NetCDFBase.delete_global_attribute`.
        """
        self._cf_history = []
        self._cf_history_seed = None
        self._cf_history_override = None
        self._cf_history_seeded = True
        self._cf_history_inherited = False

    def _set_history_override(self, value: str | None) -> None:
        """Record a hand-set ``history`` that takes precedence over the chain.

        :attr:`cf_history` answers with it, and lists the steps stamped afterwards below. The
        chain it hides is kept, and is back when the override is cleared.

        Args:
            value: The exact string a caller set through
                ``set_global_attribute("history", value)``. ``None`` clears it.
        """
        self._cf_history_override = value
        self._cf_history_override_at = len(getattr(self, "_cf_history", None) or [])

    @property
    def cf_history(self) -> str:
        """The full provenance chain (verbatim seed + stamped lines) as text, ``""`` if empty.

        An operation that records no step of its own, such as `isel` or `v * 2`, keeps the lines
        it was given. A `history` set by hand replaces them, and later steps are listed below it.

        Examples:
            - A selection after a recorded step still names that step:
                ```python
                >>> from pyramids.netcdf import NetCDFBase
                >>> cube = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
                >>> first = cube.diff("time").isel(time=0)
                >>> [line.split(": ")[1] for line in first.cf_history.splitlines()]
                ['diff']

                ```
        """
        self._ensure_cf_history_seeded()
        return self._combined_history() or ""

    def _history_to_write(self) -> str | None:
        """The ``history`` value a writer should force onto the file, or ``None`` to leave it.

        A hand-set override wins over the chain it was set on (it is not duplicated by
        it), and the steps stamped after it follow below.
        Otherwise, when this session stamped at least one line, the combined
        chain (verbatim seed + new lines) is returned so the lineage is extended.
        So is an inherited chain that is only a seed: the object was built in memory from
        another, and its store has no ``history`` of its own for the writer to copy.
        With no override and no stamped line, ``None`` is returned so the writer
        leaves whatever it already copied untouched — a pristine cube keeps no
        ``history`` key, and an unmodified round-trip preserves the source's
        ``history`` **verbatim** rather than rewriting a normalised copy of it.

        Returns:
            str | None: The override with any later steps, else the combined chain when ops
            ran or it was inherited, else ``None``.
        """
        self._ensure_cf_history_seeded()
        override: str | None = getattr(self, "_cf_history_override", None)
        if override is not None:
            return self._combined_history() or ""
        if getattr(self, "_cf_history", None) or self._cf_history_inherited:
            return self._combined_history()
        return None


def _history_receiver(owner: Any) -> RecordsHistory | None:
    """The object whose chain a call on ``owner`` extends.

    Args:
        owner: The object the decorated method was called on.

    Returns:
        RecordsHistory | None: ``owner`` itself, or the dataset behind it when ``owner`` is an
            engine accessor. ``None`` when neither keeps a history, as for a plain raster.
    """
    receiver = owner
    if not isinstance(owner, RecordsHistory):
        receiver = getattr(owner, "_ds", None)
    return receiver if isinstance(receiver, RecordsHistory) else None


def stamps_history(
    action: Callable[..., str] | str | None = None,
) -> Callable[[_Method], _Method]:
    """Decorate a mutating method so its result records one provenance line.

    After the wrapped method runs, the line is appended to whatever it returns:
    a new :class:`RecordsHistory` result first inherits the receiver's chain and
    then gains the line; an in-place result (``self`` or ``None``) appends to the
    receiver; a list/tuple of results stamps each :class:`RecordsHistory` element.
    Anything else (e.g. a deferred ``dask`` ``Delayed``) is left untouched and the
    line is recorded on the receiver instead, so the chain is never lost.

    The method may live on an engine accessor (``nc.selection.reduce``): the receiver is then
    the dataset behind it. On a dataset that keeps no history, a plain raster, nothing is
    recorded. Decorating both a method and one it forwards to still records a single line,
    because a new result takes the receiver's chain afresh each time.

    Args:
        action: How to label the step. ``None`` uses the method name;
            a ``str`` is used verbatim; a callable
            ``action(self, args, kwargs) -> str`` builds the label from the call.

    Returns:
        Callable: The method decorator.
    """

    def decorator(method: _Method) -> _Method:
        @functools.wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            result = method(self, *args, **kwargs)
            if callable(action):
                label = action(self, args, kwargs)
            elif action is not None:
                label = action
            else:
                label = method.__name__
            receiver = _history_receiver(self)
            if receiver is not None:
                _record_history(receiver, result, label)
            return result

        return cast(_Method, wrapper)

    return decorator


def _record_history(receiver: RecordsHistory, result: Any, label: str) -> None:
    """Append ``label`` to the right object(s) for a mutating op's ``result``.

    See :func:`stamps_history` for the dispatch rules.
    """
    if isinstance(result, RecordsHistory) and result is not receiver:
        result._inherit_cf_history(receiver)
        result._stamp_history(label)
    elif isinstance(result, (list, tuple)):
        stamped_any = False
        for item in result:
            if isinstance(item, RecordsHistory):
                item._inherit_cf_history(receiver)
                item._stamp_history(label)
                stamped_any = True
        if not stamped_any:
            receiver._stamp_history(label)
    else:
        # self, None (in-place), or a deferred/opaque return: record on the receiver.
        receiver._stamp_history(label)
