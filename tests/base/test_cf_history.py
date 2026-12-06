"""Unit tests for the CF `history` provenance mixin (#1706).

These exercise :mod:`pyramids.base._cf_history` in isolation — the chain
accumulator, the manual override, the seed hook, and the `stamps_history`
decorator's dispatch over the shapes a mutating op can return — with tiny host
classes, so they need no GDAL and run in the extras-free ``core`` suite.
"""

from __future__ import annotations

import re

import pytest

from pyramids.base._cf_history import (
    CFHistoryMixin,
    history_as_text,
    stamps_history,
)

pytestmark = pytest.mark.core

_STAMP_LINE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z: .+$")


class _Host(CFHistoryMixin):
    """Minimal host that initialises an empty chain, like a fresh collection."""

    def __init__(self, seed=None):
        self._init_cf_history(seed)


class _SeededHost(CFHistoryMixin):
    """Host whose seed hook pulls from a backing value, like a read NetCDFBase."""

    def __init__(self, backing):
        self._init_cf_history()
        self._cf_history_seeded = False
        self._backing = backing

    def _ensure_cf_history_seeded(self):
        if getattr(self, "_cf_history_seeded", False):
            return
        self._cf_history_seeded = True
        if self._cf_history_seed is None:
            self._cf_history_seed = history_as_text(self._backing)


class TestHistoryAsText:
    """`history_as_text` keeps a root `history` verbatim, normalising only the container."""

    @pytest.mark.parametrize(
        "value, expected",
        [
            (None, None),
            ("", None),
            ("   \n  ", None),
            ("one line", "one line"),
            ("a\nb\nc", "a\nb\nc"),
            ("a\n\n b ", "a\n\n b "),
            (["x", "y"], "x\ny"),
        ],
    )
    def test_keeps_value_verbatim(self, value, expected):
        """A non-blank value is preserved exactly; a list joins with newlines.

        Args:
            value: The raw root-attribute value.
            expected: The verbatim seed string (or None when blank/absent).
        """
        assert history_as_text(value) == expected, f"history_as_text({value!r})"


class TestChainAccumulation:
    """The core accumulate / read / override behaviour of the mixin."""

    def test_fresh_chain_is_empty(self):
        """A freshly initialised host has an empty chain and writes no history."""
        host = _Host()
        assert host.cf_history == "", "fresh chain must be empty"
        assert host._history_to_write() is None, "empty chain writes no history key"

    def test_stamp_appends_timestamped_lines_in_order(self):
        """Each `_stamp_history` appends one `ISO-8601Z: action` line, newest last."""
        host = _Host()
        host._stamp_history("first")
        host._stamp_history("second")
        lines = host.cf_history.splitlines()
        assert len(lines) == 2, f"expected two lines, got {lines}"
        assert all(_STAMP_LINE.match(ln) for ln in lines), lines
        assert lines[0].endswith(": first"), lines
        assert lines[1].endswith(": second"), lines

    def test_seed_preserves_input_lines_below_new_ones(self):
        """A seeded chain keeps the seed first and appends new lines below it."""
        host = _Host(seed="2020-01-01T00:00:00Z: external step")
        host._stamp_history("reduce(dim='time')")
        lines = host.cf_history.splitlines()
        assert lines[0] == "2020-01-01T00:00:00Z: external step", lines
        assert lines[-1].endswith(": reduce(dim='time')"), lines

    def test_manual_override_wins_and_is_not_duplicated(self):
        """A set override is what `_history_to_write` returns, not the chain."""
        host = _Host()
        host._stamp_history("auto line")
        host._set_history_override("hand set value")
        assert host._history_to_write() == "hand set value", "override must win"
        host._set_history_override(None)
        assert host._history_to_write() == host.cf_history, (
            "cleared override falls back"
        )

    def test_stamp_initialises_a_missing_chain(self):
        """`_stamp_history` initialises the chain when a host never called `_init`."""
        host = CFHistoryMixin.__new__(CFHistoryMixin)
        host._stamp_history("x")
        assert host.cf_history.splitlines()[-1].endswith(": x"), host.cf_history

    def test_lazy_seed_hook_fires_once_before_first_read(self):
        """A host seeds from its backing exactly once, on first chain access."""
        host = _SeededHost("2019-01-01T00:00:00Z: upstream")
        assert host.cf_history.splitlines() == ["2019-01-01T00:00:00Z: upstream"]
        host._backing = "changed"
        assert host.cf_history.splitlines() == ["2019-01-01T00:00:00Z: upstream"], (
            "seed must not re-read the backing after the first access"
        )


class TestInheritCfHistory:
    """A result carries its parent's chain forward, seeding the parent first."""

    def test_inherit_copies_parent_chain_and_marks_seeded(self):
        """`_inherit_cf_history` copies the (seeded) parent chain and override."""
        parent = _SeededHost("2018-01-01T00:00:00Z: base")
        parent._set_history_override(None)
        child = _Host()
        child._inherit_cf_history(parent)
        assert child.cf_history.splitlines() == ["2018-01-01T00:00:00Z: base"], (
            "child must inherit the parent's seeded chain"
        )
        assert child._cf_history is not parent._cf_history, "must copy, not alias"
        assert child._cf_history_seeded is True, "inherited child is already seeded"


class TestStampsHistoryDecorator:
    """`stamps_history` records a line on the right object for each return shape."""

    def test_new_object_result_inherits_then_gains_the_line(self):
        """Returning a new host inherits the receiver's chain, then adds one line."""

        class Host(_Host):
            @stamps_history("align")
            def op(self):
                return _Host()

        receiver = Host()
        receiver._stamp_history("earlier")
        result = receiver.op()
        assert result is not receiver, "op returns a new object"
        lines = result.cf_history.splitlines()
        assert lines[0].endswith(": earlier"), lines
        assert lines[-1].endswith(": align"), lines
        assert receiver.cf_history.splitlines() == [
            ln for ln in receiver.cf_history.splitlines()
        ], "receiver keeps only its own line"
        assert len(receiver.cf_history.splitlines()) == 1, "receiver not double-stamped"

    def test_in_place_none_result_stamps_the_receiver(self):
        """An in-place op (returns None) records the line on the receiver."""

        class Host(_Host):
            @stamps_history()
            def mutate(self):
                return None

        host = Host()
        host.mutate()
        assert host.cf_history.splitlines()[-1].endswith(": mutate"), host.cf_history

    def test_list_result_stamps_each_mixin_element(self):
        """A list result stamps every `CFHistoryMixin` element, inheriting the chain."""

        class Host(_Host):
            @stamps_history("fanout")
            def split(self):
                return [_Host(), _Host()]

        host = Host()
        host._stamp_history("seed")
        results = host.split()
        for item in results:
            lines = item.cf_history.splitlines()
            assert lines[0].endswith(": seed"), lines
            assert lines[-1].endswith(": fanout"), lines

    def test_list_result_with_no_mixin_elements_stamps_the_receiver(self):
        """A list result holding no `CFHistoryMixin` elements records on the receiver."""

        class Host(_Host):
            @stamps_history("bare")
            def rows(self):
                return [1, 2, 3]

        host = Host()
        host.rows()
        assert host.cf_history.splitlines()[-1].endswith(": bare"), host.cf_history

    def test_callable_label_builds_the_action_from_the_call(self):
        """A callable label receives `(self, args, kwargs)` to build the action."""

        class Host(_Host):
            @stamps_history(lambda self, a, k: f"scale(by={k.get('by')})")
            def scale(self, *, by):
                return _Host()

        result = Host().scale(by=3)
        assert result.cf_history.splitlines()[-1].endswith(": scale(by=3)")

    def test_opaque_result_records_on_the_receiver(self):
        """A non-mixin, non-list result (e.g. a deferred handle) stamps the receiver."""

        class Host(_Host):
            @stamps_history("deferred")
            def defer(self):
                return object()

        host = Host()
        host.defer()
        assert host.cf_history.splitlines()[-1].endswith(": deferred"), host.cf_history
