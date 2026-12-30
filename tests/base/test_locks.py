"""Tests for :mod:`pyramids.base._locks`.

locking primitives:

* :class:`SerializableLock` — pickleable, UUID-keyed, same-process lock
  sharing via `WeakValueDictionary`.
* :class:`DummyLock` — no-op lock used when `lock=False`.
* :func:`default_lock` — returns the right lock type for the current
  execution context (SerializableLock in single-process; dask
  distributed Lock when a client is running).
"""

from __future__ import annotations

import builtins
import contextlib
import pickle
import sys
import threading
import weakref
from types import ModuleType, SimpleNamespace

import pytest

from pyramids.base import _locks
from pyramids.base._locks import DummyLock, SerializableLock, default_lock

pytestmark = pytest.mark.core


class TestSerializableLock:
    """Pickleable lock that shares underlying threading.Lock across pickle."""

    def test_acquire_release(self):
        lk = SerializableLock()
        assert not lk.locked()
        lk.acquire()
        assert lk.locked()
        lk.release()
        assert not lk.locked()

    def test_context_manager(self):
        lk = SerializableLock()
        with lk:
            assert lk.locked()
        assert not lk.locked()

    def test_pickle_shares_underlying_lock(self):
        lk1 = SerializableLock()
        lk2 = pickle.loads(pickle.dumps(lk1))
        assert lk1.lock is lk2.lock

    def test_different_instances_have_different_locks(self):
        lk1 = SerializableLock()
        lk2 = SerializableLock()
        assert lk1.lock is not lk2.lock

    def test_token_stable_across_pickle(self):
        lk1 = SerializableLock()
        lk2 = pickle.loads(pickle.dumps(lk1))
        assert lk1.token == lk2.token

    def test_explicit_token_reuses_lock(self):
        lk1 = SerializableLock()
        lk2 = SerializableLock(token=lk1.token)
        assert lk1.lock is lk2.lock

    def test_non_blocking_acquire(self):
        lk = SerializableLock()
        lk.acquire()
        try:
            # Non-blocking second acquire from same thread should not
            # succeed (threading.Lock is not reentrant).
            acquired = lk.acquire(blocking=False)
            assert acquired is False
        finally:
            lk.release()


class TestDummyLock:
    """No-op lock; acquire never blocks, release is a no-op."""

    def test_acquire_always_true(self):
        lk = DummyLock()
        assert lk.acquire() is True
        assert lk.acquire(blocking=False) is True

    def test_release_no_op(self):
        DummyLock().release()

    def test_context_manager(self):
        with DummyLock() as lk:
            assert isinstance(lk, DummyLock)

    def test_locked_is_always_false(self):
        lk = DummyLock()
        lk.acquire()
        assert lk.locked() is False


class TestDefaultLock:
    """`default_lock` returns SerializableLock in single-process context."""

    def test_returns_serializable_lock_without_dask_client(self):
        lk = default_lock()
        assert isinstance(lk, SerializableLock)

    def test_returned_lock_is_usable(self):
        lk = default_lock()
        with lk:
            assert lk.locked()
        assert not lk.locked()

    @pytest.fixture
    def distributed(self, monkeypatch):
        """Stand in for `distributed`, with a client that is running."""
        module = ModuleType("distributed")
        module.get_client = object
        module.Lock = lambda name: SimpleNamespace(name=name)
        monkeypatch.setitem(sys.modules, "distributed", module)
        return module

    def test_returns_a_distributed_lock_with_a_client(self, distributed):
        """A running client gets a cluster-wide lock, which the token names."""
        assert default_lock("path/a").name == "pyramids-path/a"

    def test_returns_serializable_lock_when_no_client_runs(
        self, distributed, monkeypatch
    ):
        """`get_client` raises `ValueError` when `distributed` is loaded and no client runs."""

        def no_client():
            raise ValueError("no global client found")

        monkeypatch.setattr(distributed, "get_client", no_client)
        assert isinstance(default_lock("path/a"), SerializableLock)

    @pytest.mark.parametrize("is_installed", [True, False])
    def test_it_imports_nothing_to_look_for_a_client(self, monkeypatch, is_installed):
        """A client that runs has loaded `distributed`, so without it there is none to find.

        Args:
            monkeypatch: Unloads the package, and refuses every import.
            is_installed: Whether the package could be imported.

        Test scenario:
            Both answers are the lock of a single process. An import would take half a second
            on the first lock where dask is installed, and need its marker on every test that
            takes a lock.
        """
        monkeypatch.delitem(sys.modules, "distributed", raising=False)
        if not is_installed:
            monkeypatch.setitem(sys.modules, "distributed", None)

        def refuse(name, *args, **kwargs):
            raise AssertionError(f"imported {name}")

        with monkeypatch.context() as patch:
            patch.setattr(builtins, "__import__", refuse)
            lock = default_lock("path/a")

        assert isinstance(lock, SerializableLock)

    def test_a_package_that_is_still_loading_has_no_client(self, monkeypatch):
        """Another thread may be importing `distributed`, which has no `get_client` until then."""
        monkeypatch.setitem(sys.modules, "distributed", ModuleType("distributed"))
        assert isinstance(default_lock("path/a"), SerializableLock)


class _PausingDict(dict):
    """Holds each store until a second thread stores too, or half a second has passed."""

    def __init__(self):
        super().__init__()
        self.barrier = threading.Barrier(2)
        self.stores = 0

    def __setitem__(self, key, value):
        self.stores += 1
        with contextlib.suppress(threading.BrokenBarrierError):
            self.barrier.wait(timeout=0.5)
        super().__setitem__(key, value)


class _CollectingRegistry(weakref.WeakValueDictionary):
    """Asks for another lock during the lookup of `"outer"`, as a finalizer can."""

    answered = False

    def get(self, key, default=None):
        if key == "outer":
            SerializableLock("from a finalizer")
            self.answered = True
        return super().get(key, default)


class TestCrossThread:
    """SerializableLock genuinely protects across threads."""

    def test_lock_protects_concurrent_access(self):
        lk = SerializableLock()
        counter = {"n": 0}

        def worker():
            for _ in range(200):
                with lk:
                    counter["n"] += 1

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert counter["n"] == 800

    @pytest.mark.parametrize(
        "make",
        [
            lambda: default_lock("data/a.nc"),
            lambda payload=pickle.dumps(SerializableLock("data/a.nc")): pickle.loads(
                payload
            ),
        ],
        ids=["default_lock", "unpickling"],
    )
    def test_first_use_of_a_token_by_two_threads_gives_one_mutex(
        self, make, monkeypatch
    ):
        """Neither thread stores a mutex between the lookup and the store of the other (#2106)."""
        registry = weakref.WeakValueDictionary()
        # The dict that a weak dictionary keeps its references in, however they are stored.
        registry.data = _PausingDict()
        monkeypatch.setattr(_locks, "_LOCKS", registry)
        made = []
        threads = [threading.Thread(target=lambda: made.append(make())) for _ in "ab"]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        first, second = made
        assert first.lock is second.lock
        assert registry.data.stores == 1

    def test_a_finalizer_can_ask_for_a_lock_during_a_first_use(self, monkeypatch):
        """It runs on the thread that holds the guard, so the guard has to let it in."""
        registry = _CollectingRegistry()
        monkeypatch.setattr(_locks, "_LOCKS", registry)
        # A guard of its own, so that a thread stuck here does not block the other tests.
        guard = type(_locks._LOCKS_GUARD)()
        monkeypatch.setattr(_locks, "_LOCKS_GUARD", guard)
        thread = threading.Thread(target=SerializableLock, args=("outer",), daemon=True)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert registry.answered
