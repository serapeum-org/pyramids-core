"""Tests for the optional GPU compute-backend seam (issue #1767).

The seam is CUDA-free scaffolding: core offloads focal kernels through it when a ``pyramids-cuda``
plugin is installed, and falls back to NumPy when one is not. These tests exercise the resolver,
entry-point discovery, the :class:`GpuBackend` protocol check, the api-version handshake, and the
collision rule directly with in-memory fakes — no GPU, no cupy, so they run on every CI runner.

The contract that sets this seam apart from the lazy one is pinned here: :func:`require_gpu_backend`
and :func:`require_gpu_method` **return ``None`` rather than raising** when no usable backend is
present, because GPU offload is opportunistic and the NumPy path is always available.
"""

from __future__ import annotations

import pytest

from pyramids.base import _gpu_backend as gb


class _FakeEP:
    """A stand-in for `importlib.metadata.EntryPoint` with a controllable `load()`."""

    def __init__(self, name, value, target):
        self.name = name
        self.value = value
        self._target = target

    def load(self):
        if isinstance(self._target, Exception):
            raise self._target
        return self._target


def _make_backend(
    api_version: int = gb.GPU_BACKEND_API_VERSION, *, with_focal: bool = True
):
    """Build a minimal object that structurally satisfies the GpuBackend protocol."""

    class _Backend:
        pass

    backend = _Backend()
    backend.api_version = api_version
    backend.is_available = lambda: True
    if with_focal:
        backend.focal_gpu = lambda arr, op, radius: ("gpu", op, radius)
    return backend


@pytest.fixture(autouse=True)
def _reset_cache():
    """Each test starts and ends with a cleared discovery cache."""
    gb.clear_gpu_backend_cache()
    yield
    gb.clear_gpu_backend_cache()


class TestProtocolAndConstants:
    def test_group_and_version_constants(self):
        assert gb.GPU_BACKEND_GROUP == "pyramids.gpu_backend"
        assert gb.GPU_BACKEND_API_VERSION == 1

    def test_conforming_object_is_a_gpu_backend(self):
        assert isinstance(_make_backend(), gb.GpuBackend)

    def test_object_missing_is_available_is_not_a_gpu_backend(self):
        class _NoAvail:
            api_version = gb.GPU_BACKEND_API_VERSION

        assert not isinstance(_NoAvail(), gb.GpuBackend)

    def test_focal_gpu_is_not_a_protocol_member(self):
        # The GPU ops are duck-typed, deliberately out of the structural check, so a backend without
        # focal_gpu still conforms (and is caught later, by require_gpu_method, with a fallback).
        assert isinstance(_make_backend(with_focal=False), gb.GpuBackend)
        assert "focal_gpu" not in gb.protocol_members(gb.GpuBackend)


class TestDiscovery:
    def test_bare_install_registers_nothing(self, monkeypatch):
        monkeypatch.setattr(gb, "entry_points", lambda group=None: [])
        assert gb.gpu_backends() == {}

    def test_conforming_entry_point_is_registered(self, monkeypatch):
        backend = _make_backend()
        monkeypatch.setattr(
            gb, "entry_points", lambda group=None: [_FakeEP("cuda", "m:b", backend)]
        )
        assert gb.gpu_backends() == {"cuda": backend}

    def test_factory_entry_point_is_called(self, monkeypatch):
        backend = _make_backend()
        monkeypatch.setattr(
            gb,
            "entry_points",
            lambda group=None: [_FakeEP("cuda", "m:f", lambda: backend)],
        )
        assert gb.gpu_backends()["cuda"] is backend

    def test_class_entry_point_is_instantiated(self, monkeypatch):
        class _Backend:
            api_version = gb.GPU_BACKEND_API_VERSION

            def is_available(self):
                return True

        monkeypatch.setattr(
            gb, "entry_points", lambda group=None: [_FakeEP("cuda", "m:C", _Backend)]
        )
        resolved = gb.gpu_backends()["cuda"]
        assert isinstance(resolved, _Backend)

    def test_non_conforming_entry_point_is_skipped_with_warning(self, monkeypatch):
        monkeypatch.setattr(
            gb, "entry_points", lambda group=None: [_FakeEP("bad", "m:x", object())]
        )
        with pytest.warns(
            RuntimeWarning, match="does not implement the GpuBackend protocol"
        ):
            assert gb.gpu_backends() == {}

    def test_raising_entry_point_is_skipped_with_warning(self, monkeypatch):
        ep = _FakeEP("boom", "m:e", RuntimeError("nope"))
        monkeypatch.setattr(gb, "entry_points", lambda group=None: [ep])
        with pytest.warns(RuntimeWarning, match="could not be loaded"):
            assert gb.gpu_backends() == {}

    def test_duplicate_name_keeps_first(self, monkeypatch):
        first, second = _make_backend(), _make_backend()
        monkeypatch.setattr(
            gb,
            "entry_points",
            lambda group=None: [
                _FakeEP("cuda", "m:1", first),
                _FakeEP("cuda", "m:2", second),
            ],
        )
        with pytest.warns(RuntimeWarning, match="registered twice"):
            resolved = gb.gpu_backends()
        assert resolved["cuda"] is first

    def test_reentrant_discovery_sees_partial_map(self, monkeypatch):
        partial = {"cuda": _make_backend()}
        monkeypatch.setattr(gb._IN_PROGRESS, "resolved", partial, raising=False)
        assert gb.gpu_backends() == partial


class TestRequireGpuBackend:
    def test_registered_backend_is_returned(self, monkeypatch):
        backend = _make_backend()
        monkeypatch.setattr(
            gb, "entry_points", lambda group=None: [_FakeEP("cuda", "m:b", backend)]
        )
        assert gb.require_gpu_backend() is backend

    def test_nothing_registered_and_no_plugin_is_none(self, monkeypatch):
        monkeypatch.setattr(gb, "entry_points", lambda group=None: [])
        monkeypatch.setattr(gb, "extra_missing", lambda name: True)
        assert gb.require_gpu_backend() is None

    def test_multiple_backends_warn_and_first_wins(self, monkeypatch):
        first, second = _make_backend(), _make_backend()
        monkeypatch.setattr(
            gb,
            "entry_points",
            lambda group=None: [
                _FakeEP("a", "m:1", first),
                _FakeEP("b", "m:2", second),
            ],
        )
        with pytest.warns(RuntimeWarning, match="Multiple GPU backends"):
            assert gb.require_gpu_backend() is first

    def test_too_old_api_version_is_rejected_as_none(self, monkeypatch):
        monkeypatch.setattr(
            gb,
            "entry_points",
            lambda group=None: [_FakeEP("cuda", "m:b", _make_backend(api_version=0))],
        )
        with pytest.warns(RuntimeWarning, match="api_version"):
            assert gb.require_gpu_backend() is None

    @pytest.mark.parametrize("bad", [None, "1", True, 1.0])
    def test_non_integer_api_version_is_rejected_as_none(self, monkeypatch, bad):
        monkeypatch.setattr(
            gb,
            "entry_points",
            lambda group=None: [_FakeEP("cuda", "m:b", _make_backend(api_version=bad))],
        )
        with pytest.warns(RuntimeWarning):
            assert gb.require_gpu_backend() is None

    def test_fallback_import_when_nothing_registered(self, monkeypatch):
        backend = _make_backend()
        module = type("mod", (), {"get_gpu_backend": staticmethod(lambda: backend)})
        monkeypatch.setattr(gb, "entry_points", lambda group=None: [])
        monkeypatch.setattr(gb, "extra_missing", lambda name: False)
        monkeypatch.setattr(gb, "import_module", lambda name: module)
        assert gb.require_gpu_backend() is backend

    def test_fallback_too_old_is_none_with_warning(self, monkeypatch):
        module = type("mod", (), {})  # no get_gpu_backend
        monkeypatch.setattr(gb, "entry_points", lambda group=None: [])
        monkeypatch.setattr(gb, "extra_missing", lambda name: False)
        monkeypatch.setattr(gb, "import_module", lambda name: module)
        with pytest.warns(RuntimeWarning, match="too old"):
            assert gb.require_gpu_backend() is None

    def test_fallback_non_conforming_is_none_with_warning(self, monkeypatch):
        module = type("mod", (), {"get_gpu_backend": staticmethod(lambda: object())})
        monkeypatch.setattr(gb, "entry_points", lambda group=None: [])
        monkeypatch.setattr(gb, "extra_missing", lambda name: False)
        monkeypatch.setattr(gb, "import_module", lambda name: module)
        with pytest.warns(RuntimeWarning, match="does not implement the GpuBackend"):
            assert gb.require_gpu_backend() is None

    def test_fallback_raising_import_is_none_not_an_error(self, monkeypatch):
        def _boom(name):
            raise RuntimeError("cuda init failed: no device")

        monkeypatch.setattr(gb, "entry_points", lambda group=None: [])
        monkeypatch.setattr(gb, "extra_missing", lambda name: False)
        monkeypatch.setattr(gb, "import_module", _boom)
        with pytest.warns(RuntimeWarning, match="could not be loaded"):
            assert gb.require_gpu_backend() is None

    def test_fallback_raising_factory_is_none_not_an_error(self, monkeypatch):
        def _raises():
            raise RuntimeError("cuda init failed: no device")

        module = type("mod", (), {"get_gpu_backend": staticmethod(_raises)})
        monkeypatch.setattr(gb, "entry_points", lambda group=None: [])
        monkeypatch.setattr(gb, "extra_missing", lambda name: False)
        monkeypatch.setattr(gb, "import_module", lambda name: module)
        with pytest.warns(RuntimeWarning, match="could not be loaded"):
            assert gb.require_gpu_backend() is None

    def test_unavailable_backend_resolves_to_none(self, monkeypatch):
        backend = _make_backend()
        backend.is_available = lambda: False
        monkeypatch.setattr(
            gb, "entry_points", lambda group=None: [_FakeEP("cuda", "m:b", backend)]
        )
        assert gb.require_gpu_backend() is None

    def test_raising_is_available_resolves_to_none_with_warning(self, monkeypatch):
        def _raise():
            raise RuntimeError("driver query failed")

        backend = _make_backend()
        backend.is_available = _raise
        monkeypatch.setattr(
            gb, "entry_points", lambda group=None: [_FakeEP("cuda", "m:b", backend)]
        )
        with pytest.warns(RuntimeWarning, match="is_available"):
            assert gb.require_gpu_backend() is None


class TestRequireGpuMethod:
    def test_present_method_is_returned(self, monkeypatch):
        backend = _make_backend()
        monkeypatch.setattr(
            gb, "entry_points", lambda group=None: [_FakeEP("cuda", "m:b", backend)]
        )
        method = gb.require_gpu_method("focal_gpu", "focal box_mean")
        assert method("arr", "box_mean", 1) == ("gpu", "box_mean", 1)

    def test_no_backend_is_none_silently(self, monkeypatch):
        monkeypatch.setattr(gb, "entry_points", lambda group=None: [])
        monkeypatch.setattr(gb, "extra_missing", lambda name: True)
        assert gb.require_gpu_method("focal_gpu", "focal box_mean") is None

    def test_backend_missing_op_is_none_with_warning(self, monkeypatch):
        backend = _make_backend(with_focal=False)
        monkeypatch.setattr(
            gb, "entry_points", lambda group=None: [_FakeEP("cuda", "m:b", backend)]
        )
        with pytest.warns(RuntimeWarning, match="does not provide 'focal_gpu'"):
            assert gb.require_gpu_method("focal_gpu", "focal box_mean") is None
