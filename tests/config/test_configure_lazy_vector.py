"""Tests for :func:`pyramids.configure_lazy_vector` and its partition-size knob.

The knob is set through the compute-backend seam: core calls the backend's additive,
duck-typed ``set_lazy_vector_partition_bytes`` rather than importing a private
pyramids-lazy module by path (issue #1786). These tests drive both branches with a stub
backend injected into the seam's cache, so they need no plugin installed.
"""

from __future__ import annotations

import ast
import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import pyramids.base._compute_backend as _cb
from pyramids import configure_lazy_vector
from pyramids.base._configure import _set_lazy_backend_partition_bytes
from pyramids.base._errors import OptionalPackageDoesNotExist

pytestmark = pytest.mark.core


class _RecordingBackend:
    """A backend exposing the partition setter and recording what core passed."""

    api_version = _cb.COMPUTE_BACKEND_API_VERSION

    def __init__(self) -> None:
        self.calls: list[int] = []

    def set_lazy_vector_partition_bytes(self, value: int) -> None:
        """Record the value core handed over."""
        self.calls.append(value)


class _BackendWithoutTheSetter:
    """A backend predating the capability: current api_version, no setter attribute."""

    api_version = _cb.COMPUTE_BACKEND_API_VERSION


@pytest.fixture
def recording_backend(monkeypatch):
    """Install a backend that records `set_lazy_vector_partition_bytes` calls."""
    backend = _RecordingBackend()
    monkeypatch.setattr(_cb, "_CACHE", {"lazy": backend})
    yield backend
    _cb.clear_compute_backend_cache()


@pytest.fixture
def backend_without_setter(monkeypatch):
    """Install a backend that lacks the capability entirely."""
    backend = _BackendWithoutTheSetter()
    monkeypatch.setattr(_cb, "_CACHE", {"lazy": backend})
    yield backend
    _cb.clear_compute_backend_cache()


@pytest.fixture
def no_backend(monkeypatch):
    """Force the seam to find no backend at all."""
    monkeypatch.setattr(_cb, "extra_missing", lambda name: True)
    _cb.clear_compute_backend_cache()
    monkeypatch.setattr(_cb, "_discover", dict)
    _cb.clear_compute_backend_cache()
    yield
    _cb.clear_compute_backend_cache()


class TestSetLazyBackendPartitionBytes:
    """`_set_lazy_backend_partition_bytes` resolves the knob through the backend."""

    def test_a_backend_with_the_setter_applies_the_value(self, recording_backend):
        """The value reaches the backend's setter and the call reports success."""
        assert _set_lazy_backend_partition_bytes(64 * 1024 * 1024) is True
        assert recording_backend.calls == [67108864], recording_backend.calls

    def test_the_value_is_coerced_to_int(self, recording_backend):
        """A non-int size is coerced before it reaches the backend."""
        _set_lazy_backend_partition_bytes(1024.0)
        assert recording_backend.calls == [1024], recording_backend.calls
        assert isinstance(recording_backend.calls[0], int)

    def test_a_backend_without_the_setter_reports_not_applied(
        self, backend_without_setter
    ):
        """A backend too old to carry the capability yields False and does not raise."""
        assert _set_lazy_backend_partition_bytes(4096) is False

    def test_no_backend_installed_reports_not_applied(self, no_backend):
        """With no backend at all the call yields False and does not raise."""
        assert _set_lazy_backend_partition_bytes(4096) is False


class TestABareBackendInstallDoesNotRaise:
    """A backend whose setter needs an absent extra must degrade, not raise (review H2)."""

    def test_a_setter_that_raises_an_import_error_reports_not_applied(
        self, monkeypatch
    ):
        """The capability exists but its body needs `[parquet]`; that must yield False.

        Test scenario:
            `getattr` finds the method on any plugin build, extras or not -- the method is a
            plain attribute. Its upstream body imports the lazy vector subpackage, which at
            module scope requires `dask-geopandas`, so on a bare `pip install pyramids-lazy`
            it raises an `ImportError` subclass. `configure_lazy_vector` is public API, and the
            same call runs inside the dask worker plugin's `setup`, so an uncaught raise there
            fails worker startup. It must come back as "not applied" instead.
        """

        class _BareInstallBackend:
            api_version = _cb.COMPUTE_BACKEND_API_VERSION

            def set_lazy_vector_partition_bytes(self, value: int) -> None:
                """Raise the way the real body does when `[parquet]` is absent."""
                raise ModuleNotFoundError(
                    "dask-geopandas is required; install pyramids-lazy[parquet]"
                )

        monkeypatch.setattr(_cb, "_CACHE", {"lazy": _BareInstallBackend()})
        try:
            assert _set_lazy_backend_partition_bytes(4096) is False
            assert configure_lazy_vector(target_bytes_per_partition=4096) == {}
        finally:
            _cb.clear_compute_backend_cache()


@pytest.mark.core_only  # reaches the dask gate on purpose, with a stand-in
class TestTheSchedulerNeedsDask:
    """`scheduler=` and `client=` reach dask, which is optional."""

    def test_the_scheduler_is_set_here_and_on_the_workers(self, stub_dask):
        """The scheduler goes to `dask.config`, and to the plugin that a client gets.

        Test scenario:
            The settings are cleared before the plugin starts, so what it sets is its own.
        """
        client = MagicMock()
        applied = configure_lazy_vector(scheduler="threads", client=client)
        assert applied == {"scheduler": "threads"}
        assert stub_dask == {"scheduler": "threads"}

        stub_dask.clear()
        ((plugin,), options) = client.register_plugin.call_args
        plugin.setup(worker=None)
        assert options == {"name": "pyramids-configure-lazy-vector"}
        assert stub_dask == {"scheduler": "threads"}

    @pytest.mark.parametrize("option", [{"scheduler": "threads"}, {"client": object()}])
    def test_without_dask_the_install_hint_is_raised(self, monkeypatch, option):
        """A missing dask names the package to install, where it was a `ModuleNotFoundError`."""
        monkeypatch.setitem(sys.modules, "dask", None)
        monkeypatch.delitem(sys.modules, "dask.distributed", raising=False)
        with pytest.raises(
            OptionalPackageDoesNotExist, match="pip install pyramids-lazy"
        ):
            configure_lazy_vector(**option)


class TestConfigureLazyVectorAppliedDict:
    """What `configure_lazy_vector` reports as applied."""

    def test_applied_includes_the_knob_when_the_backend_has_it(self, recording_backend):
        """The knob is reported applied, with the coerced value."""
        applied = configure_lazy_vector(target_bytes_per_partition=64 * 1024 * 1024)
        assert applied.get("target_bytes_per_partition") == 67108864, applied
        assert recording_backend.calls == [67108864], recording_backend.calls

    def test_applied_omits_the_knob_when_the_backend_lacks_it(
        self, backend_without_setter
    ):
        """An unapplied setting is never reported as applied."""
        applied = configure_lazy_vector(target_bytes_per_partition=64 * 1024 * 1024)
        assert "target_bytes_per_partition" not in applied, applied

    def test_the_backend_is_untouched_when_the_knob_is_not_requested(
        self, recording_backend
    ):
        """Omitting `target_bytes_per_partition` never reaches the backend at all."""
        applied = configure_lazy_vector()
        assert applied == {}, applied
        assert recording_backend.calls == [], recording_backend.calls


class TestADroppedSettingIsDiscoverable:
    """A requested-but-unapplied knob must leave a trace (review R2-H1)."""

    def test_a_missing_capability_is_logged(self, backend_without_setter, caplog):
        """Dropping the knob warns, naming the capability and the remedy.

        Test scenario:
            No published pyramids-lazy carries the capability, so the knob silently stops
            applying for the whole installed base. The tutorial snippet discards the return
            value, so the absent dict key is no signal at all. A log line is the only thing
            that makes the no-op discoverable, mirroring how the zarr routing capability
            keeps its own misses visible.
        """
        with caplog.at_level(logging.WARNING, logger="pyramids.base._configure"):
            assert _set_lazy_backend_partition_bytes(4096) is False
        assert "set_lazy_vector_partition_bytes" in caplog.text, caplog.text
        assert "pyramids-lazy" in caplog.text, caplog.text

    def test_a_successful_apply_logs_no_warning(self, recording_backend, caplog):
        """The diagnostic fires only on the miss, not on every successful call."""
        with caplog.at_level(logging.WARNING, logger="pyramids.base._configure"):
            assert _set_lazy_backend_partition_bytes(4096) is True
        assert caplog.text == "", caplog.text


class TestNoPrivatePyramidsLazyImports:
    """Core must not import a private pyramids-lazy module anywhere (issue #1786, DoD 1)."""

    def test_no_source_module_imports_a_private_pyramids_lazy_path(self):
        """AST-scan `src/pyramids` for any import of a `pyramids_lazy._*` private module.

        Catches both `import pyramids_lazy._x` and `from pyramids_lazy import _x`, which a
        comment mentioning the old path would not trip -- the check is on imports, not prose.
        """
        package_root = Path(_cb.__file__).parents[1]
        offenders: list[str] = []
        for path in package_root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    offenders += [
                        f"{path.name}:{node.lineno} import {a.name}"
                        for a in node.names
                        if a.name.startswith("pyramids_lazy._")
                    ]
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if module.startswith("pyramids_lazy._"):
                        offenders.append(f"{path.name}:{node.lineno} from {module}")
                    elif module == "pyramids_lazy":
                        offenders += [
                            f"{path.name}:{node.lineno} from pyramids_lazy import {a.name}"
                            for a in node.names
                            if a.name.startswith("_")
                        ]
        assert not offenders, (
            f"private pyramids-lazy imports remain in core: {offenders}"
        )
