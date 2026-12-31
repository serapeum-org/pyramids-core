"""Fixtures for the pyramids.configure tests.

``pyramids.configure`` / ``configure_lazy_vector`` set process-wide GDAL config
options via :func:`gdal.SetConfigOption` (e.g. ``GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR``,
which stops GDAL from discovering sidecar files like ``.ovr`` / ``.msk`` / ``.aux.xml``).
Left in place, those settings leak into every suite collected after ``tests/config/`` and
silently break sidecar-dependent tests (overviews, mask bands, attribute tables). The autouse
fixture below snapshots the whole GDAL config before each config test and restores it after,
so the tests stay isolated regardless of collection order or which keys they set.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
from osgeo import gdal


@pytest.fixture(autouse=True)
def _restore_gdal_config():
    """Snapshot and restore all GDAL config options around each config test."""
    before = gdal.GetConfigOptions()
    yield
    after = gdal.GetConfigOptions()
    for key in after:
        if key not in before:
            gdal.SetConfigOption(key, None)
    for key, value in before.items():
        if after.get(key) != value:
            gdal.SetConfigOption(key, value)


@pytest.fixture
def stub_dask(monkeypatch):
    """Stand in for dask, and return the settings that were given to `dask.config.set`."""
    settings: dict = {}
    dask = ModuleType("dask")
    dask.config = SimpleNamespace(set=settings.update)
    distributed = ModuleType("dask.distributed")
    distributed.WorkerPlugin = type("WorkerPlugin", (), {})
    monkeypatch.setitem(sys.modules, "dask", dask)
    monkeypatch.setitem(sys.modules, "dask.distributed", distributed)
    return settings
