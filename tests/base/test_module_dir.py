"""`dir()` of a module that forwards names lists its own members too."""

from __future__ import annotations

import importlib

import pytest

pytestmark = pytest.mark.core


@pytest.mark.parametrize(
    "module_name, forwarded",
    [
        ("pyramids", {"read_resource", "reshape_as_image", "MemoryFile"}),
        ("pyramids.io", {"load_resource", "sniff_format"}),
        ("pyramids.feature", {"LazyFeatureCollection"}),
        ("pyramids.netcdf", {"LazyNetCDF", "UgridDataset", "Container"}),
        ("pyramids.plot", {"ColorBar", "Basemap"}),
    ],
)
def test_dir_lists_own_members_and_forwarded_names(module_name, forwarded):
    module = importlib.import_module(module_name)
    assert set(vars(module)) | set(module.__all__) | forwarded <= set(dir(module))
