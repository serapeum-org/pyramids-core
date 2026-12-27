"""A renamed module attribute still resolves, and its warning is useful."""

from __future__ import annotations

import importlib
import os
import re
import warnings

import pytest

pytestmark = pytest.mark.core

_UGRID = "pyramids.netcdf.ugrid"

# (module, old name, module holding the new one, new name)
_RENAMED = [
    (
        "pyramids.netcdf.dimensions",
        "DimMetaData",
        "pyramids.netcdf.dimensions",
        "ClassicDimensionInfo",
    ),
    (
        "pyramids.netcdf.dimensions",
        "MetaData",
        "pyramids.netcdf.dimensions",
        "ClassicDimMetadata",
    ),
    ("pyramids.netcdf", "UgridDataset", _UGRID, "MeshDataset"),
    ("pyramids.netcdf", "Container", "pyramids.netcdf", "NetCDF"),
    (_UGRID, "Network1d", _UGRID, "Mesh1d"),
    (_UGRID, "UgridDataset", _UGRID, "MeshDataset"),
    (_UGRID, "UgridMetadata", f"{_UGRID}.models", "MeshMetadata"),
    (f"{_UGRID}.dataset", "UgridDataset", _UGRID, "MeshDataset"),
    (f"{_UGRID}.dataset", "UgridMetadata", f"{_UGRID}.models", "MeshMetadata"),
    (f"{_UGRID}.models", "UgridMetadata", f"{_UGRID}.models", "MeshMetadata"),
    (f"{_UGRID}.network", "Network1d", f"{_UGRID}.mesh1d", "Mesh1d"),
]


def _is_this_file(filename: str) -> bool:
    """Whether a warning was attributed to this test module."""
    return os.path.normcase(os.path.abspath(filename)) == os.path.normcase(
        os.path.abspath(__file__)
    )


class TestRenamedAttributes:
    """Every old name still resolves, and its warning says what to do and by when."""

    @pytest.mark.parametrize("module_name, old, new_module, new", _RENAMED)
    def test_an_old_name_resolves_and_warns(self, module_name, old, new_module, new):
        module = importlib.import_module(module_name)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved = getattr(module, old)
        assert resolved is getattr(importlib.import_module(new_module), new)
        (warning,) = caught
        assert warning.category is DeprecationWarning
        message = str(warning.message)
        assert f"{module_name}.{old} is renamed to" in message
        assert new in message
        assert "will be removed in 0.100.0" in message
        assert _is_this_file(warning.filename), warning.filename

    @pytest.mark.parametrize("module_name", sorted({entry[0] for entry in _RENAMED}))
    def test_an_unknown_name_is_still_an_error(self, module_name):
        """`hasattr` and `from module import name` both rely on the `AttributeError`."""
        module = importlib.import_module(module_name)
        message = f"module '{module_name}' has no attribute 'NoSuchName'"
        with pytest.raises(AttributeError, match=re.escape(message)):
            _ = module.NoSuchName

    def test_the_old_network_submodule_still_serves_its_old_class(self, monkeypatch):
        """Resolving to `mesh1d` instead would lose `ugrid.network.Network1d`."""
        ugrid = importlib.import_module(_UGRID)
        monkeypatch.delitem(vars(ugrid), "network", raising=False)
        with pytest.warns(DeprecationWarning, match="network is renamed"):
            network = ugrid.network
        with pytest.warns(DeprecationWarning, match="Network1d is renamed"):
            assert network.Network1d is ugrid.Mesh1d

    def test_the_old_network_submodule_blames_the_line_that_used_it(self, monkeypatch):
        ugrid = importlib.import_module(_UGRID)
        monkeypatch.delitem(vars(ugrid), "network", raising=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = ugrid.network
        (warning,) = caught
        assert "will be removed in 0.100.0" in str(warning.message)
        assert _is_this_file(warning.filename), warning.filename

    def test_a_use_inside_pyramids_still_fails_the_suite(self):
        """The filter that catches pyramids using its own old names matches on the blamed module."""
        dimensions = importlib.import_module("pyramids.netcdf.dimensions")
        namespace = {"__name__": "pyramids.some_module", "dimensions": dimensions}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.filterwarnings(
                "error", category=DeprecationWarning, module=r"pyramids\..*"
            )
            with pytest.raises(DeprecationWarning, match="ClassicDimMetadata"):
                exec("dimensions.MetaData", namespace)  # noqa: S102 - a fixed string
