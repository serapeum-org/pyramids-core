"""Without xarray, the install hint names the call that needed it."""

from __future__ import annotations

import sys

import pytest

from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.netcdf import NetCDFBase
from pyramids.netcdf.ugrid import interop_xarray

pytestmark = [pytest.mark.core, pytest.mark.core_only]


class TestXarrayHint:
    """Without xarray, the message names the call that needed it."""

    @pytest.fixture(autouse=True)
    def _without_xarray(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "xarray", None)
        # `from_zarr` checks for zarr first, and this environment may not have it.
        monkeypatch.setattr(
            interop_xarray, "require_optional", lambda *args, **kwargs: None
        )

    @pytest.mark.parametrize(
        "call, member",
        [
            (lambda: NetCDFBase.from_xarray(object()), "from_xarray"),
            (
                lambda: interop_xarray.to_xarray(None, {}),
                "MeshDataset.interop.to_xarray",
            ),
            (lambda: interop_xarray.from_xarray(None), "MeshDataset.from_xarray"),
            (
                lambda: interop_xarray.open_zarr_dataset("store.zarr"),
                "MeshDataset.from_zarr",
            ),
        ],
    )
    def test_the_message_names_the_member(self, call, member):
        with pytest.raises(OptionalPackageDoesNotExist) as raised:
            call()
        assert f"xarray is required for {member}()" in str(raised.value)
        assert "pip install xarray" in str(raised.value)
        assert "conda install -c conda-forge xarray" in str(raised.value)
