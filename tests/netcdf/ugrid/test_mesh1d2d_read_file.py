"""#1701: a read entry point that returns a :class:`Mesh1d2d` via driver dispatch.

pyramids' built-in UGRID reader builds a :class:`Mesh2d` whatever dimension a file declares,
so a coupled 1D2D model (two meshes + their ``link1d2d`` contacts) can only come from a
plugin driver. Before this there was no entry point carrying ``expected=Mesh1d2d`` through
``_read_through_driver``, so a driver could not hand one back. These exercise the dispatch
with a fake driver, exactly as ``test_network_read_file.py`` does for ``Mesh1d``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf.ugrid import _drivers
from pyramids.netcdf.ugrid._drivers import (
    MESH_DRIVER_API_VERSION,
    UnsupportedMeshFormatError,
)
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.mesh1d import Mesh1d
from pyramids.netcdf.ugrid.mesh1d2d import Mesh1d2d

pytestmark = pytest.mark.core


def _coupled() -> Mesh1d2d:
    """A 3-node chain coupled to a 2-face surface by two contacts."""
    chain = Mesh1d.from_arrays(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([[0, 1], [1, 2]]),
    )
    surface = Mesh2d(
        node_x=np.array([0.0, 1.0, 0.5, 1.5]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=Connectivity(
            data=np.array([[0, 1, 2], [1, 3, 2]]),
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )
    return Mesh1d2d(
        mesh1d=chain,
        mesh2d=surface,
        contact_1d_node=np.array([0, 2]),
        contact_2d_face=np.array([0, 1]),
    )


class _Coupled1d2dDriver:
    """A driver reading a coupled 1D2D model out of a ``.nc``, like a FM ``_net.nc``."""

    name = "fm1d2d"
    long_name = "D-Flow FM 1D2D (fake)"
    suffixes = (".nc",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh"})

    def __init__(self) -> None:
        """Start with empty call logs."""
        self.sniffed: list[str] = []
        self.read_calls: list[tuple[str, str | None]] = []

    def can_open(self, path: str) -> bool:
        """Claim any file offered, recording the path."""
        self.sniffed.append(path)
        return True

    def read(self, path: str, mesh_name: str | None = None, lazy: bool = True):
        """Return a fixed coupled 1D2D model, recording the call."""
        self.read_calls.append((path, mesh_name))
        return _coupled()


class _Mesh1dDriver:
    """A driver returning a bare :class:`Mesh1d` — the wrong type for this entry point."""

    name = "net1d"
    long_name = "1D network (fake)"
    suffixes = (".nc",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh"})

    def can_open(self, path: str) -> bool:
        """Claim any file offered."""
        return True

    def read(self, path: str, mesh_name: str | None = None, lazy: bool = True):
        """Return a 1D network, which is not a Mesh1d2d."""
        return Mesh1d.from_arrays(
            np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([[0, 1]])
        )


@pytest.fixture
def registered(monkeypatch):
    """Inject drivers straight into the registry cache; returns the first instance."""

    def _register(*drivers):
        monkeypatch.setattr(
            _drivers, "_CACHE", {driver.name: driver for driver in drivers}
        )
        return drivers[0] if len(drivers) == 1 else drivers

    return _register


@pytest.fixture
def netcdf_path(tmp_path):
    """An empty ``.nc`` file the fake driver claims."""
    target = tmp_path / "model_1d2d_net.nc"
    target.write_bytes(b"")
    return target


class TestMesh1d2dReadFile:
    """Tests for ``Mesh1d2d.read_file`` driver dispatch (#1701)."""

    def test_read_file_returns_the_driver_coupled_model(self, netcdf_path, registered):
        """``read_file(path)`` dispatches to a driver and returns its ``Mesh1d2d``.

        Test scenario:
            A ``.nc`` is claimed by a 1D2D driver; ``read_file`` must return the coupled model
            the driver built, with its two contacts intact.
        """
        driver = registered(_Coupled1d2dDriver())
        result = Mesh1d2d.read_file(netcdf_path)
        assert isinstance(result, Mesh1d2d), f"got {type(result).__name__}"
        assert result.n_contact == 2, result.n_contact
        assert driver.read_calls == [(str(netcdf_path), None)], driver.read_calls

    def test_mesh_name_is_forwarded(self, netcdf_path, registered):
        """A requested ``mesh_name`` reaches the driver's ``read``."""
        driver = registered(_Coupled1d2dDriver())
        Mesh1d2d.read_file(netcdf_path, mesh_name="1d2d")
        assert driver.read_calls == [(str(netcdf_path), "1d2d")], driver.read_calls

    def test_explicit_driver_bypasses_detection(self, netcdf_path, registered):
        """Naming the driver dispatches without sniffing — the documented opt-out."""
        driver = registered(_Coupled1d2dDriver())
        result = Mesh1d2d.read_file(netcdf_path, driver="fm1d2d")
        assert isinstance(result, Mesh1d2d)
        assert driver.sniffed == [], driver.sniffed

    def test_wrong_type_is_refused(self, netcdf_path, registered):
        """A driver returning a ``Mesh1d`` is refused, not handed back.

        Test scenario:
            The end-of-read type check must reject a non-``Mesh1d2d`` and name the mismatch.
        """
        registered(_Mesh1dDriver())
        with pytest.raises(UnsupportedMeshFormatError, match="not a Mesh1d2d"):
            Mesh1d2d.read_file(netcdf_path)

    def test_no_driver_installed_is_reported(self, netcdf_path, monkeypatch):
        """With no installed driver, the read reports an unsupported format."""
        monkeypatch.setattr(_drivers, "_CACHE", {})
        with pytest.raises(UnsupportedMeshFormatError):
            Mesh1d2d.read_file(netcdf_path)

    def test_missing_file_is_a_missing_file(self, tmp_path, registered):
        """Existence is checked before any driver is consulted."""
        registered(_Coupled1d2dDriver())
        with pytest.raises(FileNotFoundError):
            Mesh1d2d.read_file(tmp_path / "absent_net.nc")
