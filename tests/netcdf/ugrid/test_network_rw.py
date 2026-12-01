"""#1702: read/write entry points for a standalone :class:`Network` (1D branch layer).

Since #1657 a ``Network`` exists (branches + polyline geometry + ``edge_length``) but a driver
could neither return one from a file (``_read_through_driver``'s type gate only admitted
``Mesh1d`` / ``MeshDataset``) nor write one. These cover:

* ``Network.read_file`` — driver dispatch carrying ``expected=Network``, exercised with a fake
  driver exactly as ``Mesh1d`` / ``Mesh1d2d`` are;
* ``Network.to_file`` — serialising the branch layer (flat branch geometry, per-branch vertex
  counts, branch ids, optional edge lengths, CRS) to UGRID NetCDF. The built-in reader builds
  a ``Mesh2d``, so the written structure is asserted through GDAL's multidimensional API.
"""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf.ugrid import _drivers
from pyramids.netcdf.ugrid._drivers import (
    MESH_DRIVER_API_VERSION,
    UnsupportedMeshFormatError,
)
from pyramids.netcdf.ugrid.branches import Network
from pyramids.netcdf.ugrid.mesh1d import Mesh1d

pytestmark = pytest.mark.core

NETWORK = "network1d"


def _network() -> Network:
    """A two-branch network ('A': 3 vertices, 'B': 2 vertices) with declared lengths."""
    return Network(
        branch_ids=["A", "B"],
        geom_x=np.array([0.0, 1.0, 2.0, 0.0, 0.0]),
        geom_y=np.array([0.0, 0.0, 0.0, 1.0, 3.0]),
        vertices_per_branch=np.array([3, 2]),
        edge_length=np.array([2.0, 2.0]),
        crs=4326,
    )


def _array(path, name: str) -> np.ndarray:
    """Return a named MDArray's values from a written NetCDF file."""
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    arr = ds.GetRootGroup().OpenMDArray(name)
    values = np.asarray(arr.ReadAsArray())
    ds = None
    return values


def _topology_attrs(path, mesh_name: str) -> dict:
    """Return the topology variable's attributes from a written NetCDF file."""
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    arr = ds.GetRootGroup().OpenMDArray(mesh_name)
    attrs = {a.GetName(): a.Read() for a in arr.GetAttributes()}
    ds = None
    return attrs


class _NetworkDriver:
    """A driver returning a standalone Network, like a Deltares network1d reader."""

    name = "net1d"
    long_name = "Deltares network1d (fake)"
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
        """Return a fixed two-branch network, recording the call."""
        self.read_calls.append((path, mesh_name))
        return _network()


class _Mesh1dDriver:
    """A driver returning a Mesh1d — the wrong type for ``Network.read_file``."""

    name = "wrong"
    long_name = "1D network as Mesh1d (fake)"
    suffixes = (".nc",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh"})

    def can_open(self, path: str) -> bool:
        """Claim any file offered."""
        return True

    def read(self, path: str, mesh_name: str | None = None, lazy: bool = True):
        """Return a Mesh1d, not a Network."""
        return Mesh1d.from_arrays(
            np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([[0, 1]])
        )


class _NotAMesh:
    """A non-mesh object with no ``read_file`` — an off-contract driver return."""


class _OffContractDriver:
    """A driver returning an object that is not a mesh type (no ``read_file``)."""

    name = "offcontract"
    long_name = "returns a non-mesh object (fake)"
    suffixes = (".nc",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh"})

    def can_open(self, path: str) -> bool:
        """Claim any file offered."""
        return True

    def read(self, path: str, mesh_name: str | None = None, lazy: bool = True):
        """Return a non-mesh object, violating the driver contract."""
        return _NotAMesh()


@pytest.fixture
def registered(monkeypatch):
    """Inject drivers into the registry cache; returns the first instance."""

    def _register(*drivers):
        monkeypatch.setattr(
            _drivers, "_CACHE", {driver.name: driver for driver in drivers}
        )
        return drivers[0] if len(drivers) == 1 else drivers

    return _register


@pytest.fixture
def netcdf_path(tmp_path):
    """An empty ``.nc`` file the fake driver claims."""
    target = tmp_path / "branches_net.nc"
    target.write_bytes(b"")
    return target


class TestNetworkReadFile:
    """Tests for ``Network.read_file`` driver dispatch (#1702)."""

    def test_read_file_returns_the_driver_network(self, netcdf_path, registered):
        """``read_file(path)`` dispatches to a driver and returns its ``Network``."""
        driver = registered(_NetworkDriver())
        result = Network.read_file(netcdf_path)
        assert isinstance(result, Network), f"got {type(result).__name__}"
        assert (result.n_branch, result.n_vertex) == (2, 5)
        assert driver.read_calls == [(str(netcdf_path), None)], driver.read_calls

    def test_mesh_name_is_forwarded(self, netcdf_path, registered):
        """A requested ``mesh_name`` reaches the driver's ``read``."""
        driver = registered(_NetworkDriver())
        Network.read_file(netcdf_path, mesh_name="network1d")
        assert driver.read_calls == [(str(netcdf_path), "network1d")], driver.read_calls

    def test_explicit_driver_bypasses_detection(self, netcdf_path, registered):
        """Naming the driver dispatches without sniffing."""
        driver = registered(_NetworkDriver())
        result = Network.read_file(netcdf_path, driver="net1d")
        assert isinstance(result, Network)
        assert driver.sniffed == [], driver.sniffed

    def test_wrong_type_is_refused(self, netcdf_path, registered):
        """A driver returning a ``Mesh1d`` is refused with the mismatch named."""
        registered(_Mesh1dDriver())
        with pytest.raises(UnsupportedMeshFormatError, match="not a Network"):
            Network.read_file(netcdf_path)

    def test_no_driver_installed_is_reported(self, netcdf_path, monkeypatch):
        """With no installed driver, the read reports an unsupported format."""
        monkeypatch.setattr(_drivers, "_CACHE", {})
        with pytest.raises(UnsupportedMeshFormatError):
            Network.read_file(netcdf_path)

    def test_missing_file_is_a_missing_file(self, tmp_path, registered):
        """Existence is checked before any driver is consulted."""
        registered(_NetworkDriver())
        with pytest.raises(FileNotFoundError):
            Network.read_file(tmp_path / "absent_net.nc")

    def test_off_contract_return_does_not_suggest_a_missing_read_file(
        self, netcdf_path, registered
    ):
        """An off-contract driver return is refused without naming a nonexistent read_file.

        Test scenario:
            A driver returning a non-mesh object (no ``read_file``) trips the type-mismatch
            branch. The advice must NOT point at ``{produced}.read_file`` for a type that has
            no such method (review N1); it still names the expected type.
        """
        registered(_OffContractDriver())
        with pytest.raises(UnsupportedMeshFormatError) as caught:
            Network.read_file(netcdf_path)
        message = str(caught.value)
        assert "_NotAMesh.read_file" not in message, message
        assert "not a Network" in message, message

    @pytest.mark.parametrize("reserved", ["ugrid", "netcdf", "NetCDF", " ugrid "])
    def test_reserved_driver_name_is_refused(self, netcdf_path, registered, reserved):
        """Naming the built-in reader is refused: it cannot build a ``Network``.

        Args:
            reserved: A reserved driver name, including case and whitespace variants, since the
                guard normalises with ``strip().lower()``.

        Test scenario:
            ``ugrid`` / ``netcdf`` identify pyramids' built-in 2D reader, so asking for one on
            the driver-only ``Network.read_file`` path must raise ``UnsupportedMeshFormatError``
            before any driver is consulted.
        """
        registered(_NetworkDriver())
        with pytest.raises(UnsupportedMeshFormatError, match="reserved name"):
            Network.read_file(netcdf_path, driver=reserved)

    def test_directory_path_is_reported_as_a_directory(self, tmp_path, monkeypatch):
        """An unclaimed directory is reported as a directory, not an unsupported format.

        Test scenario:
            With no driver installed and ``path`` a real directory (which passes the existence
            check), the fallback must raise ``IsADirectoryError`` rather than the generic
            unsupported-format message.
        """
        monkeypatch.setattr(_drivers, "_CACHE", {})
        a_dir = tmp_path / "a_directory"
        a_dir.mkdir()
        with pytest.raises(IsADirectoryError):
            Network.read_file(a_dir)


class TestNetworkToFile:
    """Tests for ``Network.to_file`` serialising the branch layer (#1702)."""

    def test_to_file_writes_a_file(self, tmp_path):
        """``to_file`` produces a NetCDF file."""
        out = tmp_path / "net.nc"
        _network().to_file(out)
        assert out.exists(), "Network.to_file must produce a file"

    def test_topology_declares_dimension_1(self, tmp_path):
        """The network topology variable is a 1D UGRID mesh topology."""
        out = tmp_path / "net.nc"
        _network().to_file(out)
        attrs = _topology_attrs(out, NETWORK)
        assert attrs["cf_role"] == "mesh_topology", attrs
        assert int(attrs["topology_dimension"]) == 1, attrs

    def test_branch_geometry_round_trips(self, tmp_path):
        """The flat branch-vertex coordinates and per-branch counts survive the write."""
        out = tmp_path / "net.nc"
        _network().to_file(out)
        np.testing.assert_allclose(
            _array(out, f"{NETWORK}_geom_x"), np.array([0.0, 1.0, 2.0, 0.0, 0.0])
        )
        np.testing.assert_allclose(
            _array(out, f"{NETWORK}_geom_y"), np.array([0.0, 0.0, 0.0, 1.0, 3.0])
        )
        np.testing.assert_array_equal(
            _array(out, f"{NETWORK}_geom_node_count"), np.array([3, 2])
        )

    def test_edge_length_round_trips(self, tmp_path):
        """A network's declared per-branch lengths are written."""
        out = tmp_path / "net.nc"
        _network().to_file(out)
        np.testing.assert_allclose(
            _array(out, f"{NETWORK}_edge_length"), np.array([2.0, 2.0])
        )

    def test_branch_ids_round_trip(self, tmp_path):
        """The branch identifiers are written as a per-branch string array.

        Test scenario:
            GDAL's SWIG ``ReadAsArray`` cannot materialise a NetCDF4 string variable, so the
            ids are read with the string-aware ``MDArray.Read()``.
        """
        out = tmp_path / "net.nc"
        _network().to_file(out)
        ds = gdal.OpenEx(str(out), gdal.OF_MULTIDIM_RASTER)
        ids = ds.GetRootGroup().OpenMDArray(f"{NETWORK}_branch_id").Read()
        ds = None
        assert [str(v) for v in ids] == ["A", "B"], ids

    def test_crs_variable_is_written(self, tmp_path):
        """A grid-mapping / CRS variable is written for the network's EPSG."""
        out = tmp_path / "net.nc"
        _network().to_file(out)
        ds = gdal.OpenEx(str(out), gdal.OF_MULTIDIM_RASTER)
        crs = ds.GetRootGroup().OpenMDArray("crs")
        assert crs is not None, "a crs variable must be written"
        names = {a.GetName() for a in crs.GetAttributes()}
        ds = None
        assert "grid_mapping_name" in names, names

    def test_integer_branch_ids_round_trip(self, tmp_path):
        """Integer branch identifiers write through the numeric ``MDArray`` path.

        Test scenario:
            ``_write_branch_ids`` branches on ``np.issubdtype(ids.dtype, np.integer)``: integer
            ids go to a ``GDT_Int64`` array (not the string path the ``["A", "B"]`` fixture
            exercises), and read back with the SWIG ``ReadAsArray`` that only works for numerics.
        """
        out = tmp_path / "int_ids.nc"
        Network(
            branch_ids=[10, 20],
            geom_x=np.array([0.0, 1.0, 2.0, 0.0, 0.0]),
            geom_y=np.array([0.0, 0.0, 0.0, 1.0, 3.0]),
            vertices_per_branch=np.array([3, 2]),
            crs=4326,
        ).to_file(out)
        np.testing.assert_array_equal(
            _array(out, f"{NETWORK}_branch_id"), np.array([10, 20])
        )

    def test_large_integer_branch_ids_are_not_narrowed(self, tmp_path):
        """An integer branch id beyond int32 range round-trips without silent narrowing.

        Test scenario:
            A 64-bit numpy array holding ``2**31 + 5`` must write and read back intact.
            Narrowing it to int32 (the former behaviour) wraps it to a negative value, so
            this fails unless the numeric branch keeps 64-bit width.
        """
        out = tmp_path / "big_ids.nc"
        big = 2**31 + 5
        Network(
            branch_ids=np.array([big, 1], dtype=np.int64),
            geom_x=np.array([0.0, 1.0, 2.0, 0.0, 0.0]),
            geom_y=np.array([0.0, 0.0, 0.0, 1.0, 3.0]),
            vertices_per_branch=np.array([3, 2]),
            crs=4326,
        ).to_file(out)
        np.testing.assert_array_equal(
            _array(out, f"{NETWORK}_branch_id"), np.array([big, 1], dtype=np.int64)
        )

    def test_to_file_without_crs_omits_the_crs_variable(self, tmp_path):
        """A CRS-less network writes its topology but no ``crs`` grid-mapping variable.

        Test scenario:
            ``crs=None`` leaves ``crs_wkt`` ``None``, so ``write_ugrid_network1d`` must skip the
            ``crs`` variable while still writing a ``topology_dimension: 1`` network topology.
        """
        out = tmp_path / "no_crs_net.nc"
        Network(
            branch_ids=["A", "B"],
            geom_x=np.array([0.0, 1.0, 2.0, 0.0, 0.0]),
            geom_y=np.array([0.0, 0.0, 0.0, 1.0, 3.0]),
            vertices_per_branch=np.array([3, 2]),
        ).to_file(out)
        assert out.exists(), "a CRS-less network must still write"
        attrs = _topology_attrs(out, NETWORK)
        assert int(attrs["topology_dimension"]) == 1, attrs
        ds = gdal.OpenEx(str(out), gdal.OF_MULTIDIM_RASTER)
        names = set(ds.GetRootGroup().GetMDArrayNames() or [])
        ds = None
        assert "crs" not in names, names

    def test_to_file_without_edge_length_omits_it(self, tmp_path):
        """A network with no declared lengths writes no ``edge_length`` variable."""
        out = tmp_path / "net.nc"
        Network(
            branch_ids=["A"],
            geom_x=np.array([0.0, 1.0]),
            geom_y=np.array([0.0, 0.0]),
            vertices_per_branch=np.array([2]),
            crs=4326,
        ).to_file(out)
        ds = gdal.OpenEx(str(out), gdal.OF_MULTIDIM_RASTER)
        present = f"{NETWORK}_edge_length" in set(ds.GetRootGroup().GetMDArrayNames())
        ds = None
        assert not present, "edge_length must be absent when the network declares none"
