"""#1749: forward read-time options from ``read_file`` down to the selected mesh driver.

The write path already forwards ``**options`` to ``driver.write`` -- that is how the 2DM and
Selafin drivers take ``precision=``. The read path had no symmetric channel, so a driver could
not accept a read-time hint even when the format needs one: the motivating case is a RiverFlow2D
``.FED``, which stores projected metric coordinates but declares no authority, so the driver
correctly reports no CRS and the caller who knows the projection had no way to supply it.
"""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf.ugrid.branches import Network
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.mesh1d import Mesh1d
from tests.netcdf.ugrid.conftest import RecordingMeshDriver

pytestmark = pytest.mark.core


def _surface() -> MeshDataset:
    """A minimal 2-face dataset for a fake driver to hand back."""
    mesh = Mesh2d(
        node_x=np.array([0.0, 1.0, 0.0, 1.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=Connectivity(
            data=np.array([[0, 1, 3], [0, 3, 2]]),
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )
    return MeshDataset(mesh=mesh, data_variables={}, global_attributes={}, crs_wkt=None)


class _OptionDriver(RecordingMeshDriver):
    """A fake driver that records the read options it was handed."""

    name = "optrec"

    def __init__(self) -> None:
        """Start with an empty option log."""
        super().__init__()
        self.read_options: list[dict] = []

    def read(self, path, mesh_name=None, lazy=True, **options):
        """Record the call and its options, then hand back a fixed surface."""
        self.read_calls.append((path, mesh_name))
        self.read_options.append(dict(options))
        return _surface()

    def mesh_names(self, path):
        """Declare one topology, so ``read_all`` can dispatch to this driver."""
        return ["mesh2d"]


class _LegacyDriver(RecordingMeshDriver):
    """A driver written before read options existed: no ``**options`` in its signature."""

    name = "legacyrec"

    def read(self, path, mesh_name=None, lazy=True):
        """Record the call and hand back a fixed surface."""
        self.read_calls.append((path, mesh_name))
        return _surface()


class TestReadOptionsReachTheDriver:
    """``read_file(..., **options)`` forwards to the driver, like the write path (#1749)."""

    def test_an_option_is_forwarded(self, netcdf_path, registered):
        """A named option given to ``read_file`` arrives at ``driver.read``."""
        driver = _OptionDriver()
        registered(driver)
        MeshDataset.read_file(netcdf_path, driver="optrec", crs=28992)
        assert driver.read_options == [{"crs": 28992}], driver.read_options

    def test_several_options_are_forwarded_uninterpreted(self, netcdf_path, registered):
        """pyramids passes options through without inspecting them."""
        driver = _OptionDriver()
        registered(driver)
        MeshDataset.read_file(
            netcdf_path, driver="optrec", crs="EPSG:28992", strict=False
        )
        assert driver.read_options == [{"crs": "EPSG:28992", "strict": False}]

    def test_no_options_means_no_options(self, netcdf_path, registered):
        """A plain read hands the driver an empty option set."""
        driver = _OptionDriver()
        registered(driver)
        MeshDataset.read_file(netcdf_path, driver="optrec")
        assert driver.read_options == [{}], driver.read_options

    def test_a_driver_written_without_options_still_works(
        self, netcdf_path, registered
    ):
        """An existing driver whose ``read`` takes no ``**options`` is called as before."""
        driver = _LegacyDriver()
        registered(driver)
        result = MeshDataset.read_file(netcdf_path, driver="legacyrec")
        assert result.mesh.n_face == 2
        assert driver.read_calls, "the legacy driver must still be called"

    def test_sibling_read_file_forwards_too(self, netcdf_path, registered):
        """``Mesh1d.read_file`` shares the channel, as the issue asks."""

        class _Mesh1dOptionDriver(_OptionDriver):
            name = "optrec1d"

            def read(self, path, mesh_name=None, lazy=True, **options):
                """Record and hand back a 1-D chain."""
                self.read_calls.append((path, mesh_name))
                self.read_options.append(dict(options))
                return Mesh1d.from_arrays(
                    np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([[0, 1]])
                )

        driver = _Mesh1dOptionDriver()
        registered(driver)
        Mesh1d.read_file(netcdf_path, driver="optrec1d", crs=4326)
        assert driver.read_options == [{"crs": 4326}], driver.read_options

    def test_the_driver_only_entries_forward_too(self, netcdf_path, registered):
        """``Network.read_file`` forwards options through the shared driver-only helper.

        ``Network``, ``Mesh1d2d`` and ``Mesh3d`` all read through the one
        ``_read_object_through_driver`` helper, so a single entry point exercises the
        forwarding for all three; ``Network`` is the cheapest to fake, since the object it
        hands back is plain branch geometry. ``MeshDataset`` and ``Mesh1d`` take the other
        route (they resolve the driver themselves) and are covered above.
        """

        class _NetworkOptionDriver(_OptionDriver):
            name = "optrecnet"

            def read(self, path, mesh_name=None, lazy=True, **options):
                """Record the call and its options, then hand back a one-branch network."""
                self.read_calls.append((path, mesh_name))
                self.read_options.append(dict(options))
                return Network(
                    branch_ids=["A"],
                    geom_x=np.array([0.0, 1.0]),
                    geom_y=np.array([0.0, 0.0]),
                    vertices_per_branch=np.array([2]),
                )

        driver = _NetworkOptionDriver()
        registered(driver)
        Network.read_file(netcdf_path, driver="optrecnet", crs=28992, strict=True)
        assert driver.read_options == [{"crs": 28992, "strict": True}], (
            driver.read_options
        )


class TestEveryArmHonoursTheOptionContract:
    """The native and lazy arms must not quietly drop what the driver arms forward (#1749)."""

    def test_read_all_rejects_options_on_the_built_in_path(self, tmp_path):
        """``read_all`` must refuse options it cannot honour, exactly as ``read_file`` does.

        Silently ignoring them is the one behaviour the rejection exists to prevent: the
        caller's ``crs=`` would be dropped on the floor with no signal.
        """
        out = tmp_path / "plain.nc"
        _surface().io.to_file(out)
        with pytest.raises(TypeError, match="driver"):
            MeshDataset.read_all(out, crs=28992)

    def test_open_mfdataset_forwards_options_on_the_lazy_path(
        self, netcdf_path, monkeypatch
    ):
        """The lazy arm must receive the options its own docstring promises to forward.

        The eager arm reads through ``read_file``, which forwards them; the lazy arm hands the
        paths to the backend instead, so it needs the channel of its own.
        """
        seen = {}

        def _fake_lazy(cls, resolved, **kwargs):
            """Record what the lazy arm was handed."""
            seen.update(kwargs)
            return "lazy-result"

        monkeypatch.setattr(
            MeshDataset, "_open_mfdataset_lazy", classmethod(_fake_lazy)
        )
        MeshDataset.open_mfdataset([netcdf_path], chunks="auto", crs=28992)
        assert seen.get("crs") == 28992, seen


class TestReadOptionsOnTheFallbackPath:
    """A driver reached by fallback gets options too, not a false rejection (#1749)."""

    def test_a_fallback_driver_receives_the_options(self, tmp_path, registered):
        """A NetCDF file with no UGRID topology falls back to a driver, which gets the options.

        The rejection below must not fire here: no ``driver=`` was named, yet a driver really
        does the reading, so refusing with "options apply to a ``driver=`` read only" would be
        both a lost option and a false statement.
        """
        driver = _OptionDriver()
        registered(driver)
        plain = tmp_path / "no_topology.nc"
        # A real NetCDF that opens cleanly but declares no mesh_topology -- the 3Di / TUFLOW FV
        # shape. An empty file would fail in GDAL's open instead, never reaching the fallback.
        ds = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(plain))
        rg = ds.GetRootGroup()
        dim = rg.CreateDimension("n", None, None, 2)
        arr = rg.CreateMDArray(
            "values", [dim], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
        )
        arr.Write(np.array([1.0, 2.0]))
        del arr, dim, rg
        ds = None
        MeshDataset.read_file(plain, crs=28992)
        assert driver.read_options == [{"crs": 28992}], driver.read_options


class TestTheWholeReadSurfaceSharesTheChannel:
    """Every public read entry point that takes ``driver=`` also takes options (#1749)."""

    def test_read_all_forwards_the_options(self, netcdf_path, registered):
        """``read_all`` dispatches through the same driver funnel, so it shares the channel."""
        driver = _OptionDriver()
        registered(driver)
        MeshDataset.read_all(netcdf_path, driver="optrec", crs=28992)
        assert driver.read_options == [{"crs": 28992}], driver.read_options

    def test_open_mfdataset_forwards_the_options(self, netcdf_path, registered):
        """``open_mfdataset`` reads each file through ``read_file``, so options reach it too."""
        driver = _OptionDriver()
        registered(driver)
        MeshDataset.open_mfdataset([netcdf_path], driver="optrec", crs=28992)
        assert driver.read_options == [{"crs": 28992}], driver.read_options

    def test_open_mfdataset_forwards_the_options_to_every_file(
        self, netcdf_path, registered
    ):
        """Each file in the stack is read with the options, not just the first.

        ``open_mfdataset`` builds one ``read_file`` call per resolved path, so a forwarding bug
        that reached only the head of the list -- or that consumed the option set on the first
        read -- is invisible to a single-path check. The driver is handed two files and must
        record the same options twice.
        """
        driver = _OptionDriver()
        registered(driver)
        second = netcdf_path.parent / "mesh_driver_input_two_net.nc"
        second.write_bytes(b"")
        MeshDataset.open_mfdataset(
            [netcdf_path, second], driver="optrec", crs=28992, strict=False
        )
        assert driver.read_options == [
            {"crs": 28992, "strict": False},
            {"crs": 28992, "strict": False},
        ], driver.read_options


class TestWriteOptionsNeedARealDriver:
    """Naming the built-in writer must refuse options, not swallow them (#1749)."""

    @pytest.mark.parametrize("reserved", ["ugrid", "netcdf", "  UGRID  "])
    def test_options_with_the_built_in_writer_named_are_rejected(
        self, tmp_path, reserved
    ):
        """The built-in writer interprets no format options, whichever way it was named.

        The bare write already refuses them. The reserved-name route skipped that check, so
        ``to_file(p, driver="ugrid", precision="single")`` wrote the file and dropped the
        option -- the silent-ignore this refusal exists to prevent.

        Args:
            reserved: A reserved driver name, including padded and differently-cased spellings.
        """
        out = tmp_path / "opts.nc"
        # Built outside the block so only the write can raise: with `_surface()` inside it, a
        # failure to construct the dataset would satisfy `pytest.raises` and the test would
        # pass without ever reaching the refusal it exists to check (SonarCloud python:S5778).
        surface = _surface()
        with pytest.raises(TypeError, match="built-in"):
            surface.io.to_file(out, driver=reserved, precision="single")
        assert not out.exists(), "a refused write must not leave a file behind"

    def test_the_built_in_writer_named_still_writes_without_options(self, tmp_path):
        """The refusal must not break the plain reserved-name write."""
        out = tmp_path / "plain.nc"
        _surface().io.to_file(out, driver="ugrid")
        assert out.exists()


class TestReadOptionsNeedADriver:
    """Options are a driver channel, mirroring the write side's rejection (#1749)."""

    def test_options_without_a_driver_are_rejected(self, tmp_path):
        """The built-in UGRID reader takes no format options, so it says so."""
        out = tmp_path / "plain.nc"
        _surface().io.to_file(out)
        with pytest.raises(TypeError, match="driver"):
            MeshDataset.read_file(out, crs=28992)
