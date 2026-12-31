"""End-to-end test for the lazy ``MeshDataset.open_mfdataset(chunks=...)`` path (issue #1458).

Every other ``chunks=`` mesh test stubs the compute backend (monkeypatching
``require_compute_backend`` or ``_open_mfdataset_lazy``) and so checks only core's forwarding and
branding. This drives the branch through the **real installed** ``pyramids-lazy`` backend: core
resolves it, forwards to ``open_mesh_mfdataset``, gets back a lazy mesh, and ``.compute()`` must
reproduce the eager ``open_mfdataset`` result value-for-value.

Marked ``lazy``, so conftest's ``requires_lazy`` auto-skips it wherever dask is absent (every
plugin-free env); it executes only in the ``e2e`` environment, which installs
``pyramids-lazy[parquet]`` -- the one core env with the backend. CI runs it there via the dedicated
``mesh_lazy`` matrix row in ``tests.yml``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.dataset import TIME_CALENDAR_ATTR, TIME_UNITS_ATTR
from pyramids.netcdf.ugrid.interop_xarray import chunked_variables
from tests.netcdf.ugrid.conftest import layered_values, write_layered_file

pytestmark = pytest.mark.lazy

_NODE_X = np.array([0.0, 1.0, 1.0, 0.0])
_NODE_Y = np.array([0.0, 0.0, 1.0, 1.0])
_TRIANGLES = np.array([[0, 1, 2], [0, 2, 3]])


def _write_run(directory):
    """Write three single-step dated mesh files sharing one topology (days 9, 10, 2)."""
    for label, day in (("t9", 9), ("t10", 10), ("t2", 2)):
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_TRIANGLES,
            data={"d": np.array([[float(day), float(day) * 2]])},
            data_locations={"d": "face"},
        )
        ds["d"].dimensions = ("time", "mesh2d_nFaces")
        ds["d"].attributes = {
            **ds["d"].attributes,
            "time_values": [np.datetime64(f"2001-01-{day:02d}")],
            TIME_UNITS_ATTR: "days since 2001-01-01",
            TIME_CALENDAR_ATTR: "standard",
        }
        ds.io.to_file(str(directory / f"run_{label}.nc"))


class TestLazyOpenMfdatasetAgainstTheRealBackend:
    """``chunks="auto"`` drives the installed pyramids-lazy backend, not a stub."""

    def test_compute_reproduces_the_eager_stack(self, tmp_path):
        """A lazy stack computed back equals the eager stack, value- and time-wise.

        Test scenario:
            The same three files read eagerly and with ``chunks="auto"``; the lazy result's
            ``.compute()`` must match the eager one's per-face time series (sorted 2, 9, 10) and
            its ``time_values``.
        """
        _write_run(tmp_path)
        pattern = str(tmp_path / "run_*.nc")

        eager = MeshDataset.open_mfdataset(pattern)
        lazy = MeshDataset.open_mfdataset(pattern, chunks="auto")
        computed = lazy.compute()

        assert computed["d"].data[:, 0].tolist() == eager["d"].data[:, 0].tolist()
        assert computed["d"].data[:, 0].tolist() == [2.0, 9.0, 10.0]
        assert (
            computed["d"].attributes["time_values"]
            == eager["d"].attributes["time_values"]
        )

    def test_the_lazy_result_is_not_a_materialised_mesh(self, tmp_path):
        """``chunks=`` returns the backend's lazy wrapper, not an eager ``MeshDataset``.

        Test scenario:
            The laziness assertion: the object handed back is the backend's ``lazy_mesh_type``
            (a wrapper carrying dask arrays), distinct from the eager ``MeshDataset`` the default
            path returns, and it only materialises on ``.compute()``.
        """
        import pyramids.base._compute_backend as cb

        _write_run(tmp_path)
        lazy = MeshDataset.open_mfdataset(str(tmp_path / "run_*.nc"), chunks="auto")

        lazy_mesh_type = cb.require_compute_backend().lazy_mesh_type()
        assert isinstance(lazy, lazy_mesh_type), type(lazy)
        assert not isinstance(lazy, MeshDataset), (
            "the lazy arm must not return an eager mesh"
        )
        assert hasattr(lazy, "compute"), "the lazy result must expose compute()"


class TestAFileThatStoresTheLayersLast:
    """The backend reads such a file by itself, so core has to turn what it gives (#2146)."""

    @pytest.mark.parametrize("chunks", ["auto", (1, 3, 2)])
    def test_the_elements_come_last(self, tmp_path, chunks):
        path = tmp_path / "fm.nc"
        write_layered_file(path, ("time", "face", "layer"))
        sal = MeshDataset.read_file(path)["sal"]

        lazy = chunked_variables({"sal": sal}, chunks=chunks)["sal"]
        if chunks != "auto":
            assert lazy.chunksize == chunks
        np.testing.assert_array_equal(lazy.compute(), layered_values(2, 3))
