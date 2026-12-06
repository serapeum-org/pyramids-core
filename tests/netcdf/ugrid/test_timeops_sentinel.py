"""#1680: cumsum / cumprod / ffill / bfill honour the declared sentinel, matching the datacube.

The gap-preserving time-ops share `_transform_time` with `rolling`, which was fixed in #1671 to stamp
the variable's declared no-data sentinel into gap cells (datacube parity) instead of leaving a bare
`NaN`. These siblings were left declaring `nodata=-9999.0` while storing `NaN`. Each must now match the
raster/datacube `NetCDFBase` equivalent cell-for-cell: a surviving gap reads back as the sentinel, and
`cumsum`/`cumprod` skip the gap and continue (the datacube's `skipna` default) rather than propagating
`NaN`.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
from pyramids.netcdf.ugrid import MeshDataset


@pytest.fixture
def sentinel_mesh() -> MeshDataset:
    """Two-face mesh; face 0 carries a leading gap, the variable declares ``nodata=-9999``."""
    raw = np.array([[-9999.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    base = MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        data={"d": raw},
        data_locations={"d": "face"},
    )
    return base.variables.with_variable("d", raw, location="face", nodata=-9999.0)


def _datacube_series(op: str) -> list[float]:
    """The datacube `NetCDFBase` result for face 0's series ``[-9999, 3, 5]`` under ``op``."""
    arr = np.array([-9999.0, 3.0, 5.0]).reshape(3, 1, 1)
    nc = NetCDFBase.from_array(
        arr,
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
        variable_name="t",
        no_data_value=-9999.0,
        dims=ExtraDimensions(name="time", values=[0.0, 6.0, 12.0]),
    )
    out = getattr(nc.selection, op)("time")
    return out.get_variable("t").read_array().ravel().tolist()


class TestTimeopsSentinel:
    @pytest.mark.parametrize("op", ["cumsum", "cumprod", "ffill", "bfill"])
    def test_matches_the_datacube_cell_for_cell(self, sentinel_mesh, op):
        # Face 0's column over time is the same series the datacube runs; the result must agree.
        out = getattr(sentinel_mesh.selection, op)()["d"]
        assert out.nodata == -9999.0
        mesh_col = [row[0] for row in out.data.tolist()]
        assert mesh_col == _datacube_series(op), (op, mesh_col)

    @pytest.mark.parametrize("op", ["cumsum", "cumprod", "ffill"])
    def test_no_bare_nan_behind_the_declaration(self, sentinel_mesh, op):
        # The data must agree with the `-9999` declaration -- no cell is a bare NaN.
        out = getattr(sentinel_mesh.selection, op)()["d"]
        assert not np.isnan(np.asarray(out.data, dtype="float64")).any(), (
            out.data.tolist()
        )

    def test_cumsum_skips_the_gap_and_continues(self, sentinel_mesh):
        # The whole point of the datacube parity: the gap does not poison later steps.
        col = [row[0] for row in sentinel_mesh.selection.cumsum()["d"].data.tolist()]
        assert col == [-9999.0, 3.0, 8.0]

    def test_cumsum_mid_series_gap_carries_the_total(self):
        """A mid-series gap holds the running total, not the sentinel, matching the datacube.

        Test scenario:
            Face-0 series ``[-9999, 2, -9999, 4]`` -> cumsum ``[-9999, 2, 2, 6]``: the leading gap
            stays the sentinel, but the mid-series gap carries the total so far (2), exactly the
            datacube ``NetCDFBase.cumsum`` result.
        """
        raw = np.array([[-9999.0, 9.0], [2.0, 9.0], [-9999.0, 9.0], [4.0, 9.0]])
        m = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"d": raw},
            data_locations={"d": "face"},
        )
        m = m.variables.with_variable("d", raw, location="face", nodata=-9999.0)
        col = [row[0] for row in m.selection.cumsum()["d"].data.tolist()]
        assert col == [-9999.0, 2.0, 2.0, 6.0], col

    def test_cumprod_overflow_emits_no_runtimewarning(self):
        """cumprod over a float64 overflow is silent, matching the datacube's suppressed warning.

        Test scenario:
            A series that overflows under a running product must still compute (inf) without leaking
            the numpy overflow RuntimeWarning that the datacube `_CumSum` hides.
        """
        raw = np.array([[1e200, 1.0], [1e200, 1.0], [1e200, 1.0]])
        m = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"d": raw},
            data_locations={"d": "face"},
        )
        m = m.variables.with_variable("d", raw, location="face", nodata=-9999.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            out = m.selection.cumprod()["d"]
        assert np.isinf(np.asarray(out.data, dtype="float64")[2, 0]), out.data.tolist()

    @pytest.mark.parametrize("op", ["cumsum", "cumprod", "ffill", "bfill"])
    def test_no_declared_sentinel_keeps_nan(self, op):
        """With nodata=None there is nothing to stamp, so an unfilled gap stays NaN (every op).

        Test scenario:
            Face-0 series ``[nan, 2, nan]`` has a leading and a trailing gap, so every op leaves at
            least one gap unfilled; with no declared sentinel the result keeps it as NaN and
            declares ``nodata is None``. (The datacube declares ``nan`` as its no-data value for the
            same case; the cell *values* agree -- a gap is NaN either way -- only the declared
            no-data representation differs, which is the mesh's own convention.)
        """
        raw = np.array([[np.nan, 9.0], [2.0, 9.0], [np.nan, 9.0]])
        m = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"d": raw},
            data_locations={"d": "face"},
        )
        out = getattr(m.selection, op)()["d"]
        assert out.nodata is None, (op, out.nodata)
        assert np.isnan(np.asarray(out.data, dtype="float64")).any(), (
            op,
            out.data.tolist(),
        )
