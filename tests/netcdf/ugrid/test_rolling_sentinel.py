"""D10: a mesh rolling gap cell holds the variable's declared sentinel, like the datacube.

A rolling window that runs off the axis (or holds fewer than ``min_periods`` valid cells) has
no statistic. When the variable declares a no-data sentinel, that gap must be stored *as the
sentinel*, so the result's data and its ``nodata`` declaration agree -- the same contract the
raster/datacube ``NetCDFBase.rolling`` keeps (``[-9999.0, 2.0, 4.0, 6.0]``). A bare NaN left behind
a ``nodata == -9999`` declaration is the D10 lie.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
from pyramids.netcdf.ugrid import MeshDataset


@pytest.fixture
def sentinel_mesh() -> MeshDataset:
    """Two-face mesh, four time steps, a face variable declaring ``nodata=-9999``."""
    base = MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        data={"d": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])},
        data_locations={"d": "face"},
    )
    return base.variables.with_variable(
        "d", base["d"].data, location="face", nodata=-9999.0
    )


class TestRollingSentinel:
    def test_gap_cell_holds_the_declared_sentinel(self, sentinel_mesh):
        # Default min_periods is the full window, so step 0's trailing window of 2 has only
        # one valid cell -> no statistic. The variable declares -9999, so the gap is -9999.
        out = sentinel_mesh.selection.rolling(2, "mean")["d"]
        assert out.nodata == -9999.0
        assert out.data[0].tolist() == [-9999.0, -9999.0]
        # and the real statistics are unchanged
        assert out.data[1:].tolist() == [[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]

    def test_declaration_and_data_agree(self, sentinel_mesh):
        # No cell is a bare NaN behind a -9999 declaration.
        out = sentinel_mesh.selection.rolling(3, "mean")["d"]
        assert out.nodata == -9999.0
        assert not np.isnan(np.asarray(out.data, dtype="float64")).any()
        assert out.data[0].tolist() == [-9999.0, -9999.0]
        assert out.data[1].tolist() == [-9999.0, -9999.0]

    def test_parity_with_the_datacube(self, sentinel_mesh):
        # The same series through the raster/datacube rolling reads the gap as the sentinel;
        # the mesh must match cell for cell on the first face's column.
        var = NetCDFBase.from_array(
            np.array([1.0, 3.0, 5.0, 7.0]).reshape(4, 1, 1),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
            variable_name="t",
            no_data_value=-9999.0,
            dims=ExtraDimensions(name="time", values=[0.0, 6.0, 12.0, 18.0]),
        ).get_variable("t")
        raster = var.rolling("time", 2).read_array().ravel().tolist()
        mesh_col = [
            row[0]
            for row in sentinel_mesh.selection.rolling(2, "mean")["d"].data.tolist()
        ]
        assert mesh_col == raster == [-9999.0, 2.0, 4.0, 6.0]

    def test_no_declared_sentinel_keeps_nan(self):
        # With nodata=None there is nothing to stamp: NaN is itself the honest gap.
        m = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"d": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])},
            data_locations={"d": "face"},
        )
        out = m.selection.rolling(2, "mean")["d"]
        assert out.nodata is None
        assert np.isnan(out.data[0]).all()
