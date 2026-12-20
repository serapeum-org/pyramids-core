"""`MeshDataset` must expose the same bounding-box surface as the raster classes (#1855).

`pyramids.base.protocols.SpatialObject` is the contract both `Dataset` and `FeatureCollection`
satisfy so callers can write utilities that accept either. `MeshDataset` did not satisfy it: it
lacked `total_bounds`, `top_left_corner` and a flat `plot`, and its `bounds` returned a bare tuple
where the raster returns a `GeoDataFrame`.
"""

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset

MESH = "tests/data/netcdf/ugrid/ugrid.nc"


@pytest.fixture
def mesh() -> MeshDataset:
    """A mesh read from the committed UGRID fixture."""
    return MeshDataset.read_file(MESH)


class TestTotalBounds:
    """`MeshDataset.total_bounds` -- the canonical `[minx, miny, maxx, maxy]` array."""

    def test_returns_a_numpy_array(self, mesh):
        """The canonical box comes back as an ndarray, matching `Dataset.total_bounds`."""
        result = mesh.total_bounds

        assert isinstance(result, np.ndarray), (
            f"expected ndarray, got {type(result).__name__}"
        )

    def test_holds_the_four_corners_min_before_max(self, mesh):
        """The array is `[minx, miny, maxx, maxy]` with each axis normalised min-before-max."""
        minx, miny, maxx, maxy = mesh.total_bounds

        assert minx < maxx, f"x not min-before-max: {minx} !< {maxx}"
        assert miny < maxy, f"y not min-before-max: {miny} !< {maxy}"

    def test_agrees_with_the_mesh_topology(self, mesh):
        """The dataset's box is the topology's box -- one source of truth, not two."""
        assert tuple(mesh.total_bounds) == tuple(mesh.mesh.bounds), (
            f"dataset box {tuple(mesh.total_bounds)} != topology box {tuple(mesh.mesh.bounds)}"
        )


class TestTopLeftCorner:
    """`MeshDataset.top_left_corner` -- the NW corner, the third protocol member."""

    def test_is_minx_maxy(self, mesh):
        """The corner is `[minx, maxy]`, derived from the same box."""
        minx, _, _, maxy = mesh.total_bounds

        assert list(mesh.top_left_corner) == [minx, maxy], (
            f"expected [{minx}, {maxy}], got {list(mesh.top_left_corner)}"
        )
