"""`MeshDataset` must expose the same bounding-box surface as the raster classes (#1855).

`pyramids.base.protocols.SpatialObject` is the contract both `Dataset` and `FeatureCollection`
satisfy so callers can write utilities that accept either. `MeshDataset` did not satisfy it: it
lacked `total_bounds`, `top_left_corner` and a flat `plot`, and its `bounds` returned a bare tuple
where the raster returns a `GeoDataFrame`.
"""

import geopandas as gpd
import numpy as np
import pytest
from geopandas import GeoDataFrame

from pyramids.base.protocols import SpatialObject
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


class TestBoundsIsAGeoDataFrame:
    """`MeshDataset.bounds` -- the polygon frame, matching `Dataset.bounds`."""

    def test_returns_a_geodataframe(self, mesh):
        """A frame, not a tuple -- the divergence #1855 reported."""
        assert isinstance(mesh.bounds, GeoDataFrame), (
            f"expected GeoDataFrame, got {type(mesh.bounds).__name__}"
        )

    def test_holds_one_polygon_covering_the_box(self, mesh):
        """The single polygon's own bounds are the mesh's box."""
        frame = mesh.bounds

        assert len(frame) == 1, f"expected one row, got {len(frame)}"
        assert frame.geometry.iloc[0].geom_type == "Polygon", (
            f"expected a Polygon, got {frame.geometry.iloc[0].geom_type}"
        )
        assert tuple(frame.total_bounds) == pytest.approx(tuple(mesh.total_bounds)), (
            f"polygon box {tuple(frame.total_bounds)} != {tuple(mesh.total_bounds)}"
        )

    def test_carries_the_mesh_crs(self, mesh):
        """The frame declares the mesh's CRS rather than leaving it unset by accident."""
        frame = mesh.bounds

        assert isinstance(frame, gpd.GeoDataFrame), "fixture must produce a frame"
        if mesh.epsg is not None:
            assert frame.crs is not None, (
                "the mesh declares an EPSG, so the frame must too"
            )


class TestThePlotFacade:
    """`MeshDataset.plot` -- the flat forwarder the protocol requires."""

    def test_forwards_to_the_glyph_engine(self, mesh, monkeypatch):
        """The facade calls `glyph.plot` and returns what it returns, adding no behaviour."""
        seen = {}

        def fake_plot(*args, **kwargs):
            seen["args"], seen["kwargs"] = args, kwargs
            return "glyph-result"

        monkeypatch.setattr(type(mesh.glyph), "plot", fake_plot)

        result = mesh.plot("mesh2d_node_z", cmap="magma")

        assert result == "glyph-result", f"the facade swallowed the result: {result!r}"
        assert seen["args"][1:] == ("mesh2d_node_z",), (
            f"positional args not forwarded: {seen['args']}"
        )
        assert seen["kwargs"] == {"cmap": "magma"}, (
            f"keyword args not forwarded: {seen['kwargs']}"
        )


class TestTheProtocolIsSatisfied:
    """The point of the members above: the mesh becomes a `SpatialObject`."""

    def test_mesh_is_a_spatial_object(self, mesh):
        """`isinstance` must pass, which it cannot while any protocol member is absent."""
        missing = [
            m for m in sorted(SpatialObject.__protocol_attrs__) if not hasattr(mesh, m)
        ]

        assert isinstance(mesh, SpatialObject), (
            f"not a SpatialObject; missing {missing}"
        )


class TestTimeStampIsCanonical:
    """`time_stamp` is the parsed time coordinate on both classes (#1855)."""

    def test_time_stamp_matches_the_old_time_values(self, mesh):
        """The canonical name answers exactly what `time_values` used to."""
        with pytest.warns(DeprecationWarning):
            legacy = mesh.time_values

        assert mesh.time_stamp == legacy, (
            f"time_stamp {mesh.time_stamp!r} != legacy time_values {legacy!r}"
        )

    def test_time_values_is_deprecated(self, mesh):
        """The old name still works but warns, naming its replacement."""
        with pytest.warns(DeprecationWarning, match="time_stamp"):
            mesh.time_values

    def test_the_name_matches_the_netcdf_side(self, mesh):
        """`NetCDFBase` calls the parsed coordinate `time_stamp`; so does the mesh now.

        `get_time_values` on `NetCDFBase` returns the RAW, undecoded values, so reusing the word
        `time_values` for the parsed ones was the collision this rename removes.
        """
        assert hasattr(mesh, "time_stamp"), "the mesh must expose the canonical name"
