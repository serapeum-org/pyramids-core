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

from pyramids.base._compute_backend import protocol_members
from pyramids.base.protocols import SpatialObject
from pyramids.netcdf.ugrid import MeshDataset

pytestmark = pytest.mark.core

MESH = "tests/data/netcdf/ugrid/ugrid.nc"


@pytest.fixture
def mesh() -> MeshDataset:
    """A mesh read from the committed UGRID fixture."""
    return MeshDataset.read_file(MESH)


def _constructed_mesh(stamps=None) -> MeshDataset:
    """A two-face mesh built in memory, carrying an EPSG and optionally CF time stamps.

    Args:
        stamps: Optional time values to attach to the variable's `time_values` attribute.

    Returns:
        MeshDataset: A mesh with `epsg=4326` and a 3-step `depth` variable.
    """
    mesh = MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        data={"depth": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
        data_locations={"depth": "face"},
    )
    mesh["depth"].dimensions = ("time", "mesh2d_nFaces")
    if stamps is not None:
        mesh["depth"].attributes = {
            **mesh["depth"].attributes,
            "time_values": list(stamps),
        }
    return mesh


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
        # `protocol_members`, not `SpatialObject.__protocol_attrs__`: that dunder is 3.12+ and
        # the py311 CI leg collects this directory. The helper derives the same set from typing
        # and falls back on 3.11, where it reports four of the five (`read_file` is invisible to
        # the fallback scan). Only the message uses it; `isinstance` below is the real assertion.
        missing = [
            m for m in sorted(protocol_members(SpatialObject)) if not hasattr(mesh, m)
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


class TestTheCrsAndStampsOnAConstructedMesh:
    """The branches `ugrid.nc` cannot reach: it declares no EPSG and carries no time stamps."""

    def test_bounds_declares_the_crs(self):
        """`set_crs` really runs -- the fixture mesh has `epsg is None`, so this is the only
        test that exercises a non-None CRS on the frame."""
        mesh = _constructed_mesh()

        assert mesh.epsg == 4326, f"from_arrays should default to 4326, got {mesh.epsg}"
        assert mesh.bounds.crs is not None, "the frame must carry the mesh CRS"
        assert mesh.bounds.crs.to_epsg() == 4326, (
            f"expected EPSG:4326, got {mesh.bounds.crs}"
        )

    def test_total_bounds_of_a_constructed_mesh(self):
        """The unit square's box, so the numbers are checkable by hand rather than by fixture."""
        assert list(_constructed_mesh().total_bounds) == [0.0, 0.0, 1.0, 1.0], (
            f"expected the unit square, got {list(_constructed_mesh().total_bounds)}"
        )

    def test_time_stamp_returns_real_stamps(self):
        """With stamps present, `time_stamp` answers them -- not `None`, which is what the
        read_file fixture returns and would let the alias test pass vacuously."""
        mesh = _constructed_mesh(stamps=[10, 20, 30])

        assert mesh.time_stamp == [10, 20, 30], (
            f"expected [10, 20, 30], got {mesh.time_stamp!r}"
        )

    def test_the_deprecated_alias_returns_the_same_stamps(self):
        """The alias forwards a real value, not just a matching `None`."""
        mesh = _constructed_mesh(stamps=[10, 20, 30])

        with pytest.warns(DeprecationWarning, match="time_stamp"):
            legacy = mesh.time_values

        assert legacy == [10, 20, 30], f"alias returned {legacy!r}"
        assert legacy == mesh.time_stamp, "alias and canonical name must agree"


class TestTheSummaryLineStaysReadable:
    """`__str__` renders the box as plain numbers, not NumPy scalar reprs (#1855)."""

    def test_bounds_line_has_no_numpy_scalar_repr(self, mesh):
        """`tuple()` over an ndarray yields `np.float64(...)`, which four published notebooks
        would print verbatim via `print(ds)`."""
        line = next(l for l in str(mesh).splitlines() if "Bounds" in l)

        assert "np.float64" not in line, (
            f"NumPy scalar repr leaked into the summary: {line}"
        )

    def test_bounds_line_still_carries_the_four_numbers(self, mesh):
        """Readability must not cost the content."""
        line = next(l for l in str(mesh).splitlines() if "Bounds" in l)

        for value in mesh.total_bounds:
            assert repr(float(value)) in line, (
                f"{value} missing from the summary line: {line}"
            )


class TestTheBoxOnDegenerateAndBareMeshes:
    """Shapes the committed 2D fixture cannot produce: no variables, and a collinear 1D network."""

    def test_a_mesh_with_no_variables_still_reports_its_box(self):
        """Topology alone is enough -- the box comes from the nodes, not from any variable."""
        bare = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        )

        assert list(bare.total_bounds) == [0.0, 0.0, 1.0, 1.0], (
            f"got {list(bare.total_bounds)}"
        )
        assert "np.float64" not in next(
            l for l in str(bare).splitlines() if "Bounds" in l
        )

    def test_a_collinear_1d_network_yields_a_zero_area_polygon(self):
        """A 1D network along a straight line has a degenerate box, and the polygon built from it
        is zero-area and `is_valid is False`.

        Test scenario:
            Pinned rather than asserted away. `MeshDataset.bounds` did not exist in polygon form
            before #1855, so this is an edge of the new member, not a regression: the four numbers
            are still correct and `total_bounds` is unaffected. Recorded so that a later change to
            degrade degenerate extents to an envelope (as shapely's own `envelope` does, returning
            a LineString) is a deliberate decision with a failing test, not a silent one.
        """
        network = MeshDataset.from_mesh1d(
            node_x=np.array([0.0, 1.0, 2.0]),
            node_y=np.array([0.0, 0.0, 0.0]),
            edge_node_connectivity=np.array([[0, 1], [1, 2]]),
            epsg=4326,
        )

        assert list(network.total_bounds) == [0.0, 0.0, 2.0, 0.0], (
            f"the box itself must stay correct, got {list(network.total_bounds)}"
        )
        polygon = network.bounds.geometry.iloc[0]
        assert polygon.area == 0.0, f"a zero-height box has no area, got {polygon.area}"
        assert not polygon.is_valid, (
            "shapely calls a collinear ring invalid; if this starts passing, bounds has begun "
            "degrading degenerate extents and the docstring must say so"
        )
