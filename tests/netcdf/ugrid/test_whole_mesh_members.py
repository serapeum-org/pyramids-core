"""`same_grid`, `wrap_longitude`, `subset` and `to_stac_item` on a mesh (#1923)."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import shape

from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.stac import Footprint
from tests.netcdf.ugrid.conftest import make_raster_row, make_square_row

pytestmark = pytest.mark.core

GAP = -9999.0


class TestSameGrid:
    """Whether two meshes can be combined face by face."""

    def test_itself_and_a_shifted_copy(self):
        mesh = make_square_row([1.0, 2.0])
        assert mesh.spatial.same_grid(make_square_row([3.0, 4.0]))
        assert not mesh.spatial.same_grid(make_square_row([1.0, 2.0], x0=5.0))
        assert not mesh.spatial.same_grid(make_square_row([1.0, 2.0, 3.0]))

    def test_the_crs(self):
        here, there = make_square_row([1.0]), make_square_row([1.0], epsg=32632)
        assert not here.spatial.same_grid(there)
        assert here.spatial.same_grid(there, compare_crs=False)
        here._crs_wkt = here._cached_crs = None
        assert not here.spatial.same_grid(there)
        there._crs_wkt = there._cached_crs = None
        assert here.spatial.same_grid(there)

    def test_another_type(self):
        mesh, raster = make_square_row([1.0]), make_raster_row([1.0])
        with pytest.raises(TypeError, match="expected another MeshDataset"):
            mesh.spatial.same_grid(raster)


def _globe(lon):
    """A band of quads round the globe with their node columns at `lon`."""
    n = len(lon)
    return MeshDataset.from_arrays(
        node_x=np.tile(np.asarray(lon, dtype="float64"), 2),
        node_y=np.repeat([0.0, 10.0], n),
        face_node_connectivity=np.array(
            [[i, i + 1, i + n + 1, i + n] for i in range(n - 1)]
        ),
        data={
            "t": np.arange(n - 1.0),
            "z": np.tile(np.asarray(lon, dtype="float64"), 2),
        },
        data_locations={"t": "face", "z": "node"},
        epsg=4326,
    )


class TestWrapLongitude:
    """The mesh moves to -180/180 with every face, value and join intact."""

    def test_agrees_with_the_raster(self):
        values = np.arange(12.0)
        mesh = make_square_row(values, epsg=4326, size=30.0).spatial.wrap_longitude()
        raster = make_raster_row(values, epsg=4326, size=30.0).spatial.wrap_longitude()
        assert mesh.total_bounds.tolist() == raster.total_bounds.tolist()
        x = raster.lon
        np.testing.assert_array_equal(
            mesh.analysis.sample("depth", x, np.full(x.size, 15.0)),
            raster.io.read_array().ravel(),
        )

    def test_every_face_keeps_its_number_shape_and_value(self):
        before = _globe(np.arange(0.0, 361.0, 30.0))
        after = before.spatial.wrap_longitude()
        assert after["t"].data.tolist() == before["t"].data.tolist()
        np.testing.assert_allclose(after.mesh.face_areas, before.mesh.face_areas)
        centre = after.mesh.face_centroids[0]
        assert centre.min() >= -180.0
        assert centre.max() < 180.0

    def test_the_cut_moves_from_zero_to_180(self):
        before = _globe(np.arange(0.0, 361.0, 30.0))
        after = before.spatial.wrap_longitude()
        hops = after.analysis.proximity([0])
        assert before.analysis.proximity([0])[-1] == 11
        assert hops[-1] == 1, "the faces either side of 0 are neighbours now"
        assert hops[5:7].tolist() == [5, 6], "and those either side of 180 are not"
        assert after.n_node == before.n_node

    def test_node_values_follow_their_nodes(self):
        after = _globe(np.arange(0.0, 361.0, 30.0)).spatial.wrap_longitude()
        np.testing.assert_allclose(after["z"].data % 360.0, after.mesh.node_x % 360.0)

    def test_a_face_across_180_is_not_torn(self):
        """Columns at 170 and 190: the face between them reaches a little past the line."""
        lon = np.arange(10.0, 371.0, 20.0)
        before = _globe(lon)
        after = before.spatial.wrap_longitude()
        assert after.n_face == before.n_face
        np.testing.assert_allclose(after.mesh.face_areas, before.mesh.face_areas)
        assert after.total_bounds[0] == -190.0

    def test_a_stored_centre_stays_with_its_face(self):
        """A stored centre need not be the mean of the corners, so the two could part."""
        x = np.array([170.0, 175.0, 179.0, 179.0, 181.5, 190.0, 190.0])
        mesh = MeshDataset.from_arrays(
            node_x=x,
            node_y=np.array([0.0, 5.0, 0.0, 5.0, 2.5, 0.0, 5.0]),
            face_node_connectivity=np.array(
                [[0, 2, 1], [1, 2, 3], [2, 4, 3], [2, 5, 4], [4, 5, 6], [3, 4, 6]]
            ),
            data={"t": np.arange(6.0)},
        )
        mesh.mesh._face_x = np.array([174.0, 178.0, 180.25, 183.0, 187.0, 184.0])
        mesh.mesh._face_y = np.array([1.5, 3.5, 2.5, 1.0, 2.5, 4.5])
        after = mesh.spatial.wrap_longitude()
        corners = after.mesh.face_node_connectivity.data
        middle = after.mesh.node_x[corners].mean(axis=1)
        assert np.abs(after.mesh.face_x - middle).max() < 5.0
        np.testing.assert_allclose(after.mesh.face_x % 360.0, mesh.mesh.face_x % 360.0)
        near = after.analysis.sample("t", [180.2], [2.4], method="nearest")
        assert near.tolist() == [2.0]

    def test_a_face_stored_across_zero(self):
        """Nodes at 350 and 10 are 20 degrees apart, not 340."""
        mesh = MeshDataset.from_arrays(
            node_x=np.array([350.0, 10.0, 10.0, 350.0]),
            node_y=np.array([0.0, 0.0, 10.0, 10.0]),
            face_node_connectivity=np.array([[0, 1, 2, 3]]),
        ).spatial.wrap_longitude()
        assert mesh.total_bounds.tolist() == [-10.0, 0.0, 10.0, 10.0]

    def test_mixed_faces(self):
        """A triangle beside a quad, so one row of the face table is padded."""
        mesh = MeshDataset.from_arrays(
            node_x=np.array([170.0, 190.0, 190.0, 170.0, 200.0]),
            node_y=np.array([0.0, 0.0, 10.0, 10.0, 5.0]),
            face_node_connectivity=np.array([[0, 1, 2, 3], [1, 4, 2, -1]]),
        )
        after = mesh.spatial.wrap_longitude()
        np.testing.assert_allclose(after.mesh.face_areas, mesh.mesh.face_areas)

    def test_edge_values_follow_their_edges(self):
        before = _globe(np.arange(0.0, 361.0, 90.0))
        n = before.n_node // 2
        pairs = [[i, i + 1] for i in range(n - 1)]
        pairs += [[i + n, i + n + 1] for i in range(n - 1)]
        pairs += [[i, i + n] for i in range(n)]
        before.mesh._edge_node_connectivity = Connectivity(
            data=np.array(pairs, dtype=np.intp),
            fill_value=-1,
            cf_role="edge_node_connectivity",
            original_start_index=0,
        )
        middle = before.mesh.node_x[np.array(pairs)].mean(axis=1)
        before.mesh._edge_x = middle
        before.mesh._edge_y = before.mesh.node_y[np.array(pairs)].mean(axis=1)
        with_edges = before.variables.with_variable("m", middle, location="edge")
        after = with_edges.spatial.wrap_longitude()
        nodes = np.asarray(after.mesh.edge_node_connectivity.data)
        moved = after.mesh.node_x[nodes].mean(axis=1)
        np.testing.assert_allclose(after["m"].data % 360.0, moved % 360.0)
        np.testing.assert_allclose(after.mesh.edge_x, moved)
        # 13 edges: the pair at 0 and 360 is one edge now, and the one at 180 is two.
        assert len(nodes) == len(pairs) == 13

    @pytest.mark.parametrize(
        ("mesh", "message"),
        [
            (make_square_row([1.0], epsg=32631), "projected CRS"),
            (make_square_row([1.0, 2.0], epsg=4326), "runs from 0 to 2"),
        ],
    )
    def test_what_it_refuses(self, mesh, message):
        with pytest.raises(ValueError, match=message):
            mesh.spatial.wrap_longitude()


class TestSubset:
    """One variable, some steps, one box."""

    @staticmethod
    def _run():
        mesh = make_square_row([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        return mesh.variables.with_variable("bed", np.zeros(3))

    @pytest.mark.parametrize(
        ("time", "expected"),
        [
            (None, [[1.0, 2.0], [4.0, 5.0], [7.0, 8.0]]),
            (1, [4.0, 5.0]),
            ((0, 2), [[1.0, 2.0], [4.0, 5.0]]),
            (slice(1, None), [[4.0, 5.0], [7.0, 8.0]]),
        ],
    )
    def test_steps_and_box(self, time, expected):
        part = self._run().selection.subset(
            "depth", time=time, bbox=(0.2, 0.2, 1.8, 0.8), crs=None
        )
        assert list(part.variable_names) == ["depth"]
        assert part["depth"].data.tolist() == expected

    def test_a_box_in_longitude_and_latitude(self):
        mesh = make_square_row([1.0, 2.0, 3.0], size=1000.0, x0=500000.0)
        near = 1700.0 / 111319.5
        part = mesh.selection.subset("depth", bbox=(2.9999, 0.0, 3.0 + near, 0.005))
        assert part["depth"].data.tolist() == [1.0, 2.0]

    def test_the_whole_variable_is_a_copy(self):
        mesh = make_square_row([1.0, 2.0])
        part = mesh.selection.subset("depth")
        assert part is not mesh
        assert part["depth"].data.tolist() == [1.0, 2.0]

    def test_what_it_refuses(self):
        run = self._run().selection
        with pytest.raises(KeyError, match="nope"):
            run.subset("nope")
        with pytest.raises(ValueError, match="no face has its centre"):
            run.subset("depth", bbox=(50.0, 50.0, 51.0, 51.0), crs=None)
        with pytest.raises(ValueError, match="must be a 4-tuple"):
            run.subset("depth", bbox=(0.0, 1.0))
        bare = make_square_row([1.0])
        bare._crs_wkt = bare._cached_crs = None
        with pytest.raises(ValueError, match="crs=None"):
            bare.selection.subset("depth", bbox=(0.0, 0.0, 1.0, 1.0))


class TestToStacItem:
    """The Item a catalogue reads."""

    HREF = {"asset_href": "s3://runs/map.nc"}

    def test_the_shared_fields_agree_with_the_raster(self):
        moment = {"datetime": "2020-01-01T00:00:00Z"}
        mesh = make_square_row([1.0, 2.0], epsg=4326).io.to_stac_item(
            "a", **self.HREF, **moment, asset_media_type="application/x-netcdf"
        )
        raster = make_raster_row([1.0, 2.0], epsg=4326).io.to_stac_item(
            "a", **self.HREF, **moment
        )
        for field in ("type", "stac_version", "id", "bbox", "links"):
            assert mesh[field] == raster[field]
        assert shape(mesh["geometry"]).equals(shape(raster["geometry"]))
        assert mesh["properties"]["proj:bbox"] == raster["properties"]["proj:bbox"]
        assert "proj:shape" not in mesh["properties"]
        assert mesh["assets"]["data"] == {
            "href": "s3://runs/map.nc",
            "roles": ["data"],
            "type": "application/x-netcdf",
        }

    def test_the_outline_of_the_data(self):
        item = make_square_row([1.0, GAP, 3.0], epsg=4326).io.to_stac_item(
            "a", **self.HREF, footprint=Footprint(mode="data")
        )
        assert item["geometry"]["type"] == "MultiPolygon"
        assert shape(item["geometry"]).area == pytest.approx(2.0)

    def test_the_outline_and_the_dates_of_a_run(self):
        """The outline is of the faces that hold data at any step."""
        mesh = make_square_row([[1.0, GAP, GAP], [1.0, 2.0, GAP]], epsg=4326)
        stamps = list(np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"))
        mesh["depth"].attributes = {"time_values": stamps}
        item = mesh.io.to_stac_item("a", **self.HREF, footprint=Footprint(mode="data"))
        assert shape(item["geometry"]).bounds == (0.0, 0.0, 2.0, 1.0)
        assert item["properties"]["end_datetime"] == "2020-01-02T00:00:00Z"

    def test_no_data_to_outline(self):
        mesh, outline = make_square_row([GAP], epsg=4326), Footprint(mode="data")
        with pytest.warns(RuntimeWarning, match="falling back to the bbox"):
            item = mesh.io.to_stac_item("a", **self.HREF, footprint=outline)
        assert item["bbox"] == [0.0, 0.0, 1.0, 1.0]

    @pytest.mark.parametrize(
        ("days", "expected"),
        [
            (["2020-01-01"], {"datetime": "2020-01-01T00:00:00Z"}),
            (
                ["2020-01-01", "2020-01-03"],
                {
                    "datetime": None,
                    "start_datetime": "2020-01-01T00:00:00Z",
                    "end_datetime": "2020-01-03T00:00:00Z",
                },
            ),
        ],
    )
    def test_the_mesh_own_dates(self, days, expected):
        mesh = make_square_row(np.ones((len(days), 2)), epsg=4326)
        stamps = list(np.array(days, dtype="datetime64[ns]"))
        mesh["depth"].attributes = {"time_values": stamps}
        properties = mesh.io.to_stac_item("a", **self.HREF)["properties"]
        assert {key: properties.get(key) for key in expected} == expected

    def test_without_a_crs(self):
        mesh = make_square_row([1.0])
        mesh._crs_wkt = mesh._cached_crs = None
        with pytest.warns(RuntimeWarning, match="world extent"):
            item = mesh.io.to_stac_item("a", **self.HREF)
        assert item["bbox"] == [-180.0, -90.0, 180.0, 90.0]
        assert item["stac_extensions"] == []
