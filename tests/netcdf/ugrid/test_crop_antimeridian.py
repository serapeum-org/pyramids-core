"""#1591: face centroids and crop must be antimeridian-aware on a global wrapping mesh.

A face whose nodes straddle the +/-pi (or +/-180) seam must not have its centroid placed at
longitude 0 by a naive arithmetic mean, because `crop`/`subset_by_bounds` and every other
centroid consumer then treat a dateline cell as a prime-meridian cell. The centroid of such a
face belongs at the seam; a bbox crossing longitude 0 must keep only the faces actually inside
it.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset
from tests.netcdf.ugrid.conftest import make_square_row

PI = float(np.pi)


@pytest.fixture
def wrapping_mesh() -> MeshDataset:
    """Three quad faces in radians: a dateline cell (~+/-pi), a near-0 cell, a cell at lon~2."""
    node_x = np.array(
        [
            3.1,
            -3.1,
            -3.1,
            3.1,  # 0-3: dateline cell, nodes straddle the +/-pi seam
            -0.05,
            0.05,
            0.05,
            -0.05,  # 4-7: legitimate cell at longitude 0
            1.9,
            2.1,
            2.1,
            1.9,  # 8-11: cell at longitude ~2
        ]
    )
    node_y = np.array(
        [-0.1, -0.1, 0.1, 0.1, -0.1, -0.1, 0.1, 0.1, -0.1, -0.1, 0.1, 0.1]
    )
    fnc = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
    return MeshDataset.from_arrays(
        node_x=node_x,
        node_y=node_y,
        face_node_connectivity=fnc,
        data={"d": np.array([10.0, 20.0, 30.0])},
        data_locations={"d": "face"},
    )


class TestAntimeridianCentroid:
    def test_dateline_face_centroid_sits_at_the_seam_not_zero(self, wrapping_mesh):
        """The +/-pi-straddling face's longitude centroid is at the seam (~pi), not 0."""
        cx, _ = wrapping_mesh.mesh.face_centroids
        assert abs(abs(float(cx[0])) - PI) < 0.05, (
            f"dateline centroid {cx[0]} should be ~+/-pi"
        )

    def test_interior_face_centroids_are_the_plain_mean(self, wrapping_mesh):
        """A non-straddling face keeps the plain arithmetic-mean centroid (unchanged)."""
        cx, _ = wrapping_mesh.mesh.face_centroids
        assert float(cx[1]) == pytest.approx(0.0, abs=1e-9), cx[1]
        assert float(cx[2]) == pytest.approx(2.0, abs=1e-9), cx[2]


class TestCropAcrossLongitudeZero:
    def test_bbox_crossing_zero_excludes_the_dateline_cell(self, wrapping_mesh):
        """A bbox crossing longitude 0 keeps only the near-0 face, not the dateline cell."""
        c = wrapping_mesh.spatial.crop(bbox=(-0.1, -0.1, 0.1, 0.1))
        assert c.mesh.n_face == 1, f"expected 1 face, got {c.mesh.n_face}"
        assert float(c.mesh.node_x.min()) >= -0.1, (
            f"node_x min {float(c.mesh.node_x.min())} escaped the bbox"
        )
        assert float(c.mesh.node_x.max()) <= 0.1, (
            f"node_x max {float(c.mesh.node_x.max())} escaped the bbox"
        )

    def test_one_sided_bbox_still_correct(self, wrapping_mesh):
        """A bbox entirely on one side of 0 is unaffected (regression guard)."""
        c = wrapping_mesh.spatial.crop(bbox=(1.8, -0.2, 2.2, 0.2))
        assert c.mesh.n_face == 1
        assert float(c.mesh.node_x.min()) == pytest.approx(1.9)
        assert float(c.mesh.node_x.max()) == pytest.approx(2.1)


class TestProjectedMeshNotWrapped:
    def test_small_projected_mesh_uses_plain_mean(self):
        """A projected-range mesh (no seam-wide face) is never wrapped: plain mean stands."""
        node_x = np.array([0.0, 100.0, 100.0, 0.0])  # a 100-unit square, no wrapping
        node_y = np.array([0.0, 0.0, 100.0, 100.0])
        m = MeshDataset.from_arrays(
            node_x=node_x,
            node_y=node_y,
            face_node_connectivity=np.array([[0, 1, 2, 3]]),
            data={"d": np.array([1.0])},
            data_locations={"d": "face"},
        )
        cx, cy = m.mesh.face_centroids
        assert float(cx[0]) == pytest.approx(50.0), cx[0]
        assert float(cy[0]) == pytest.approx(50.0), cy[0]


class TestDegreesAndNoSeamBranches:
    def test_degrees_global_dateline_cell_centroid_at_the_seam(self):
        """A degrees (~360) global mesh wraps at +/-180, not radians."""
        node_x = np.array([179.0, -179.0, -179.0, 179.0, -0.5, 0.5, 0.5, -0.5])
        node_y = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0])
        m = MeshDataset.from_arrays(
            node_x=node_x,
            node_y=node_y,
            face_node_connectivity=np.array([[0, 1, 2, 3], [4, 5, 6, 7]]),
            data={"d": np.array([1.0, 2.0])},
            data_locations={"d": "face"},
        )
        cx, _ = m.mesh.face_centroids
        assert abs(abs(float(cx[0])) - 180.0) < 2.0, (
            f"dateline centroid {cx[0]} should be ~+/-180"
        )
        assert float(cx[1]) == pytest.approx(0.0, abs=1e-9), cx[1]

    def test_global_range_but_no_seam_cell_uses_plain_mean(self):
        """A mesh spanning a full period but with no seam-straddling face keeps the plain mean."""
        node_x = np.array([-3.1, -1.5, 0.0, 1.5, 3.1])
        node_y = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        tri = np.array([[0, 1, 2], [2, 3, 4]])  # neither cell crosses the +/-pi seam
        yy = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
        m = MeshDataset.from_arrays(
            node_x=node_x,
            node_y=yy,
            face_node_connectivity=tri,
            data={"d": np.array([1.0, 2.0])},
            data_locations={"d": "face"},
        )
        cx, _ = m.mesh.face_centroids
        assert float(cx[0]) == pytest.approx((-3.1 - 1.5 + 0.0) / 3.0), cx[0]
        assert float(cx[1]) == pytest.approx((0.0 + 1.5 + 3.1) / 3.0), cx[1]


class TestRaggedWrappingFace:
    def test_padded_triangle_straddling_the_seam(self):
        """A seam-straddling triangle padded to the quad width wraps correctly (padding masked)."""
        node_x = np.array([1.0, 1.2, 1.2, 1.0, 3.1, -3.1, -3.1])  # global range ~6.2
        node_y = np.array([-0.1, -0.1, 0.1, 0.1, -0.1, -0.1, 0.1])
        fnc = np.array([[0, 1, 2, 3], [4, 5, 6, -1]])  # a quad and a -1-padded triangle
        m = MeshDataset.from_arrays(
            node_x=node_x,
            node_y=node_y,
            face_node_connectivity=fnc,
            data={"d": np.array([10.0, 20.0])},
            data_locations={"d": "face"},
        )
        cx, _ = m.mesh.face_centroids
        assert float(cx[0]) == pytest.approx(1.1, abs=1e-9), cx[0]
        assert abs(abs(float(cx[1])) - PI) < 0.05, (
            f"padded seam triangle centroid {cx[1]} should be ~+/-pi"
        )


class TestCropChecksItsBox:
    """A box that cannot be one is refused, and one across the 180 line is not (#1959)."""

    @staticmethod
    def _band(start: float, stop: float, epsg: int | None = 4326) -> MeshDataset:
        """Ten-degree squares from `start` to `stop`, each holding its western longitude."""
        lon = np.arange(start, stop + 1.0, 10.0)
        n = lon.size - 1
        return MeshDataset.from_arrays(
            node_x=np.tile(lon, 2),
            node_y=np.repeat([0.0, 10.0], n + 1),
            face_node_connectivity=np.array(
                [[i, i + 1, i + n + 2, i + n + 1] for i in range(n)]
            ),
            data={"west": lon[:-1]},
            epsg=epsg,
        )

    @pytest.mark.parametrize(
        ("bbox", "message"),
        [
            ((0.0, 10.0, 10.0, 0.0), "south < north"),
            ((5.0, 0.0, 5.0, 10.0), "west < east"),
            ((np.nan, 0.0, 10.0, 10.0), "must not be NaN"),
            ((20.0, 0.0, 0.0, 10.0), "may be transposed"),
        ],
    )
    def test_a_malformed_box(self, bbox, message):
        mesh = self._band(0.0, 40.0)
        with pytest.raises(ValueError, match=message):
            mesh.spatial.crop(bbox=bbox)

    def test_west_past_east_means_nothing_in_a_projected_crs(self):
        mesh = self._band(0.0, 40.0, epsg=32631)
        with pytest.raises(ValueError, match="west < east"):
            mesh.spatial.crop(bbox=(20.0, 0.0, 0.0, 10.0))

    @pytest.mark.parametrize(
        ("frame", "expected"),
        [((-180.0, 180.0), [-180.0, 170.0]), ((0.0, 360.0), [170.0, 180.0])],
        ids=["-180 to 180", "0 to 360"],
    )
    def test_a_box_across_the_180_line(self, frame, expected):
        kept = self._band(*frame).spatial.crop(bbox=(170.0, 0.0, -170.0, 10.0))
        assert sorted(kept["west"].data.tolist()) == expected

    @pytest.mark.parametrize("epsg", [4326, 4258, 4269, 4283])
    @pytest.mark.parametrize("frame", [(-180.0, 180.0), (0.0, 360.0)])
    @pytest.mark.parametrize(
        ("west", "east", "expected"),
        [(170.0, -170.0, {170, 180}), (190.0, 220.0, {190, 200, 210})],
    )
    def test_a_box_past_180_in_any_datum(self, epsg, frame, west, east, expected):
        """Moving such a box whole can give the rest of the globe instead, as from NAD83."""
        mesh = self._band(*frame)
        box = (west, -5.0, east, 20.0)
        kept = mesh.spatial.crop(bbox=box, epsg=epsg)
        assert {int(west) % 360 for west in kept["west"].data} == expected
        part = mesh.selection.subset("west", bbox=box, crs=epsg)
        assert part["west"].data.tolist() == kept["west"].data.tolist()

    @pytest.mark.parametrize("stop", [190.0, 200.0])
    def test_a_mesh_that_ends_just_past_the_line(self, stop):
        kept = self._band(150.0, stop).spatial.crop(bbox=(170.0, 0.0, -170.0, 10.0))
        assert kept["west"].data.tolist() == [170.0, 180.0]

    def test_a_mesh_without_faces(self):
        empty = self._band(0.0, 40.0).spatial.crop(bbox=(50.0, 0.0, 60.0, 10.0))
        assert empty.spatial.crop(bbox=(170.0, 0.0, -170.0, 10.0)).n_face == 0

    def test_a_box_across_the_180_line_onto_a_projected_mesh(self):
        """EPSG:3832 is centred on the Pacific, so the line is not an edge there."""
        mesh = self._band(150.0, 210.0).spatial.to_crs(3832)
        kept = mesh.spatial.crop(bbox=(170.0, -1.0, -170.0, 11.0), epsg=4326)
        assert sorted(kept["west"].data.tolist()) == [170.0, 180.0]

    def test_an_open_side(self):
        kept = self._band(0.0, 40.0).spatial.crop(bbox=(20.0, 0.0, np.inf, 10.0))
        assert kept["west"].data.tolist() == [20.0, 30.0]

    def test_an_open_side_in_another_crs(self):
        """In degrees north and south end at a pole; nothing else has a place to end."""
        mesh = make_square_row([1.0] * 4, size=1000.0, x0=500000.0, y0=5000000.0)
        box = (0.0, 40.0, 10.0, np.inf)
        assert mesh.spatial.crop(bbox=box, epsg=4326).n_face == 4
        with pytest.raises(ValueError, match="infinite side"):
            mesh.spatial.crop(bbox=(0.0, 0.0, 1e6, np.inf), epsg=3857)
        with pytest.raises(ValueError, match="infinite side"):
            self._band(0.0, 360.0).spatial.crop(
                bbox=(190.0, -5.0, np.inf, 20.0), epsg=4269
            )

    @pytest.mark.parametrize("frame", [(-180.0, 180.0), (0.0, 360.0)])
    @pytest.mark.parametrize(
        ("epsg", "box", "expected"),
        [
            (3832, (2226389.0, -5e5, 4452780.0, 2e6), {170, 180}),
            (4322, (170.0, -5.0, -170.0, 20.0), {170, 180}),
            (4322, (150.0, -5.0, 180.0, 20.0), {150, 160, 170}),
            (4322, (-180.0, -5.0, 180.0, 20.0), set(range(0, 360, 10))),
            (4326, (0.0, -5.0, 360.0, 20.0), set(range(0, 360, 10))),
        ],
    )
    def test_a_box_that_reaches_the_line_when_it_is_moved(
        self, frame, epsg, box, expected
    ):
        """It is not across the line in its own CRS, or only just, but is in the mesh's."""
        kept = self._band(*frame).spatial.crop(bbox=box, epsg=epsg)
        assert {int(west) % 360 for west in kept["west"].data} == expected

    def test_a_transposed_box_on_a_projected_mesh(self):
        mesh = make_square_row([1.0] * 8, size=10000.0, x0=505000.0, y0=5000000.0)
        box = (3.5, 44.0, 3.2, 46.0)
        with pytest.raises(ValueError, match="may be transposed"):
            mesh.spatial.crop(bbox=box, epsg=4326)
        with pytest.raises(ValueError, match="may be transposed"):
            mesh.selection.subset("depth", bbox=box)
