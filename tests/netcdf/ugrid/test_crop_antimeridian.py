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
