"""#1688: analysis.clip and spatial.subset_by_bounds are deprecating aliases of spatial.crop.

``spatial.crop`` is the sole mesh spatial-subset method. The polygon form (``analysis.clip``)
and the bbox form (``spatial.subset_by_bounds``) stay as thin deprecating aliases that point
at ``crop`` and return the same result, and ``crop`` itself (and the flat ``mesh.*`` facades)
must fire exactly one DeprecationWarning per call path — never a double warning.
"""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from pyramids.feature import FeatureCollection
from pyramids.netcdf.ugrid import MeshDataset
from tests.netcdf.ugrid.conftest import make_square_row

pytestmark = pytest.mark.core


def _mesh() -> MeshDataset:
    """A 4-node, 2-face triangle mesh carrying one face variable."""
    return MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 2.0, 3.0]),
        node_y=np.array([0.0, 1.0, 0.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [1, 2, 3]]),
        data={"v": np.array([10.0, 20.0])},
        data_locations={"v": "face"},
    )


_MASK = Polygon([(-1.0, -1.0), (1.2, -1.0), (1.2, 2.0), (-1.0, 2.0)])
_BBOX = (-1.0, -1.0, 1.2, 2.0)


class TestCropItselfDoesNotWarn:
    """``spatial.crop`` is the canonical method and must emit no DeprecationWarning."""

    def test_crop_bbox_is_silent(self):
        """The bbox path does not self-warn via the deprecated sibling."""
        ds = _mesh()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            ds.spatial.crop(bbox=_BBOX)

    def test_crop_mask_is_silent(self):
        """The mask path does not self-warn via the deprecated sibling."""
        ds = _mesh()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            ds.spatial.crop(_MASK)


class TestCropBboxReprojectsWithEpsg:
    """``crop`` reprojects a foreign-``epsg`` bbox into the mesh CRS before subsetting."""

    def test_foreign_epsg_bbox_matches_native_and_is_silent(self):
        """A 3857 bbox over a 4326 mesh crops to the same faces as the native bbox, silently."""
        ds = _mesh()
        ds.spatial.set_crs(epsg=4326)
        expected = ds.spatial.crop(bbox=_BBOX)
        foreign = tuple(
            gpd.GeoSeries([box(*_BBOX)], crs=4326).to_crs(3857).total_bounds
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            via_epsg = ds.spatial.crop(bbox=foreign, epsg=3857)
        assert via_epsg.n_face == expected.n_face, (
            f"{via_epsg.n_face} vs {expected.n_face}"
        )


class TestCropByABoxInAnotherCrs:
    """The box is placed on the mesh with its edges followed, not its corners alone (#1944)."""

    BOX = (-100.0, 20.0, -80.0, 50.0)

    def test_a_face_past_the_corners_is_kept(self):
        """On a conic projection the edge between two corners bulges past both of them.

        The southern edge of this box reaches y = -324039 in EPSG:5070, and its corners only
        -315034. The face lies between the two.
        """
        mesh = make_square_row([1.0], epsg=5070, size=1000.0, x0=0.0, y0=-320000.0)
        assert mesh.spatial.crop(bbox=self.BOX, epsg=4326).n_face == 1
        part = mesh.selection.subset("depth", bbox=self.BOX, crs=4326)
        assert part.n_face == 1

    def test_a_mesh_whose_crs_has_no_epsg_code(self):
        """It has a CRS, so a box in another one can be placed on it."""
        mesh = make_square_row([1.0, 2.0], epsg=4326).spatial.to_crs("ESRI:54030")
        assert mesh.epsg is None
        kept = mesh.spatial.crop(bbox=(-0.5, -0.5, 1.0, 1.5), epsg=4326)
        assert kept["depth"].data.tolist() == [1.0]


class TestFeaturesInAnotherCrs:
    """Features are placed on the mesh by their CRS, whichever method takes them (#1948)."""

    #: Inside the first of two squares, on a mesh in degrees.
    REGION = box(0.1, 0.1, 0.9, 0.9)

    @pytest.mark.parametrize("epsg", [4326, 3857, 32631])
    @pytest.mark.parametrize(
        "kind", [gpd.GeoDataFrame, FeatureCollection, gpd.GeoSeries]
    )
    def test_every_method_finds_the_same_face(self, epsg, kind):
        mesh = make_square_row([1.0, 2.0], epsg=4326)
        region = gpd.GeoSeries([self.REGION], crs=4326).to_crs(epsg)
        if kind is not gpd.GeoSeries:
            region = kind(geometry=region)
        assert mesh.spatial.crop(region)["depth"].data.tolist() == [1.0]
        burned = mesh.io.burn(region, 5.0)["burned"].data
        np.testing.assert_array_equal(burned, [5.0, np.nan])
        if kind is not gpd.GeoSeries:
            table = mesh.vector.to_geodataframe("depth", mask=region)
            assert table["depth"].tolist() == [1.0]

    def test_features_without_a_crs_are_in_the_mesh_coordinates(self):
        mesh = make_square_row([1.0, 2.0], epsg=4326)
        region = gpd.GeoDataFrame(geometry=[self.REGION])
        assert mesh.spatial.crop(region).n_face == 1
        assert mesh.spatial.crop(self.REGION).n_face == 1
