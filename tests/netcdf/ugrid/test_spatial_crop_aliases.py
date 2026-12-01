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

from pyramids.netcdf.ugrid import MeshDataset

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


class TestSubsetByBoundsDeprecated:
    """``spatial.subset_by_bounds`` warns and matches ``crop(bbox=...)``."""

    def test_warns_pointing_at_crop(self):
        """It raises a DeprecationWarning naming ``spatial.crop``."""
        ds = _mesh()
        with pytest.warns(DeprecationWarning, match=r"spatial\.crop"):
            ds.spatial.subset_by_bounds(*_BBOX)

    def test_result_matches_crop_bbox(self):
        """The subset it returns equals ``crop(bbox=...)``'s subset."""
        ds = _mesh()
        with pytest.warns(DeprecationWarning):
            via_alias = ds.spatial.subset_by_bounds(*_BBOX)
        via_crop = ds.spatial.crop(bbox=_BBOX)
        assert via_alias.n_face == via_crop.n_face, (
            f"{via_alias.n_face} vs {via_crop.n_face}"
        )
        assert via_alias.n_face <= ds.n_face


class TestAnalysisClipDeprecated:
    """``analysis.clip`` warns and matches ``crop(mask)``."""

    def test_warns_pointing_at_crop(self):
        """It raises a DeprecationWarning naming ``spatial.crop``."""
        ds = _mesh()
        with pytest.warns(DeprecationWarning, match=r"spatial\.crop"):
            ds.analysis.clip(_MASK)

    def test_result_matches_crop_mask(self):
        """The subset it returns equals ``crop(mask)``'s subset, touch forwarded."""
        ds = _mesh()
        with pytest.warns(DeprecationWarning):
            via_alias = ds.analysis.clip(_MASK, touch=False)
        via_crop = ds.spatial.crop(_MASK, touch=False)
        assert via_alias.n_face == via_crop.n_face, (
            f"{via_alias.n_face} vs {via_crop.n_face}"
        )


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


class TestFlatFacadesWarnExactlyOnce:
    """The flat ``mesh.clip`` / ``mesh.subset_by_bounds`` fire one warning, not two."""

    def test_mesh_clip_single_warning(self):
        """``mesh.clip`` warns once (not flat-facade + engine-alias twice)."""
        ds = _mesh()
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            ds.clip(_MASK)
        deprecations = [w for w in rec if issubclass(w.category, DeprecationWarning)]
        assert len(deprecations) == 1, [str(w.message) for w in deprecations]

    def test_mesh_subset_by_bounds_single_warning(self):
        """``mesh.subset_by_bounds`` warns once, not twice."""
        ds = _mesh()
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            ds.subset_by_bounds(*_BBOX)
        deprecations = [w for w in rec if issubclass(w.category, DeprecationWarning)]
        assert len(deprecations) == 1, [str(w.message) for w in deprecations]
