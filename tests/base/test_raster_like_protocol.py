"""Tests for the :class:`pyramids.base.protocols.RasterLike` protocol.

Both :class:`pyramids.dataset.Dataset` and its
:class:`pyramids.netcdf.NetCDFBase` subclass implement the raster-specific
`RasterLike` structural type, so callers can write generic raster code
that accepts either without importing the concrete classes.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from pyramids.base.protocols import RasterLike, SpatialObject
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection
from pyramids.netcdf import GeoReference
from pyramids.netcdf.netcdf import NetCDFBase

pytestmark = pytest.mark.core

GEO = (0.0, 0.01, 0, 1.0, 0, -0.01)


@pytest.fixture
def ds() -> Dataset:
    """A small in-memory single-band Dataset in EPSG:32636."""
    src = Dataset.create(
        rows=10,
        columns=10,
        dtype="float32",
        bands=1,
        no_data_value=-9999.0,
        geo_ref=GeoReference(
            cell_size=1000.0, top_left_corner=(500000.0, 3410000.0), epsg=32636
        ),
    )
    src.raster.GetRasterBand(1).WriteArray(np.ones((10, 10), dtype=np.float32))
    return src


@pytest.fixture
def nc() -> NetCDFBase:
    """A small in-memory NetCDFBase container built from a 2-D array."""
    return NetCDFBase.from_array(
        arr=np.ones((5, 8), dtype=np.float64),
        geo_ref=GeoReference(geo=GEO),
        variable_name="v",
    )


class TestRasterLikeProtocol:
    """Dataset and NetCDFBase satisfy RasterLike; it refines SpatialObject."""

    def test_dataset_is_raster_like(self, ds: Dataset):
        """`isinstance(ds, RasterLike)` is True at runtime."""
        assert isinstance(ds, RasterLike)

    def test_netcdf_is_raster_like(self, nc: NetCDFBase):
        """`isinstance(nc, RasterLike)` is True at runtime."""
        assert isinstance(nc, RasterLike)

    def test_raster_like_is_a_spatial_object(self, ds: Dataset):
        """A RasterLike is also a SpatialObject (the protocol extends it)."""
        assert isinstance(ds, SpatialObject)

    def test_exposes_raster_surface(self, ds: Dataset):
        """The raster-specific members are present and have sane values."""
        assert ds.rows == 10 and ds.columns == 10
        assert ds.band_count == 1
        assert ds.cell_size == pytest.approx(1000.0)
        assert len(ds.geotransform) == 6
        assert ds.raster is not None

    def test_generic_consumer_accepts_both(self, ds: Dataset, nc: NetCDFBase):
        """A function typed against RasterLike accepts both Dataset and NetCDFBase.

        This is the value of the protocol — raster-generic utilities without
        importing the concrete Dataset / NetCDFBase classes.
        """

        def cell_count(raster: RasterLike) -> int:
            return raster.rows * raster.columns

        assert cell_count(ds) == 100
        # The NetCDFBase container's rows/columns reflect its underlying multidim
        # handle (not a variable's dims); assert only that the RasterLike-typed
        # function accepts and runs on it.
        assert isinstance(cell_count(nc), int)


class TestRasterLikeNegative:
    """Objects missing the raster surface must NOT be RasterLike."""

    def test_plain_string_is_not_raster_like(self):
        """A string lacks every raster attribute."""
        assert not isinstance("not a raster", RasterLike)

    def test_dict_is_not_raster_like(self):
        """A dict with a stray `epsg` key still lacks the raster surface."""
        assert not isinstance({"epsg": 4326}, RasterLike)

    def test_bare_gdal_dataset_is_not_raster_like(self, ds: Dataset):
        """A raw `gdal.Dataset` handle has no `epsg`/`read_array`, so it is not RasterLike."""
        assert not isinstance(ds.raster, RasterLike)

    def test_ndarray_is_not_raster_like(self):
        """A numpy array is not a raster object."""
        assert not isinstance(np.zeros((4, 4)), RasterLike)

    def test_an_object_missing_a_required_member_is_not_raster_like(self):
        """`RasterLike` is satisfied by the read surface plus three methods -- miss one and it fails.

        Test scenario:
            This asserted something else until 0.90.0: "the raster operations are required
            members, not just the geo/grid read properties", with a fixture ending
            `# deliberately NO crop / to_crs / overlay / extract / overview ops`. #1645 removed
            exactly those twelve stubs from the protocol, so the claim stopped being true while
            the test kept passing -- it lacked `from_array` as well, and that alone was enough to
            fail the check. Measured: the same fixture plus a bare `from_array` classmethod and
            still no operations satisfies `RasterLike`.

            So the negative case is restated against a member the protocol really does require.
            `test_operations_are_not_required_members` below pins the other half, so the contract
            cannot be misread as the old one again.
        """

        class _MissingConstructor:
            epsg = 4326
            total_bounds = None
            top_left_corner = None
            geotransform = None
            raster = None
            no_data_value = None
            shape = None
            crs = None
            cell_size = 1.0
            rows = 1
            columns = 1
            band_count = 1

            def read_file(self, *a, **k): ...

            def plot(self, *a, **k): ...

            # no `from_array`, which RasterLike declares

        assert not isinstance(_MissingConstructor(), RasterLike), (
            "an object without `from_array` must not satisfy RasterLike"
        )

    def test_an_object_missing_the_read_surface_is_not_raster_like(self):
        """The declared data attributes are enforced too, not just the methods."""

        class _MethodsOnly:
            @classmethod
            def from_array(cls, *a, **k): ...

            def read_file(self, *a, **k): ...

            def plot(self, *a, **k): ...

        assert not isinstance(_MethodsOnly(), RasterLike), (
            "an object with the methods but none of the geo/grid attributes must not satisfy "
            "RasterLike"
        )

    def test_operations_are_not_required_members(self):
        """After 0.90.0 the raster operations are reached through the engines, not the protocol.

        Test scenario:
            The inverse of the two above, stated so the removal is explicit rather than implied
            by an absence: an object carrying the read surface and the three methods satisfies
            `RasterLike` with no `crop`, `to_crs`, `overlay`, `extract` or overview member on it
            at all. Those live on `ds.spatial` / `ds.analysis` / `ds.io` now. If they are ever
            made required again, this test fails and says where to look.
        """

        class _NoOperations:
            epsg = 4326
            total_bounds = None
            top_left_corner = None
            geotransform = None
            raster = None
            no_data_value = None
            shape = None
            crs = None
            cell_size = 1.0
            rows = 1
            columns = 1
            band_count = 1

            @classmethod
            def from_array(cls, *a, **k): ...

            def read_file(self, *a, **k): ...

            def plot(self, *a, **k): ...

        instance = _NoOperations()
        for operation in ("crop", "to_crs", "overlay", "extract", "create_overviews"):
            assert not hasattr(instance, operation), (
                f"fixture must not carry {operation}"
            )
        assert isinstance(instance, RasterLike), (
            "the read surface plus from_array/read_file/plot is the whole of RasterLike now; if "
            "this fails, an operation was added back to the protocol"
        )

    def test_vector_spatial_object_is_not_raster_like(self):
        """A FeatureCollection is a SpatialObject but lacks the raster surface, so not RasterLike.

        This locks RasterLike to the raster-specific contract: refining
        SpatialObject must not accidentally widen back to accepting vectors.
        """
        fc = FeatureCollection(
            gpd.GeoDataFrame({"v": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
        )
        assert isinstance(fc, SpatialObject), "fixture must be a SpatialObject"
        assert not isinstance(fc, RasterLike), (
            "a vector SpatialObject must not be RasterLike"
        )
