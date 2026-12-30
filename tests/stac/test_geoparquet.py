"""Tests for pyramids.stac._geoparquet (STAC <-> GeoParquet round-trip, PD-3)."""

from __future__ import annotations

from pathlib import Path

import geopandas
import pytest

from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.base.georeference import GeoReference
from pyramids.dataset import DatasetCollection
from pyramids.stac._geoparquet import from_geoparquet, to_geoparquet

pytestmark = pytest.mark.core

_RASTER = str(
    Path(__file__).parents[1] / "data" / "geotiff" / "era5_land_monthly_averaged.tif"
)


def _item(item_id, lon, lat):
    """A minimal STAC item dict with a Point geometry."""
    return {
        "type": "Feature",
        "id": item_id,
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "bbox": [lon, lat, lon, lat],
        "properties": {"datetime": "2023-06-01T00:00:00Z", "eo:cloud_cover": 12},
        "assets": {"data": {"href": f"s3://b/{item_id}.tif", "type": "image/tiff"}},
        "stac_extensions": [],
    }


class TestToGeoparquetGuards:
    """Argument/format guards that need no pyarrow."""

    def test_empty_items_raises(self):
        """No items raises a clear ValueError (before any Parquet write).

        Test scenario:
            An empty list cannot be serialised.
        """
        with pytest.raises(ValueError, match="no items"):
            to_geoparquet([], "x.parquet")

    def test_bad_item_type_raises(self):
        """A non-dict, non-pystac item raises TypeError.

        Test scenario:
            An int is neither a dict nor exposes to_dict().
        """
        with pytest.raises(TypeError, match="to_dict"):
            to_geoparquet([123], "x.parquet")


@pytest.mark.parquet
class TestRoundTrip:
    """Round-trip items through GeoParquet (needs pyarrow)."""

    def test_round_trip_preserves_items(self, tmp_path):
        """Items survive a to_geoparquet -> from_geoparquet round-trip.

        Test scenario:
            Two items written and read back equal the originals (id,
            properties, assets, geometry).
        """
        items = [_item("a", 1.0, 2.0), _item("b", 3.0, 4.0)]
        path = str(tmp_path / "items.parquet")
        to_geoparquet(items, path)
        restored = from_geoparquet(path)
        assert [r["id"] for r in restored] == [
            "a",
            "b",
        ], f"ids: {[r['id'] for r in restored]}"
        assert restored[0]["properties"]["eo:cloud_cover"] == 12, restored[0][
            "properties"
        ]
        assert restored[0]["assets"]["data"]["href"] == "s3://b/a.tif", restored[0][
            "assets"
        ]
        assert restored[0]["geometry"]["coordinates"] == [1.0, 2.0], restored[0][
            "geometry"
        ]

    def test_round_trip_feeds_from_stac(self, tmp_path):
        """Restored items can drive from_stac (the intended consumer).

        Test scenario:
            Write items pointing at real local rasters, read back, and build a
            collection from the restored dicts.
        """
        import numpy as np

        from pyramids.dataset import Dataset, DatasetCollection

        items = []
        for i in range(2):
            p = str(tmp_path / f"r{i}.tif")
            Dataset.from_array(
                np.ones((3, 3), "float32"),
                geo_ref=GeoReference(
                    top_left_corner=(0.0, 3.0), cell_size=1.0, epsg=4326
                ),
            ).io.to_file(p)
            items.append(
                {
                    "id": f"r{i}",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0, 0], [3, 0], [3, 3], [0, 3], [0, 0]]],
                    },
                    "bbox": [0.0, 0.0, 3.0, 3.0],
                    "properties": {"datetime": "2023-06-0%dT00:00:00Z" % (i + 1)},
                    "assets": {"data": {"href": p, "type": "image/tiff"}},
                }
            )
        path = str(tmp_path / "scenes.parquet")
        to_geoparquet(items, path)
        coll = DatasetCollection.from_stac(from_geoparquet(path), asset="data")
        assert coll.time_length == 2, f"expected 2 timesteps, got {coll.time_length}"

    def test_from_stac_item_round_trip(self, tmp_path):
        """A Dataset.to_stac_item dict round-trips through GeoParquet.

        Test scenario:
            to_stac_item -> to_geoparquet -> from_geoparquet preserves proj:code.
        """
        import numpy as np

        from pyramids.dataset import Dataset

        ds = Dataset.from_array(
            np.ones((4, 4), "float32"),
            geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
        )
        item = ds.io.to_stac_item("scene-1", asset_href="s3://b/s.tif")
        path = str(tmp_path / "one.parquet")
        to_geoparquet([item], path)
        restored = from_geoparquet(path)[0]
        assert restored["properties"]["proj:code"] == "EPSG:4326", restored[
            "properties"
        ]


@pytest.mark.parquet
class TestBboxVerdictMatchesFromStac:
    """The writer and `from_stac(bbox=...)` must judge one Item's bbox alike (#1977)."""

    @staticmethod
    def _bbox_item(**bbox):
        """An item whose extent comes only from `bbox`, so both paths must read it."""
        return {
            "id": "i1",
            "geometry": None,
            "properties": {},
            "assets": {"data": {"href": _RASTER}},
            **bbox,
        }

    @pytest.mark.parametrize("spec", [False, True])
    @pytest.mark.parametrize("bbox", [{}, {"bbox": None}, {"bbox": []}])
    def test_absent_and_empty_are_accepted_by_both(self, tmp_path, bbox, spec):
        """An item without a usable bbox is written, and kept by the bbox filter.

        Args:
            bbox: The item's bbox member, or nothing at all.
            spec: Which GeoParquet layout to write.
        """
        item = self._bbox_item(**bbox)
        to_geoparquet([item], str(tmp_path / "items.parquet"), spec=spec)
        cube = DatasetCollection.from_stac([item], "data", bbox=(0, 0, 5, 5))
        assert cube.time_length == 1

    def test_geometry_falls_back_to_the_horizontal_bbox(self, tmp_path):
        """A geometry-less item is written with its bbox as the footprint.

        Test scenario:
            A 3D bbox, so the elevation members must not end up in the polygon.
        """
        item = self._bbox_item(bbox=[1, 2, 0, 3, 4, 100])
        path = str(tmp_path / "items.parquet")
        to_geoparquet([item], path)
        bounds = geopandas.read_parquet(path).geometry.iloc[0].bounds
        assert bounds == (1.0, 2.0, 3.0, 4.0)

    @pytest.mark.parametrize("spec", [False, True])
    def test_malformed_is_refused_by_both_with_one_message(self, tmp_path, spec):
        """A 3-element bbox is refused by both, naming the item in the same words.

        Args:
            spec: Which GeoParquet layout to write.
        """
        item = self._bbox_item(bbox=[1, 2, 3])
        with pytest.raises(ValueError, match="'i1'") as written:
            to_geoparquet([item], str(tmp_path / "items.parquet"), spec=spec)
        with pytest.raises(ValueError) as read:
            DatasetCollection.from_stac([item], "data", bbox=(0, 0, 5, 5))
        assert str(read.value) == str(written.value)

    def test_null_corner_is_refused_by_both_with_one_message(self, tmp_path):
        """A null corner is refused by the spec writer in the words `from_stac` uses.

        Test scenario:
            The item has a geometry, so the error can only come from the `bbox`
            column, which used to store the corner as a null ordinate.
        """
        item = self._bbox_item(bbox=[None, 0, 2, 2])
        item["geometry"] = {"type": "Point", "coordinates": [1.0, 1.0]}
        with pytest.raises(ValueError, match="'i1'.*not a number") as written:
            to_geoparquet([item], str(tmp_path / "items.parquet"), spec=True)
        with pytest.raises(ValueError) as read:
            DatasetCollection.from_stac([item], "data", bbox=(0, 0, 5, 5))
        assert str(read.value) == str(written.value)
