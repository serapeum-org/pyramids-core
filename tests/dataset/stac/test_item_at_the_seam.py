"""STAC items of rasters at the 180 degree meridian publish the area that the raster covers."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from pyproj import Transformer
from shapely.geometry import shape

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.stac import Footprint

pytestmark = pytest.mark.core

GAP = np.nan
FULL = [[1] * 5] * 2
#: Easting of the 180 degree meridian in EPSG:3832.
SEAM_3832 = 3339584.7237979
#: Ten degrees of longitude in EPSG:3832, which is centred on 150 E.
TEN_3832 = 1113194.9079327358
WIDE = {columns: [[1] * columns] * 2 for columns in (28, 34, 36)}

#: West edge, north edge, cell size, EPSG code, cells, and the west and east of the right bbox.
RASTERS = {
    "utm-across": (7e5, 2e5, 5e4, 32660, FULL, 178.797275, -178.957344),
    "utm-gap-on-the-line": (
        *(7e5, 2e5, 5e4, 32660),
        [[1, 1, GAP, 1, 1]] * 2,
        *(178.797275, -178.957344),
    ),
    "utm-hole-on-the-line": (
        *(7e5, 2.5e5, 5e4, 32660),
        [[1] * 5, [1, 1, GAP, 1, 1], [1] * 5],
        *(178.797275, -178.956391),
    ),
    "starts-on-the-line": (SEAM_3832, 2e5, 5e4, 3832, FULL, -180.0, -177.754212),
    "ends-on-the-line": (SEAM_3832 - 2.5e5, 2e5, 5e4, 3832, FULL, 177.754212, 180.0),
    "degrees-below-minus-180": (-183.0, 2.0, 1.0, 4326, FULL, 177.0, -178.0),
    "degrees-above-180": (178.0, 2.0, 1.0, 4326, FULL, 178.0, -177.0),
    "wholly-below-minus-180": (-186.0, 2.0, 1.0, 4326, FULL, 174.0, 179.0),
    "two-turns-away": (541.0, 2.0, 1.0, 4326, FULL, -179.0, -174.0),
    "global-0-to-360": (0.0, 90.0, 60.0, 4326, [[1] * 6] * 3, -180.0, 180.0),
    "global-centred-cells": (-0.5, 90.0, 60.0, 4326, [[1] * 6] * 3, -180.0, 180.0),
    "0-to-360-without-europe": (20.0, 60.0, 40.0, 4326, [[1] * 8] * 3, 20.0, -20.0),
    "pacific-280-wide": (
        -14 * TEN_3832,
        TEN_3832,
        TEN_3832,
        3832,
        WIDE[28],
        10.0,
        -70.0,
    ),
    "pacific-340-wide": (
        -17 * TEN_3832,
        TEN_3832,
        TEN_3832,
        3832,
        WIDE[34],
        -20.0,
        -40.0,
    ),
    "pacific-global": (
        -18 * TEN_3832,
        TEN_3832,
        TEN_3832,
        3832,
        WIDE[36],
        -180.0,
        180.0,
    ),
}
#: Rasters whose items were right already, and have to stay as they are.
AWAY = {
    "utm": (5e5, 5.4e6, 5e4, 32633, FULL, 15.0, 18.398256),
    "global": (-180.0, 90.0, 60.0, 4326, [[1] * 6] * 3, -180.0, 180.0),
    "global-mercator": (
        *(-20037508.34, 10018754.17, 4007501.668, 3857),
        [[1] * 10] * 5,
        *(-180.0, 180.0),
    ),
    "wide": (-170.0, 34.0, 68.0, 4326, FULL, -170.0, 170.0),
}
OPTIONS = {
    "bbox": Footprint(),
    "data": Footprint(mode="data"),
    "densified": Footprint(mode="data", densify=9000.0),
    "simplified": Footprint(mode="data", densify=9000.0, simplify_tolerance=1e-3),
}


def _raster(west, north, size, epsg, cells) -> Dataset:
    """A north-up raster whose gaps are no-data."""
    return Dataset.from_array(
        np.asarray(cells, dtype="float64"),
        geo_ref=GeoReference(geo=(west, size, 0.0, north, 0.0, -size), epsg=epsg),
        no_data_value=np.nan,
    )


def _item(raster: Dataset, options: str) -> dict:
    """The item under one set of footprint options, in native units that suit the raster."""
    footprint = OPTIONS[options]
    if footprint.densify and raster.epsg == 4326:
        footprint = Footprint(mode="data", densify=0.3)
    return raster.io.to_stac_item("a", asset_href="a.tif", footprint=footprint)


def _cells_inside(raster: Dataset, item: dict) -> np.ndarray:
    """Which cell centres the geometry of the item covers, projected without the code under test."""
    west, size, _, north, _, _ = raster.geotransform
    rows, columns = np.indices((raster.rows, raster.columns))
    x, y = west + (columns + 0.5) * size, north - (rows + 0.5) * size
    lon, lat = Transformer.from_crs(raster.epsg, 4326, always_xy=True).transform(x, y)
    lon = (np.asarray(lon) + 180.0) % 360.0 - 180.0
    return shapely.covers(shape(item["geometry"]), shapely.points(lon, lat))


def _longitudes(geometry: dict) -> np.ndarray:
    """Every longitude of a GeoJSON polygon or multi-polygon."""
    polygons = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        polygons = [polygons]
    return np.array([p[0] for polygon in polygons for ring in polygon for p in ring])


@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize("name", [*RASTERS, *AWAY])
def test_the_bbox_is_the_extent_of_the_raster(name, options):
    """West and east are right, and every longitude is one that GeoJSON allows."""
    *raster, west, east = {**RASTERS, **AWAY}[name]
    item = _item(_raster(*raster), options)
    # 2e-3: simplifying may move a corner by its tolerance.
    assert item["bbox"][0] == pytest.approx(west, abs=2e-3)
    assert item["bbox"][2] == pytest.approx(east, abs=2e-3)
    assert np.abs(_longitudes(item["geometry"])).max() <= 180.0
    assert shape(item["geometry"]).is_valid


@pytest.mark.parametrize("options", ["data", "densified"])
@pytest.mark.parametrize("epsg", [32660, 32601, 3832, 4326])
def test_the_geometry_covers_the_cells_and_nothing_else(epsg, options):
    """The centre of a cell is inside the geometry exactly when the cell holds data.

    Test scenario:
        A raster with scattered gaps, placed across the 180 degree meridian in four CRSs. The cell
        centres are projected with pyproj, so the check does not use the code under test.
    """
    size = 1.0 if epsg == 4326 else 5e4
    middle = {32660: 834000.0, 32601: 166000.0, 3832: SEAM_3832, 4326: 180.0}[epsg]
    rng = np.random.default_rng(epsg)
    cells = np.where(rng.random((6, 9)) < 0.3, np.nan, 1.0)
    raster = _raster(middle - 4.3 * size, 10 * size, size, epsg, cells)
    item = _item(raster, options)
    assert (_cells_inside(raster, item) == np.isfinite(cells)).all()
    west, _, east, _ = item["bbox"]
    assert west > east
    assert 360.0 + east - west < 10.0


def test_an_outline_around_the_pole_is_left_alone():
    """A ring that goes once around the pole cannot be cut, so its item stays as it was."""
    raster = Dataset.from_array(
        np.ones((4, 4)),
        geo_ref=GeoReference(geo=(-2e6, 1e6, 0, 2e6, 0, -1e6), epsg=3413),
    )
    footprint = Footprint(mode="data", densify=1e5)
    item = raster.io.to_stac_item("a", asset_href="a.tif", footprint=footprint)
    assert item["bbox"] == [-180.0, 64.311742, 178.531199, 71.688607]
    assert item["geometry"]["type"] == "Polygon"


@pytest.mark.parametrize(
    ("epsg", "west", "north", "shape_", "bbox"),
    [
        (3031, -1225000.0, 625000.0, (96, 99), (63.434949, -62.96914)),
        (3413, -2750000.0, 2275000.0, (105, 214), (37.333196, -127.746805)),
    ],
)
def test_a_rectangle_around_the_pole_keeps_its_item(epsg, west, north, shape_, bbox):
    """A raster that holds the pole away from its centre is described as it was before #2071."""
    raster = _raster(west, north, 25000.0, epsg, np.ones(shape_))
    published = _item(raster, "bbox")["bbox"]
    assert (published[0], published[2]) == pytest.approx(bbox, abs=1e-5)


def test_a_gap_close_to_a_long_edge_can_be_cut():
    """An edge that is not densified becomes a chord, and a gap next to it can lie outside.

    Test scenario:
        One empty cell in the second row of a raster 1000 km wide at 70 N. The rings of the outline
        cross in lon/lat, and cutting such an outline at the meridian raised a `GEOSException`.
    """
    cells = np.ones((20, 20))
    cells[1, 9] = GAP
    raster = _raster(534000.0, 7.8e6, 5e4, 32660, cells)
    item = _item(raster, "data")
    assert item["bbox"][0] > item["bbox"][2]
    assert shape(item["geometry"]).is_valid
    assert not _cells_inside(raster, item)[1, 9]


@pytest.mark.parametrize("centre", [90, 180, -120, 0])
def test_a_gap_in_a_swath_around_the_pole_stays_empty(centre):
    """The gap is on the same turn as the swath, whichever side of the pole it lies on.

    Test scenario:
        A ring of data around the south pole that is open between 60 W and 30 W, with a gap
        around one longitude. Nothing is published as covered inside the gap.
    """
    y, x = np.indices((80, 80)) * -1.0
    x, y = (-x - 39.5) * 25000.0, (y + 39.5) * 25000.0
    radius, lon = np.hypot(x, y), np.degrees(np.arctan2(x, y))
    swath = (radius > 5e5) & (radius < 9.5e5) & ~((lon > -60) & (lon < -30))
    away = np.abs((lon - centre + 180.0) % 360.0 - 180.0)
    gap = swath & (away < 5) & (radius > 6.5e5) & (radius < 8e5)
    raster = _raster(-1e6, 1e6, 25000.0, 3031, np.where(swath & ~gap, 1.0, GAP))
    inside = _cells_inside(raster, _item(raster, "densified"))
    assert gap.sum() > 20
    assert (inside == (swath & ~gap)).all()
