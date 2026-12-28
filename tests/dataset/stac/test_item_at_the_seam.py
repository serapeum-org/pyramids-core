"""STAC items of rasters at the 180 degree meridian publish the area that the raster covers."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon, box, shape

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.dataset._stac import _repaired
from pyramids.stac import Footprint

pytestmark = pytest.mark.core

GAP = np.nan
FULL = [[1] * 5] * 2
#: Easting of the 180 degree meridian in EPSG:3832.
SEAM_3832 = 3339584.7237979
#: Ten degrees of longitude in EPSG:3832, which is centred on 150 E.
TEN_3832 = 1113194.9079327358
ARC_SECONDS = np.ones((1, 43200))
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
    # 43200 cells of a rounded 30 arc-seconds, which add up to 359.99999856 degrees.
    "global-rounded-cells": (0.0, 1.0, 0.0083333333, 4326, ARC_SECONDS, -180.0, 180.0),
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


@pytest.mark.parametrize("epsg", [8857, 8859])
def test_a_world_map_covers_every_longitude(epsg):
    """The corners of an Equal Earth world map lie outside the globe, and its item is still global."""
    raster = _raster(-17243959.06, 8392927.6, 839292.76, epsg, np.ones((20, 41)))
    assert _item(raster, "bbox")["bbox"][::2] == [-180.0, 180.0]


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
    assert published[::2] == pytest.approx(bbox, abs=1e-5)


@pytest.mark.parametrize(
    ("epsg", "size", "middle", "bbox"),
    [
        (3408, 25067.525, 0.0, (-135.0, 77.221307, 135.0, 77.221307)),
        (3571, 5e4, 0.0, (-135.0, 64.449675, 135.0, 64.449675)),
        (5936, 5e4, 2e6, (-105.0, 64.916412, 165.0, 64.916412)),
        (3031, 5e4, 0.0, (-135.0, -64.386164, 135.0, -64.386164)),
    ],
)
def test_a_rectangle_centred_on_the_pole_keeps_its_item(epsg, size, middle, bbox):
    """All four corners have one latitude, so the outline has no area and there is nothing to cut."""
    raster = _raster(
        middle - 40 * size, middle + 40 * size, size, epsg, np.ones((80, 80))
    )
    item = _item(raster, "bbox")
    assert item["bbox"] == pytest.approx(bbox, abs=1e-5)
    assert item["geometry"]["type"] == "Polygon"


@pytest.mark.parametrize(
    ("epsg", "shape_", "middle", "gap", "bbox"),
    [
        (3031, (28, 12), 0.0, (1, 8), (-156.801409, 156.801409)),
        (32661, (17, 13), 2e6, (9, 0), (-142.594643, 142.594643)),
        (3031, (28, 12), 0.0, (1, 3), (-156.801409, 156.801409)),
        (3031, (28, 12), 0.0, (10, 1), (-156.801409, 156.801409)),
    ],
    ids=[
        "gap-inside",
        "gap-at-the-edge",
        "outline-that-cannot-be-cut",
        "gap-further-in",
    ],
)
def test_an_outline_centred_on_the_pole_loses_nothing_to_the_cut(
    epsg, shape_, middle, gap, bbox
):
    """Where an outline around the pole has nothing on one side of the line, all of it is kept."""
    (rows, columns), (row, column) = shape_, gap
    cells = np.ones(shape_)
    cells[row : row + 4, column : column + 6] = GAP
    west, north = middle - columns * 12500.0, middle + rows * 12500.0
    item = _item(_raster(west, north, 25000.0, epsg, cells), "data")
    assert item["bbox"][::2] == pytest.approx(bbox, abs=1e-5)
    assert np.abs(_longitudes(item["geometry"])).max() <= 180.0
    # The latitudes are those of the shells, which a gap around the pole can pass.
    polygons = shapely.get_parts(shape(item["geometry"]))
    south, north = shapely.total_bounds(polygons)[1::2]
    assert item["bbox"][1::2] == pytest.approx((south, north), abs=1e-5)


def test_a_centre_with_the_longitude_of_a_corner_does_not_cut():
    """The point that decides is rounded like the corners, so it does not lie beside them by 5e-7."""
    raster = _raster(-75000.0, 525000.0, 25000.0, 3408, np.ones((28, 12)))
    item = _item(raster, "bbox")
    assert item["bbox"][::2] == pytest.approx((-171.869898, 156.801409), abs=1e-5)


@pytest.mark.parametrize("mode", ["bbox", "data"])
def test_an_outline_that_rounds_to_a_line_still_crosses(mode):
    """A strip of 10 m cells has no height in three decimals, and its box still names both sides."""
    x, y = Transformer.from_crs(4326, 32760, always_xy=True).transform(180.0, -16.8)
    raster = _raster(x - 150.0, y, 10.0, 32760, np.ones((1, 30)))
    footprint = Footprint(mode=mode, precision=3)
    item = raster.io.to_stac_item("a", asset_href="a.tif", footprint=footprint)
    assert item["bbox"][::2] == [179.999, -179.999]
    assert np.abs(_longitudes(item["geometry"])).max() <= 180.0


@pytest.mark.parametrize(
    ("mirrored", "bbox"),
    [(False, [179.994, -179.996]), (True, [179.996, -179.994])],
    ids=["patch-in-the-east", "patch-in-the-west"],
)
def test_a_patch_that_rounds_to_a_point_stays_in_the_box(mirrored, bbox):
    """The box is that of all the data, also of a part too small for the number of decimals.

    Test scenario:
        A block of 400 m on one side of the 180 degree meridian and one cell of 10 m on the other,
        in three decimals. The cell has no area left, so the geometry shows the block alone.
    """
    x, y = Transformer.from_crs(4326, 32760, always_xy=True).transform(180.0, -16.8)
    cells = np.full((40, 120), GAP)
    cells[:, :40] = 1.0
    cells[20, 100] = 1.0
    raster = _raster(x - 600.0, y, 10.0, 32760, cells[:, ::-1] if mirrored else cells)
    footprint = Footprint(mode="data", precision=3)
    item = raster.io.to_stac_item("a", asset_href="a.tif", footprint=footprint)
    assert item["bbox"][::2] == bbox
    assert item["geometry"]["type"] == "Polygon"
    assert np.abs(_longitudes(item["geometry"])).max() <= 180.0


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


@pytest.mark.parametrize(
    ("epsg", "west", "north", "size", "densify", "bbox"),
    [
        (3413, -750000.0, 625000.0, 5e5, 5e5, (-174.805571, 156.801409)),
        (3031, -300000.0, 150000.0, 3e5, 1e5, (-167.471192, 180.0)),
    ],
    ids=["not-after-densifying", "not-the-centroid"],
)
def test_the_point_that_decides_around_the_pole(epsg, west, north, size, densify, bbox):
    """The longitude of a point inside the outline decides whether it is cut at the meridian.

    Test scenario:
        Two rasters on which another point would decide differently: the one that is found after
        densifying, and the centroid. Their items are those from before #2071.
    """
    raster = _raster(west, north, size, epsg, np.ones((2, 2)))
    footprint = Footprint(mode="data", densify=densify)
    item = raster.io.to_stac_item("a", asset_href="a.tif", footprint=footprint)
    assert item["bbox"][::2] == pytest.approx(bbox, abs=1e-5)


def test_an_outline_wider_than_two_turns_keeps_all_its_cells():
    """Every turn of an outline is folded back, not only the first two.

    Test scenario:
        Two rings of data around the south pole, one inside the other, that are open at 20 W and
        at 0. Following both gives an outline that ends 690 degrees east.
    """
    row, column = np.indices((60, 60))
    x, y = (column - 29.5) * 4e4, (29.5 - row) * 4e4
    radius, lon = np.hypot(x, y), np.degrees(np.arctan2(x, y))
    inner = (radius > 3e5) & (radius < 5.5e5) & (np.abs(lon + 20.0) > 12.0)
    outer = (radius > 7e5) & (radius < 1e6) & (np.abs(lon) > 12.0)
    raster = _raster(-1.2e6, 1.2e6, 4e4, 3031, np.where(inner | outer, 1.0, GAP))
    footprint = Footprint(mode="data", densify=8000.0)
    item = raster.io.to_stac_item("a", asset_href="a.tif", footprint=footprint)
    assert (_cells_inside(raster, item) == (inner | outer)).all()


SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]
OUT_OF_THE_SQUARE = [(4, 8), (6, 8), (6, 12), (4, 12)]


@pytest.mark.parametrize(
    ("outline", "area"),
    [
        (Polygon(SQUARE, [OUT_OF_THE_SQUARE]), 100 - 4),
        (Polygon([(0, 0), (10, 10), (10, 0), (0, 10)], [box(1, 4, 2, 6).exterior]), 48),
        (
            Polygon(
                [(0, 0), (10, 0), (10, 10), (5, 10), (5, 15), (5, 10), (0, 10)],
                [box(4, 4, 6, 6).exterior],
            ),
            100 - 4,
        ),
        (
            MultiPolygon(
                [
                    Polygon(SQUARE, [OUT_OF_THE_SQUARE, box(1, 1, 5, 5).exterior]),
                    box(2, 2, 4, 4),
                ]
            ),
            100 - 4 - 16 + 4,
        ),
    ],
    ids=[
        "gap-sticks-out",
        "shell-crosses-itself",
        "shell-with-a-spur",
        "island-in-a-gap",
    ],
)
def test_a_repaired_outline_is_its_shells_without_their_gaps(outline, area):
    """The repair adds no area outside the shells, and a gap only empties its own polygon."""
    assert not outline.is_valid
    repaired = _repaired(outline)
    assert repaired.is_valid
    assert repaired.geom_type in {"Polygon", "MultiPolygon"}
    assert repaired.area == pytest.approx(area)
