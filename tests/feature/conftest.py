from collections.abc import Sequence
from pathlib import Path
from typing import List, Tuple

import geopandas as gpd
import pytest
from geopandas.geodataframe import GeoDataFrame
from osgeo import ogr
from osgeo.gdal import Dataset
from shapely import wkt
from shapely.geometry import Polygon

from pyramids.feature import FeatureCollection


def point_gauges(
    n: int = 3, *, crs: int = 4326, names: Sequence[str] | None = None
) -> FeatureCollection:
    """Build `n` named point gauges at x = 0..n-1, y = 50..50+n-1.

    The synthetic gauge geometry the `SamplingDataset` tests build on. It is a plain function
    rather than a `@pytest.fixture` on purpose: most callers reach it from another module-level
    helper (`_shared()`, `_ragged_with_layers()`, `_with_one_sentinel_cell()`, ...), and a
    non-test callable cannot request a fixture.

    Args:
        n: How many gauges to build.
        crs: EPSG code for the collection.
        names: Station names, defaulting to `g0`, `g1`, ... Pass a sequence when a test asserts
            on specific names; it must be `n` long.

    Returns:
        FeatureCollection: `n` points carrying a `name` column.
    """
    collection = FeatureCollection.from_xyz(
        [float(i) for i in range(n)], [50.0 + i for i in range(n)], crs=crs
    )
    collection["name"] = (
        list(names) if names is not None else [f"g{i}" for i in range(n)]
    )
    return collection


@pytest.fixture(scope="module")
def coordinates() -> List[Tuple[int, int]]:
    return [(-106.64, 24), (-106.49, 24.05), (-106.49, 24.01), (-106.49, 23.98)]


@pytest.fixture(scope="module")
def coordinates_wkt() -> str:
    return "POLYGON ((-106.64 24, -106.49 24.05, -106.49 24.01, -106.49 23.98, -106.64 24))"


@pytest.fixture(scope="module")
def create_vector_path() -> Path:
    return Path("tests/data/create_geojson_datasource.geojson")


@pytest.fixture(scope="module")
def test_vector_path() -> str:
    return "tests/data/test_vector.geojson"


@pytest.fixture(scope="module")
def data_source(test_vector_path: str) -> Dataset:
    return ogr.Open(test_vector_path)


@pytest.fixture(scope="module")
def coello_gauges_ds() -> Dataset:
    return ogr.Open("tests/data/coello-gauges.geojson")


@pytest.fixture(scope="module")
def coello_gauges_gdf() -> GeoDataFrame:
    return gpd.read_file("tests/data/coello-gauges.geojson")


@pytest.fixture(scope="module")
def ds_geodataframe(test_vector_path: str) -> GeoDataFrame:
    return gpd.read_file(test_vector_path)


@pytest.fixture(scope="module")
def gdf(test_vector_path: str) -> GeoDataFrame:
    return gpd.read_file(test_vector_path)


@pytest.fixture(scope="session")
def gdf_bound() -> list:
    return [
        -92.03658482384117,
        41.27256171142609,
        -92.03450381936825,
        41.27464271589901,
    ]


@pytest.fixture(scope="module")
def test_save_vector_path() -> Path:
    return Path("tests/data/test_save_vector.geojson")


@pytest.fixture(scope="module")
def points_gdf() -> GeoDataFrame:
    return gpd.read_file("tests/data/geometries/points.geojson")


@pytest.fixture(scope="module")
def points_gdf_x() -> list:
    return [
        457856.6918398,
        448255.85541664,
        440500.96721295,
        452283.93249295,
        459949.38026518,
        469463.5364471,
        480065.41504773,
        471982.66728089,
        486715.13473295,
        478295.75897145,
    ]


@pytest.fixture(scope="module")
def points_gdf_y() -> list:
    return [
        510972.07404114,
        499571.95362685,
        483558.69331881,
        479106.24112879,
        488578.97325903,
        494864.72736348,
        481107.79467665,
        477336.23141282,
        476997.17491253,
        473979.83130823,
    ]


@pytest.fixture(scope="module")
def multi_points_gdf_x() -> list:
    return [
        [455243.8492871],
        [449352.86247269],
        [457010.31748332],
        [453309.62867196],
        [449940.67615038],
        [450021.25667651],
        [465841.24623257],
        [462389.17611447],
        [447490.01431479],
        [468536.80929769],
    ]


@pytest.fixture(scope="module")
def multi_points_gdf_y() -> list:
    return [
        [503677.19079414],
        [504100.0349884],
        [501998.91152385],
        [506194.27378391],
        [502003.00927511],
        [496216.196409],
        [487569.94865028],
        [485726.42324731],
        [486573.17656299],
        [492600.7403421],
    ]


@pytest.fixture(scope="module")
def polygons_gdf() -> GeoDataFrame:
    return gpd.read_file("tests/data/geometries/polygons.geojson")


@pytest.fixture(scope="module")
def polygon_gdf_y() -> list:
    return [
        509964.21257697075,
        509631.2332886145,
        507701.8140655741,
        506861.91622624977,
        507531.1843646694,
        509964.21257697075,
    ]


@pytest.fixture(scope="module")
def polygon_gdf_x() -> list:
    return [
        460717.3717217822,
        456004.5874004898,
        456929.2331169145,
        459285.1699671757,
        462651.74958306097,
        460717.3717217822,
    ]


@pytest.fixture(scope="module")
def multi_points_gdf() -> GeoDataFrame:
    """the geometry type is multi point but each geometry has only one point inside"""
    return gpd.read_file("tests/data/geometries/multi-points.geojson")


@pytest.fixture(scope="module")
def multi_points_gdf_2() -> GeoDataFrame:
    """multipoint geometry type and there is multiple points inside"""
    return gpd.read_file("tests/data/geometries/multi-points-2.geojson")


@pytest.fixture(scope="module")
def point_coords() -> list:
    return [455243.8492871, 503677.19079413556]


@pytest.fixture(scope="module")
def point_coords_2() -> list:
    return [[100, 0], [101, 1]]


@pytest.fixture(scope="module")
def multi_point_geom(point_coords: list) -> str:
    return wkt.loads(
        f"MULTIPOINT (({point_coords[0]} {point_coords[1]}), ({point_coords[0]} {point_coords[1]}))"
    )


@pytest.fixture(scope="module")
def multi_point_one_point_geom(point_coords: list):
    return wkt.loads(f"MULTIPOINT ({point_coords[0]} {point_coords[1]})")


@pytest.fixture(scope="module")
def multi_polygon_geom():
    return wkt.loads(
        "MULTIPOLYGON(((40 40, 20 45, 45 30, 40 40)), ((20 35, 10 30, 10 10, 30 5, 45 20, 20 35), "
        "(30 20, 20 15, 20 25, 30 20)))"
    )


@pytest.fixture(scope="module")
def multi_polygon_coords_x() -> List:
    return [[40.0, 20.0, 45.0, 40.0], [20.0, 10.0, 10.0, 30.0, 45.0, 20.0]]


@pytest.fixture(scope="module")
def multi_line_geom():
    return wkt.loads("MULTILINESTRING ((30 20, 45 40, 10 40), (15 5, 40 10, 10 20))")


@pytest.fixture(scope="module")
def multi_linestring_coords_x() -> List:
    return [[30.0, 45.0, 10.0], [15.0, 40.0, 10.0]]


@pytest.fixture(scope="module")
def multi_polygon_gdf() -> GeoDataFrame:
    """multipoint geometry type and there is multiple points inside"""
    return gpd.read_file("tests/data/geometries/multi-polygons.geojson")


@pytest.fixture(scope="module")
def multi_polygon_gdf_coords_x() -> List:
    return [102.0, 103.0, 103.0, 102.0, 102.0]


@pytest.fixture(scope="module")
def geometry_collection_gdf() -> GeoDataFrame:
    """multipoint geometry type and there is multiple points inside"""
    return gpd.read_file("tests/data/geometries/geometry-collection.geojson")


# H3/indexing and point-geometry fixtures, moved from the root conftest: only feature
# tests consume them (point_gdf today; the hex/H3 helpers are kept here for indexing tests).


@pytest.fixture(scope="session")
def lat_lon() -> Tuple[float, float]:
    return 89.83, -157.30


@pytest.fixture(scope="session")
def h3_resolution() -> int:
    return 5


@pytest.fixture(scope="session")
def hex_index() -> str:
    return "8503262bfffffff"


@pytest.fixture(scope="session")
def hex_8503262bfffffff_res5_wkt() -> str:
    return "POLYGON ((-172.2805493519069 89.93768444958565, 174.22059417805994 89.84926816814777, -166.73742982292657 89.77732549241466, -144.1902385971999 89.75925746884819, -123.07348396782385 89.80388603154616, -112.33490395174248 89.8939283971607, -172.2805493519069 89.93768444958565))"


@pytest.fixture(scope="session")
def hex_8503262bfffffff_res5_polygon(hex_8503262bfffffff_res5_wkt: str) -> Polygon:
    return wkt.loads(hex_8503262bfffffff_res5_wkt)


@pytest.fixture(scope="session")
def index_column() -> str:
    return "hex"


@pytest.fixture(scope="session")
def point_gdf() -> GeoDataFrame:
    geom_list = [
        "POINT (-75.13333 21.93333)",
        "POINT (108.00000 3.00000)",
        "POINT (90.00000 -1.00000)",
        "POINT (42.00000 14.00000)",
    ]
    hex_index = [
        "854c91cffffffff",
        "854c91cffffffff",
        "854c91cffffffff",
        "854c91cffffffff",
    ]
    geoms = list(map(wkt.loads, geom_list))
    gdf = GeoDataFrame(geometry=geoms)
    gdf["hex"] = hex_index
    gdf.set_crs(epsg=4326, inplace=True)
    return gdf
