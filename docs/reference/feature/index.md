# Feature Subpackage

The `pyramids.feature` subpackage is the vector-data counterpart of
`pyramids.dataset`. It ships a single user-facing class,
[`FeatureCollection`](#featurecollection-class), plus two helper
modules with pure functions for geometry manipulation and CRS handling.

## Module Layout

```mermaid
classDiagram
    class GeoDataFrame {
        <<geopandas>>
    }

    class FeatureCollection {
        +from_features(data, crs)
        +from_records(records, orient, geometry, crs)
        +iter_features(path, layer, bbox, chunksize, tile_strategy, as_dict)
        +read_file(path, layer, bbox, columns, where)
        +read_parquet(path, columns, bbox)
        +to_parquet(path, compression)
        +to_file(path, driver, layer, mode, creation_options)
        +list_layers(path)
        +list_layers_cache_clear()
        +schema
        +epsg
        +top_left_corner
        +column
        +with_coordinates()
        +with_centroid()
        +voronoi(values, clip)
        +quadtree(column, agg, nmax, nmin, clip)
        +concat(other)
        +plot(column, basemap, **kwargs)
        +create_polygon(coords)
        +polygon_wkt(coords)
        +create_points(coords)
        +point_collection(coords, crs)
        +get_epsg_from_prj(prj)
        +reproject_coordinates(x, y, from_crs, to_crs, precision)
        +__enter__()
        +__exit__(exc_type, exc, tb)
        +close()
    }

    class geometry {
        <<module>>
        +create_polygon(coords)
        +polygon_wkt(coords)
        +create_points(coords)
        +point_collection(coords, crs)
        -_get_coords(row, geom_col, coord_type)
        -_get_xy_coords(geometry, coord_type)
        -_get_point_coords(geometry, coord_type)
        -_get_line_coords(geometry, coord_type)
        -_get_poly_coords(geometry, coord_type)
        -_explode_multipart(gdf, geometry)
        -_multi_geom_handler(multi_geometry, coord_type, geom_type)
        -_geometry_collection_coords(geom, coord_type)
    }

    class crs {
        <<module>>
        +create_sr_from_proj(prj, string_type)
        +get_epsg_from_prj(prj)
        +reproject_coordinates(x, y, from_crs, to_crs, precision)
    }

    class _ogr {
        <<private>>
        +gdf_to_datasource(gdf)
        +datasource_to_gdf(ds)
    }

    GeoDataFrame <|-- FeatureCollection
    FeatureCollection ..> geometry : delegates
    FeatureCollection ..> crs : delegates
    FeatureCollection ..> _ogr : "OGR bridge\n(internal)"
```

- [`FeatureCollection`](#featurecollection-class) — the public class, a direct subclass of
  `geopandas.GeoDataFrame`.
- [`geometry`](geometry.md) — shape factories and coordinate-extraction helpers.
- [`crs`](../base/crs.md) — CRS / EPSG / reprojection helpers.
- `_ogr` — private OGR bridge (OGR `DataSource` never leaves the subpackage).

## When to reach for which

| Task | Entry point |
|------|-------------|
| Read a vector file (Shapefile / GeoJSON / GPKG / Parquet / zipped / cloud) | `FeatureCollection.read_file` / `read_parquet` |
| Stream a large file in chunks | `FeatureCollection.iter_features` |
| Build from Python data (records or columnar dict) | `FeatureCollection.from_records` |
| Wrap an existing `GeoDataFrame` | `FeatureCollection(gdf)` or `FeatureCollection.from_features(gdf)` |
| Inspect layers / schema without reading | `FeatureCollection.list_layers`, `.schema` |
| Attach per-vertex or centroid columns | `.with_coordinates()`, `.with_centroid()` |
| Tessellate points into Voronoi/Thiessen cells | `.voronoi(values=…, clip=…)` |
| Bin points into adaptive quad-tree cells with a per-cell aggregate | `.quadtree(column=…, agg=…, nmax=…)` |
| Concatenate two FCs safely (CRS-checked) | `.concat(other)` |
| Build raw geometries | `pyramids.feature.geometry.create_polygon` / `create_points` |
| Reproject coordinate arrays | `pyramids.base.crs.reproject_coordinates` |

## `clip` here means geometry, not values

`FeatureCollection.clip(mask)` cuts geometries to a mask extent — it is `geopandas`'
`GeoDataFrame.clip`, inherited rather than written here. That is **the opposite of what `clip`
means on the raster and mesh classes**, where it clamps values into `[min, max]` and `crop`
does the geometry (issue #1687):

| | clamp values | subset geometry |
|---|---|---|
| `Dataset`, `NetCDF`, `MeshDataset`, `DatasetCollection` | `.analysis.clip(min, max)` | `.spatial.crop(mask, bbox)` |
| `FeatureCollection` | — (no raster array to clamp) | `.clip(mask)`, `.clip_by_rect(...)` |

The split is deliberate and follows the ecosystem rather than fighting it: `geopandas` and
`rasterio` both spend `clip` on geometry, while `numpy` and `xarray` spend it on clamping, and
the raster side followed the latter. Overriding the inherited method would break every caller
reaching `GeoDataFrame.clip` through a `FeatureCollection`, and a vector collection has
attribute columns rather than a raster band, so a clamp has no natural meaning on it. Tracked
in #1852.

The same holds on the CLI: `pyramids vector clip` subsets geometry, while `pyramids raster clip`
and `pyramids mesh select clip` clamp values.

## Lazy / Dask reads

For files too large to load eagerly — multi-GB GeoParquet, cloud-hosted
vector tables, planet-scale datasets like Overture Maps — pyramids
offers a dask-backed path:

```python
from pyramids.feature import FeatureCollection

lfc = FeatureCollection.read_parquet(
    "s3://overturemaps-us-west-2/release/2024-07-22.0/theme=places/type=place",
    backend="dask",
    columns=["id", "names", "geometry"],
    bbox=(2.0, 48.8, 2.5, 49.0),
)
lfc.spatial_shuffle().sjoin(zones).compute()
```

The `backend="dask"` branch returns a `LazyFeatureCollection`
(a subclass of `dask_geopandas.GeoDataFrame`) whose partition-aware
ops (`to_crs`, `clip`, `sjoin`, `spatial_shuffle`) run lazily.

See [Lazy vector reads](../../tutorials/lazy/lazy-vector.md) for the full
guide: `spatial_shuffle` → `sjoin` pruning workflow, `compute` vs
`persist`, `to_parquet`, `compute_total_bounds`, and how to wire a
distributed scheduler with `pyramids.configure_lazy_vector`.

Install: `pip install 'pyramids-lazy[parquet]'`.

## Build a one-row FC from a bbox — `from_bbox`

`FeatureCollection.from_bbox((W, S, E, N), epsg=…)` is the shared
primitive behind `Dataset.spatial.crop(bbox=…)`, `Dataset.io.read_array(bbox=…)`,
and `DatasetCollection.crop(bbox=…)`. It returns a single-row FC whose
only geometry is the rectangular polygon — convenient when you want to
hand the same mask to multiple downstream operations, or when you need
the polygon for some other geopandas / shapely call.

```python
from pyramids.feature import FeatureCollection

mask = FeatureCollection.from_bbox((6.8, 50.3, 7.2, 50.6), epsg=4326)
mask.to_file("aoi.geojson")
```

`epsg` is required (a bbox without a CRS is ambiguous); the bbox must
satisfy `west < east` and `south < north`.

## FeatureCollection Class

::: pyramids.feature.FeatureCollection
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source
