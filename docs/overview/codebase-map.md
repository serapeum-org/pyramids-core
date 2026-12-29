# Codebase Map

This page summarizes the main modules, key classes, and the public API surface
of the `pyramids` package.

## Packages and Modules

The main components and how they relate — data classes on top, the support layers they share
underneath:

```mermaid
flowchart TB
    subgraph DATA["data classes"]
        direction LR
        DS["<b>pyramids.dataset</b><br/>Dataset · DatasetCollection · RasterBase<br/>engines · ops · cog · merge"]
        NC["<b>pyramids.netcdf</b><br/>NetCDF · CF conventions · kerchunk"]
        UG["<b>pyramids.netcdf.ugrid</b><br/>MeshDataset · Mesh2d"]
        FC["<b>pyramids.feature</b><br/>FeatureCollection · Coords"]
    end

    ST["<b>pyramids.stac</b><br/>catalog search · asset loading · signers"]

    subgraph SUPPORT["support layers"]
        direction LR
        BASE["<b>pyramids.base</b><br/>crs · config · remote · file cache<br/>errors · protocols · RasterMeta"]
        IO["<b>pyramids._io · pyramids.io</b><br/>zip / gzip / tar · s3 / gs / az VSI<br/>format sniffing"]
        BM["<b>pyramids.basemap</b><br/>web-tile plot underlays"]
    end

    NC -->|extends| DS
    UG -->|interpolates to| DS
    ST -->|loads items into| DS
    FC -->|rasterize| DS
    DS -->|vectorize| FC
    DATA --> BASE
    DS & FC --> IO
```

- `pyramids.base`
  - Cross-cutting primitives shared across the raster and vector subpackages:
    - `pyramids.base.crs` — single source of truth for `osr.SpatialReference`
      construction (`sr_from_epsg`, `sr_from_wkt`, `create_sr_from_proj`,
      `epsg_from_wkt`, `reproject_coordinates`).
    - `pyramids.base._domain` — `is_no_data` / `inside_domain` helpers
      (NaN- / None-safe nodata domain masks).
    - `pyramids.base._file_manager` — pickle-safe `CachingFileManager` /
      `ThreadLocalFileManager` plus the process-global `FILE_CACHE` LRU.
    - `pyramids.base._raster_meta` — `RasterMeta` snapshot type (geobox + dtype
      + nodata) used by lazy paths.
    - `pyramids.base._dtypes`, `pyramids.base._catalog`, `pyramids.base._packing`,
      `pyramids.base._resampling`, `pyramids.base._color_interp`, `pyramids.base._band_layout`,
      `pyramids.base._optional_deps` — one shared concept each.
    - `pyramids.base._errors`, `pyramids.base.protocols`,
      `pyramids.base.remote`, `pyramids.base.config`, `pyramids.base._locks`.
- `pyramids.dataset`
  - Raster data subpackage: `Dataset` (concrete GeoTIFF wrapper),
    `DatasetCollection` (temporal stack), and `RasterBase` (ABC). Engine
    collaborators live under `pyramids.dataset.engines.*`. Free-function
    helpers under `pyramids.dataset.ops.*` (focal, zarr, zonal,
    reproject, vectorize, io). Merge entry points in
    `pyramids.dataset.merge`. Reduction op dispatcher in
    `pyramids.dataset._reduce_ops`.
- `pyramids.dataset.engines`
  - The ten `Dataset` engines: `ds.io`, `ds.spatial`, `ds.bands`, `ds.analysis`, `ds.cell`,
    `ds.vector`, `ds.cog`, `ds.georef`, `ds.terrain` and `ds.glyph`. Each accessor builds its
    engine on access, and the engine holds a reference to the dataset. Which class owns an
    operation is in [ADR-0008](../adr/0008-engine-ownership.md).
- `pyramids.dataset.cog`
  - COG creation options, validate / write helpers backing `ds.cog`.
- `pyramids.netcdf`
  - `NetCDF` (extends Dataset for NetCDF files, classic + multidimensional),
    plus CF-convention support, kerchunk side-cars, and an MFDataset reader.
  - `pyramids.netcdf.ugrid` — `MeshDataset` (UGRID-1.0 unstructured meshes,
    triangles / quads / mixed) and an interpolation pathway to `Dataset`.
- `pyramids.feature`
  - `FeatureCollection` (GeoPandas + OGR DataSource hybrid) and the
    `Coords` / `GeometryCoords` value-object classes that replace the old
    static-method shims.
- `pyramids.stac`
  - STAC catalog access: `open_client` / `search` (pystac-client wrappers),
    `load_asset` / `download_item` for reading assets into `Dataset` (and
    `DatasetCollection.from_stac` for temporal stacks), `build_vrt_from_stac`,
    GeoParquet item I/O (`to_geoparquet` / `from_geoparquet`), and the signer
    family (`Signer`, `AnonymousSigner`, `BearerTokenSigner`,
    `AWSRequesterPaysSigner`) for authenticated cloud reads. Requires the
    `[stac]` extra.
- `pyramids.basemap`
  - `add_basemap` / `get_provider` — thin wrappers over `cleopatra.basemap`
    (the `[viz]` extra's `cleopatra[tiles]`) for web-tile plot underlays.
- `pyramids._io`
  - Compressed-archive (zip/gzip/tar) and remote-URL (`s3://`, `gs://`,
    `az://`, `http(s)://`, `file://`) handling via GDAL's virtual
    filesystem.

## Key Public Classes

- `pyramids.dataset.Dataset`
- `pyramids.dataset.DatasetCollection`
- `pyramids.netcdf.NetCDF`
- `pyramids.netcdf.ugrid.MeshDataset`
- `pyramids.feature.FeatureCollection`

## Representative Public API

- `Dataset`
  - Constructors: `read_file(path, read_only=True)`, `from_array(arr, ...)`,
    `dataset_like(template, ...)`.
  - Engines: `ds.io`, `ds.spatial`, `ds.bands`, `ds.analysis`, `ds.cell`, `ds.vector`, `ds.cog`,
    `ds.georef`, `ds.terrain`, `ds.glyph` — since 0.90.0 these accessors are the API, not a layer
    behind facades.
  - I/O: `ds.io.read_array(band=None, window=None)`, `ds.io.to_file(path, ...)`,
    `ds.cog.to_cog(path, ...)`, `ds.cog.is_cog`, `ds.cog.validate_cog()`.
  - Spatial: `ds.spatial.crop(mask)`, `.to_crs(crs)`, `.align(reference)`, `.resample(...)`.
  - Data: `ds.analysis.apply(ufunc)`.
- `DatasetCollection`
  - Constructors: `from_files(paths)`, `from_stac(items, ...)`.
  - Lazy stack: `data` (dask `(T, B, R, C)` array), `iloc(i)`, `head/tail/first/last`.
  - Per-timestep ops: `crop`, `to_crs`, `align`, `apply` — all `inplace=False` by default.
  - Reductions: `mean / sum / min / max / std / var` (nan-aware via dask).
  - Groupby: `cube.groupby(labels).mean()` etc.
  - I/O: `to_file(path)`, `to_zarr(...)`, `to_kerchunk(...)`, `merge(dst)`.
- `FeatureCollection`
  - Constructors: `read_file(path)`, from a `GeoDataFrame`.
  - I/O: `to_file(path, driver="geojson")`.
  - Geometry helpers (free functions in `pyramids.feature.geometry` re-exported
    at package level for one-shot use): `create_polygon`, `create_point`,
    `multi_geometry_handler`, `xy`, etc.

## Data Flow (High Level)

- External data (GeoTIFF / ASC / NetCDF / Vector) → `pyramids._io` /
  `pyramids.base.remote` parsers → `Dataset` / `NetCDF` / `FeatureCollection` /
  `MeshDataset` instances.
- `DatasetCollection` orchestrates collections of `Dataset` for temporal
  / spatial ops; the cube is lazy by default (per-timestep gdal handles
  open on demand, dask graph for time-axis ops).
- Outputs → `to_file` / `to_zarr` / `to_kerchunk` / `to_cog` /
  `merge` / `to_geodataframe` / `to_dataset`.

See the Architecture section for diagrams and deeper internals, and the API
Reference for exhaustive signatures.

## Class & Dependency Graph

High-level Mermaid class diagram showing the main modules and primary classes,
plus key dependencies between them.

```mermaid
classDiagram
  class RasterBase {
    <<abstract>>
    +read_file(path, read_only)
  }
  class Dataset {
    +io
    +spatial
    +bands
    +analysis
    +cell
    +vector
    +cog
    +georef
    +terrain
    +glyph
    +read_file(path)
  }
  class NetCDF {
    +variables
    +get_variable(name)
    +read_array(band, window, unpack)
    +time_stamp
  }
  class MeshDataset {
    +mesh
    +io / spatial / vector / glyph
    +read_file(path)
  }
  class DatasetCollection {
    +data
    +datasets
    +iloc(i)
    +mean / sum / min / max / std / var
    +groupby(labels)
    +crop / to_crs / align / apply
    +to_file / to_zarr / to_kerchunk / merge
  }
  class FeatureCollection {
    +read_file(path)
    +to_file(path, driver)
    +epsg
    +total_bounds
  }
  class _Engine {
    <<abstract>>
    -_ds
  }
  class IO
  class Spatial
  class Bands
  class Analysis
  class Cell
  class Vector
  class COG

  RasterBase <|-- Dataset
  Dataset <|-- NetCDF
  _Engine <|-- IO
  _Engine <|-- Spatial
  _Engine <|-- Bands
  _Engine <|-- Analysis
  _Engine <|-- Cell
  _Engine <|-- Vector
  _Engine <|-- COG
  Dataset *-- "1" IO : ds.io
  Dataset *-- "1" Spatial : ds.spatial
  Dataset *-- "1" Bands : ds.bands
  Dataset *-- "1" Analysis : ds.analysis
  Dataset *-- "1" Cell : ds.cell
  Dataset *-- "1" Vector : ds.vector
  Dataset *-- "1" COG : ds.cog
  DatasetCollection o-- "N" Dataset : per-timestep
  MeshDataset ..> Dataset : interpolate
  FeatureCollection ..> Dataset : rasterize
  Dataset ..> FeatureCollection : vectorize
```

Notes:
- An engine holds a reference to its dataset, and the dataset stores no engine, so there is no
  cycle and a dropped dataset releases its GDAL handle at once. See
  `pyramids.dataset.engines._base._Engine`.
- The `pyramids.base.*` helpers (CRS, file manager, domain mask, raster
  meta) are used by every concrete class and engine but elided from this
  diagram for clarity.
