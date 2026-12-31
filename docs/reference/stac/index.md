# STAC Subpackage

The `pyramids.stac` subpackage connects pyramids to the
[SpatioTemporal Asset Catalog](https://stacspec.org/) ecosystem — searching STAC
APIs, reading assets as pyramids `Dataset` / `NetCDF` objects, building cubes,
signing cloud credentials, and writing STAC Items back out. Everything is
**GDAL-native** (no rasterio, no labeled-array stack) and **duck-typed** over the STAC
Item/Asset contract, so `pystac` is never imported by pyramids itself — raw STAC
JSON dicts work as well as `pystac.Item` objects.

## Module layout

```mermaid
classDiagram
    class Signer {
        <<protocol>>
        +name
        +sign_request(request)
        +sign_item(item)
        +sign_href(href) str
        +gdal_env() dict
    }
    class AnonymousSigner
    class AWSRequesterPaysSigner
    class BearerTokenSigner
    Signer <|.. AnonymousSigner
    Signer <|.. AWSRequesterPaysSigner
    Signer <|.. BearerTokenSigner
```

## Public API at a glance

| Concern | Symbol | Page |
|---------|--------|------|
| Open a STAC API client | `open_client` | [Client & search](#client) |
| Typed item search | `search` (bbox/intersects/datetime/query/CQL2) | [Client & search](#search) |
| Read one asset → `Dataset`/`NetCDF` | `load_asset` · `which_engine` · `resolved_href` | [Assets](assets.md) |
| Read `proj`/`raster`/`eo` metadata (no file open) | `read_extension_metadata` | [Assets](assets.md) |
| Mosaic one asset across items (lazy VRT) | `build_vrt_from_stac` | [Assets](assets.md) |
| Item search, un-executed (hit count, paging) | `item_search` | [Client & search](#search) |
| Discover collections | `list_collections` · `search_collections` · `get_queryables` | [Search](#search) |
| Prefer an `alternate-assets` href | `preferred_asset_href` · `asset_alternate_href` | [Assets](assets.md) |
| Prefer an href and learn its media type | `preferred_asset_source` | [Assets](assets.md) |
| Verify an asset is reachable & well-typed | `verify_asset` | [Assets](assets.md) |
| Windowed read from an Item | `read_item_part` · `read_item_preview` · `read_item_point` | [Assets](assets.md) |
| Download assets (`[stac]` extra) | `download_item` · `download_item_collection` | [Assets](assets.md) |
| Serialize items ↔ GeoParquet (`[parquet]` extra) | `to_geoparquet` · `from_geoparquet` | [Assets](assets.md) |
| Interoperable stac-geoparquet 1.1 layout | `to_geoparquet_spec` · `from_geoparquet_spec` | [Assets](assets.md) |
| Cloud credentials (generic signers) | `Signer` protocol + concrete signers | [Signers](signers.md) |

Two STAC entry points live on the raster classes (documented there):

- **`DatasetCollection.from_stac(items, asset, *, patch_url, bbox, max_items, signer, groupby,
  alignment, tolerance, fusion, read, provenance)`** — build a time-stacked cube from STAC
  items (single asset → time stack, or a list of assets → band axis). `groupby` takes
  `"solar_day"`, `"id"`, `"time"`, any item **property key**, or a **callable**, and each
  group is mosaicked with `GroupFusion(method=...)`
  (`first`/`last`/`min`/`max`/`sum`/`count`/`mean`) or a custom
  `GroupFusion(fuse_func=...)`. `Alignment(grid=...)` matches a target grid,
  `AssetRead(rescale=True)` returns physical units, `AssetRead(cfg=...)` supplies missing
  metadata and band aliases, and `ReadTolerance(errors_as_nodata=True)` fills a nodata
  plane for an unreadable asset instead of losing the cube.
  See [DatasetCollection](../dataset/collection.md).
- **`DatasetCollection.from_point(lat, lon, *, collection, bands, start_date, end_date, edge_size, resolution)`**
  — a cubo-style point + edge-size convenience cube. See
  [DatasetCollection](../dataset/collection.md).
- **`Dataset.io.to_stac_item(item_id, *, asset_href, …, bands, footprint, extensions)`** —
  describe a raster as a STAC Item dict, with `BandMetadata` choosing how much per-band
  metadata is published, `Footprint` how the geometry and bbox are derived, and
  `StacExtensions` which extension blocks (`proj`, `raster`) are stamped. The moment and
  the asset's key, media type and roles can also be given as `ItemTime` and `ItemAsset`.
  See [I/O](../dataset/io.md).

## Install

`open_client` / `search` need the `[stac]` extra (which also bundles the optional
asset downloader `stac-asset`); `read_extension_metadata`, `load_asset`,
`build_vrt_from_stac`, `to_stac_item`, and the signers need only core pyramids:

```bash
pip install 'pyramids-core[stac]'           # client/search + download_item
pip install 'pyramids-core[stac,parquet]'   # + GeoParquet round-trip
```

See the [STAC tutorial](../../tutorials/stac.md) for an end-to-end walkthrough,
the [offline STAC notebook](../../examples/stac/stac-local.ipynb), and the
live-endpoint notebook for
[Earth Search](../../examples/stac/stac-cloud-earth-search.ipynb) (anonymous).

## Option objects

The frozen, all-defaulted groups that the entry points take. Each is re-exported
from `pyramids.stac`, so `from pyramids.stac import Alignment, Footprint` is the
import to use.

`SearchCriteria` is shared by `search`, `item_search` and `search_collections`;
`AssetSelection` and `DownloadPolicy` by the three `download_*` functions. These, and
`ItemTime` and `ItemAsset`, stand for keywords that the functions also still take one by
one. Use one form or the other for a group: passing both raises `ValueError`.

<a id="options"></a>

::: pyramids.dataset.stac_options
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source

## Client & search

<a id="client"></a>

::: pyramids.stac.client
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source

<a id="search"></a>

::: pyramids.stac.search
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source
