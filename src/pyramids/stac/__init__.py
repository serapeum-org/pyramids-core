"""Read STAC catalogs with GDAL: search, sign, open, mosaic, and describe.

pyramids consumes STAC without depending on `pystac`: Items and Assets are
duck-typed (a `pystac.Item` and a raw STAC-JSON dict are read identically), and
every asset resolves to a GDAL-backed :class:`~pyramids.dataset.Dataset`.

Search and discovery, and authentication:

- :func:`search` — a typed item search bounded at the API (AOI, time, CQL2),
  returning the matched `ItemCollection`.
- :func:`item_search` — the same query left **unexecuted**, so the total hit
  count (`.matched()`) and page-by-page iteration stay available.
- :func:`list_collections` / :func:`search_collections` — what the endpoint
  publishes: every collection it advertises, or the subset the API itself
  narrows to (free text, bbox, time, CQL2).
- :func:`get_queryables` — the JSON Schema of the fields a CQL2 `filter` may
  reference, endpoint-wide or merged over named collections.
- :func:`open_client` — open a `pystac-client` Client with a signer wired into
  both of its hooks (requires the `[stac]` extra).
- :class:`Signer` — the three-boundary signing protocol (search request, item
  rewrite, asset read), with :class:`AnonymousSigner` for public catalogs,
  :class:`AWSRequesterPaysSigner` for Requester-Pays buckets, and
  :class:`BearerTokenSigner` for token-authenticated hosts.

Reading assets:

- :func:`load_asset` — open one asset as a `Dataset` / `NetCDFBase`, dispatched by
  media type (COG/GeoTIFF, JPEG2000, NetCDFBase, GRIB, Zarr).
- :func:`which_engine` / :func:`resolved_href` — the read-free companions: which
  reader would be used, and what href would be opened.
- :func:`verify_asset` — pre-flight an href with one HEAD: is it reachable, and
  are its bytes the media type the catalog claims? Reports an
  :class:`AssetVerificationWarning`, or raises under `strict`.
- :func:`read_item_part` / :func:`read_item_preview` / :func:`read_item_point` /
  :func:`read_item_feature` — item-level **windowed** reads: a bbox, a
  whole-asset thumbnail, one coordinate, or a geometry's bounding window. Each
  is decimated from the asset's overviews rather than read whole.
- :data:`STAC_WINDOW_CRS` — the CRS those windows are stated in by default
  (EPSG:4326, STAC's lon/lat); pass `bbox_crs=None` to use the raster's own
  coordinates instead.
- :func:`geometry_bounds` — the envelope :func:`read_item_feature` windows on,
  taken from a shapely geometry, a GeoJSON `Feature` / `FeatureCollection` /
  `GeometryCollection`, or a bare `coordinates` nesting.
- :func:`build_vrt_from_stac` — mosaic one asset across many items into a lazy
  VRT-backed `Dataset` that reads its sources on demand.
- :func:`download_item` / :func:`download_item_collection` /
  :func:`download_collection` — fetch assets to local files instead, one Item,
  a whole ItemCollection, or a Collection's own assets (requires the `[stac]`
  extra).
- :class:`AssetMetadataWarning` — a `cfg` override `load_asset` could not apply,
  because the asset already declares it or its reader cannot be stamped.

Item metadata:

- :func:`read_extension_metadata` — the `proj` / `raster` / `eo` grid and band
  metadata, read from the Item JSON without opening any asset.
- :func:`preferred_asset_href` / :func:`asset_alternate_href` — read the
  `alternate-assets` extension: the href a preference selects (an `s3://` mirror
  over the public HTTPS copy), with the canonical href as the fallback.
- :func:`preferred_asset_source` — the same choice as
  :func:`preferred_asset_href`, reporting the selected location's media type
  alongside its href, so a reader knows which format it is about to open.
- :func:`asset_field` — read one field off an asset, whether it is a raw dict
  key or a `pystac.Asset`'s `extra_fields` entry; the extension point every
  `proj` / `raster` / `eo` read above goes through.
- :func:`affine_to_geotransform` / :func:`geotransform_to_affine` — convert
  between a STAC `proj:transform` affine and a GDAL geotransform.
- :func:`parse_number` — coerce a STAC numeric field, honouring the
  `raster` extension's `"nan"` / `"inf"` spellings.
- :func:`to_geoparquet` / :func:`from_geoparquet` — round-trip an
  ItemCollection through a spatially-filterable GeoParquet file. Two layouts:
  one JSON-blob column by default, or `spec=True` for the STAC-GeoParquet spec
  layout; a read auto-detects which one a file uses.
- :func:`to_geoparquet_spec` / :func:`from_geoparquet_spec` — that spec layout
  on its own, one typed column per STAC field, for the readers that query it
  (DuckDB, `geopandas.read_parquet(bbox=...)`).

To build a time-stacked cube from many items use
:meth:`pyramids.dataset.DatasetCollection.from_stac`; to describe a raster as a
STAC Item, :meth:`pyramids.dataset.engines.io._IO.to_stac_item`. Both take their
options as frozen, all-defaulted option objects, one per concern, so neither
signature is a flat wall of flags:

- :class:`BandMetadata` — how much per-band metadata an Item's asset publishes:
  the `statistics` / `histogram` / `eo:bands` blocks that make GDAL look at the
  raster's bands.
- :class:`Footprint` — how an Item's geometry and bbox are derived from a
  dataset's extent (bounding rectangle or valid-pixel polygon) and rounded.
- :class:`StacExtensions` — which extension blocks (`proj`, `raster`) get
  stamped onto the emitted Item.
- :class:`ItemTime` / :class:`ItemAsset` — the moment or range an Item covers, and
  the key, media type and roles of its asset. Also accepted as separate keywords.
- :class:`Alignment` — which grid a cube's pixels land on, and how they get
  there (target grid, whether to resample, which algorithm).
- :class:`ReadTolerance` — what to do with an Item whose asset is not usable: a
  key the Item never declared, or one that will not open.
- :class:`GroupFusion` — how a group's overlapping pixels resolve into one
  timestep (a mosaic method, or an in-place fuser that replaces it).
- :class:`AssetRead` — how each asset's values and metadata are normalised on
  the way in (rescaling to physical units, `stac_cfg` overrides and aliases).
- :class:`CubeProvenance` — what STAC metadata rides along on the built cube
  (the per-timestep property table, and `eo:bands`-derived band names).

The searches and downloads above also take their shared options either as separate
keywords or as objects:

- :class:`SearchCriteria` — what a search matches and how the API returns it, for
  :func:`search`, :func:`item_search` and :func:`search_collections`.
- :class:`AssetSelection` / :class:`DownloadPolicy` — which assets a download
  fetches, and how, for the three `download_*` functions.

Where STAC code belongs, from the bottom up. Each layer imports only the ones above
it in this list:

- `pyramids.base._stac_item` and `pyramids.base._stac_extensions` read what an Item
  or Asset says: its fields, bbox, times, media type and extension metadata. They
  open nothing.
- `pyramids.dataset` turns resolved assets into a `Dataset` or a
  `DatasetCollection`, and describes a dataset as an Item. That is `_stac.py`,
  `_stac_config.py` (rescaling and `stac_cfg` overrides) and `stac_options.py` (the
  option objects above, which this package re-exports).
- `pyramids.stac` is the catalog side: searching, signing, choosing a reader for an
  asset, downloading and GeoParquet.

So this package imports `pyramids.dataset`, and `pyramids.dataset` does not import
this package. The one exception is `DatasetCollection.from_point`, which has to search
a catalog and imports :func:`search` when it is called.

Provider-specific signers that hardcode a single Earth-observation catalog
(Microsoft Planetary Computer, NASA Earthdata, Copernicus CDSE) live in
earthlens, which implements the :class:`Signer` protocol downstream.
"""

from __future__ import annotations

from pyramids.base._stac_extensions import (
    affine_to_geotransform,
    geotransform_to_affine,
    parse_number,
    read_extension_metadata,
)
from pyramids.base._stac_item import (
    asset_alternate_href,
    asset_field,
    preferred_asset_href,
    preferred_asset_source,
)
from pyramids.dataset._stac_config import AssetMetadataWarning
from pyramids.dataset.stac_options import (
    Alignment,
    AssetRead,
    AssetSelection,
    BandMetadata,
    CubeProvenance,
    DownloadPolicy,
    Footprint,
    GroupFusion,
    ItemAsset,
    ItemTime,
    ReadTolerance,
    SearchCriteria,
    StacExtensions,
)
from pyramids.stac._geoparquet import (
    from_geoparquet,
    from_geoparquet_spec,
    to_geoparquet,
    to_geoparquet_spec,
)
from pyramids.stac._loader import (
    AssetVerificationWarning,
    load_asset,
    resolved_href,
    verify_asset,
    which_engine,
)
from pyramids.stac._vrt import build_vrt_from_stac
from pyramids.stac._windowed import (
    STAC_WINDOW_CRS,
    geometry_bounds,
    read_item_feature,
    read_item_part,
    read_item_point,
    read_item_preview,
)
from pyramids.stac.client import open_client
from pyramids.stac.collections import (
    get_queryables,
    list_collections,
    search_collections,
)
from pyramids.stac.download import (
    download_collection,
    download_item,
    download_item_collection,
)
from pyramids.stac.search import item_search, search
from pyramids.stac.signers import (
    AnonymousSigner,
    AWSRequesterPaysSigner,
    BearerTokenSigner,
    Signer,
)

__all__ = [
    "AWSRequesterPaysSigner",
    "Alignment",
    "AnonymousSigner",
    "AssetMetadataWarning",
    "AssetRead",
    "AssetSelection",
    "AssetVerificationWarning",
    "BandMetadata",
    "BearerTokenSigner",
    "CubeProvenance",
    "DownloadPolicy",
    "Footprint",
    "GroupFusion",
    "ItemAsset",
    "ItemTime",
    "ReadTolerance",
    "STAC_WINDOW_CRS",
    "SearchCriteria",
    "Signer",
    "StacExtensions",
    "affine_to_geotransform",
    "asset_alternate_href",
    "asset_field",
    "build_vrt_from_stac",
    "download_collection",
    "download_item",
    "download_item_collection",
    "from_geoparquet",
    "from_geoparquet_spec",
    "geometry_bounds",
    "geotransform_to_affine",
    "get_queryables",
    "item_search",
    "list_collections",
    "load_asset",
    "open_client",
    "parse_number",
    "preferred_asset_href",
    "preferred_asset_source",
    "read_extension_metadata",
    "read_item_feature",
    "read_item_part",
    "read_item_point",
    "read_item_preview",
    "resolved_href",
    "search",
    "search_collections",
    "to_geoparquet",
    "to_geoparquet_spec",
    "verify_asset",
    "which_engine",
]
