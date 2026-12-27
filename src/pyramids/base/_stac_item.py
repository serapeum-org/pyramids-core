"""Duck-typed accessors for STAC Items and Assets (no pystac dependency).

Both :mod:`pyramids.stac._loader` (asset → reader dispatch) and
:mod:`pyramids.dataset._stac` (ItemCollection → :class:`DatasetCollection`)
need to read the same fields off a STAC Item / Asset that may be a
:class:`pystac.Item` / :class:`pystac.Asset` object **or** a raw STAC JSON
dict. Before this module those two readers each carried their own
`getattr`-then-dict-fallback resolver, which duplicated the contract and
risked drifting apart.

Centralising the access here gives one duck-typed contract:

* :class:`pystac.Item` / :class:`pystac.Asset` objects (attribute access:
  `item.assets`, `asset.href`, `asset.media_type`, `asset.extra_fields`).
* Raw STAC JSON dicts (`item["assets"]`, `asset["href"]`, `asset["type"]`,
  and extension fields as top-level keys on the asset dict).

pyramids does **not** import or depend on pystac. The extension-field accessor
(:func:`asset_field`) is the extension point for reading `proj` / `raster` /
`eo` metadata (PB-1).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from pyramids.base._bbox import Bbox
from pyramids.base._errors import StacAssetError, UnsupportedAssetError

_GEOTIFF_EXTS = (".tif", ".tiff")
_JP2_EXTS = (".jp2", ".jpx")
_NETCDF_EXTS = (".nc", ".nc4", ".cdf")
_GRIB_EXTS = (".grib", ".grib2", ".grb", ".grb2")
_ZARR_EXTS = (".zarr",)

# Media-type prefix -> reader. Matched on a normalized lowercase *prefix* (via
# str.startswith) rather than a bare substring, so a vendor media type that
# merely contains e.g. "zarr" cannot mis-route (L4). The prefix sets are
# disjoint, so iteration order is irrelevant. "image/tiff" as a prefix also
# catches the COG profile string "image/tiff; application=geotiff; ...".
_MEDIA_TYPE_ENGINES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gdal", ("image/tiff", "image/geotiff", "image/vnd.stac.geotiff")),
    ("gdal", ("image/jp2", "image/jpeg2000", "image/jpx")),
    ("grib", ("application/wmo-grib2", "application/x-grib", "application/grib")),
    ("netcdf", ("application/x-netcdf", "application/netcdf")),
    ("zarr", ("application/vnd+zarr", "application/vnd.zarr", "application/zarr")),
)

# Href extension -> reader (fallback used when the media type is absent or
# unrecognised). GDAL reads both GeoTIFF and JPEG2000.
_EXTENSION_ENGINES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("grib", _GRIB_EXTS),
    ("netcdf", _NETCDF_EXTS),
    ("zarr", _ZARR_EXTS),
    ("gdal", _GEOTIFF_EXTS + _JP2_EXTS),
)


def item_id(item: Any) -> Any:
    """Return a STAC Item's id for error messages, or `"?"` when absent.

    Args:
        item: A STAC Item (pystac object or raw dict).

    Returns:
        The item id (`item.id` or `item["id"]`), or `"?"` when neither is set.

    Examples:
        - A raw dict item exposes its id:
            ```python
            >>> from pyramids.base._stac_item import item_id
            >>> item_id({"id": "scene-1", "assets": {}})
            'scene-1'

            ```
        - A missing id falls back to a placeholder:
            ```python
            >>> item_id({"assets": {}})
            '?'

            ```
    """
    iid = getattr(item, "id", None)
    if iid is None and isinstance(item, dict):
        iid = item.get("id", "?")
    return iid if iid is not None else "?"


def item_properties(item: Any) -> Mapping[str, Any]:
    """Return a STAC Item's `properties` mapping (empty when absent).

    Args:
        item: A STAC Item (pystac object or raw dict).

    Returns:
        The item's `properties` mapping, or an empty dict when not present.

    Examples:
        - Properties carry item-level extension fields (e.g. `proj:epsg`):
            ```python
            >>> from pyramids.base._stac_item import item_properties
            >>> item_properties({"properties": {"proj:epsg": 32633}})["proj:epsg"]
            32633

            ```
        - A property-less item yields an empty mapping:
            ```python
            >>> item_properties({"id": "x"})
            {}

            ```
    """
    props = getattr(item, "properties", None)
    if props is None and isinstance(item, dict):
        props = item.get("properties")
    return props or {}


def item_bbox(item: Any) -> Sequence[float] | None:
    """Return a STAC Item's `bbox`, or `None` when absent.

    A STAC bbox is WGS84 by spec and is either 2D (`[west, south, east, north]`)
    or 3D (`[west, south, min_elev, east, north, max_elev]`). This accessor only
    locates it on either item shape and returns whatever is there, an empty or
    malformed box included; :func:`checked_item_bbox` and
    :func:`item_horizontal_bounds` interpret it.

    Args:
        item: A STAC Item (pystac object or raw dict).

    Returns:
        The bbox sequence, or `None` when the item carries none.

    Examples:
        - A raw dict item exposes its bbox:
            ```python
            >>> from pyramids.base._stac_item import item_bbox
            >>> item_bbox({"bbox": [1.0, 2.0, 3.0, 4.0]})
            [1.0, 2.0, 3.0, 4.0]

            ```
        - A bbox-less item returns None:
            ```python
            >>> item_bbox({"id": "x"}) is None
            True

            ```
        - A 3D bbox comes back with its elevation members intact:
            ```python
            >>> item_bbox({"bbox": [1.0, 2.0, 0.0, 3.0, 4.0, 100.0]})[2]
            0.0

            ```

    See Also:
        - :func:`item_properties`: the sibling accessor for item-level
          extension fields.
        - :func:`item_horizontal_bounds`: reduces either bbox length to
          `(west, south, east, north)`.
    """
    bbox = getattr(item, "bbox", None)
    if bbox is None and isinstance(item, dict):
        bbox = item.get("bbox")
    return bbox


def _require_bbox_length(bbox: Sequence[Any], owner: str) -> None:
    """Refuse a bbox that is neither 2D nor 3D.

    Args:
        bbox: The bbox sequence.
        owner: What the bbox belongs to, opening the error message.

    Raises:
        ValueError: `bbox` has neither 4 nor 6 elements.
    """
    if len(bbox) not in (4, 6):
        raise ValueError(
            f"{owner} must have 4 (2D) or 6 (3D) elements, got {len(bbox)}: "
            f"{list(bbox)!r}"
        )


def horizontal_bounds(bbox: Sequence[float], owner: str = "bbox") -> Bbox:
    """Extract `(west, south, east, north)` from a 2D or 3D bbox.

    A GeoJSON / STAC bbox (RFC 7946 §5) is `[west, south, east, north]` in 2D
    and `[west, south, min_elev, east, north, max_elev]` in 3D. The horizontal
    members are the first two values and the two values starting at the midpoint,
    so one rule covers both lengths.

    Args:
        bbox: A bbox sequence of length 4 (2D) or 6 (3D).
        owner: What the bbox belongs to, opening the error message.

    Returns:
        The `(west, south, east, north)` horizontal extent as floats.

    Raises:
        ValueError: `bbox` has neither 4 nor 6 elements, or one of its
            horizontal members is not a number.

    Examples:
        - A 3D bbox loses its elevation members:
            ```python
            >>> from pyramids.base._stac_item import horizontal_bounds
            >>> horizontal_bounds([1, 2, 0, 3, 4, 100])
            (1.0, 2.0, 3.0, 4.0)

            ```
        - Any other length is refused:
            ```python
            >>> horizontal_bounds([1, 2, 3])
            Traceback (most recent call last):
                ...
            ValueError: bbox must have 4 (2D) or 6 (3D) elements, got 3: [1, 2, 3]

            ```
    """
    _require_bbox_length(bbox, owner)
    half = len(bbox) // 2
    try:
        west, south, east, north = (
            float(value) for value in (bbox[0], bbox[1], bbox[half], bbox[half + 1])
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{owner} has a horizontal member that is not a number: {list(bbox)!r}"
        ) from exc
    return west, south, east, north


def _bbox_owner(item: Any) -> str:
    """Return the words naming an item's bbox in an error message."""
    return f"STAC item {item_id(item)!r} bbox"


def checked_item_bbox(item: Any) -> list[Any] | None:
    """Return a STAC Item's bbox as a list, or `None` when it declares no extent.

    A missing, null and empty bbox all mean the same thing — real catalogs emit
    each of them — so every reader that goes through here treats them alike
    instead of deciding the empty case for itself.

    Args:
        item: A STAC Item (pystac object or raw dict).

    Returns:
        The bbox values, elevation members included, or `None` when the item
        carries no bbox or an empty one.

    Raises:
        ValueError: The bbox has neither 4 nor 6 elements. The message names the
            item.

    Examples:
        - An empty bbox is the same as none at all:
            ```python
            >>> from pyramids.base._stac_item import checked_item_bbox
            >>> checked_item_bbox({"id": "a", "bbox": []}) is None
            True

            ```
        - A malformed one is refused by name:
            ```python
            >>> checked_item_bbox({"id": "a", "bbox": [1, 2]})
            Traceback (most recent call last):
                ...
            ValueError: STAC item 'a' bbox must have 4 (2D) or 6 (3D) elements, got 2: [1, 2]

            ```
    """
    bbox = item_bbox(item)
    checked: list[Any] | None = None
    if bbox is not None and len(bbox) > 0:
        _require_bbox_length(bbox, _bbox_owner(item))
        checked = list(bbox)
    return checked


def item_horizontal_bounds(item: Any) -> Bbox | None:
    """Return a STAC Item's `(west, south, east, north)`, or `None` without a bbox.

    Args:
        item: A STAC Item (pystac object or raw dict).

    Returns:
        The horizontal extent as floats, or `None` when the item carries no bbox
        or an empty one (see :func:`checked_item_bbox`).

    Raises:
        ValueError: The bbox has neither 4 nor 6 elements, or a horizontal
            member that is not a number. The message names the item.

    Examples:
        - Elevation members are dropped:
            ```python
            >>> from pyramids.base._stac_item import item_horizontal_bounds
            >>> item_horizontal_bounds({"id": "a", "bbox": [1, 2, 0, 3, 4, 100]})
            (1.0, 2.0, 3.0, 4.0)

            ```
        - An item without an extent gives None:
            ```python
            >>> item_horizontal_bounds({"id": "a", "bbox": []}) is None
            True

            ```
    """
    bbox = checked_item_bbox(item)
    return None if bbox is None else horizontal_bounds(bbox, _bbox_owner(item))


def get_assets(item: Any) -> Mapping[str, Any] | None:
    """Return a STAC Item's `assets` mapping, or `None` when absent.

    Args:
        item: A STAC Item (pystac object or raw dict).

    Returns:
        The assets mapping (asset key → asset object/dict), or `None`.

    Examples:
        - A raw item exposes its assets mapping:
            ```python
            >>> from pyramids.base._stac_item import get_assets
            >>> sorted(get_assets({"assets": {"B04": {"href": "b04.tif"}}}))
            ['B04']

            ```
        - An item without assets returns None:
            ```python
            >>> get_assets({"id": "x"}) is None
            True

            ```
    """
    assets = getattr(item, "assets", None)
    if assets is None and isinstance(item, dict):
        assets = item.get("assets")
    return assets


def get_asset(item: Any, asset_key: str) -> Any:
    """Return the named asset object/dict on a STAC Item.

    Args:
        item: A STAC Item (pystac object or raw dict).
        asset_key: The asset key to look up (e.g. `"B04"`, `"visual"`).

    Returns:
        The asset (a `pystac.Asset` or a raw asset dict).

    Raises:
        StacAssetError: The asset key is absent from the item (subclasses
            :class:`KeyError`, so `except KeyError:` still catches it).

    Examples:
        - Resolve a named asset dict:
            ```python
            >>> from pyramids.base._stac_item import get_asset
            >>> get_asset({"assets": {"B04": {"href": "b04.tif"}}}, "B04")["href"]
            'b04.tif'

            ```
        - A missing asset raises an error that lists what is available:
            ```python
            >>> get_asset({"assets": {"B04": {"href": "x"}}}, "B99")
            Traceback (most recent call last):
                ...
            pyramids.base._errors.StacAssetError: "asset 'B99' not found on STAC item ?; available: ['B04']"

            ```
    """
    assets = get_assets(item)
    if assets is None or asset_key not in assets:
        raise StacAssetError(
            f"asset {asset_key!r} not found on STAC item {item_id(item)}; "
            f"available: {list(assets or [])}"
        )
    return assets[asset_key]


def asset_href(asset: Any, *, item: Any = None, asset_key: str | None = None) -> str:
    """Return an asset's `href` as a string.

    Args:
        asset: A STAC Asset (pystac object with `.href`, or a dict with
            `"href"`).
        item: The owning Item, used only to enrich the error message.
        asset_key: The asset key, used only to enrich the error message.

    Returns:
        The asset href as a string.

    Raises:
        StacAssetError: The asset has no href (subclasses :class:`KeyError`).

    Examples:
        - Read the href from a dict asset:
            ```python
            >>> from pyramids.base._stac_item import asset_href
            >>> asset_href({"href": "s3://b/scene.tif", "type": "image/tiff"})
            's3://b/scene.tif'

            ```
        - A href-less asset raises a descriptive error:
            ```python
            >>> asset_href({"type": "image/tiff"}, asset_key="B04")
            Traceback (most recent call last):
                ...
            pyramids.base._errors.StacAssetError: "asset 'B04' on STAC item ? has no 'href'"

            ```
    """
    href = getattr(asset, "href", None)
    if href is None and isinstance(asset, dict):
        href = asset.get("href")
    if href is None:
        raise StacAssetError(
            f"asset {asset_key!r} on STAC item {item_id(item)} has no 'href'"
        )
    return str(href)


def asset_alternate_entry(asset: Any, name: str) -> Mapping[str, Any] | None:
    """Return the `alternate-assets` entry under `name`, or `None` when absent.

    The entry is a whole object, not just an href: the extension lets each
    alternate carry its own properties (`title`, `type`, `roles`, ...). Reading
    it once keeps the href and the media type of a given location together —
    which is what :func:`preferred_asset_source` needs.

    Args:
        asset: A STAC Asset (pystac object or raw dict).
        name: The alternate key to look up (e.g. `"s3"`, `"gs"`).

    Returns:
        The entry mapping, or `None` when the asset carries no `alternate`
        block, no entry under `name`, or a non-mapping entry.

    Examples:
        - Read a typed `s3` mirror's whole entry:
            ```python
            >>> from pyramids.base._stac_item import asset_alternate_entry
            >>> asset = {
            ...     "href": "https://h/a.tif",
            ...     "alternate": {"s3": {"href": "s3://b/a", "type": "application/vnd+zarr"}},
            ... }
            >>> asset_alternate_entry(asset, "s3")["type"]
            'application/vnd+zarr'

            ```
        - An absent alternate answers `None`:
            ```python
            >>> asset_alternate_entry(asset, "gs") is None
            True

            ```
    """
    alternate = asset_field(asset, "alternate")
    entry: Any = None
    if isinstance(alternate, Mapping):
        entry = alternate.get(name)
    return entry if isinstance(entry, Mapping) else None


def asset_alternate_href(asset: Any, name: str) -> str | None:
    """Return `asset["alternate"][name]["href"]`, or `None` when absent.

    Reads the STAC `alternate-assets` extension, which publishes the same data
    at several locations — typically a public `https` href next to an `s3`
    mirror that is cheaper (or the only readable one) from inside the cloud
    region hosting it.

    Resolution goes through :func:`asset_field`, so the block is found both as a
    top-level `"alternate"` key on a raw asset dict and in a `pystac.Asset`'s
    `extra_fields`.

    Args:
        asset: A STAC Asset (pystac object or raw dict).
        name: The alternate key to look up (e.g. `"s3"`, `"gs"`).

    Returns:
        The alternate href as a string, or `None` when the asset carries no
        `alternate` block, no entry under `name`, or an entry without an href.

    Examples:
        - Read an `s3` mirror published beside the canonical href:
            ```python
            >>> from pyramids.base._stac_item import asset_alternate_href
            >>> asset = {
            ...     "href": "https://h/a.tif",
            ...     "alternate": {"s3": {"href": "s3://b/a.tif"}},
            ... }
            >>> asset_alternate_href(asset, "s3")
            's3://b/a.tif'

            ```
        - An absent alternate answers `None` rather than raising:
            ```python
            >>> asset_alternate_href(asset, "gs") is None
            True

            ```

    See Also:
        - :func:`preferred_asset_href`: picks an alternate with the canonical
          href as the fallback.
    """
    entry = asset_alternate_entry(asset, name)
    href = None if entry is None else entry.get("href")
    return str(href) if href else None


def preferred_asset_href(
    asset: Any,
    alternate: str | Sequence[str] | None = None,
    *,
    item: Any = None,
    asset_key: str | None = None,
) -> str:
    """Return the first available alternate href, else the canonical `href`.

    `alternate` is a *preference*, never a requirement: an asset that publishes
    no `alternate` block, or none under the requested keys, falls back to its
    canonical href silently. That keeps a single call site working across a
    mixed item collection where only some assets carry the extension.

    pyramids accepts one key or an ordered sequence of them; stac-asset's
    `Config.alternate_assets` is always a list. Passing a bare string here is
    the single-key spelling of a one-element list, not a different contract.

    Args:
        asset: A STAC Asset (pystac object or raw dict).
        alternate: An alternate key (`"s3"`) or keys in preference order
            (`["s3", "gs"]`). `None` (the default) uses the canonical href.
        item: The owning Item, used only to enrich the error message.
        asset_key: The asset key, used only to enrich the error message.

    Returns:
        The preferred href as a string.

    Raises:
        StacAssetError: No alternate matched and the asset has no canonical
            `href` (subclasses :class:`KeyError`).

    Examples:
        - A requested alternate wins over the canonical href:
            ```python
            >>> from pyramids.base._stac_item import preferred_asset_href
            >>> asset = {
            ...     "href": "https://h/a.tif",
            ...     "alternate": {"s3": {"href": "s3://b/a.tif"}},
            ... }
            >>> preferred_asset_href(asset, "s3")
            's3://b/a.tif'

            ```
        - The first key that resolves wins, and an unmatched preference falls
          back to the canonical href:
            ```python
            >>> preferred_asset_href(asset, ["gs", "s3"])
            's3://b/a.tif'
            >>> preferred_asset_href(asset, "gs")
            'https://h/a.tif'

            ```
        - No preference at all keeps today's behaviour:
            ```python
            >>> preferred_asset_href(asset)
            'https://h/a.tif'

            ```

    See Also:
        - :func:`preferred_asset_source`: the same choice, reported together
          with the media type of the chosen href — which is what a caller
          picking a reader needs, since an alternate may declare its own `type`.
    """
    href, _media_type = preferred_asset_source(
        asset, alternate, item=item, asset_key=asset_key
    )
    return href


def preferred_asset_source(
    asset: Any,
    alternate: str | Sequence[str] | None = None,
    *,
    item: Any = None,
    asset_key: str | None = None,
) -> tuple[str, str | None]:
    """Return the `(href, media_type)` pair describing the location to read.

    The companion of :func:`preferred_asset_href` for callers that then have to
    pick a *reader*: an alternate may declare its own `type`, and the
    `alternate-assets` extension does not require it to match the canonical
    asset's. An `s3://` mirror published as a Zarr store beside an HTTPS COG is
    a legitimate pair, so the media type has to travel with the href that was
    chosen rather than being read off the asset afterwards.

    An alternate that declares no `type` inherits the asset's, which is the
    common case (a mirror of the same bytes) and keeps the href-extension
    fallback working for a typeless asset.

    Args:
        asset: A STAC Asset (pystac object or raw dict).
        alternate: An alternate key (`"s3"`) or keys in preference order
            (`["s3", "gs"]`). `None` (the default) uses the canonical href.
        item: The owning Item, used only to enrich the error message.
        asset_key: The asset key, used only to enrich the error message.

    Returns:
        The chosen href, and the media type describing *that* href — the
        alternate's own `type` when it declares one, else the asset's declared
        media type, else `None`.

    Raises:
        StacAssetError: No alternate matched and the asset has no canonical
            `href` (subclasses :class:`KeyError`).

    Examples:
        - A typed alternate reports its own media type:
            ```python
            >>> from pyramids.base._stac_item import preferred_asset_source
            >>> asset = {
            ...     "href": "https://h/a.tif",
            ...     "type": "image/tiff",
            ...     "alternate": {"s3": {"href": "s3://b/a", "type": "application/vnd+zarr"}},
            ... }
            >>> preferred_asset_source(asset, "s3")
            ('s3://b/a', 'application/vnd+zarr')

            ```
        - A typeless alternate inherits the asset's media type:
            ```python
            >>> asset["alternate"]["gs"] = {"href": "gs://b/a.tif"}
            >>> preferred_asset_source(asset, "gs")
            ('gs://b/a.tif', 'image/tiff')

            ```
        - No preference keeps the canonical pair:
            ```python
            >>> preferred_asset_source(asset)
            ('https://h/a.tif', 'image/tiff')

            ```
    """
    if alternate is None:
        names: tuple[str, ...] = ()
    elif isinstance(alternate, str):
        names = (alternate,)
    else:
        names = tuple(alternate)
    href: str | None = None
    declared: Any = None
    for name in names:
        entry = asset_alternate_entry(asset, name)
        href = None if entry is None else entry.get("href")
        if href:
            declared = entry.get("type") if entry is not None else None
            break
        href = None
    if href is None:
        href = asset_href(asset, item=item, asset_key=asset_key)
    media_type = asset_media_type(asset) if declared is None else str(declared)
    return str(href), media_type


def asset_media_type(asset: Any) -> str | None:
    """Return an asset's media type, or `None` when absent.

    Reads `asset.media_type` (pystac) or `asset["type"]` (raw STAC JSON).

    Args:
        asset: A STAC Asset (pystac object or raw dict).

    Returns:
        The media-type string, or `None`.

    Examples:
        - A dict asset stores the media type under `"type"`:
            ```python
            >>> from pyramids.base._stac_item import asset_media_type
            >>> asset_media_type({"href": "x.tif", "type": "image/tiff"})
            'image/tiff'

            ```
        - A typeless asset returns None:
            ```python
            >>> asset_media_type({"href": "x.tif"}) is None
            True

            ```
    """
    media_type = getattr(asset, "media_type", None)
    if media_type is None and isinstance(asset, dict):
        media_type = asset.get("type")
    return media_type


def asset_field(asset: Any, key: str, default: Any = None) -> Any:
    """Return an extension field from an asset (e.g. `proj:transform`).

    Extension fields live as top-level keys on a raw asset dict, and in
    `asset.extra_fields` on a `pystac.Asset`. This is the building block for
    reading `proj` / `raster` / `eo` metadata (PB-1).

    Args:
        asset: A STAC Asset (pystac object or raw dict).
        key: The extension field key (e.g. `"proj:transform"`, `"raster:bands"`).
        default: Value returned when the field is absent.

    Returns:
        The field value, or `default`.

    Examples:
        - Read a projection field from a dict asset:
            ```python
            >>> from pyramids.base._stac_item import asset_field
            >>> asset_field({"href": "x.tif", "proj:epsg": 32633}, "proj:epsg")
            32633

            ```
        - Absent fields fall back to the default:
            ```python
            >>> asset_field({"href": "x.tif"}, "proj:epsg", default="missing")
            'missing'

            ```
    """
    if isinstance(asset, dict):
        return asset.get(key, default)
    extra = getattr(asset, "extra_fields", None)
    if isinstance(extra, dict) and key in extra:
        return extra[key]
    return default


__all__ = [
    "asset_alternate_href",
    "asset_field",
    "asset_href",
    "asset_media_type",
    "checked_item_bbox",
    "get_asset",
    "get_assets",
    "horizontal_bounds",
    "item_bbox",
    "item_horizontal_bounds",
    "item_id",
    "item_properties",
    "preferred_asset_href",
    "preferred_asset_source",
]


def engine_for(media_type: str | None, href: str) -> str:
    """Pick a reader name from a media type, falling back to the href extension.

    Args:
        media_type: The asset's media type (may be `None`).
        href: The asset href (used for the extension fallback).

    Returns:
        One of `"gdal"` (GeoTIFF/COG/JPEG2000), `"netcdf"`, `"grib"`, `"zarr"`.

    Raises:
        UnsupportedAssetError: Neither media type nor extension identifies a
            reader (subclasses :class:`ValueError`).

    Examples:
        - The media type decides, whatever the file is called:
            ```python
            >>> from pyramids.base._stac_item import engine_for
            >>> engine_for("image/tiff; application=geotiff", "s3://b/scene")
            'gdal'

            ```
        - Without a media type the extension decides, and a query string is ignored:
            ```python
            >>> from pyramids.base._stac_item import engine_for
            >>> engine_for(None, "https://h/era5.nc?token=abc")
            'netcdf'

            ```
    """
    mt = (media_type or "").lower().strip()
    result: str | None = None
    if mt:
        for engine, prefixes in _MEDIA_TYPE_ENGINES:
            if mt.startswith(prefixes):
                result = engine
                break
    if result is None:
        low = href.lower().split("?")[0].rstrip("/")
        for engine, exts in _EXTENSION_ENGINES:
            if low.endswith(exts):
                result = engine
                break
    if result is None:
        raise UnsupportedAssetError(
            f"Cannot determine a reader for media_type={media_type!r} and "
            f"href={href!r}; supported: GeoTIFF/COG, JPEG2000, NetCDFBase, GRIB, Zarr."
        )
    return result


def parse_rfc3339(value: Any) -> datetime | None:
    """Coerce an RFC 3339 string (or datetime) to an aware UTC `datetime`.

    Args:
        value: An RFC 3339 timestamp string, a `datetime`, or `None`.

    Returns:
        datetime | None: The timezone-aware datetime, or `None` when `value` is
            `None` / an empty string.

    Raises:
        ValueError: When `value` is a string that is not RFC 3339.
        TypeError: When `value` is neither a string, a `datetime`, nor `None`.

    Examples:
        - A `Z` suffix and a value without a zone both mean UTC:
            ```python
            >>> from pyramids.base._stac_item import parse_rfc3339
            >>> parse_rfc3339("2024-01-02T03:04:05Z").isoformat()
            '2024-01-02T03:04:05+00:00'
            >>> parse_rfc3339("2024-01-02T03:04:05") == parse_rfc3339("2024-01-02T03:04:05Z")
            True

            ```
    """
    moment: datetime | None = None
    if isinstance(value, datetime):
        moment = value
    elif value is None:
        moment = None
    elif isinstance(value, str):
        text = value.strip()
        if text:
            if text.endswith(("Z", "z")):
                text = f"{text[:-1]}+00:00"
            moment = datetime.fromisoformat(text)
    else:
        raise TypeError(f"not a timestamp: {type(value).__name__}")
    if moment is not None and moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment


def format_rfc3339(value: datetime) -> str:
    """Render an aware `datetime` as the RFC 3339 spelling STAC uses.

    Args:
        value: The datetime to render (naive values are read as UTC).

    Returns:
        str: `YYYY-MM-DDTHH:MM:SSZ`, with fractional seconds only when the
            value carries microseconds.

    Examples:
        - Any zone is written in UTC:
            ```python
            >>> from pyramids.base._stac_item import format_rfc3339, parse_rfc3339
            >>> format_rfc3339(parse_rfc3339("2024-01-02T03:00:00+02:00"))
            '2024-01-02T01:00:00Z'

            ```
    """
    moment = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    moment = moment.astimezone(UTC)
    pattern = "%Y-%m-%dT%H:%M:%S.%f" if moment.microsecond else "%Y-%m-%dT%H:%M:%S"
    return f"{moment.strftime(pattern)}Z"
