"""STAC ItemCollection → :class:`DatasetCollection`.

Given a sequence of STAC Items — :class:`pystac.Item`
objects, raw JSON dicts, or anything else with `.assets` and
`.bbox` semantics — extract the chosen asset's `href` from each
item and delegate to :meth:`DatasetCollection.from_files`. Grouped
builds (`groupby`) mosaic each group into one timestep, optionally
through a caller-supplied `fuse_func`, and `errors_as_nodata` keeps a
cube alive when a present asset turns out to be unreadable. Advanced
features (geobox-tiled graph, auto-geobox derivation) are deliberately
out of scope.

The implementation is fully duck-typed. pyramids does **not** import
or depend on pystac; the STAC Item / Asset contract is interpreted
via :func:`getattr` + dict lookup. Users typically build Items via
:mod:`pystac-client` (which carries pystac transitively) or from
raw JSON.

Per-timestep STAC provenance (`properties=`) is stored on the built collection
as a flat list of plain dicts, one per emitted timestep, behind the read-only
:attr:`DatasetCollection.time_attrs` property (written here through its
`_attach_time_attrs` hook). `DatasetCollection` had no per-timestep attribute
store — only the scalar `time` coordinate, whose length contract this mirrors —
so a minimal additive one was added rather than a labelled-coordinate layer:
the dicts stay JSON-able, so they survive pickling to dask workers and the
Zarr / netCDF writers untouched.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import shutil
import warnings
from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, timedelta
from datetime import datetime as _datetime_cls
from typing import TYPE_CHECKING, Any, TypedDict, Unpack, cast

import numpy as np
import shapely
from osgeo import osr
from pyproj import Transformer
from shapely.geometry import MultiPolygon, box, mapping, shape

from pyramids.base._artifacts import artifact_dir
from pyramids.base._errors import StacAssetError, UnsupportedAssetError
from pyramids.base._grid import grid_size
from pyramids.base.crs import sr_from_user_input
from pyramids.base.georeference import GeoReference
from pyramids.base.remote import (
    asset_read_env,
    cloud_config_from_env,
    redact_credentials,
)
from pyramids.dataset.grid import Grid
from pyramids.dataset.stac_options import (
    Alignment,
    AssetRead,
    BandMetadata,
    CubeProvenance,
    Footprint,
    GroupFusion,
    ReadTolerance,
    StacExtensions,
)
from pyramids.utm import utm_epsg

if TYPE_CHECKING:
    from pyramids.dataset.collection import DatasetCollection

_GridSpec = tuple[Any, Any, int, int, int, str]
"""A remembered reference grid: `(geotransform, epsg, rows, columns, bands, crs)`.

What :func:`_grid_spec` learns from a source and :func:`_write_nodata_plane`
rebuilds an `errors_as_nodata` filler plane on. The projection is kept **twice**
on purpose — as the EPSG code `GeoReference` accepts, and as the WKT that
survives a CRS with no authority code (see :func:`_carry_projection`)."""


def _iter_items(items: Any) -> list[Any]:
    """Normalise `items` to a list of STAC Items.

    Accepts a :class:`pystac.ItemCollection`, a list, or any iterable
    yielding STAC items.
    """
    if hasattr(items, "__iter__"):
        return list(items)
    raise TypeError(
        f"items must be iterable (ItemCollection or list), got {type(items).__name__}"
    )


def _resolve_asset_href(
    item: Any, asset_key: str, alternate: str | Sequence[str] | None = None
) -> str:
    """Return the href of a named asset on a STAC Item.

    Supports both :class:`pystac.Asset` (`.href` attribute) and
    raw-dict STAC assets (`{"href": "..."}`) so callers can pass
    either a :class:`pystac.Item` or a plain JSON dict. Delegates to the
    shared duck-typed accessors in :mod:`pyramids.stac._item` so this loader
    and :func:`pyramids.stac._loader._resolve_asset` interpret the contract
    identically.

    Args:
        item: Any object with an `assets` dict mapping asset keys
            to objects / dicts bearing an `href`.
        asset_key: Asset name (`"B04"`, `"visual"`,...).
        alternate: `alternate-assets` key (or keys in preference order) to
            prefer over the canonical href. `None` (the default) uses the
            canonical href; an unmatched preference falls back to it.

    Returns:
        str: The href of the copy to read.

    Raises:
        StacAssetError: When `asset_key` is not present on the item, or when
            the asset exists but has no `href` (subclasses :class:`KeyError`).
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle: dataset/__init__ loads collection -> _stac
    # before Dataset is bound, and pyramids.stac.__init__ imports _loader, which
    # imports pyramids.dataset.Dataset. Top-level importing pyramids.stac here
    # would therefore fail mid-init. (Same carve-out as the DatasetCollection
    # import in from_stac below.)
    from pyramids.stac._item import get_asset, preferred_asset_href

    asset = get_asset(item, asset_key)
    return preferred_asset_href(asset, alternate, item=item, asset_key=asset_key)


def _asset_key_for(item: Any, asset_key: str, cfg: Any) -> tuple[str, str | None]:
    """Resolve one item's asset key and collection id through `cfg`.

    Alias resolution runs **per item**, because an ItemCollection can span
    collections and `cfg` is keyed by collection id — and it runs **before**
    href resolution, or the real asset key is never looked up.

    Args:
        item: A STAC Item (pystac object or raw dict).
        asset_key: The asset key, or the alias, the caller asked for.
        cfg: The `stac_cfg`-style mapping (see :mod:`pyramids.stac._config`), or
            `None`.

    Returns:
        The real asset key and the item's collection id — `asset_key` unchanged
        and `None` when no `cfg` was given.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.stac._config import item_collection_id, resolve_alias

    collection_id: str | None = None
    resolved = asset_key
    if cfg is not None:
        collection_id = item_collection_id(item)
        resolved = resolve_alias(cfg, collection_id, asset_key)
    return resolved, collection_id


def _read_env(
    hrefs: str | Sequence[str], gdal_env: dict[str, str] | None = None
) -> dict[str, str]:
    """Return the GDAL options to read these hrefs with.

    The shared remote-read options are added only when every href has the extension of a GeoTIFF or
    a JPEG2000 file. Any other file may need sidecars that those options hide, so one such href
    leaves all of them with the signer's options alone. Only the extension counts here, whereas
    `load_asset` checks the asset's media type first.

    Args:
        hrefs: The resolved, already signed href or hrefs read together.
        gdal_env: The signer's GDAL options.

    Returns:
        dict[str, str]: The options to install around the read, or to store on a collection that
        reads the hrefs later.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.stac._loader import _engine_for

    paths = [hrefs] if isinstance(hrefs, str) else hrefs
    try:
        fast_read = all(_engine_for(None, path) == "gdal" for path in paths)
    except UnsupportedAssetError:
        # The extension says nothing about the reader, but GDAL may still open the file.
        fast_read = False
    return asset_read_env(hrefs, gdal_env, fast_read=fast_read)


def _read_config(
    hrefs: str | Sequence[str], gdal_env: dict[str, str] | None = None
) -> AbstractContextManager[Any]:
    """Return the context that installs `_read_env` around one read of these hrefs."""
    return cloud_config_from_env(_read_env(hrefs, gdal_env), path=hrefs)


@dataclass(frozen=True)
class _StagedAsset:
    """Where one asset's pixels come from, and whether it could be opened.

    Staging an asset has **three** outcomes, and conflating two of them was a
    real defect: a copy was written, nothing had to be applied, or the asset
    could not be opened at all. The first two both leave a usable backing path
    and were reported as "no copy"; so was the third, which left the caller
    backing the timestep with the raw, unrescaled href.

    Reporting that third outcome here is what makes the `errors_as_nodata`
    substitution unconditional. The alternative — letting the caller's probe
    open the same href a second time — only works while the failure is
    *persistent*, and a transient failure (an expiring signed URL, a 5xx, a
    dropped connection) is exactly what `errors_as_nodata` exists for.

    Attributes:
        path: The backing path for the asset — the materialised copy when one
            was written, otherwise the href unchanged.
        error: The open failure that was tolerated, or `None` when the asset
            opened (or never had to be opened).
        copy: The copy this call wrote, or `None`, so a caller that deletes its
            intermediates knows which paths are its own.
    """

    path: str
    error: Exception | None = None
    copy: str | None = None

    @property
    def unreadable(self) -> bool:
        """Whether the asset could not be opened at all.

        Returns:
            `True` when the open failed and was tolerated, so :attr:`path`
            carries no usable pixels and the caller must substitute a no-data
            plane rather than publish what the href happens to hold.
        """
        return self.error is not None


def _materialise_asset(
    item: Any,
    asset_key: str,
    href: str,
    out_path: str,
    *,
    rescale: bool,
    cfg: Any,
    collection_id: str | None,
    gdal_env: dict[str, str] | None,
    tolerate: bool = False,
) -> _StagedAsset:
    """Write a physical-unit / override-stamped copy of one asset.

    The `from_stac` counterpart of :func:`pyramids.stac._loader._apply_overrides`
    — it shares the same resolver and the same materialiser, but writes the
    result to a file, because a collection is backed by paths rather than by
    open handles.

    Args:
        item: The STAC Item the asset belongs to.
        asset_key: The (already alias-resolved) asset key.
        href: The asset href to open, already signed.
        out_path: Where the materialised copy is written.
        rescale: Apply the asset's `raster:bands` `scale` / `offset`.
        cfg: The `stac_cfg`-style mapping, or `None`.
        collection_id: The item's collection id, or `None`.
        gdal_env: Signer GDAL config installed around the read.
        tolerate: Report the failure on the result instead of raising when the
            asset cannot be **opened**, so the caller can mark the timestep
            unreadable. A failure of the materialisation itself is never
            tolerated (see below).

    Returns:
        The staged asset: the copy's path when one was written, else `href`
        unchanged, and — when `tolerate` is set and the open failed — the
        exception, so the caller substitutes a no-data plane instead of
        publishing whatever the href holds.

    Raises:
        OSError: The asset could not be opened and `tolerate` is `False`, or
            the materialised copy could not be written.
        RuntimeError: GDAL failed to open the asset and `tolerate` is `False`,
            or the materialisation of an asset that *did* open failed.

    Notes:
        Only the **open** is tolerated, never the materialisation. A tolerated
        materialisation failure would leave the raw href backing the timestep,
        which silently puts stored counts in a cube whose other timesteps carry
        physical units — the numbers all look plausible and nothing marks the
        mixture. A tolerated *open* failure is reported rather than swallowed
        for the same reason: inferring it from a second open that may well
        succeed is what let the mixture through.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.dataset.dataset import Dataset
    from pyramids.stac._config import materialise, resolve_overrides

    staged = _StagedAsset(href)
    overrides = resolve_overrides(
        item, asset_key, rescale=rescale, cfg=cfg, collection_id=collection_id
    )
    if not overrides.is_empty:
        with _read_config(href, gdal_env):
            try:
                dataset = Dataset.read_file(href)
            except (OSError, RuntimeError) as exc:
                if not tolerate:
                    raise
                staged = _StagedAsset(href, error=exc)
                dataset = None
            if dataset is not None:
                built = materialise(dataset, overrides)
                if built is not dataset:
                    built.io.to_file(out_path)
                    staged = _StagedAsset(out_path, copy=out_path)
    return staged


def _single_asset_hrefs(
    item_list: list[Any],
    asset: str,
    locate: Callable[[Any, str], str],
    *,
    cfg: Any,
    rescale: bool,
    gdal_env: dict[str, str] | None,
    tolerate: bool,
    skip_missing: bool,
) -> tuple[list[str], list[Any], dict[int, Exception]]:
    """Resolve one asset per item, materialising it when overrides apply.

    Args:
        item_list: The (already filtered) STAC items.
        asset: The asset key, or alias, to read from each item.
        locate: Maps an item and asset key to the href to open
            (:meth:`_HrefRewriter.locate`).
        cfg: The `stac_cfg`-style mapping, or `None`.
        rescale: Apply each asset's `raster:bands` `scale` / `offset`.
        gdal_env: Signer GDAL config installed around the materialising reads.
        tolerate: Pass an unreadable asset through to the caller's
            `errors_as_nodata` path instead of raising.
        skip_missing: Drop an item that does not declare the asset instead of
            raising — the single-asset half of the `from_stac` contract, which
            the grouped and multi-asset paths honour in their own loops.

    Returns:
        One backing path per **kept** item — the resolved href, or the
        materialised copy when `rescale` / `cfg` had something to apply — the
        kept items themselves, in the same order, so the caller's `properties=`
        attributes stay aligned with the emitted timesteps, and the positions
        whose materialising open already failed, mapped to the exception.
        Those positions carry no usable pixels whatever their href holds, so
        the caller must substitute a plane rather than re-probe and hope the
        failure repeats.

    Raises:
        StacAssetError: An item is missing the requested asset and
            `skip_missing` is `False`.
    """
    out_dir = artifact_dir() if rescale or cfg is not None else None
    hrefs: list[str] = []
    kept_items: list[Any] = []
    unreadable: dict[int, Exception] = {}
    for index, item in enumerate(item_list):
        key, collection_id = _asset_key_for(item, asset, cfg)
        try:
            href = locate(item, key)
        except StacAssetError:
            if not skip_missing:
                raise
            continue
        if out_dir is not None:
            staged = _materialise_asset(
                item,
                key,
                href,
                os.path.join(out_dir, f"asset_{index:04d}.tif"),
                rescale=rescale,
                cfg=cfg,
                collection_id=collection_id,
                gdal_env=gdal_env,
                tolerate=tolerate,
            )
            if staged.unreadable:
                unreadable[len(hrefs)] = cast("Exception", staged.error)
            href = staged.path
        hrefs.append(href)
        kept_items.append(item)
    return hrefs, kept_items, unreadable


def _validate_lonlat_bbox(bbox: Sequence[float]) -> None:
    """Validate that `bbox` is a lon/lat (WGS84) box (L1).

    STAC item bboxes are WGS84 by spec, and :meth:`from_stac` compares the
    query box against them directly, so the query box must also be lon/lat.
    A projected box (e.g. UTM metres like `600000`) silently matches nothing;
    rejecting it up front turns that into a clear error.

    Args:
        bbox: A 2D (4-element) or 3D (6-element) bbox.

    Raises:
        ValueError: When any horizontal coordinate falls outside
            `[-180, 180]` (longitude) / `[-90, 90]` (latitude).
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.stac._item import horizontal_bounds

    west, south, east, north = horizontal_bounds(bbox)
    lon_ok = -180.0 <= west <= 180.0 and -180.0 <= east <= 180.0
    lat_ok = -90.0 <= south <= 90.0 and -90.0 <= north <= 90.0
    if not (lon_ok and lat_ok):
        raise ValueError(
            "bbox must be lon/lat (WGS84) within longitude [-180, 180] and "
            f"latitude [-90, 90], got {list(bbox)!r}. STAC item bboxes are "
            "WGS84; reproject a projected box before filtering."
        )


def _lon_segments(west: float, east: float) -> list[tuple[float, float]]:
    """Split a longitude interval into non-wrapping segments (L3).

    A box with ``west > east`` crosses the antimeridian and covers
    ``[west, 180] ∪ [-180, east]``; otherwise it is a single ``[west, east]``.
    """
    if west <= east:
        return [(west, east)]
    return [(west, 180.0), (-180.0, east)]


def _lon_overlaps(a_west: float, a_east: float, b_west: float, b_east: float) -> bool:
    """Return True if two longitude intervals overlap, antimeridian-aware (L3)."""
    return any(
        not (a_e < b_w or a_w > b_e)
        for a_w, a_e in _lon_segments(a_west, a_east)
        for b_w, b_e in _lon_segments(b_west, b_east)
    )


def _item_intersects_bbox(
    item: Any,
    bbox: Sequence[float],
) -> bool:
    """Return True if `item.bbox` overlaps `bbox` (lon/lat box).

    Reads `item.bbox` through the shared duck-typed accessor
    (:func:`pyramids.stac._item.item_horizontal_bounds`), so pystac Items and raw
    JSON dicts are handled identically here and in the STAC readers. Both the
    query `bbox` and the item bbox may be 2D (4-element) or 3D (6-element) — only
    the horizontal extent is compared. Longitude overlap is antimeridian-aware (a
    box with `west > east` is treated as wrapping the dateline). Items without a
    bbox, or with an empty one, are treated as intersecting (permissive default —
    the caller opted in to the bbox filter, not the item).
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.stac._item import horizontal_bounds, item_horizontal_bounds

    item_bounds = item_horizontal_bounds(item)
    if item_bounds is None:
        result = True
    else:
        q_west, q_south, q_east, q_north = horizontal_bounds(bbox)
        i_west, i_south, i_east, i_north = item_bounds
        lat_overlap = not (i_north < q_south or i_south > q_north)
        result = lat_overlap and _lon_overlaps(q_west, q_east, i_west, i_east)
    return result


class _HrefRewriter:
    """How a build turns a catalogue href into something GDAL can open.

    `alternate`, `patch_url`, `signer` and the signer's `gdal_env()` are one
    concept rather than four arguments: they are born together as
    :func:`from_stac` parameters, `alternate` picks which copy of the asset to
    read, its href passes through `patch_url` then `signer.sign_href` in that
    fixed order, and the GDAL configuration the signer carries is read once and
    installed around every read of the hrefs it produced. Keeping them here means
    the mode builders receive one collaborator instead of threading them all
    through their own signatures.

    Attributes:
        patch_url: The caller's href rewriter, applied first, or `None`.
        signer: The caller's signer, applied second, or `None`.
        gdal_env: The signer's GDAL configuration, read once at construction —
            exactly as often as the pre-refactor code read it — or `None` when
            there is no signer.
        alternate: The caller's `alternate-assets` preference, or `None`.
    """

    def __init__(
        self,
        patch_url: Callable[[str], str] | None,
        signer: Any,
        alternate: str | Sequence[str] | None = None,
    ) -> None:
        """Capture the rewriting pair and read the signer's GDAL environment.

        Args:
            patch_url: Optional callable applied to each href before the signer.
            signer: Optional signer exposing `sign_href` and `gdal_env`.
            alternate: Optional `alternate-assets` key, or keys in preference
                order.
        """
        self.patch_url = patch_url
        self.signer = signer
        self.gdal_env = signer.gdal_env() if signer is not None else None
        self.alternate = alternate

    def resolve(self, item: Any, asset_key: str) -> str:
        """Return the declared href of the copy to read, not yet rewritten.

        Args:
            item: The STAC Item.
            asset_key: The asset key on that item.

        Returns:
            The preferred alternate's href, else the canonical one.

        Raises:
            StacAssetError: The item lacks the asset, or the asset has no href.
        """
        return _resolve_asset_href(item, asset_key, self.alternate)

    def locate(self, item: Any, asset_key: str) -> str:
        """Return the href of the copy to read, rewritten and ready to open.

        Args:
            item: The STAC Item.
            asset_key: The asset key on that item.

        Returns:
            The :meth:`resolve` href after :meth:`sign`.

        Raises:
            StacAssetError: The item lacks the asset, or the asset has no href.
        """
        return self.sign(self.resolve(item, asset_key))

    def sign(self, href: str) -> str:
        """Apply `patch_url` then the signer to one href.

        Args:
            href: The href as the STAC item declares it.

        Returns:
            The rewritten href; `href` itself when neither hook is set.
        """
        if self.patch_url is not None:
            href = self.patch_url(href)
        if self.signer is not None:
            href = self.signer.sign_href(href)
        return href


def _validate_grouped_asset(asset: str | Sequence[str], groupby: Any) -> None:
    """Reject a multi-asset sequence combined with `groupby`.

    A grouped build mosaics each group into one timestep, which has no band axis
    to stack assets onto, so only a single asset key can be grouped. Companion
    to :func:`_validate_overlap_options` and :func:`_validate_band_options`.

    Args:
        asset: The `asset` spec given to :func:`from_stac`.
        groupby: The `groupby` spec given to :func:`from_stac`.

    Raises:
        ValueError: `groupby` was given together with a sequence of asset keys.
    """
    if groupby is not None and not isinstance(asset, str):
        raise ValueError(
            "groupby supports a single asset (str), not a multi-asset sequence."
        )


def _require_timesteps(hrefs: list[str], item_list: list[Any], asset: str) -> None:
    """Reject a single-asset build that resolved no href at all.

    Args:
        hrefs: The resolved backing hrefs, one per kept item.
        item_list: The items that reached the resolution step, used to tell the
            two causes apart.
        asset: The requested asset key, named in the message.

    Raises:
        ValueError: `hrefs` is empty — either nothing arrived (an empty list, or
            `bbox` / `max_items` filtered every item out) or `skip_missing`
            dropped every item for lacking the asset.
    """
    if not hrefs:
        # Two distinct causes, kept distinct in the message: nothing arrived
        # (an empty list, or bbox / max_items filtered everything out), or
        # items arrived and skip_missing dropped every one of them.
        cause = (
            "no item was left to read (the item list was empty, or bbox / "
            "max_items filtered every item out)"
            if not item_list
            else f"every item was missing asset {asset!r}, and skip_missing "
            "dropped them all"
        )
        raise ValueError(f"from_stac produced no timesteps: {cause}.")


def _from_stac_single_asset(
    item_list: list[Any],
    asset: str,
    rewriter: _HrefRewriter,
    collection_cls: Any,
    *,
    cfg: Any,
    rescale: bool,
    errors_as_nodata: bool,
    skip_missing: bool,
    reference: Any,
) -> tuple[DatasetCollection, list[Any]]:
    """Build the one-timestep-per-item stack of a single asset.

    The counterpart of :func:`_from_stac_grouped` and
    :func:`_from_stac_multi_asset` for the default mode: each kept item's asset
    href backs one timestep directly, so the collection stays lazy over
    `/vsicurl` unless `errors_as_nodata` forces the eager open probe.

    Args:
        item_list: The (already filtered/capped) STAC items.
        asset: The single asset key, or alias, to read from each item.
        rewriter: The href rewriter carrying `patch_url`, the signer and its
            GDAL environment.
        collection_cls: The :class:`DatasetCollection` class (passed in to keep
            this helper import-cycle-free).
        cfg: The `stac_cfg`-style mapping supplying per-asset overrides and band
            aliases, or `None`.
        rescale: Apply each asset's `raster:bands` `scale` / `offset`,
            materialising the affected timesteps.
        errors_as_nodata: Substitute a no-data plane for an href that is
            declared but cannot be opened.
        skip_missing: Drop items lacking the asset key instead of raising.
        reference: The `grid=` template Dataset used as a no-data plane's grid,
            or `None`.

    Returns:
        The collection — one timestep per kept item — and the kept items
        themselves, in emitted order, so the caller can derive per-timestep
        attributes.

    Raises:
        StacAssetError: An item lacks the asset and `skip_missing` is `False`.
        ValueError: No href was resolved at all.
    """
    hrefs, timestep_items, unreadable = _single_asset_hrefs(
        item_list,
        asset,
        rewriter.locate,
        cfg=cfg,
        rescale=rescale,
        gdal_env=rewriter.gdal_env,
        tolerate=errors_as_nodata,
        skip_missing=skip_missing,
    )
    _require_timesteps(hrefs, item_list, asset)
    if errors_as_nodata:
        collection = _single_asset_tolerant(
            hrefs, rewriter.gdal_env, collection_cls, reference, unreadable
        )
    else:
        collection = cast(
            "DatasetCollection",
            collection_cls.from_files(
                hrefs, gdal_env=_read_env(hrefs, rewriter.gdal_env)
            ),
        )
    return collection, timestep_items


def from_stac(
    items: Any,
    asset: str | Sequence[str],
    *,
    patch_url: Callable[[str], str] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    max_items: int | None = None,
    signer: Any = None,
    alternate: str | Sequence[str] | None = None,
    groupby: str | Callable[[Any], Hashable] | None = None,
    alignment: Alignment | None = None,
    tolerance: ReadTolerance | None = None,
    fusion: GroupFusion | None = None,
    read: AssetRead | None = None,
    provenance: CubeProvenance | None = None,
) -> DatasetCollection:
    """Build a :class:`DatasetCollection` from a STAC ItemCollection.

    .. note::
        This is the private implementation. The **public API** is the
        :meth:`DatasetCollection.from_stac` classmethod — call
        `DatasetCollection.from_stac(items, asset, ...)` rather than importing
        this function. It lives in a separate module only to break the
        `dataset` ↔ `stac` ↔ `collection` import cycle, and is not
        re-exported from :mod:`pyramids.dataset`.

    Two modes, selected by the type of `asset`:

    * **Single asset** (`asset` is a `str`): extract that asset's href from
      each item, run `patch_url` then `signer` on it, and forward the hrefs
      to :meth:`DatasetCollection.from_files` — a lazy, file-backed time
      stack (one band-set per timestep, read on demand via `/vsicurl`).
    * **Multi-asset** (`asset` is a sequence of keys, e.g.
      `["red", "green", "blue", "nir"]`): for each item, stack the named
      assets band-wise into one multi-band raster (band order = `asset`
      order, band names = the asset keys), then time-stack those per-item
      rasters. This is the "assets → band axis" model. Mixed-resolution
      assets are resampled onto the **first** asset's grid when
      `Alignment(align=True)` (the default).

    The five option objects (`alignment`, `tolerance`, `fusion`, `read`,
    `provenance`) each default every field, so omitting one is the same as
    passing its all-defaults instance, and `from_stac(items, "B04")` behaves
    exactly as it always has.

    The item interface is fully duck-typed. Any of these shapes work:

    * :class:`pystac.Item` objects (`item.assets["B04"].href`).
    * Raw STAC JSON dicts (`item["assets"]["B04"]["href"]`).
    * Any object exposing a dict-like `.assets` attribute whose
      values bear a `.href` attribute or `"href"` key.

    pyramids does not import pystac; users who construct Items via
    :mod:`pystac_client` / :mod:`pystac` pick that dependency up
    through those libraries directly.

    Args:
        items: Iterable of STAC Items (see duck-typed shapes above).
        asset: Either a single asset key (`str`, e.g. `"B04"`, `"visual"`) for
            a single-asset time stack, or a sequence of keys (e.g.
            `["B04", "B03", "B02"]`) to stack those assets band-wise into one
            multi-band raster per timestep (band order = sequence order).
        patch_url: Optional callable applied to each href (runs before
            `signer`) — a low-level hook for ad-hoc URL rewriting.
        bbox: Optional `(minx, miny, maxx, maxy)` lon/lat filter;
            items whose `bbox` doesn't intersect are dropped
            before hrefs are resolved, and items without a bbox (or with an
            empty one) are kept. This is a **client-side
            post-filter** over the already-materialised `items`; to bound
            the query at the STAC API itself use
            :func:`pyramids.stac.search` (M3).
        max_items: Optional cap on the number of items consumed (after
            bbox filtering). Also a **client-side** cap over `items`, not
            an API paging limit — see :func:`pyramids.stac.search`.
        signer: Optional signer exposing `sign_href(str) -> str` and
            `gdal_env() -> dict[str, str]` (e.g. a
            :class:`pyramids.stac.signers.Signer`). When given, **both**
            hooks are applied — exactly as :func:`pyramids.stac.load_asset`
            does: every resolved href is rewritten through
            `signer.sign_href` (e.g. grafting a SAS token), and
            `signer.gdal_env()` is captured onto the returned collection so
            every (eager and lazy) read of the backing files installs those
            credentials (`AWS_REQUEST_PAYER`, an `Authorization` header, …).
            This makes both URL-signing signers and env-credentialed signers
            (Requester-Pays, bearer) work through `from_stac`. `None`
            (default) leaves hrefs untouched and captures no config.
        alternate: `alternate-assets` key (`"s3"`), or keys in preference order
            (`["s3", "gs"]`), naming the mirror to read instead of the canonical
            href. Resolved per item and asset, before `patch_url` and `signer`;
            an asset without a matching mirror falls back to its canonical href.
            `None` (default) always uses the canonical href.
        groupby: How items map to timesteps. `None` (default) keeps one
            timestep per item. Anything else collapses the items into groups
            and mosaics each group into a single timestep (single-asset only),
            emitting the groups in sorted-key order so `time_length` and the
            per-timestep order are deterministic. Accepted values:

            * `"solar_day"` — one timestep per acquisition date for **tiled
              optical Earth-observation** catalogs (Sentinel-2, Landsat, HLS,
              MODIS), where one overpass of an AOI is delivered as many
              granules/tiles. Each item's solar day is its UTC timestamp
              shifted by `centroid_longitude / 15` hours (≈ local solar time;
              see :func:`_solar_day`), reduced to a calendar date — the shift
              keeps a single overpass on one date instead of splitting it
              across UTC midnight.
            * `"id"` — one group per item id (the item's `id`, or `"?"` when it
              declares none, so id-less items collapse together).
            * `"time"` — one group per distinct item datetime (ISO 8601).
            * any other `str` — a **property key**, read from the item's
              `properties` mapping; an item that lacks the key raises
              `ValueError` (naming the item) even when
              `ReadTolerance(skip_missing=True)`, since a silent regrouping is
              worse than a stop.
            * a **callable** `(item) -> hashable` — pyramids' callable is
              **1-arg**, deliberately unlike odc-stac's 3-arg
              `(pystac.Item, ParsedItem, index)`, because pyramids has no
              `ParsedItem`. A callable that returns an unhashable key, or fails
              the way reading an absent field fails (`TypeError`,
              `AttributeError`, `KeyError`, `IndexError`), is reported as a
              `ValueError` naming the item. Any other exception the callable
              raises propagates **with its own type**, so a real bug in the
              callback is not relabelled as a grouping error.

            **Precedence.** The reserved names `"solar_day"`, `"id"` and
            `"time"` always win over a property of the same name. To group by a
            property literally called `"time"`, pass a callable instead
            (`groupby=lambda item: item["properties"]["time"]`).

            Group keys are sorted with `sorted`, falling back to `sorted(key=str)`
            when they are of mixed, mutually-unorderable types.
        alignment: Which grid the cube's pixels land on and how they get there
            — the output `grid`, whether a mixed-resolution item may be
            resampled onto its first asset's grid, and the algorithm that does
            it. See :class:`~pyramids.dataset.stac_options.Alignment`; `None`
            (default) keeps each timestep's native grid and resamples a
            multi-asset item on nearest neighbour.
        tolerance: What to do with an item whose asset is not usable — one the
            item never declared, and one it declares but that will not open.
            See :class:`~pyramids.dataset.stac_options.ReadTolerance`; `None`
            (default) raises on both. Dropping *every* item raises `ValueError`
            rather than returning an empty cube, and a dropped item is left out
            of the `provenance` attributes too, so `time_attrs` stays aligned
            with the emitted timesteps.
        fusion: How a group's overlapping pixels resolve into one timestep —
            the mosaic `method`, or a `fuse_func` that replaces it. Grouped
            modes only; either one combined with `groupby=None` raises rather
            than being silently ignored. See
            :class:`~pyramids.dataset.stac_options.GroupFusion`; `None`
            (default) is the first-valid-pixel mosaic.
        read: How each asset's values and metadata are normalised on the way in
            — `rescale` to physical units, and a `cfg` mapping supplying the
            per-asset metadata and band aliases the items omit. Either one
            materialises the affected timestep rather than reading it lazily.
            See :class:`~pyramids.dataset.stac_options.AssetRead`; `None`
            (default) reads stored counts through the asset URLs.
        provenance: What STAC metadata rides along on the built cube — the
            per-timestep `properties` attribute table, and whether the band
            axis is named from `eo:bands`. See
            :class:`~pyramids.dataset.stac_options.CubeProvenance`; `None`
            (default) attaches nothing and keeps the asset keys as band names.

    Returns:
        DatasetCollection: A file-backed collection whose `time_length`
        equals the number of items kept. Single-asset mode backs each
        timestep directly with the resolved asset URL (lazy); multi-asset
        mode backs each timestep with a per-item multi-band raster
        materialised under a shared process-level temp root that is removed at
        interpreter exit (see :mod:`pyramids.base._artifacts`).

    Raises:
        StacAssetError: When an item is missing a requested asset and
            `ReadTolerance(skip_missing=...)` is `False` (subclasses
            `KeyError`).
        AlignmentError: Multi-asset with `Alignment(align=False)` and an item's
            assets do not share a grid/CRS.
        ValueError: When no items remain after filtering / skipping; when
            an item's own bbox is malformed and is needed, for the `bbox`
            filter or for `groupby="solar_day"`; when `groupby` is neither
            `None`, a string nor a callable, or resolves to an absent property /
            an unusable key; when a `fusion` field is combined with a mode it
            cannot apply to; or when `ReadTolerance(errors_as_nodata=True)` has
            no reference grid to fill a plane on.

    Examples:
        - Build a DatasetCollection from raw STAC JSON dicts (no
          pystac required) via the public classmethod:
            ```python
            >>> raw_items = [  # doctest: +SKIP
            ...     {"assets": {"B04": {"href": "s3://.../scene1_B04.tif"}}},
            ...     {"assets": {"B04": {"href": "s3://.../scene2_B04.tif"}}},
            ... ]
            >>> from pyramids.dataset import DatasetCollection  # doctest: +SKIP
            >>> collection = DatasetCollection.from_stac(raw_items, asset="B04")  # doctest: +SKIP
            >>> collection.time_length  # doctest: +SKIP
            2

            ```
    """
    grids = Alignment() if alignment is None else alignment
    tolerated = ReadTolerance() if tolerance is None else tolerance
    overlap = GroupFusion() if fusion is None else fusion
    reader = AssetRead() if read is None else read
    carried = CubeProvenance() if provenance is None else provenance

    item_list = _iter_items(items)
    if bbox is not None:
        _validate_lonlat_bbox(bbox)
        item_list = [i for i in item_list if _item_intersects_bbox(i, bbox)]
    if max_items is not None:
        item_list = item_list[:max_items]

    rewriter = _HrefRewriter(patch_url, signer, alternate)

    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.dataset.collection import DatasetCollection

    target_grid = _resolve_target_grid(grids.grid)
    _validate_overlap_options(groupby, overlap.method, overlap.fuse_func)
    _validate_band_options(asset, groupby, grids.resampling, carried.eo_band_names)
    _warn_reduced_representative(
        groupby, overlap.method, overlap.fuse_func, carried.properties
    )
    _validate_grouped_asset(asset, groupby)

    # The items that produced the emitted timesteps, in emitted order — the
    # source of the per-timestep `properties` attributes. One item per timestep
    # in the ungrouped modes; the group's representative in the grouped ones.
    if groupby is not None:
        collection, timestep_items = _from_stac_grouped(
            item_list,
            cast("str", asset),
            _resolve_groupby(groupby),
            rewriter,
            DatasetCollection,
            method=overlap.method,
            fuse_func=overlap.fuse_func,
            errors_as_nodata=tolerated.errors_as_nodata,
            skip_missing=tolerated.skip_missing,
            reference=target_grid,
            rescale=reader.rescale,
            cfg=reader.cfg,
        )
    elif isinstance(asset, str):
        collection, timestep_items = _from_stac_single_asset(
            item_list,
            asset,
            rewriter,
            DatasetCollection,
            cfg=reader.cfg,
            rescale=reader.rescale,
            errors_as_nodata=tolerated.errors_as_nodata,
            skip_missing=tolerated.skip_missing,
            reference=target_grid,
        )
    else:
        collection, timestep_items = _from_stac_multi_asset(
            item_list,
            list(asset),
            rewriter,
            grids.align,
            tolerated.skip_missing,
            DatasetCollection,
            errors_as_nodata=tolerated.errors_as_nodata,
            reference=target_grid,
            rescale=reader.rescale,
            cfg=reader.cfg,
            resampling=grids.resampling,
            eo_band_names=carried.eo_band_names,
        )

    if target_grid is not None:
        # align()'s default inplace=False (used here) always returns a new
        # collection; only inplace=True returns None.
        collection = cast("DatasetCollection", collection.align(target_grid))
    # After the align, which builds a fresh collection that would not inherit
    # them (see DatasetCollection.time_attrs).
    time_attrs = _collect_time_attrs(timestep_items, carried.properties)
    if time_attrs is not None:
        collection._attach_time_attrs(time_attrs)
    return collection


def _validate_band_options(
    asset: str | Sequence[str],
    groupby: Any,
    resampling: str | dict[str, str] | None,
    eo_band_names: bool,
) -> None:
    """Reject `resampling` / `eo_band_names` outside the multi-asset mode.

    Both describe the band axis that only the multi-asset mode builds: the
    single-asset and grouped modes emit whatever bands their source rasters
    carry, so neither option could be honoured there. Failing loudly beats
    ignoring an argument the caller clearly meant.

    This is the **cross-group** half of the check: both options live on
    :class:`~pyramids.dataset.stac_options.Alignment` and
    :class:`~pyramids.dataset.stac_options.CubeProvenance`, neither of which can
    see `asset` or `groupby`, so the mode check has to happen here.

    Args:
        asset: The `asset` spec given to :func:`from_stac`.
        groupby: The `groupby` spec given to :func:`from_stac`.
        resampling: The requested per-band resampling
            (:attr:`Alignment.resampling`), or `None`.
        eo_band_names: Whether `eo:bands` names were requested
            (:attr:`CubeProvenance.eo_band_names`).

    Raises:
        ValueError: Either option was combined with a single-asset or grouped
            build.
    """
    multi_asset = groupby is None and not isinstance(asset, str)
    if not multi_asset:
        if resampling is not None:
            raise ValueError(
                "resampling only applies to a multi-asset build, which is the only "
                "mode that resamples assets onto one band axis. Pass a sequence of "
                "asset keys (and no groupby), or drop resampling."
            )
        if eo_band_names:
            raise ValueError(
                "eo_band_names only applies to a multi-asset build, which is the "
                "only mode that names bands after the requested assets. Pass a "
                "sequence of asset keys (and no groupby), or drop eo_band_names."
            )


def _warn_reduced_representative(
    groupby: Any,
    method: str,
    fuse_func: Callable[[np.ndarray, np.ndarray], None] | None,
    properties: bool | str | Sequence[str],
) -> None:
    """Warn that a group's representative item does not describe reduced pixels.

    `properties=` attaches the group's **first item in item order** to the
    emitted timestep. That item is the one whose pixels win under
    `method="first"`, but every other reduction (and any `fuse_func`) derives
    the timestep from the whole group, so the attached per-granule properties
    describe a granule that did not produce most of the raster. The build is
    still well defined, so this warns rather than raising.

    The gate is "will anything be attached", which is
    :func:`_property_keys`' answer and not `properties is not False`: an
    explicitly empty selection (`properties=[]`) attaches nothing, exactly as
    `False` does, so warning about its representative was advice about
    attributes that were never going to exist.

    Args:
        groupby: The `groupby` spec given to :func:`from_stac`.
        method: The overlap-resolution rule.
        fuse_func: The in-place fuser, or `None`.
        properties: The `properties` spec given to :func:`from_stac`.

    Raises:
        TypeError: `properties` is not a bool / string / sequence of strings —
            raised by :func:`_property_keys`, which this consults for the gate.
    """
    reduced = method != "first" or fuse_func is not None
    if groupby is not None and reduced and properties is not False:
        keys = _property_keys(properties)
        if keys is None or keys:
            rule = "fuse_func" if fuse_func is not None else f"method={method!r}"
            warnings.warn(
                "properties= attaches each group's first item in item order, but "
                f"{rule} derives the timestep from the whole group, so the attached "
                "properties describe a granule that did not produce most of the "
                "emitted pixels. Use method='first', or treat the attributes as the "
                "representative's own.",
                RuntimeWarning,
                stacklevel=3,
            )


def _property_keys(properties: bool | str | Sequence[str]) -> list[str] | None:
    """Normalise a `properties` spec to the key list to keep, or `None` for all.

    Args:
        properties: `True` (every property), a single key, or a sequence of keys.
            `False` is handled by the caller and never reaches here.

    Returns:
        The explicit keys to keep, or `None` when every property is wanted.

    Raises:
        TypeError: `properties` is neither a bool, a string nor a sequence of
            strings.
    """
    if properties is True:
        keys = None
    elif isinstance(properties, str):
        keys = [properties]
    elif isinstance(properties, Sequence):
        if not all(isinstance(key, str) for key in properties):
            raise TypeError(
                f"properties must contain only property-key strings, got {properties!r}."
            )
        keys = list(properties)
    else:
        raise TypeError(
            "properties must be a bool, a property-key string, or a sequence of "
            f"them, got {type(properties).__name__}."
        )
    return keys


def _collect_time_attrs(
    item_list: list[Any],
    properties: bool | str | Sequence[str],
) -> list[dict[str, Any]] | None:
    """Collect the per-timestep attribute dicts requested by `properties`.

    One dict per entry of `item_list`, which the caller has already reduced to
    one item per **emitted** timestep (the group's representative in the grouped
    modes), so the result's length matches `time_length` by construction.

    Args:
        item_list: One STAC item per emitted timestep, in emitted order.
        properties: The `from_stac` `properties` spec. `False` (and an empty
            sequence) means "attach nothing".

    Returns:
        One plain dict per timestep, or `None` when nothing was requested. With
        explicit keys every dict carries all of them, `None` filling the ones an
        item does not declare, so the attribute table is rectangular.

    Raises:
        TypeError: `properties` is not a bool / string / sequence of strings.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.stac._item import item_properties

    attrs: list[dict[str, Any]] | None = None
    if properties is not False:
        keys = _property_keys(properties)
        # `keys == []` is an explicitly empty selection: nothing to attach.
        if keys is None or keys:
            attrs = []
            for item in item_list:
                props = dict(item_properties(item))
                attrs.append(
                    props if keys is None else {key: props.get(key) for key in keys}
                )
    return attrs


def _resolve_target_grid(grid: Grid | None) -> Any:
    """Resolve a :class:`~pyramids.dataset.Grid` to a template Dataset (or None).

    The mode invariants (``like`` xor the ``crs``/``resolution``/``bounds`` trio,
    the trio being all-or-nothing, and the ``anchor`` value) are validated by
    :meth:`Grid.__post_init__`, so this only has to build the template.

    Args:
        grid: A :class:`~pyramids.dataset.Grid`, or `None`.

    Returns:
        The `grid.like` Dataset, a freshly built template Dataset for an explicit
        grid, or `None` when no grid was requested (``None`` or an empty
        ``Grid()``).
    """
    if grid is None or grid.is_empty:
        return None
    if grid.like is not None:
        return grid.like
    # The trio is complete here (guaranteed by Grid.__post_init__).
    crs, resolution, bounds = grid.crs, grid.resolution, grid.bounds
    assert crs is not None and resolution is not None and bounds is not None

    import math

    import numpy as np

    from pyramids.dataset.dataset import Dataset

    minx, miny, maxx, maxy = (float(v) for v in bounds)
    minx = math.floor(minx / resolution) * resolution
    miny = math.floor(miny / resolution) * resolution
    maxx = math.ceil(maxx / resolution) * resolution
    maxy = math.ceil(maxy / resolution) * resolution
    # The shared extent-to-size home, which carries the positivity guard this division
    # open-coded past. The floor/ceil snap above stays where it is -- `grid_size` does no
    # snapping, so folding it in would change the result -- and so does the pixel ceiling
    # below.
    cols, rows = grid_size(
        maxx - minx, maxy - miny, (resolution, resolution), max_px=None
    )
    # Guard against an absurd request (e.g. a degrees/metres resolution mix-up)
    # so a typo raises a clear, actionable error instead of allocating a
    # multi-GB template and OOM-ing. The template carries only the target CRS +
    # geotransform + shape for align; its pixels are never read.
    n_pixels = rows * cols
    if n_pixels > _MAX_TEMPLATE_PIXELS:
        raise ValueError(
            f"target grid is {rows} x {cols} = {n_pixels:,} pixels, exceeding "
            f"the {_MAX_TEMPLATE_PIXELS:,}-pixel limit for an in-memory alignment "
            "template. Use a coarser resolution, a smaller bounds, or pass "
            "like=<Dataset> to match an existing grid."
        )
    return Dataset.from_array(
        np.zeros((rows, cols), dtype="float32"),
        geo_ref=GeoReference(
            top_left_corner=(minx, maxy), cell_size=resolution, epsg=crs
        ),
    )


def _item_datetime(item: Any) -> _datetime_cls:
    """Return a STAC Item's datetime as a tz-aware :class:`datetime`.

    Reads `item.datetime` (pystac) or `properties["datetime"]` (raw JSON, via
    the shared :func:`pyramids.stac._item.item_properties` accessor). An RFC
    3339 string is parsed; a naive datetime is assumed to be UTC.

    Args:
        item: A STAC Item (pystac object or raw dict).

    Returns:
        The item's acquisition time as a timezone-aware :class:`datetime`.

    Raises:
        ValueError: The item carries neither `.datetime` nor
            `properties["datetime"]` — the error names the item via the shared
            :func:`pyramids.stac._item.item_id` accessor.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.stac._item import item_id, item_properties

    when = getattr(item, "datetime", None)
    if when is None:
        when = item_properties(item).get("datetime")
    if when is None:
        raise ValueError(
            f"item {item_id(item)} has no datetime; required for groupby='solar_day'."
        )
    if isinstance(when, str):
        when = _datetime_cls.fromisoformat(when.replace("Z", "+00:00"))
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return when


def _item_centroid_lon(item: Any) -> float:
    """Return the longitude of an item's bbox centroid (0.0 when no bbox).

    The bbox is read through the shared
    :func:`pyramids.stac._item.item_horizontal_bounds` accessor, so pystac Items
    and raw JSON dicts behave identically. A box crossing the antimeridian
    (`west > east`) is averaged across the dateline rather than through the
    prime meridian.

    Args:
        item: A STAC Item (pystac object or raw dict).

    Returns:
        The centroid longitude in degrees, normalised to `[-180, 180]`, or
        `0.0` when the item carries no bbox (no solar-day shift is applied).
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.stac._item import item_horizontal_bounds

    bounds = item_horizontal_bounds(item)
    if bounds is None:
        centroid = 0.0
    else:
        west, _s, east, _n = bounds
        if west <= east:
            centroid = (west + east) / 2.0
        else:
            # Antimeridian-crossing box (L3): average across the dateline by
            # shifting the eastern edge +360, then normalise the midpoint back
            # to [-180, 180].
            mid = (west + east + 360.0) / 2.0
            centroid = mid - 360.0 if mid > 180.0 else mid
    return centroid


def _solar_day(item: Any) -> str:
    """Return an item's solar-day label (ISO date).

    The UTC datetime is shifted by the centroid longitude (15°/hour) so a
    single overpass is not split across the UTC-midnight boundary, then reduced
    to its calendar date.
    """
    shifted = _item_datetime(item) + timedelta(hours=_item_centroid_lon(item) / 15.0)
    return shifted.date().isoformat()


def _item_time_key(item: Any) -> str:
    """Return an item's datetime as an ISO 8601 string (the `groupby="time"` key).

    Items sharing an acquisition instant land in one group; unlike
    :func:`_solar_day` nothing is rounded to a date, so two passes on the same
    day stay apart.

    Args:
        item: A STAC Item (pystac object or raw dict).

    Returns:
        The item's datetime, as returned by :func:`_item_datetime`, in ISO 8601
        form — a string, so the key sorts chronologically.
    """
    return _item_datetime(item).isoformat()


def _resolve_groupby(
    groupby: str | Callable[[Any], Hashable],
) -> Callable[[Any], Hashable]:
    """Resolve a `groupby` spec to a key function `(item) -> hashable`.

    Every grouping mode goes through this one resolver so the modes cannot drift
    apart: :func:`_from_stac_grouped` only ever sees a key function.

    Precedence: a callable is honoured first, then the reserved names
    `"solar_day"`, `"id"` and `"time"`, and only then is a string treated as an
    item property key — so a property named `"time"` is shadowed by the reserved
    word and has to be reached through a callable.

    Args:
        groupby: `"solar_day"`, `"id"`, `"time"`, any other property-key string,
            or a 1-arg callable returning a hashable key.

    Returns:
        A callable mapping one STAC item to its group key.

    Raises:
        ValueError: `groupby` is neither a string nor a callable.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.stac._item import item_id, item_properties

    def _by_property(item: Any, _key: str = str(groupby)) -> Hashable:
        """Group by the value of one item property — the non-reserved fallback.

        The property name is bound as a default argument rather than read from
        the enclosing scope, so the resolved name travels with the returned key
        function.

        Args:
            item: The STAC item being grouped.
            _key: The property name, bound from the enclosing `groupby`.

        Returns:
            The item's value for that property, used as-is as the group key.

        Raises:
            ValueError: The item does not declare the property. Every item has
                to carry it, because a missing key cannot be grouped.
        """
        properties = item_properties(item)
        if _key not in properties:
            raise ValueError(
                f"groupby property {_key!r} is absent on item {item_id(item)!r}. "
                "Pass a property every item declares, one of 'solar_day' / 'id' / "
                "'time', or a callable."
            )
        return cast("Hashable", properties[_key])

    reserved: dict[str, Callable[[Any], Hashable]] = {
        "solar_day": _solar_day,
        "id": item_id,
        "time": _item_time_key,
    }
    if callable(groupby):
        key_fn = groupby
    elif isinstance(groupby, str):
        key_fn = reserved.get(groupby, _by_property)
    else:
        raise ValueError(
            "groupby must be None, 'solar_day', 'id', 'time', a property-key "
            f"string, or a callable (item) -> hashable, got {groupby!r}."
        )
    return key_fn


def _group_key(item: Any, key_fn: Callable[[Any], Hashable]) -> Hashable:
    """Return `key_fn(item)`, reporting a failing or unhashable key clearly.

    Args:
        item: The STAC item being grouped.
        key_fn: The key function from :func:`_resolve_groupby`.

    Returns:
        The item's group key.

    Raises:
        ValueError: The key function raised a **lookup-shaped** failure
            (`TypeError`, `AttributeError`, `KeyError` / `IndexError`) — the
            shape of "this item does not carry what the key function reads" —
            or returned an unhashable key. The message names the offending
            item.
        Exception: Anything else the key function raised reaches the caller
            unchanged, with its own type. Re-labelling every exception as a
            `ValueError` about grouping hid real programming errors in the
            callback, and swallowed `MemoryError` / `RecursionError` too.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.stac._item import item_id

    try:
        key = key_fn(item)
    except ValueError:
        raise
    except (TypeError, AttributeError, LookupError) as exc:
        raise ValueError(
            f"groupby key function failed on item {item_id(item)!r}: {exc}"
        ) from exc
    try:
        hash(key)
    except TypeError as exc:
        raise ValueError(
            f"groupby key {key!r} for item {item_id(item)!r} is not hashable; a "
            "group key must be usable as a dict key."
        ) from exc
    return key


def _sorted_group_keys(keys: Any) -> list[Any]:
    """Sort group keys deterministically, falling back to their `str` form.

    Keys of one type sort naturally (dates, ids, orbit numbers). A property that
    yields mutually-unorderable types (e.g. `1` and `"1"`) would raise, so those
    are ordered by `str(key)` instead of failing the build.

    Args:
        keys: Any iterable of group keys (typically the grouping dict's keys).

    Returns:
        A new list holding the same keys, sorted — natively when they compare,
        by their `str` form otherwise. The keys themselves are not converted.
    """
    try:
        ordered = sorted(keys)
    except TypeError:
        ordered = sorted(keys, key=str)
    return ordered


def _group_slug(key: Any) -> str:
    """Return a filename-safe label for a group key.

    The key is stringified, every character outside `A-Za-z0-9_.+-` is replaced
    by an underscore, and the result is cut to 60 characters, so a key holding a
    path separator, a colon or a very long property value still names a file.

    Args:
        key: A group key of any type (a date string, an item id, a property
            value, whatever the `groupby` key function returned).

    Returns:
        The sanitised label, at most 60 characters. It is not unique by itself —
        two keys can slug the same — so the caller prefixes it with the group's
        ordinal when building the file name.
    """
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", str(key))[:60]


def _validate_overlap_options(
    groupby: Any,
    method: str,
    fuse_func: Callable[[np.ndarray, np.ndarray], None] | None,
) -> None:
    """Reject `method` / `fuse_func` combinations that cannot be honoured.

    Both describe how overlapping pixels in one group are resolved, so they are
    mutually exclusive, and both are meaningless without a `groupby` (one
    timestep per item has no overlap to resolve). Failing loudly here beats
    silently ignoring an argument the caller clearly meant.

    This is the **cross-group** half of the check: it reads `groupby`, which
    :class:`~pyramids.dataset.stac_options.GroupFusion` cannot see. The
    within-group half — that `fuse_func` is callable at all — is enforced by
    that dataclass' own `__post_init__`.

    Args:
        groupby: The `groupby` spec given to :func:`from_stac`.
        method: The requested mosaic method.
        fuse_func: The requested in-place fuser, or `None`.

    Raises:
        ValueError: `fuse_func` or a non-default `method` was combined with
            `groupby=None`, or `fuse_func` with a non-default `method`.
    """
    if groupby is None:
        if fuse_func is not None:
            raise ValueError(
                "fuse_func only applies to a grouped mosaic: with groupby=None every "
                "item is its own timestep, so there is no overlap to fuse. Pass "
                "groupby='solar_day' (or another grouping), or drop fuse_func."
            )
        if method != "first":
            raise ValueError(
                f"method={method!r} only applies to a grouped mosaic; with groupby=None "
                "each item is its own timestep. Pass a groupby, or drop method."
            )
    elif fuse_func is not None and method != "first":
        raise ValueError(
            "fuse_func and method are mutually exclusive: fuse_func replaces the "
            f"built-in mosaic for each group, so method={method!r} could not be "
            "honoured. Pass one or the other."
        )


def _sign_href(href: str, signer: Any) -> str:
    """Apply a signer's `sign_href` to `href` (a no-op without a signer).

    The grouped path hands raw hrefs to `merge_rasters`, which signs them
    itself; the fusing and probing paths open the hrefs directly and so have to
    sign them here, with the same hook, to stay consistent with the merge.

    Args:
        href: The asset href to sign.
        signer: A signer exposing `sign_href(href)`, or `None`.

    Returns:
        The signed href, or `href` unchanged when `signer` is `None`.
    """
    return href if signer is None else signer.sign_href(href)


def _carry_projection(crs: Any, target: Any) -> None:
    """Re-assign a source raster's projection onto a rebuilt one, as WKT.

    :class:`~pyramids.base.georeference.GeoReference` only takes an `epsg` code,
    and `AbstractDataset.epsg` is `None` for every CRS with no EPSG authority
    code (MODIS sinusoidal, a geostationary product, a custom LCC) — so a raster
    rebuilt from the code alone comes back with **no CRS at all**, which
    silently breaks every later `to_crs`, `crop(bbox)`, `align` and write. The
    WKT carries what the code cannot. A falsy `crs` is skipped: assigning an
    empty WKT would wipe the `from_array` default.

    Args:
        crs: The source raster's `crs` (WKT), possibly empty.
        target: The freshly built, writable raster to stamp it onto.
    """
    if crs:
        target.crs = crs


def _grid_spec(dataset: Any) -> _GridSpec:
    """Summarise a dataset's grid as `(geotransform, epsg, rows, columns, bands, crs)`.

    Only the grid is kept, not the dataset, so a reference grid can outlive the
    raster it was learned from without holding a GDAL handle open. The
    projection travels as **WKT alongside** the EPSG code, because `epsg` is
    `None` for a CRS with no authority code and would lose the projection
    entirely (see :func:`_carry_projection`).

    Args:
        dataset: An open :class:`~pyramids.dataset.dataset.Dataset` whose grid
            is to be remembered.

    Returns:
        A plain `(geotransform, epsg, rows, columns, bands, crs)` tuple — the
        three counts cast to `int` — in the shape :func:`_write_nodata_plane`
        expects.
    """
    return (
        dataset.geotransform,
        dataset.epsg,
        int(dataset.rows),
        int(dataset.columns),
        int(dataset.band_count),
        dataset.crs,
    )


def _write_nodata_plane(
    spec: _GridSpec | None,
    out_path: str,
    *,
    band_count: int | None = None,
    reason: str = "",
) -> None:
    """Write an all-`NaN` raster on `spec`'s grid (the `errors_as_nodata` filler).

    Args:
        spec: The reference grid from :func:`_grid_spec`, or `None` when none is
            known yet.
        out_path: Where to write the plane.
        band_count: Band count to write; defaults to the reference's.
        reason: Appended to the error raised when `spec` is `None`, naming what
            could not be substituted.

    Raises:
        ValueError: `spec` is `None` — a no-data plane needs a grid, and none is
            known.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.dataset.dataset import Dataset

    if spec is None:
        raise ValueError(
            "errors_as_nodata cannot synthesise a no-data plane: no reference grid "
            "is known because no timestep opened successfully and no grid= was "
            f"given. Pass grid=Grid(...) to fix the output grid up front.{reason}"
        )
    geo, epsg, rows, columns, bands, crs = spec
    bands = bands if band_count is None else band_count
    shape = (rows, columns) if bands == 1 else (bands, rows, columns)
    plane = np.full(shape, np.nan, dtype="float32")
    built = Dataset.from_array(
        plane, geo_ref=GeoReference(geo=geo, epsg=epsg), no_data_value=np.nan
    )
    _carry_projection(crs, built)
    built.io.to_file(out_path)


def _warn_unreadable(href: str, exc: Exception) -> None:
    """Warn that `href` could not be read, with its credentials redacted.

    Args:
        href: The unreadable asset href; it is passed through
            :func:`redact_credentials` before it reaches the message, so a
            signed URL does not leak its token into the warning.
        exc: The exception the open failed with, quoted in the message.
    """
    warnings.warn(
        f"errors_as_nodata: substituting a no-data plane for unreadable asset "
        f"{redact_credentials(href)}: {exc}",
        RuntimeWarning,
        stacklevel=3,
    )


def _warn_borrowed_plane_grid(key: Any, spec: _GridSpec | None) -> None:
    """Warn that an empty group's filler plane lands on another group's grid.

    A group whose every source was unreadable has no grid of its own left to
    learn, so the plane is built on the one grid the build knows — the first
    source that opened, in some *other* group. For a collection spanning one
    UTM zone and one resolution that is exactly right; across several it puts a
    timestep on a foreign CRS/resolution, and the mixture is otherwise
    unmarked. Only `grid=` can pin it, which is why this warns when no `grid=`
    was given.

    Args:
        key: The empty group's key, named in the message.
        spec: The grid the plane will use, or `None` — in which case
            :func:`_write_nodata_plane` is about to raise and there is nothing
            to warn about.
    """
    if spec is not None:
        geo, epsg, rows, columns, _bands, _crs = spec
        warnings.warn(
            f"errors_as_nodata: group {key!r} has no readable source, so its no-data "
            f"plane borrows the grid of another group's first readable source "
            f"(epsg={epsg}, {rows}x{columns}, cell size {abs(geo[1])}). Pass "
            "grid=Grid(...) to pin every timestep onto one grid; a collection "
            "spanning several CRSs or resolutions otherwise mixes grids.",
            RuntimeWarning,
            # Five frames out to the caller of `from_stac`: this function,
            # `_GroupMosaicWriter.write`, `_from_stac_grouped`, `from_stac`.
            stacklevel=5,
        )


def _nan_array(dataset: Any) -> np.ndarray:
    """Read a dataset's values as floats with its no-data normalised to `NaN`.

    `fuse_func` callbacks detect "still empty" cells by testing for `NaN`, so
    every array handed to one has to share that convention regardless of the
    sentinel the source file declares.

    Args:
        dataset: An open :class:`~pyramids.dataset.dataset.Dataset` to read.

    Returns:
        The dataset's values as a plain (unmasked) `float64` array, with every
        masked cell replaced by `NaN`. The shape is whatever
        :meth:`pyramids.dataset.engines.io._IO.read_array` returns for that raster.
    """
    values = np.ma.asanyarray(dataset.io.read_array(masked=True)).astype("float64")
    return np.ma.filled(values, np.nan)


def _fuse_group(
    hrefs: list[str],
    out_path: str,
    fuse_func: Callable[[np.ndarray, np.ndarray], None],
    gdal_env: dict[str, str] | None,
) -> _GridSpec:
    """Fuse one group's sources with an in-place callback and write the result.

    The first source defines the grid; the remaining ones are aligned onto it
    (nearest) when they differ, so the callback never sees mismatched shapes.
    Values are read with no-data normalised to `NaN`
    (see :func:`_nan_array`), the callback is applied pairwise in item order,
    and the accumulator is written as a `NaN`-no-data raster.

    Args:
        hrefs: The group's (already signed) source hrefs, in item order.
        out_path: Where to write the fused raster.
        fuse_func: In-place fuser `(dst, src) -> None`; its return is ignored.
        gdal_env: Signer GDAL config installed around the reads.

    Returns:
        The written raster's grid spec (see :func:`_grid_spec`).
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.dataset.dataset import Dataset

    with _read_config(hrefs, gdal_env):
        reference = Dataset.read_file(hrefs[0])
        accumulator = _nan_array(reference)
        for href in hrefs[1:]:
            source = Dataset.read_file(href)
            if not source.spatial.same_grid(reference):
                source = source.spatial.align(reference)
            fuse_func(accumulator, _nan_array(source))
        fused = Dataset.from_array(
            accumulator,
            geo_ref=GeoReference(geo=reference.geotransform, epsg=reference.epsg),
            no_data_value=np.nan,
        )
        _carry_projection(reference.crs, fused)
        fused.io.to_file(out_path)
        spec = _grid_spec(reference)
    return spec


def _readable_hrefs(
    hrefs: list[str],
    signer: Any,
    gdal_env: dict[str, str] | None,
    spec: _GridSpec | None,
) -> tuple[list[str], _GridSpec | None]:
    """Probe `hrefs`, dropping the unreadable ones and learning a grid.

    The probe opens the **signed** href but returns the surviving hrefs
    unsigned, because the merge that consumes them signs every source itself —
    signing twice could graft a second token onto an already-signed URL.

    Args:
        hrefs: Candidate source hrefs, unsigned.
        signer: Optional signer whose `sign_href` is applied for the probe.
        gdal_env: Signer GDAL config installed around the probe opens.
        spec: The reference grid learned so far, or `None`.

    Returns:
        The readable subset of `hrefs` (order preserved, unsigned) and the
        reference grid, taken from the first source that opened when none was
        known yet.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.dataset.dataset import Dataset

    readable: list[str] = []
    for href in hrefs:
        signed = _sign_href(href, signer)
        try:
            with _read_config(signed, gdal_env):
                dataset = Dataset.read_file(signed)
        except (OSError, RuntimeError) as exc:
            _warn_unreadable(signed, exc)
            continue
        if spec is None:
            spec = _grid_spec(dataset)
        readable.append(href)
    return readable, spec


def _single_asset_tolerant(
    hrefs: list[str],
    gdal_env: dict[str, str] | None,
    collection_cls: Any,
    reference: Any,
    known_unreadable: dict[int, Exception] | None = None,
) -> DatasetCollection:
    """Build the single-asset stack, swapping unreadable hrefs for no-data planes.

    Every href whose fate is not already known is opened once up front
    (`errors_as_nodata` cannot be lazy — an unreadable URL is only discovered by
    opening it); the readable ones still back the collection directly, so the
    pixel reads stay lazy.

    Args:
        hrefs: The resolved, signed asset hrefs, one per item.
        gdal_env: Signer GDAL config for the probe opens and the collection.
        collection_cls: The :class:`DatasetCollection` class (cycle-free).
        reference: The `grid=` template Dataset, or `None`.
        known_unreadable: Positions whose staging open already failed, mapped
            to the exception, from :func:`_single_asset_hrefs`. They are
            substituted without being probed again: re-probing would pass for a
            transient failure and leave the unrescaled href backing the
            timestep.

    Returns:
        DatasetCollection: One timestep per item, unreadable ones filled.

    Raises:
        ValueError: No href opened and no `grid=` was given, so no plane can be
            synthesised.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.dataset.dataset import Dataset

    failures = {} if known_unreadable is None else known_unreadable
    spec = None if reference is None else _grid_spec(reference)
    opened: list[str | None] = []
    for index, href in enumerate(hrefs):
        if index in failures:
            _warn_unreadable(href, failures[index])
            opened.append(None)
            continue
        try:
            with _read_config(href, gdal_env):
                dataset = Dataset.read_file(href)
        except (OSError, RuntimeError) as exc:
            _warn_unreadable(href, exc)
            opened.append(None)
            continue
        if spec is None:
            spec = _grid_spec(dataset)
        opened.append(href)

    out_dir = artifact_dir()
    paths: list[str] = []
    for index, probed in enumerate(opened):
        if probed is not None:
            paths.append(probed)
            continue
        out_path = os.path.join(out_dir, f"nodata_{index:04d}.tif")
        _write_nodata_plane(spec, out_path, reason=" The failing timestep is kept.")
        paths.append(out_path)
    # collection_cls is always the real DatasetCollection class (passed by every
    # caller); typed Any here only to dodge the import cycle noted above.
    return cast(
        "DatasetCollection",
        collection_cls.from_files(paths, gdal_env=_read_env(paths, gdal_env)),
    )


class _AssetStaging:
    """Where a build materialises the sources that `rescale` / `cfg` rewrite.

    `rescale` and `cfg` are the only two reasons a source has to be copied
    before it is read, so they decide *together* whether a scratch directory is
    needed at all, whether the mosaic keeps its own signer (a copy is opened
    here, so its href is signed here, and signing it again downstream would
    graft a second token onto an already-signed URL), and where each copy
    lands. The `gdal_env` the copy is opened under and the `tolerate` flag
    travel with them, so the five are one unit: the staging area, which either
    exists or does not.

    Attributes:
        rescale: Whether each source's `raster:bands` packing is applied.
        cfg: The `stac_cfg`-style mapping supplying overrides, or `None`.
        gdal_env: Signer GDAL config installed around the materialising reads.
        tolerate: Pass an unreadable source through instead of raising.
        active: Whether anything has to be materialised at all.
        directory: The scratch directory holding the copies, or `None` when
            `active` is `False`.
    """

    def __init__(
        self,
        *,
        rescale: bool,
        cfg: Any,
        gdal_env: dict[str, str] | None,
        tolerate: bool,
    ) -> None:
        """Decide whether staging is needed and claim its directory if so.

        Args:
            rescale: Apply each source's `raster:bands` `scale` / `offset`.
            cfg: The `stac_cfg`-style mapping, or `None`.
            gdal_env: Signer GDAL config for the materialising reads.
            tolerate: Tolerate an unreadable source (the caller's
                `errors_as_nodata`).
        """
        self.rescale = rescale
        self.cfg = cfg
        self.gdal_env = gdal_env
        self.tolerate = tolerate
        self.active = rescale or cfg is not None
        self.directory = artifact_dir() if self.active else None

    def stage(
        self, item: Any, key: str, href: str, filename: str, collection_id: str | None
    ) -> _StagedAsset:
        """Materialise one source into the staging directory.

        Args:
            item: The STAC item declaring the asset.
            key: The resolved asset key on that item.
            href: The asset href, already signed.
            filename: The copy's base name inside the staging directory.
            collection_id: The item's collection id, for the `cfg` lookup.

        Returns:
            The staged asset — the copy's path, or `href` unchanged when there
            was nothing to apply, and the open failure when one was tolerated.
            A caller that ignores :attr:`_StagedAsset.unreadable` publishes the
            raw source in place of the rewritten one.
        """
        return _materialise_asset(
            item,
            key,
            href,
            os.path.join(cast("str", self.directory), filename),
            rescale=self.rescale,
            cfg=self.cfg,
            collection_id=collection_id,
            gdal_env=self.gdal_env,
            tolerate=self.tolerate,
        )

    def discard(self) -> None:
        """Reclaim the staging directory, if there was one.

        The copies are only needed until the output they feed is written — the
        collection is backed by the output, not by them — so they are reclaimed
        here instead of at interpreter exit.
        """
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)


@dataclass
class _ItemGroups:
    """Items bucketed by group key, each bucket with its representative item.

    `sources` and `representatives` are filled in the same pass, keyed by the
    same group key, and read back together in the same sorted order — the
    bucket's hrefs become one timestep and its representative describes that
    timestep — so they are one concept rather than two parallel dicts the
    caller has to keep in step.

    Attributes:
        sources: Group key → the group's source hrefs, in item order.
        representatives: Group key → the group's first item in item order, the
            documented representative for `from_stac(properties=...)`.
    """

    sources: dict[Hashable, list[str]] = field(
        default_factory=lambda: defaultdict(list)
    )
    representatives: dict[Hashable, Any] = field(default_factory=dict)

    def add(
        self, key: Hashable, item: Any, href: str, *, readable: bool = True
    ) -> None:
        """Record one item's href under its group key.

        Args:
            key: The item's group key.
            item: The item itself; kept as the representative when it is the
                first of its group.
            href: The item's resolved (and possibly staged) source href.
            readable: `False` when the source is already known not to open, so
                the group *key* is registered — the timestep is still emitted,
                filled from the reference grid — but the href is not offered to
                the mosaic. Dropping the href rather than the whole entry is
                what keeps `time_length` the same as it is for a persistent
                failure.
        """
        bucket = self.sources[key]
        if readable:
            bucket.append(href)
        self.representatives.setdefault(key, item)

    def __bool__(self) -> bool:
        """Return whether any group was recorded.

        Returns:
            `True` when at least one item was bucketed.
        """
        return bool(self.sources)

    @property
    def ordered_keys(self) -> list[Any]:
        """The group keys in emitted order.

        Returns:
            The keys sorted by :func:`_sorted_group_keys`, so `time_length` and
            the per-timestep order are deterministic.
        """
        return _sorted_group_keys(self.sources)

    def represent(self, keys: Sequence[Any]) -> list[Any]:
        """Return each key's representative item, in `keys` order.

        Args:
            keys: The group keys in emitted order.

        Returns:
            One item per key — the group's first item in item order.
        """
        return [self.representatives[key] for key in keys]


def _bucket_group_hrefs(
    item_list: list[Any],
    asset: str,
    key_fn: Callable[[Any], Hashable],
    rewriter: _HrefRewriter,
    staging: _AssetStaging,
    skip_missing: bool,
) -> _ItemGroups:
    """Resolve one asset per item and bucket the hrefs by group key.

    Args:
        item_list: The (already filtered) STAC items.
        asset: The single asset key, or alias, to resolve on each item.
        key_fn: Maps an item to its group key (built by
            :func:`_resolve_groupby`).
        rewriter: The href rewriter; only its `patch_url` runs on the merge's
            path, because the merge signs its own sources — a staged copy, which
            is opened here, is signed here instead.
        staging: The staging area that materialises `rescale` / `cfg` sources.
        skip_missing: Drop items lacking the asset key instead of raising.

    Returns:
        The bucketed hrefs and each group's representative item.

    Raises:
        StacAssetError: An item lacks the asset and `skip_missing` is `False`.
    """
    groups = _ItemGroups()
    for index, item in enumerate(item_list):
        key, collection_id = _asset_key_for(item, asset, staging.cfg)
        try:
            href = rewriter.resolve(item, key)
        except StacAssetError:
            if skip_missing:
                continue
            raise
        if rewriter.patch_url is not None:
            href = rewriter.patch_url(href)
        readable = True
        if staging.active:
            staged = staging.stage(
                item,
                key,
                _sign_href(href, rewriter.signer),
                f"source_{index:04d}.tif",
                collection_id,
            )
            href = staged.path
            if staged.unreadable:
                # The staging open already failed, so this source has no usable
                # pixels. Leaving it in the bucket would mosaic the raw, un-
                # rewritten href whenever the group's own probe happens to
                # succeed on a second attempt (a transient outage).
                _warn_unreadable(href, cast("Exception", staged.error))
                readable = False
        groups.add(_group_key(item, key_fn), item, href, readable=readable)
    return groups


class _GroupMosaicWriter:
    """Writes one raster per item group, carrying the filler-plane grid along.

    The `reference` grid and the `spec` learned from the first source that opens
    are one piece of state — the grid an `errors_as_nodata` filler plane is
    built on — and that state is the only thing that travels from one group to
    the next. Holding it here is what lets a group be written by a single call
    instead of threading the evolving grid back out of a helper per group.

    Attributes:
        out_dir: Where the per-group mosaics are written.
        reference: The caller's `grid=` template Dataset, or `None`.
        spec: The grid a filler plane is built on — the `grid=` template when
            given, else the grid of the first source that opens anywhere in the
            build. A group that needs a plane has, by definition, nothing
            readable of its own left to learn a grid from, so the plane's grid
            is necessarily another group's; `_warn_borrowed_plane_grid` says so
            rather than letting it pass silently.
        signer: The signer the mosaic applies to its own sources, or `None` when
            the sources were staged (and so are already signed).
        gdal_env: Signer GDAL config installed around the probes and reads.
        method: The overlap-resolution rule handed to `merge_rasters`.
        fuse_func: The in-place fuser replacing the built-in mosaic, or `None`.
        errors_as_nodata: Drop unreadable sources from their group.
    """

    def __init__(
        self,
        out_dir: str,
        *,
        reference: Any,
        signer: Any,
        gdal_env: dict[str, str] | None,
        method: str,
        fuse_func: Callable[[np.ndarray, np.ndarray], None] | None,
        errors_as_nodata: bool,
    ) -> None:
        """Seed the filler-plane grid from the caller's `grid=`, if any.

        Args:
            out_dir: Directory the per-group mosaics are written into.
            reference: The `grid=` template Dataset, or `None`.
            signer: The signer the mosaic applies to its sources, or `None`.
            gdal_env: Signer GDAL config for the probes and reads.
            method: Overlap-resolution rule for `merge_rasters`.
            fuse_func: Optional in-place `(dst, src) -> None` fuser.
            errors_as_nodata: Drop unreadable sources from their group.
        """
        self.out_dir = out_dir
        self.reference = reference
        self.signer = signer
        self.gdal_env = gdal_env
        self.method = method
        self.fuse_func = fuse_func
        self.errors_as_nodata = errors_as_nodata
        self.spec = None if reference is None else _grid_spec(reference)

    def write(self, index: int, key: Any, sources: list[str]) -> str:
        """Write one group's timestep and remember any grid it taught us.

        Args:
            index: The group's ordinal in emitted order, prefixed to the file
                name so two keys that slug the same still name two files.
            key: The group key, named in the file name and in the warnings.
            sources: The group's source hrefs, in item order.

        Returns:
            The written raster's path.

        Raises:
            ValueError: The group is empty and no reference grid is known.
        """
        # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
        # pyramids.dataset import cycle (see _resolve_asset_href above).
        from pyramids.dataset.merge import merge_rasters

        out_path = os.path.join(self.out_dir, f"{index:04d}_{_group_slug(key)}.tif")
        if self.errors_as_nodata:
            sources, self.spec = _readable_hrefs(
                sources, self.signer, self.gdal_env, self.spec
            )
        if not sources:
            if self.reference is None:
                _warn_borrowed_plane_grid(key, self.spec)
            _write_nodata_plane(
                self.spec, out_path, reason=f" The empty group is key {key!r}."
            )
        elif self.fuse_func is not None:
            self.spec = _fuse_group(
                [_sign_href(href, self.signer) for href in sources],
                out_path,
                self.fuse_func,
                self.gdal_env,
            )
        else:
            with _read_config(sources):
                merge_rasters(sources, out_path, method=self.method, signer=self.signer)
        return out_path


def _from_stac_grouped(
    item_list: list[Any],
    asset: str,
    key_fn: Callable[[Any], Hashable],
    rewriter: _HrefRewriter,
    collection_cls: Any,
    *,
    method: str = "first",
    fuse_func: Callable[[np.ndarray, np.ndarray], None] | None = None,
    errors_as_nodata: bool = False,
    skip_missing: bool = False,
    reference: Any = None,
    rescale: bool = False,
    cfg: Any = None,
) -> tuple[DatasetCollection, list[Any]]:
    """Mosaic each group of items of one asset into a single timestep.

    Items are bucketed by `key_fn` (built by :func:`_resolve_groupby`), and each
    bucket's asset hrefs are mosaicked with
    ``merge_rasters(method=method)`` — or, when a `fuse_func` is given, fused
    with that callback instead. The per-group mosaics, in sorted-key order, back
    the returned collection. The signer is applied by `merge_rasters`, so hrefs
    are not pre-signed for that path (only `patch_url` is); the fusing path
    signs them itself.

    Args:
        item_list: The (filtered) STAC items.
        asset: The single asset key to mosaic.
        key_fn: Maps an item to its group key.
        rewriter: The href rewriter carrying `patch_url` (applied before the
            merge's signer), the signer (applied by `merge_rasters` / the fuser)
            and the signer's GDAL environment.
        collection_cls: The :class:`DatasetCollection` class (cycle-free).
        method: Overlap-resolution rule for `merge_rasters` (default
            ``"first"`` — the historical solar-day behaviour).
        fuse_func: Optional in-place `(dst, src) -> None` fuser replacing the
            built-in merge.
        errors_as_nodata: Drop unreadable sources from their group, and emit a
            no-data plane for a group left with none.
        skip_missing: Drop items lacking the asset key instead of raising.
        reference: The `grid=` template Dataset used as every no-data plane's
            grid, or `None` — in which case the plane is built on the grid of
            the first source that opens anywhere in the build. A group that
            needs a plane has nothing readable of its own left, so that grid is
            necessarily **another group's**; the substitution warns about it,
            and `grid=` is the only way to pin it.
        rescale: Apply each source's `raster:bands` `scale` / `offset` before
            it is mosaicked, so a group fuses physical values rather than
            stored counts.
        cfg: The `stac_cfg`-style mapping supplying per-asset overrides and
            band aliases, or `None`.

    Returns:
        The collection — one timestep per distinct group key — and each group's
        **representative item** (the first item of the group in item order) in
        the same emitted order, so the caller can derive per-timestep
        attributes without re-deriving the grouping.

    Raises:
        ValueError: No items remain to group, or a group needs a no-data plane
            and no reference grid is known.
    """
    if not item_list:
        raise ValueError("from_stac(groupby=...) received no items.")

    staging = _AssetStaging(
        rescale=rescale,
        cfg=cfg,
        gdal_env=rewriter.gdal_env,
        tolerate=errors_as_nodata,
    )
    groups = _bucket_group_hrefs(
        item_list, asset, key_fn, rewriter, staging, skip_missing
    )
    if not groups:
        raise ValueError(
            "from_stac(groupby=...) produced no groups (every item was missing the "
            "requested asset)."
        )

    writer = _GroupMosaicWriter(
        artifact_dir(),
        reference=reference,
        # A staged source was opened — and so signed — while it was staged, so
        # the mosaic's own signer is dropped there, or an already-signed href
        # would be signed twice.
        signer=None if staging.active else rewriter.signer,
        gdal_env=rewriter.gdal_env,
        method=method,
        fuse_func=fuse_func,
        errors_as_nodata=errors_as_nodata,
    )
    ordered_keys = groups.ordered_keys
    # An explicit loop, not a comprehension: `write` emits warnings whose
    # `stacklevel` counts frames out to the caller of `from_stac`, and a
    # comprehension is a frame of its own before Python 3.12 inlined it.
    group_paths: list[str] = []
    for index, key in enumerate(ordered_keys):
        group_paths.append(writer.write(index, key, groups.sources[key]))
    staging.discard()

    # collection_cls is always the real DatasetCollection class (passed by every
    # caller); typed Any here only to dodge the import cycle noted above.
    collection = cast("DatasetCollection", collection_cls.from_files(group_paths))
    return collection, groups.represent(ordered_keys)


def _item_band_hrefs(
    item: Any,
    asset_keys: list[str],
    locate: Callable[[Any, str], str],
    out_dir: str,
    index: int,
    *,
    rescale: bool,
    cfg: Any,
    gdal_env: dict[str, str] | None,
    tolerate: bool,
) -> tuple[list[str], list[str], tuple[str, Exception] | None]:
    """Resolve one item's band assets, materialising those with overrides.

    Args:
        item: The STAC Item.
        asset_keys: The asset keys (or aliases) to stack, in band order.
        locate: Maps an item and asset key to the href to open
            (:meth:`_HrefRewriter.locate`).
        out_dir: Directory the materialised copies are written to.
        index: The item's position, used to name those copies.
        rescale: Apply each asset's `raster:bands` `scale` / `offset`.
        cfg: The `stac_cfg`-style mapping, or `None`.
        gdal_env: Signer GDAL config installed around the materialising reads.
        tolerate: Pass an unreadable asset through instead of raising.

    Returns:
        One path per requested asset, in band order; the subset of those paths
        this call **materialised** — intermediates the caller deletes once the
        band stack has been written, since the collection is backed by the stack
        and never by them; and the first `(href, exception)` whose staging open
        failed, or `None`. That failure makes the whole timestep unreadable: a
        band left on its raw href while its siblings were rewritten puts one
        timestep's bands in **different units**, which nothing downstream marks.

    Raises:
        StacAssetError: The item lacks one of the requested assets.
    """
    hrefs: list[str] = []
    materialised: list[str] = []
    failure: tuple[str, Exception] | None = None
    for position, asset_key in enumerate(asset_keys):
        key, collection_id = _asset_key_for(item, asset_key, cfg)
        href = locate(item, key)
        if rescale or cfg is not None:
            staged = _materialise_asset(
                item,
                key,
                href,
                os.path.join(out_dir, f"stac_item_{index}_band_{position}.tif"),
                rescale=rescale,
                cfg=cfg,
                collection_id=collection_id,
                gdal_env=gdal_env,
                tolerate=tolerate,
            )
            href = staged.path
            if staged.copy is not None:
                materialised.append(staged.copy)
            if staged.unreadable and failure is None:
                failure = (href, cast("Exception", staged.error))
        hrefs.append(href)
    return hrefs, materialised, failure


def _unreadable_source(
    hrefs: list[str], gdal_env: dict[str, str] | None
) -> tuple[str, Exception] | None:
    """Return the first href that will not open, with the error it failed with.

    The `errors_as_nodata` probe for the multi-asset band stack. The stack
    itself (:meth:`Dataset.from_band_files`) does far more than open its
    sources — dtype promotion, alignment warps, band naming and the output
    write — and GDAL reports a bad creation option, a full disk or a failed
    warp as the same `RuntimeError` / `OSError` an unreachable source raises.
    Probing the sources separately keeps `errors_as_nodata` to the IO failures
    it documents and lets a build failure raise.

    Args:
        hrefs: The item's resolved band hrefs, in band order.
        gdal_env: Signer GDAL config installed around the probe opens.

    Returns:
        The first `(href, exception)` that failed to open, or `None` when every
        source opens.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.dataset.dataset import Dataset

    failure: tuple[str, Exception] | None = None
    for href in hrefs:
        try:
            with _read_config(href, gdal_env):
                Dataset.read_file(href)
        except (OSError, RuntimeError) as exc:
            failure = (href, exc)
            break
    return failure


def _disambiguate(
    candidate: str,
    fallback: str,
    taken: Sequence[str],
    reserved: Sequence[str] = (),
) -> str:
    """Return the first of `candidate` / `fallback` / a suffix that is free.

    The band-name uniqueness guard for :func:`_eo_band_names`. Preferring the
    `eo:bands` name and falling back to the asset key is not enough on its own:
    the asset key can be taken too — `asset=["B04", "red"]` where `B04`'s
    `eo:bands` name is `"red"` collides on *both* candidates — so the last
    resort appends `_2`, `_3`, … until the name is free.

    The suffix also has to skip `reserved`. Minting a name that a **later**
    asset was asked for by key kept the names unique but mis-attributed them:
    for `asset=["B04", "red", "red_2"]` with `B04`'s `eo:bands` name `"red"`,
    the `red` asset minted `"red_2"`, so `band_names.index("red_2")` selected
    the `red` asset's pixels while the asset the caller literally named `red_2`
    answered to `red_2_2`. Only the suffix is restricted this way: `candidate`
    and `fallback` keep the documented `eo:bands`-first preference.

    Args:
        candidate: The preferred name (the `eo:bands` one).
        fallback: The name to use when `candidate` is taken (the asset key).
        taken: The names already assigned to earlier bands.
        reserved: Names a later band will claim as its own asset key, which a
            minted suffix must not take.

    Returns:
        A name that is not in `taken`, and — when it had to be minted — not in
        `reserved` either.
    """
    name = candidate if candidate not in taken else fallback
    if name in taken:
        suffix = 2
        while f"{name}_{suffix}" in taken or f"{name}_{suffix}" in reserved:
            suffix += 1
        name = f"{name}_{suffix}"
    return name


def _eo_band_names(item: Any, asset_keys: list[str], cfg: Any) -> list[str]:
    """Name one item's bands from `eo:bands`, falling back to the asset keys.

    An asset's `eo:bands` may name several bands, but a `from_stac` band is one
    whole asset, so only a single-entry `eo:bands` can rename it; anything else
    (absent, nameless, or multi-band) keeps the asset key. A name that would
    collide with another band's falls back to the asset key, and then — when
    that is taken as well — to a `_2` / `_3` suffix, because
    :meth:`Dataset.band_names` must stay one unique name per band. The suffix
    skips the keys of the assets still to be named, so it can never label one
    band with another band's own asset key (see :func:`_disambiguate`).

    Args:
        item: The STAC Item whose assets are being stacked.
        asset_keys: The asset keys (or aliases) being stacked, in band order.
        cfg: The `stac_cfg`-style mapping used to resolve an alias, or `None`.

    Returns:
        One band name per requested asset, in band order, with no duplicates.
    """
    # Imported lazily to break the pyramids.dataset -> pyramids.stac ->
    # pyramids.dataset import cycle (see _resolve_asset_href above).
    from pyramids.stac._extensions import read_extension_metadata

    names: list[str] = []
    for position, asset_key in enumerate(asset_keys):
        key, _collection_id = _asset_key_for(item, asset_key, cfg)
        derived = read_extension_metadata(item, key).get("band_names")
        candidate = derived[0] if derived and len(derived) == 1 else asset_key
        names.append(
            _disambiguate(candidate, asset_key, names, asset_keys[position + 1 :])
        )
    return names


def _rekey_resampling(
    resampling: str | dict[str, str] | None,
    asset_keys: list[str],
    band_names: list[str],
) -> str | dict[str, str] | None:
    """Re-key an asset-keyed `resampling` mapping onto the output band names.

    A caller keys `resampling` by asset key (what they asked for), while
    :meth:`Dataset.from_band_files` matches it against the band names — which
    `eo_band_names` may have renamed. A scalar method and `None` pass straight
    through.

    A key requested twice resolves to its **first** band. The plain dict
    comprehension kept the last index, so `asset=["B04", "B04"]` sent
    `resampling={"B04": ...}` to the disambiguated `B04_2` rather than to the
    band that still answers to `B04` — a silently misdirected resampling
    method, and the sort of thing that pairs badly with the band-name
    disambiguator.

    Args:
        resampling: The `from_stac` `resampling` spec.
        asset_keys: The requested asset keys, in band order.
        band_names: The output band names, in the same order.

    Returns:
        The spec as :meth:`Dataset.from_band_files` expects it.
    """
    if isinstance(resampling, dict):
        positions: dict[str, int] = {}
        for index, key in enumerate(asset_keys):
            positions.setdefault(key, index)
        rekeyed: str | dict[str, str] | None = {
            band_names[positions[key]] if key in positions else key: method
            for key, method in resampling.items()
        }
    else:
        rekeyed = resampling
    return rekeyed


class _BandAxis:
    """The band axis a multi-asset build stacks the requested assets onto.

    `asset_keys`, `align`, `resampling` and `eo_band_names` describe one thing —
    the band axis that only the multi-asset mode builds, which is why
    :func:`_validate_band_options` rejects them together elsewhere. They are
    born together as :func:`from_stac` arguments and are all consumed at a
    single point, the band stack, with `cfg` joining them for the `eo:bands`
    name lookup. The two derivations that touch nothing else —
    :func:`_eo_band_names` and :func:`_rekey_resampling` — live here with them.

    Attributes:
        asset_keys: The asset keys to stack, in band order. Also the default
            band names, and always the keys a `resampling` mapping is read by.
        align: Resample mismatched assets onto the first asset's grid.
        resampling: Global or per-asset-key resampling method, or `None`.
        eo_band_names: Name the bands from each asset's `eo:bands` metadata.
        cfg: The `stac_cfg`-style mapping, or `None`.
    """

    def __init__(
        self,
        asset_keys: list[str],
        *,
        align: bool,
        resampling: str | dict[str, str] | None,
        eo_band_names: bool,
        cfg: Any,
    ) -> None:
        """Capture the band-axis description of one multi-asset build.

        Args:
            asset_keys: Asset keys to stack, in band order.
            align: Resample mismatched assets onto the first asset's grid.
            resampling: Global or per-asset-key resampling method, or `None`.
            eo_band_names: Name the bands from `eo:bands` metadata.
            cfg: The `stac_cfg`-style mapping, or `None`.
        """
        self.asset_keys = asset_keys
        self.align = align
        self.resampling = resampling
        self.eo_band_names = eo_band_names
        self.cfg = cfg

    def names_for(self, item: Any) -> list[str]:
        """Return the band names one item's stack carries.

        Args:
            item: The STAC item whose `eo:bands` metadata is read when
                `eo_band_names` is set.

        Returns:
            The `eo:bands` names (falling back per band to the asset key), or
            the asset keys themselves.
        """
        return (
            _eo_band_names(item, self.asset_keys, self.cfg)
            if self.eo_band_names
            else self.asset_keys
        )

    def resampling_for(self, band_names: list[str]) -> str | dict[str, str] | None:
        """Re-key the requested resampling onto the emitted band names.

        Args:
            band_names: The band names this item's stack will carry.

        Returns:
            The resampling spec as :meth:`Dataset.from_band_files` expects it.
        """
        return _rekey_resampling(self.resampling, self.asset_keys, band_names)


class _MultiAssetTimesteps:
    """The accumulating result of a multi-asset build.

    `per_item_paths`, `kept_items`, `unreadable` and the learned grid `spec` are
    born together, are appended to in lockstep by every iteration (the
    `unreadable` entries index into `paths`, so the two cannot drift), and are
    read back together once the loop ends. They are the state of one operation
    rather than four loose locals, and the three steps that only ever touch
    them — learning a grid, recording a timestep, and filling the deferred
    planes — belong with them.

    Attributes:
        out_dir: Where the per-item stacks and filler planes are written.
        spec: The grid a filler plane is built on: the `grid=` template when
            given, else the first readable item's grid.
        paths: One backing raster per kept item, in emitted order.
        items: The kept items themselves, in the same order.
        unreadable: `(position in paths, item index)` for every timestep whose
            plane is written once the grid is known.
    """

    def __init__(self, out_dir: str, reference: Any) -> None:
        """Seed the filler-plane grid from the caller's `grid=`, if any.

        Args:
            out_dir: Directory the per-item rasters are written into.
            reference: The `grid=` template Dataset, or `None`.
        """
        self.out_dir = out_dir
        self.spec = None if reference is None else _grid_spec(reference)
        self.paths: list[str] = []
        self.items: list[Any] = []
        self.unreadable: list[tuple[int, int]] = []

    def add_stack(
        self,
        item: Any,
        index: int,
        hrefs: list[str],
        axis: _BandAxis,
        gdal_env: dict[str, str] | None,
    ) -> None:
        """Stack one item's assets band-wise and record the result.

        Args:
            item: The STAC item being stacked.
            index: The item's index in the input list, used in the file name.
            hrefs: The item's resolved, signed per-asset hrefs, in band order.
            axis: The band axis describing names, alignment and resampling.
            gdal_env: Signer GDAL config installed around the stack's reads.
        """
        # Lazy import to break the cycle (see _resolve_asset_href above).
        from pyramids.dataset.dataset import Dataset

        out_path = os.path.join(self.out_dir, f"stac_item_{index}.tif")
        band_names = axis.names_for(item)
        with _read_config(hrefs, gdal_env):
            Dataset.from_band_files(
                hrefs,
                band_names=band_names,
                align=axis.align,
                resampling=axis.resampling_for(band_names),
                path=out_path,
            )
        if self.spec is None:
            self.spec = _grid_spec(Dataset.read_file(out_path))
        self.paths.append(out_path)
        self.items.append(item)

    def defer_plane(self, item: Any, index: int) -> None:
        """Record a timestep whose filler plane is written at the end.

        The plane cannot be written yet: a later item may be the first one that
        opens, and its grid is then the one the plane is built on.

        Args:
            item: The STAC item whose assets could not be opened.
            index: The item's index in the input list, used in the file name and
                in the error naming the failing timestep.
        """
        self.unreadable.append((len(self.paths), index))
        self.paths.append(os.path.join(self.out_dir, f"stac_item_{index}_nodata.tif"))
        self.items.append(item)

    def collection(
        self, collection_cls: Any, band_count: int
    ) -> tuple[DatasetCollection, list[Any]]:
        """Write the deferred planes and build the collection.

        Args:
            collection_cls: The :class:`DatasetCollection` class (cycle-free).
            band_count: Bands each filler plane must carry.

        Returns:
            The collection — one multi-band timestep per kept item — and the
            kept items, in emitted order.

        Raises:
            ValueError: No item was kept, or a plane is needed and no reference
                grid is known.
        """
        if not self.paths:
            raise ValueError(
                "from_stac produced no items (all were missing a requested asset "
                "or filtered out)."
            )
        for position, item_index in self.unreadable:
            _write_nodata_plane(
                self.spec,
                self.paths[position],
                band_count=band_count,
                reason=f" The failing timestep is item index {item_index}.",
            )
        # collection_cls is always the real DatasetCollection class (passed by
        # every caller); typed Any here only to dodge the import cycle above.
        built = cast("DatasetCollection", collection_cls.from_files(self.paths))
        return built, self.items


def _discard_staged_copies(copies: Sequence[str]) -> None:
    """Delete the per-band copies a finished band stack consumed.

    They were only needed until the stack was written; the collection is backed
    by the stack, not by them. Best-effort: a GDAL handle the stack has not
    released yet keeps the file locked on Windows, and the exit sweep then
    reclaims it.

    Args:
        copies: Paths of the materialised per-band copies.
    """
    for copy in copies:
        with contextlib.suppress(OSError):
            os.unlink(copy)


def _from_stac_multi_asset(
    item_list: list[Any],
    asset_keys: list[str],
    rewriter: _HrefRewriter,
    align: bool,
    skip_missing: bool,
    collection_cls: Any,
    *,
    errors_as_nodata: bool = False,
    reference: Any = None,
    rescale: bool = False,
    cfg: Any = None,
    resampling: str | dict[str, str] | None = None,
    eo_band_names: bool = False,
) -> tuple[DatasetCollection, list[Any]]:
    """Stack multiple assets per item into a band axis, then time-stack them.

    For each item, the named assets are resolved, signed, and stacked
    band-wise into one multi-band GeoTIFF (band names = `asset_keys`) under a
    temporary directory; those per-item rasters then back the collection. See
    :func:`from_stac` for the parameter contract.

    Args:
        item_list: The (already filtered/capped) STAC items.
        asset_keys: Asset keys to stack, in band order.
        rewriter: The href rewriter carrying `patch_url`, the signer and the
            signer GDAL config installed around the per-asset opens.
        align: Resample mismatched assets onto the first asset's grid.
        skip_missing: Drop items missing any requested asset instead of raising.
        collection_cls: The :class:`DatasetCollection` class (passed in to keep
            this helper import-cycle-free).
        errors_as_nodata: Substitute a no-data plane for an item whose assets
            are declared but cannot be **opened**, instead of raising. The
            sources are probed one by one (so every href is opened twice); a
            failure of the band stack itself is not an IO failure and still
            raises.
        reference: The `grid=` template Dataset used as the no-data plane's
            grid, or `None` (the first readable item's grid is then used).
        rescale: Apply each asset's own `raster:bands` `scale` / `offset`
            **before** the band stacking, so bands with different packings end
            up in one comparable physical-unit raster.
        cfg: The `stac_cfg`-style mapping supplying per-asset overrides and
            band aliases, or `None`. Band names stay the keys the caller asked
            for, alias or not.
        resampling: Per-band (or global) resampling method handed to
            :meth:`Dataset.from_band_files` for the alignment, keyed by asset
            key. `None` keeps nearest neighbour.
        eo_band_names: Name the bands from each asset's `eo:bands` metadata
            instead of the asset keys, per item, falling back to the asset key
            where that metadata is absent.

    Returns:
        The collection — one multi-band timestep per kept item — and the kept
        items themselves, in emitted order (items dropped by `skip_missing` are
        absent), so the caller can derive per-timestep attributes.

    Raises:
        StacAssetError: An item lacks a requested asset and `skip_missing`
            is `False`.
        ValueError: No items remain after skipping, or an item needs a no-data
            plane and no reference grid is known.
    """
    out_dir = artifact_dir()
    axis = _BandAxis(
        asset_keys,
        align=align,
        resampling=resampling,
        eo_band_names=eo_band_names,
        cfg=cfg,
    )
    timesteps = _MultiAssetTimesteps(out_dir, reference)
    for idx, item in enumerate(item_list):
        try:
            hrefs, materialised, staging_failure = _item_band_hrefs(
                item,
                asset_keys,
                rewriter.locate,
                out_dir,
                idx,
                rescale=rescale,
                cfg=cfg,
                gdal_env=rewriter.gdal_env,
                tolerate=errors_as_nodata,
            )
        except StacAssetError:
            if skip_missing:
                continue
            raise
        # The sources are probed separately from the stack, so only an IO/open
        # failure converts to a no-data plane: the stack's own failures (a bad
        # creation option, a full disk, a failed warp) raise, as the from_stac
        # contract promises. The probe is what makes errors_as_nodata open every
        # href twice. A staging open that already failed wins over the probe:
        # re-probing would pass for a transient outage and leave that one band
        # on its raw href while its siblings were rewritten.
        failure = staging_failure
        if failure is None and errors_as_nodata:
            failure = _unreadable_source(hrefs, rewriter.gdal_env)
        if failure is None:
            timesteps.add_stack(item, idx, hrefs, axis, rewriter.gdal_env)
        else:
            _warn_unreadable(failure[0], failure[1])
            timesteps.defer_plane(item, idx)
        _discard_staged_copies(materialised)
    return timesteps.collection(collection_cls, len(asset_keys))


DEFAULT_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Safety ceiling for an in-memory grid-match template. The template is a
# float32 raster (DatasetCollection.align adopts the template's dtype for its
# resampled output, so it must stay compatible with the source data — a smaller
# dtype would corrupt floats), i.e. ~1 GiB at this limit. Large enough for a
# full Sentinel-2 tile grid (~10980²) or a sizeable mosaic, small enough to turn
# a degrees/metres resolution mix-up into a clear error instead of an OOM.
_MAX_TEMPLATE_PIXELS = 250_000_000


def _utm_epsg(lon: float, lat: float) -> int:
    """Return the EPSG code of the UTM zone containing `(lon, lat)`.

    Thin private wrapper delegating to the public :func:`pyramids.utm.utm_epsg`, so
    the STAC point-cube path and the public helper stay in lock-step.

    Args:
        lon: Longitude in degrees.
        lat: Latitude in degrees.

    Returns:
        `326NN` (northern hemisphere) or `327NN` (southern) for UTM zone `NN`.

    Examples:
        - A point in the Italian Alps falls in UTM 32N:
            ```python
            >>> from pyramids.dataset._stac import _utm_epsg
            >>> _utm_epsg(11.0, 46.0)
            32632

            ```
        - A southern-hemisphere point uses the 327xx band:
            ```python
            >>> _utm_epsg(-58.0, -34.0)
            32721

            ```
    """
    return utm_epsg(lon, lat)


def _point_aoi_bbox(
    lat: float,
    lon: float,
    edge_size: int,
    resolution: float,
    units: str,
) -> tuple[int, tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Compute the local-UTM EPSG, the UTM AOI, and the 4326 search bbox.

    The center `(lat, lon)` is reprojected to its local UTM, snapped to the
    `resolution` grid, and expanded to a square AOI of `edge_size` pixels
    (`units="px"`) or metres (`units="m"`); the UTM square is reprojected back
    to EPSG:4326 for the STAC search.

    Args:
        lat: Center latitude (degrees).
        lon: Center longitude (degrees).
        edge_size: Cube side length, in pixels (`units="px"`) or metres
            (`units="m"`).
        resolution: Pixel size in metres.
        units: `"px"` or `"m"`.

    Returns:
        A `(utm_epsg, utm_bbox, bbox_4326)` tuple: the local UTM EPSG code, the
        resolution-snapped AOI square `(minx, miny, maxx, maxy)` in that UTM CRS
        (the exact target grid), and the same square reprojected to EPSG:4326
        `(w, s, e, n)` for the STAC search.

    Raises:
        ValueError: When `units` is not `"px"` or `"m"`.
    """
    if units not in ("px", "m"):
        raise ValueError(f"units must be 'px' or 'm', got {units!r}.")
    epsg = _utm_epsg(lon, lat)
    to_utm = Transformer.from_crs(4326, epsg, always_xy=True)
    cx, cy = to_utm.transform(lon, lat)
    cx = round(cx / resolution) * resolution
    cy = round(cy / resolution) * resolution
    half = (edge_size / 2.0) * resolution if units == "px" else edge_size / 2.0
    utm_bbox = (cx - half, cy - half, cx + half, cy + half)

    to_wgs = Transformer.from_crs(epsg, 4326, always_xy=True)
    minx, miny, maxx, maxy = utm_bbox
    corners = [(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)]
    lons, lats = [], []
    for x, y in corners:
        clon, clat = to_wgs.transform(x, y)
        lons.append(clon)
        lats.append(clat)
    return epsg, utm_bbox, (min(lons), min(lats), max(lons), max(lats))


class PointCubeOptions(TypedDict, total=False):
    """The keywords :func:`from_point` only passes on to the cube build.

    Attributes:
        align: Multi-asset resolution policy, `True` by default. See
            :attr:`~pyramids.dataset.stac_options.Alignment.align`.
        alternate: `alternate-assets` preference, `None` by default. See
            :func:`from_stac`.
    """

    align: bool
    alternate: str | Sequence[str] | None


def from_point(
    lat: float,
    lon: float,
    *,
    collection: str,
    bands: str | Sequence[str],
    start_date: str,
    end_date: str,
    edge_size: int,
    resolution: float,
    units: str = "px",
    stac: str = DEFAULT_STAC_URL,
    query: Any = None,
    signer: Any = None,
    **options: Unpack[PointCubeOptions],
) -> DatasetCollection:
    """Build a point-centred STAC cube (cubo-style convenience constructor).

    Composes :func:`pyramids.stac.search` (find items) and :func:`from_stac`
    (build the cube) around a point + edge-size + resolution. The center
    `(lat, lon)` is reprojected to its local UTM zone, snapped to the
    `resolution` grid, and expanded to a square AOI of `edge_size` pixels (or
    metres); that AOI (reprojected to EPSG:4326) drives the STAC search.

    The returned cube is resampled onto the exact `edge_size`×`edge_size`
    local-UTM target grid the AOI defines: `from_point` builds a
    :class:`~pyramids.dataset.Grid` (`crs` = the local UTM zone, `resolution`,
    `bounds` = the snapped UTM square) and forwards it to :func:`from_stac`, so
    every timestep is co-registered on that grid regardless of the assets'
    native CRS.

    Args:
        lat: Center latitude in degrees (EPSG:4326).
        lon: Center longitude in degrees (EPSG:4326).
        collection: STAC collection id to search.
        bands: A single asset key or a sequence (multi-asset band axis; see
            :func:`from_stac`).
        start_date: Search start (RFC 3339 / `YYYY-MM-DD`).
        end_date: Search end (RFC 3339 / `YYYY-MM-DD`).
        edge_size: Cube side length, in pixels (`units="px"`) or metres
            (`units="m"`).
        resolution: Pixel size in metres.
        units: `"px"` (default) or `"m"`.
        stac: STAC API root URL. Defaults to the Microsoft Planetary Computer
            (which needs an `earthlens.stac.PlanetaryComputerSigner`).
        query: Optional STAC `query` extension dict (e.g.
            `{"eo:cloud_cover": {"lt": 10}}`).
        signer: Optional signer, forwarded to both the search and the reads.
        **options: How the cube is built from the items: `align` (`True` by
            default), the multi-asset resolution policy, and `alternate`
            (`None` by default), the `alternate-assets` preference. Both are
            forwarded to :func:`from_stac`.

    Returns:
        DatasetCollection: A time-stacked cube over the point AOI, resampled
        onto the exact `edge_size`×`edge_size` local-UTM grid.

    Raises:
        TypeError: When `options` holds a name other than `align` or
            `alternate`.
        ValueError: When `units` is invalid, or the search yields no items.
        OptionalPackageDoesNotExist: When `pystac-client` (the `[stac]` extra)
            is not installed.

    Examples:
        - Build a 64×64 px, 10 m Sentinel-2 cube around a point (network +
          a PC signer required):
            ```python
            >>> from pyramids.dataset import DatasetCollection  # doctest: +SKIP
            >>> from earthlens.stac import PlanetaryComputerSigner  # doctest: +SKIP
            >>> cube = DatasetCollection.from_point(  # doctest: +SKIP
            ...     lat=46.0, lon=11.0, collection="sentinel-2-l2a",
            ...     bands=["B04", "B03", "B02"],
            ...     start_date="2021-06-01", end_date="2021-06-10",
            ...     edge_size=64, resolution=10,
            ...     query={"eo:cloud_cover": {"lt": 10}},
            ...     signer=PlanetaryComputerSigner(),
            ... )

            ```
    """
    unknown = sorted(options.keys() - PointCubeOptions.__annotations__.keys())
    if unknown:
        raise TypeError(
            f"from_point() got an unexpected keyword argument {unknown[0]!r}"
        )
    utm_epsg, utm_bbox, bbox_4326 = _point_aoi_bbox(
        lat, lon, edge_size, resolution, units
    )

    from pyramids.stac.search import search

    items = search(
        stac,
        collection,
        bbox=bbox_4326,
        datetime=f"{start_date}/{end_date}",
        query=query,
        signer=signer,
    )
    # Resample every timestep onto the exact edge_size x edge_size local-UTM
    # target grid the AOI defines (PC-2), so the point cube is co-registered.
    grid = Grid(crs=utm_epsg, resolution=resolution, bounds=utm_bbox)
    return from_stac(
        items,
        bands,
        signer=signer,
        alternate=options.get("alternate"),
        alignment=Alignment(align=options.get("align", True), grid=grid),
    )


def _bbox_ring(bbox: Sequence[float]) -> dict[str, Any]:
    """Return a closed GeoJSON Polygon ring for `[minx, miny, maxx, maxy]`."""
    minx, miny, maxx, maxy = bbox
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [minx, miny],
                [maxx, miny],
                [maxx, maxy],
                [minx, maxy],
                [minx, miny],
            ]
        ],
    }


def _native_bbox_ring(bbox: Sequence[float]) -> list[tuple[float, float]]:
    """Return the closed four-corner ring of a native-CRS bbox.

    Deliberately **not** densified. Subdividing the edges before reprojection
    would let the emitted polygon follow the projection's curvature, but it
    also fills the whole longitude range for an extent that straddles the
    antimeridian: a 16-segment UTM 60N ring measures
    `span=(-179.9684, 179.9227)`, which no `[west, east]` containment test can
    tell apart from a wide ordinary extent (measured: the crossing goes
    undetected). The seam split is worth more than the curvature, so the ring
    stays at its corners and the polar limitation is documented on
    :func:`to_stac_item` instead.

    Args:
        bbox: `[minx, miny, maxx, maxy]` in the dataset's CRS.

    Returns:
        The ring's five `(x, y)` vertices, closed by repeating the first.

    Examples:
        >>> _native_bbox_ring([0.0, 0.0, 2.0, 2.0])
        [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)]
    """
    minx, miny, maxx, maxy = (float(v) for v in bbox)
    return [
        (minx, miny),
        (maxx, miny),
        (maxx, maxy),
        (minx, maxy),
        (minx, miny),
    ]


def _transform_to_4326(
    points: Sequence[tuple[float, float]], epsg: int, precision: int
) -> list[tuple[float, float]]:
    """Reproject `(x, y)` pairs from `epsg` into lon/lat, rounded to `precision`.

    The single reprojection path for everything this module emits — the bbox
    ring and the valid-data footprint both go through it, so their axis order
    can never diverge.

    Args:
        points: The native-CRS coordinate pairs to reproject.
        epsg: The source EPSG code.
        precision: Decimal places to round the lon/lat output to.

    Returns:
        The rounded `(lon, lat)` pairs, in the input order.
    """
    if int(epsg) != 4326:
        # `sr_from_user_input` already stamps traditional axis order, which is
        # the whole reason both operands were being built by hand here.
        src = sr_from_user_input(int(epsg))
        dst = sr_from_user_input(4326)
        transform = osr.CoordinateTransformation(src, dst)
        out = [
            (round(x, precision), round(y, precision))
            for x, y, *_ in transform.TransformPoints([tuple(p) for p in points])
        ]
    else:
        out = [(round(x, precision), round(y, precision)) for x, y in points]
    return out


@dataclass(frozen=True)
class _Footprint:
    """An emitted EPSG:4326 footprint and the native point that represents it.

    The antimeridian split needs a centre longitude, and it has to be the
    centre of the geometry **being split** — the two are born together or they
    describe different polygons. Keeping the representative point beside the
    geometry that produced it is what makes that impossible to get wrong: a
    bbox ring carries its rectangle's centre, a valid-pixel footprint carries
    its own representative point, and a new footprint mode cannot forget to
    supply one.

    Deriving the discriminator from the dataset's bounding rectangle while
    splitting the valid-pixel footprint published the geographic *complement*
    of a partial footprint that missed the rectangle's centre longitude, and
    missed a genuine crossing whose footprint did span it.

    Attributes:
        geometry: The GeoJSON geometry in EPSG:4326.
        bbox: Its `[w, s, e, n]` bbox in EPSG:4326.
        native_center: A point inside the geometry, in the **native** CRS, or
            `None` when there is no CRS to reproject it from (the split then
            relies on the out-of-range test alone).
    """

    geometry: dict[str, Any]
    bbox: list[float]
    native_center: tuple[float, float] | None

    def center_lon(self, epsg: int | None, precision: int) -> float | None:
        """Reproject :attr:`native_center` and return its longitude.

        This is the signal that separates the two readings of an emitted bbox:
        a footprint straddling the antimeridian and a footprint spanning most
        of the globe both land vertices near +/-179, but only the former has a
        centre outside them.

        Args:
            epsg: The native EPSG code, or `None` when the dataset has no CRS.
            precision: Decimal places to round the reprojected longitude to.

        Returns:
            float | None: The centre longitude in EPSG:4326, or `None` when
            there is no point or no CRS, or the reprojection fails.
        """
        centre = None
        if self.native_center is not None and epsg is not None:
            try:
                centre = _transform_to_4326([self.native_center], int(epsg), precision)[
                    0
                ][0]
            except (RuntimeError, TypeError, ValueError):
                centre = None
        return centre

    def split_antimeridian(
        self, epsg: int | None, precision: int
    ) -> tuple[dict[str, Any], list[float]]:
        """Split this footprint at the seam if its own centre says it crosses.

        Args:
            epsg: The native EPSG code, or `None` when the dataset has no CRS.
            precision: Decimal places to round re-emitted coordinates to.

        Returns:
            A `(geometry, bbox)` tuple — this footprint unchanged when it does
            not cross, otherwise a `MultiPolygon` and a `west > east` bbox.
        """
        return _split_antimeridian(
            self.geometry, self.bbox, precision, self.center_lon(epsg, precision)
        )


def _footprint_4326(
    native_bbox: Sequence[float], epsg: int | None, precision: int
) -> _Footprint:
    """Reproject a native-CRS bbox ring to EPSG:4326.

    Args:
        native_bbox: `[minx, miny, maxx, maxy]` in the dataset's CRS.
        epsg: The dataset's EPSG code, or a falsy value when it has no CRS.
        precision: Decimal places to round the reprojected coordinates to.

    Returns:
        The footprint: a GeoJSON Polygon, its `[w, s, e, n]` bbox, and the
        native bbox centre as its representative point. A CRS-less dataset
        yields the world extent (with a warning) and no representative point.

    Notes:
        Only the four corners are sampled (see :func:`_native_bbox_ring`), so a
        projected bbox is emitted as the straight lon/lat quadrilateral through
        them. For a polar stereographic extent all four corners can land on one
        latitude, and the emitted bbox then has zero height; `to_stac_item`
        documents that and names `footprint="data", densify=...` as the way to
        follow the curvature.
    """
    if not epsg:
        warnings.warn(
            "Cannot reproject the footprint to EPSG:4326 (the dataset has no "
            "EPSG code); setting the STAC geometry/bbox to the world extent "
            "(-180, -90, 180, 90).",
            RuntimeWarning,
            # Four frames out, counted through `_resolve_footprint`, so the
            # warning still lands on the caller of `to_stac_item`.
            stacklevel=4,
        )
        world = [-180.0, -90.0, 180.0, 90.0]
        footprint = _Footprint(_bbox_ring(world), world, None)
    else:
        minx, miny, maxx, maxy = (float(v) for v in native_bbox)
        ring = _transform_to_4326(_native_bbox_ring(native_bbox), int(epsg), precision)
        lons = [point[0] for point in ring]
        lats = [point[1] for point in ring]
        footprint = _Footprint(
            {"type": "Polygon", "coordinates": [[list(point) for point in ring]]},
            [min(lons), min(lats), max(lons), max(lats)],
            ((minx + maxx) / 2.0, (miny + maxy) / 2.0),
        )
    return footprint


def _round_coords(value: Any, precision: int) -> Any:
    """Convert a GeoJSON coordinate tree to rounded, plain Python lists.

    Args:
        value: A coordinate tree (nested sequences) or a single number.
        precision: Decimal places to round every coordinate to.

    Returns:
        The same tree with `list` containers and rounded `float` leaves.
    """
    if isinstance(value, list | tuple):
        rounded: Any = [_round_coords(item, precision) for item in value]
    else:
        rounded = round(float(value), precision)
    return rounded


def _geojson_geometry(geom: Any, precision: int) -> dict[str, Any]:
    """Serialise a shapely geometry as a GeoJSON dict with rounded list coordinates.

    Args:
        geom: The shapely geometry to serialise (already in EPSG:4326).
        precision: Decimal places to round every coordinate to.

    Returns:
        A GeoJSON geometry dict (`type` + `coordinates`).
    """
    mapped = mapping(geom)
    return {
        "type": mapped["type"],
        "coordinates": _round_coords(mapped["coordinates"], precision),
    }


def _reproject_geometry_4326(geom: Any, epsg: int, precision: int) -> Any:
    """Reproject an arbitrary shapely geometry into EPSG:4326.

    Args:
        geom: The shapely geometry, in the CRS `epsg` describes.
        epsg: The source EPSG code.
        precision: Decimal places to round the lon/lat output to.

    Returns:
        The reprojected shapely geometry.
    """

    def _project(coords: np.ndarray) -> np.ndarray:
        """Reproject one coordinate block, the callback :func:`shapely.transform` calls.

        Shapely hands every ring of the geometry over as a single array and
        rebuilds the geometry from what comes back, so the rounding and the
        axis order are applied by the same :func:`_transform_to_4326` the bbox
        ring uses.

        Args:
            coords: An `(n, 2)` array of `(x, y)` pairs in the CRS `epsg`
                describes.

        Returns:
            An `(n, 2)` `float64` array of the rounded `(lon, lat)` pairs, in
            the input order.
        """
        pairs = _transform_to_4326(
            [(float(x), float(y)) for x, y in coords], epsg, precision
        )
        return np.asarray(pairs, dtype="float64").reshape(len(pairs), 2)

    return shapely.transform(geom, _project)


def _shift_lon(geom: Any, offset: float) -> Any:
    """Return `geom` with every longitude moved by `offset` degrees.

    Args:
        geom: A shapely geometry in lon/lat.
        offset: The longitude shift in degrees (e.g. `-360.0`).

    Returns:
        The shifted shapely geometry.
    """
    return shapely.transform(
        geom, lambda c: np.column_stack([c[:, 0] + offset, c[:, 1]])
    )


def _unwrap_lon(geom: Any) -> Any:
    """Lift negative longitudes into a continuous `[0, 360)` frame.

    Args:
        geom: A shapely geometry whose longitudes all sit in `[-180, 180]` but
            which wraps the antimeridian.

    Returns:
        The geometry with its eastern-hemisphere (negative) longitudes raised
        by 360 degrees, so the ring is continuous across the seam.
    """
    return shapely.transform(
        geom,
        lambda c: np.column_stack(
            [np.where(c[:, 0] < 0.0, c[:, 0] + 360.0, c[:, 0]), c[:, 1]]
        ),
    )


def _polygon_parts(geom: Any) -> list[Any]:
    """Return the non-empty polygonal parts of a possibly mixed geometry.

    Args:
        geom: Any shapely geometry (a clip can yield a collection).

    Returns:
        The `Polygon` parts, dropping empties and lower-dimension leftovers.
    """
    geoms = list(getattr(geom, "geoms", [geom]))
    return [g for g in geoms if g.geom_type == "Polygon" and not g.is_empty]


def _split_at_seam(
    geom: Any, precision: int
) -> tuple[dict[str, Any], list[float]] | None:
    """Cut a continuous-longitude geometry at the +180 meridian.

    Args:
        geom: A shapely geometry whose longitudes run continuously across the
            seam (so some of them exceed +180 or fall below -180).
        precision: Decimal places to round the emitted coordinates to.

    Returns:
        A `(geometry, bbox)` tuple whose geometry is a `MultiPolygon` and whose
        bbox follows the RFC 7946 antimeridian convention (`west > east`), or
        `None` when the geometry turns out to sit wholly on one side of the
        seam (nothing to split).
    """
    coords = shapely.get_coordinates(geom)
    miny, maxy = float(coords[:, 1].min()), float(coords[:, 1].max())
    minx, maxx = float(coords[:, 0].min()), float(coords[:, 0].max())
    pad = 1.0
    western = geom.intersection(box(minx - pad, miny - pad, 180.0, maxy + pad))
    eastern = geom.intersection(box(180.0, miny - pad, maxx + pad, maxy + pad))
    west_parts = _polygon_parts(western)
    east_parts = _polygon_parts(_shift_lon(eastern, -360.0))
    if not west_parts or not east_parts:
        result = None
    else:
        merged = MultiPolygon(west_parts + east_parts)
        west = min(shapely.get_coordinates(p)[:, 0].min() for p in west_parts)
        east = max(shapely.get_coordinates(p)[:, 0].max() for p in east_parts)
        bbox = [
            round(float(west), precision),
            round(miny, precision),
            round(float(east), precision),
            round(maxy, precision),
        ]
        result = (_geojson_geometry(merged, precision), bbox)
    return result


@dataclass(frozen=True)
class _LonSpan:
    """A geometry's longitude span, and every reading of it the seam logic needs.

    `west` and `east` are born from one call, are never used apart, and are the
    sole input of all five predicates the antimeridian split asks about — is
    this a global extent, does it run past the seam, is the centre outside it,
    is it already inside the lon/lat domain, and which way does it wrap back.
    Those predicates read nothing else, so they live here with the pair rather
    than as five throwaway booleans in the caller.

    Attributes:
        west: The smallest longitude in the geometry, as it is stored (so
            possibly below -180).
        east: The largest longitude in the geometry, as it is stored (so
            possibly above +180).
    """

    west: float
    east: float

    @classmethod
    def of(cls, geom: Any) -> _LonSpan:
        """Measure the longitude span of a shapely geometry.

        Args:
            geom: Any shapely geometry.

        Returns:
            The span of its stored longitudes.
        """
        lons = shapely.get_coordinates(geom)[:, 0]
        return cls(float(lons.min()), float(lons.max()))

    @property
    def global_extent(self) -> bool:
        """Whether the span reaches both -180 and +180 (a whole-globe extent).

        Returns:
            `True` for a geometry that spans the entire longitude domain, which
            is left alone rather than split.
        """
        return self.west <= -180.0 and self.east >= 180.0

    @property
    def out_of_range(self) -> bool:
        """Whether the span runs past the seam in stored coordinates.

        Returns:
            `True` when a longitude falls outside `[-180, 180]`.
        """
        return self.east > 180.0 or self.west < -180.0

    @property
    def within_domain(self) -> bool:
        """Whether every longitude already lies inside `[-180, 180]`.

        Returns:
            `True` when the span needs unwrapping before it can be cut, because
            its crossing is only visible from the centre test.
        """
        return self.west >= -180.0 and self.east <= 180.0

    @property
    def wrap_offset(self) -> float:
        """The shift that brings a wholly-beyond-the-seam span back in range.

        Returns:
            `-360.0` for a span sitting past +180, `+360.0` for one below -180.
        """
        return -360.0 if self.west >= 180.0 else 360.0

    def crosses(self, center_lon: float | None) -> bool:
        """Whether the footprint crosses the antimeridian.

        A non-finite `center_lon` is treated exactly like `None`.
        `osr.CoordinateTransformation.TransformPoints` does not raise for a
        point outside the projection's domain — it answers `inf` or `nan` — and
        `not (west <= nan <= east)` is `True`, so a non-finite centre used to
        force a split and publish the complement of the extent. The guard lives
        here, at the decision, rather than in one producer of the value.

        Args:
            center_lon: The extent's centre longitude in EPSG:4326, or `None`
                when it is unavailable — the out-of-range test then decides
                alone.

        Returns:
            `True` when the span runs past the seam, or when the reprojected
            centre falls outside it (so `west`/`east` are the complement of the
            real extent). A global extent is never a crossing.
        """
        centre_known = center_lon is not None and math.isfinite(center_lon)
        centre_outside = centre_known and not (
            self.west <= cast("float", center_lon) <= self.east
        )
        return not self.global_extent and (self.out_of_range or centre_outside)


def _rounded_bounds(geom: Any, precision: int) -> list[float]:
    """Return a geometry's `[w, s, e, n]` bbox, rounded.

    Args:
        geom: Any shapely geometry.
        precision: Decimal places to round each ordinate to.

    Returns:
        The bbox as four plain, rounded floats.
    """
    coords = shapely.get_coordinates(geom)
    return [
        round(float(coords[:, 0].min()), precision),
        round(float(coords[:, 1].min()), precision),
        round(float(coords[:, 0].max()), precision),
        round(float(coords[:, 1].max()), precision),
    ]


def _wrapped_into_domain(
    geom: Any, offset: float, precision: int
) -> tuple[dict[str, Any], list[float]]:
    """Shift a wholly-beyond-the-seam geometry back into `[-180, 180]`.

    A grid sitting at e.g. lon 181..185 does not straddle the seam at all, so
    cutting it yields nothing; shifting it is what keeps the emitted GeoJSON
    valid instead of out of range.

    Args:
        geom: The geometry whose longitudes lie outside `[-180, 180]`.
        offset: The shift to apply, from :attr:`_LonSpan.wrap_offset`.
        precision: Decimal places to round the emitted coordinates to.

    Returns:
        A `(geometry, bbox)` tuple holding the shifted plain polygon.
    """
    shifted = _shift_lon(geom, offset)
    return _geojson_geometry(shifted, precision), _rounded_bounds(shifted, precision)


def _split_antimeridian(
    geometry: dict[str, Any],
    bbox: list[float],
    precision: int,
    center_lon: float | None = None,
) -> tuple[dict[str, Any], list[float]]:
    """Split an emitted EPSG:4326 footprint that crosses the antimeridian.

    GeoJSON cannot carry a ring that wraps +/-180, so a crossing footprint is
    cut at the seam into a two-part `MultiPolygon` and its bbox is emitted with
    `west > east` (RFC 7946 section 5.2) rather than collapsed to the whole
    globe. A footprint that does not cross is returned untouched, so the
    default (`footprint="bbox"`) output is unchanged.

    Crossing is detected two ways. A longitude outside `[-180, 180]` means the
    grid simply runs past the seam. Otherwise the extent's **centre** decides:
    reprojected into lon/lat it must fall between the emitted `west` and
    `east`, and when it does not, those two are the complement of the real
    extent and the footprint crosses. A geometry reaching both -180 and +180 is
    a global extent and is left alone.

    The centre is what makes the two ambiguous readings of a bbox separable. A
    reprojected scene straddling the seam emits corners near +179 and -179, and
    so does a scene spanning almost the whole globe; a longitude span alone
    cannot tell them apart, and treating every span over 180 degrees as a
    crossing emitted the complement of any ordinary wide extent.

    Args:
        geometry: The emitted GeoJSON geometry in EPSG:4326.
        bbox: Its `[w, s, e, n]` bbox.
        precision: Decimal places to round re-emitted coordinates to.
        center_lon: The extent's centre longitude in EPSG:4326, or `None` when
            it is unavailable (a CRS-less dataset), in which case only the
            out-of-range test applies.

    Returns:
        A `(geometry, bbox)` tuple — the inputs unchanged when there is no
        crossing, otherwise a `MultiPolygon` and a `west > east` bbox.
    """
    geom = shape(geometry)
    span = _LonSpan.of(geom)
    result = (geometry, bbox)
    if span.crosses(center_lon):
        if span.within_domain:
            geom = _unwrap_lon(geom)
        split = _split_at_seam(geom, precision)
        if split is not None:
            result = split
        elif span.out_of_range:
            # Wholly beyond the seam (e.g. a grid at lon 181..185): wrap it back
            # into [-180, 180] as a plain polygon rather than leaving it invalid.
            # `span` still describes `geom` here: the unwrap above only runs on
            # the branch where the span is inside the domain, i.e. not this one.
            result = _wrapped_into_domain(geom, span.wrap_offset, precision)
    return result


def _data_footprint_4326(
    dataset: Any,
    epsg: int,
    precision: int,
    *,
    band: int,
    max_samples: int | None,
    simplify_tolerance: float | None,
    densify: float | None,
) -> _Footprint:
    """Build the valid-pixel footprint of a dataset in EPSG:4326.

    Uses :meth:`pyramids.dataset.engines.analysis._Analysis.footprint` (the polygonised non-nodata
    mask, in the dataset CRS), densifies it in native units, reprojects it
    through the same path as the bbox ring, then optionally simplifies it in
    degrees. Multi-part coverage stays a `MultiPolygon` — it is never merged to
    a convex hull.

    Args:
        dataset: The dataset to footprint.
        epsg: The dataset's EPSG code.
        precision: Decimal places to round the reprojected coordinates to.
        band: Zero-based band index to footprint.
        max_samples: Approximate pixel budget for the mask read — accuracy
            traded for speed — or `None` for an exact read.
        simplify_tolerance: Douglas-Peucker tolerance **in degrees**, applied
            after reprojection, or `None` to keep every vertex.
        densify: Maximum segment length **in native CRS units**, applied before
            reprojection so long edges bend with the projection, or `None`/`0`
            to leave the edges alone.

    Returns:
        The footprint in EPSG:4326, carrying the **native-CRS** representative
        point of the polygonised valid pixels as its centre — the only point
        that describes the geometry this function actually produced. Falls back
        to the bbox ring (with a warning, and so to the bbox centre) when the
        band holds no valid pixels.
    """
    gdf = dataset.analysis.footprint(band=band, max_samples=max_samples)
    if gdf is None:
        warnings.warn(
            "footprint='data' found no valid pixels; falling back to the bbox "
            "footprint.",
            RuntimeWarning,
            # Four frames out, counted through `_resolve_footprint`, so the
            # warning still lands on the caller of `to_stac_item`.
            stacklevel=4,
        )
        result = _footprint_4326(list(dataset.total_bounds), epsg, precision)
    else:
        result = _outline_footprint_4326(
            gdf.geometry.union_all(),
            epsg,
            precision,
            simplify_tolerance=simplify_tolerance,
            densify=densify,
        )
    return result


def _outline_footprint_4326(
    native: Any,
    epsg: int,
    precision: int,
    *,
    simplify_tolerance: float | None,
    densify: float | None,
) -> _Footprint:
    """Reproject an outline in a native CRS to an EPSG:4326 footprint.

    Args:
        native: The outline, in the CRS of `epsg`.
        epsg: The EPSG code `native` is in.
        precision: Decimal places to round the reprojected coordinates to.
        simplify_tolerance: Douglas-Peucker tolerance in degrees, or `None`.
        densify: Maximum segment length in native units, or `None`/`0`.

    Returns:
        The footprint, with a point inside `native` as its centre.
    """
    # Taken before the reprojection, from the native geometry, so it is
    # unambiguously inside the footprint rather than inside the dataset's
    # bounding rectangle (see `_Footprint`). `representative_point` is
    # guaranteed to lie within the geometry even for a multi-part or
    # concave footprint, which a centroid is not.
    point = native.representative_point()
    center = (float(point.x), float(point.y))
    geom = native
    if densify:
        geom = shapely.segmentize(geom, max_segment_length=densify)
    geom = _reproject_geometry_4326(geom, int(epsg), precision)
    if simplify_tolerance is not None:
        geom = geom.simplify(simplify_tolerance, preserve_topology=True)
    bounds = [round(float(v), precision) for v in geom.bounds]
    return _Footprint(_geojson_geometry(geom, precision), bounds, center)


def _to_iso(value: Any) -> Any:
    """Render a datetime-like value as the RFC 3339 spelling STAC requires.

    A naive value is read as UTC, matching every other datetime entry point in the
    package, and an aware value in another zone is normalised to UTC -- so one instant
    has one spelling whichever form it arrived in. `None` and anything that is not a
    datetime or a string pass through untouched.

    Args:
        value: A `datetime`, an RFC 3339 string, or `None`.

    Returns:
        Any: `YYYY-MM-DDTHH:MM:SSZ` for a datetime or timestamp string, else `value`.

    """
    # Function-scoped to break the pyramids.stac -> _loader -> pyramids.dataset cycle,
    # the same reason the other `pyramids.stac` imports in this module are scoped.
    from pyramids.stac._geoparquet import _format_rfc3339, _parse_rfc3339

    rendered = value
    if isinstance(value, (_datetime_cls, str)):
        try:
            moment = _parse_rfc3339(value)
        except ValueError:
            # A string that is not a timestamp passed through before this change, and
            # `to_stac_item` types these `Any`; raising here would turn a tolerated
            # oddity into a new failure mode.
            moment = None
        if moment is not None:
            rendered = _format_rfc3339(moment)
    elif hasattr(value, "isoformat"):
        # A `datetime.date` is outside the documented contract but used to be serialised
        # by the duck-typed `hasattr` test this replaced. Narrowing to `isinstance` left
        # the object in the item, where `json.dumps` raised "Object of type date is not
        # JSON serializable" -- a failure at write time rather than at the call.
        rendered = value.isoformat()
    return rendered


def _proj_fields(
    dataset: Any, epsg: Any, native_bbox: list, transform_fn: Any
) -> dict[str, Any]:
    """Build the ``proj`` extension property fields from the dataset grid."""
    return {
        "proj:epsg": epsg,
        "proj:code": f"EPSG:{epsg}",
        "proj:shape": [dataset.rows, dataset.columns],
        "proj:transform": transform_fn(dataset.geotransform),
        "proj:bbox": native_bbox,
    }


def _encode_nodata(nd: Any) -> Any:
    """Encode a nodata value the way the raster extension expects.

    A non-finite sentinel cannot be written as JSON, so the schema spells it as
    the strings `"nan"`, `"inf"` or `"-inf"`. A finite sentinel is passed
    through **as it came in**.

    This **changes the emitted type** for a non-finite no-data: earlier versions
    put the float itself in the field, which `json.dumps` then wrote as the
    invalid JSON literal `NaN`. Fixing the JSON means a consumer doing
    `float(band["nodata"])` now sees `"nan"` instead of `nan` — a string that
    `float()` still parses, but `isinstance(..., float)` no longer accepts.

    Args:
        nd: The band's nodata value.

    Returns:
        The sentinel itself when finite, or its string spelling when not.
    """
    try:
        value = float(nd)
    except (TypeError, ValueError):
        encoded: Any = nd
    else:
        if math.isnan(value):
            encoded = "nan"
        elif math.isinf(value):
            encoded = "inf" if value > 0 else "-inf"
        else:
            encoded = nd
    return encoded


def _packing_field(value: Any, identities: tuple[float, ...]) -> float | None:
    """Return a CF packing value worth publishing, or `None` to omit the field.

    A band's `scale` / `offset` is only meaningful `raster:bands` metadata when
    it is finite and not an identity. A **zero scale** is refused along with
    `1.0`: the reader's identity check
    (:func:`pyramids.base._packing._is_identity_packing`) deliberately declines to
    apply one, so publishing it would advertise packing nothing reads back.

    Args:
        value: The band's `scale` or `offset`, possibly `None`.
        identities: The values that mean "no packing" for this field —
            `(0.0, 1.0)` for a scale, `(0.0,)` for an offset.

    Returns:
        The value as a float, or `None` when the field should be omitted.
    """
    field: float | None = None
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = None
    if number is not None and math.isfinite(number) and number not in identities:
        field = number
    return field


def _band_statistics(
    dataset: Any, index: int, approx_ok: bool
) -> dict[str, float] | None:
    """Build a raster-extension `statistics` object for one band.

    Args:
        dataset: The dataset to read statistics from.
        index: Zero-based band index.
        approx_ok: Let GDAL answer from overviews / a subsample.

    Returns:
        `{minimum, maximum, mean, stddev}` in physical units, or `None` when
        GDAL cannot compute them (a band with no valid pixels), in which case a
        warning is emitted.
    """
    try:
        row = dataset.analysis.stats(band=index, approx_ok=approx_ok).iloc[0]
    except RuntimeError:
        warnings.warn(
            f"band {index} has no valid pixels; omitting raster statistics",
            RuntimeWarning,
            # Four frames out: this function, `_measure_band`,
            # `_raster_bands`, and so `to_stac_item`'s own call site.
            stacklevel=4,
        )
        stats = None
    else:
        stats = {
            "minimum": float(row["min"]),
            "maximum": float(row["max"]),
            "mean": float(row["mean"]),
            "stddev": float(row["std"]),
        }
    return stats


def _band_histogram(dataset: Any, index: int, bins: int) -> dict[str, Any] | None:
    """Build a raster-extension `histogram` object for one band.

    Args:
        dataset: The dataset to read the histogram from.
        index: Zero-based band index.
        bins: Number of buckets to ask for.

    Returns:
        `{count, min, max, buckets}` with `count` the number of buckets (the
        schema's meaning), or `None` when GDAL cannot bucket the band — a
        constant or all-nodata band has no range to split — in which case a
        warning is emitted.
    """
    try:
        counts, edges = dataset.analysis.get_histogram(band=index, bins=bins)
    except RuntimeError:
        warnings.warn(
            f"band {index} has no value range; omitting the raster histogram",
            RuntimeWarning,
            # Four frames out: this function, `_measure_band`,
            # `_raster_bands`, and so `to_stac_item`'s own call site.
            stacklevel=4,
        )
        histogram = None
    else:
        bounds = [float(v) for edge in edges for v in edge]
        histogram = {
            "count": len(counts),
            "min": min(bounds),
            "max": max(bounds),
            "buckets": [int(c) for c in counts],
        }
    return histogram


class _BandMetadata:
    """The four parallel per-band metadata lists a dataset exposes.

    `no_data_value`, `scale` and `offset` are read from the dataset in one
    breath, are indexed by the same band position, each needs the same
    short-list guard (a dataset may report fewer entries than it has bands), and
    they are only ever emitted together as one `raster:bands` record. They are
    therefore one per-band record rather than three lists the caller indexes in
    parallel, and the encoding each needs — :func:`_encode_nodata`,
    :func:`_packing_field` — belongs with them.

    Attributes:
        nodata: Per-band no-data sentinels.
        dtypes: Per-band data-type names.
        scales: Per-band CF `scale` values.
        offsets: Per-band CF `offset` values.
    """

    def __init__(self, dataset: Any) -> None:
        """Read the per-band metadata lists off a dataset.

        Args:
            dataset: The dataset whose bands are described.
        """
        self.nodata = dataset.no_data_value
        self.dtypes = dataset.dtype
        self.scales = dataset._band_scale()
        self.offsets = dataset._band_offset()

    @staticmethod
    def _at(values: Sequence[Any], index: int) -> Any:
        """Read one band's entry from a possibly short list.

        Args:
            values: A per-band list that may be shorter than the band count.
            index: Zero-based band index.

        Returns:
            The entry, or `None` when the list does not reach that band.
        """
        return values[index] if index < len(values) else None

    def fields(self, index: int) -> dict[str, Any]:
        """Build one band's always-emitted `raster:bands` fields.

        Args:
            index: Zero-based band index.

        Returns:
            `data_type`, plus `nodata` / `scale` / `offset` for the ones this
            band declares and that are worth publishing. Keys are inserted in
            schema order.
        """
        band: dict[str, Any] = {"data_type": self.dtypes[index]}
        nd = self._at(self.nodata, index)
        if nd is not None:
            band["nodata"] = _encode_nodata(nd)
        scale = _packing_field(self._at(self.scales, index), (0.0, 1.0))
        if scale is not None:
            band["scale"] = scale
        offset = _packing_field(self._at(self.offsets, index), (0.0,))
        if offset is not None:
            band["offset"] = offset
        return band


def _measure_band(bands: BandMetadata, dataset: Any, index: int) -> dict[str, Any]:
    """Measure one band, omitting whatever GDAL cannot answer.

    The behaviour half of :class:`~pyramids.dataset.stac_options.BandMetadata`:
    the options live on the public dataclass, while the reads they ask for stay
    here, beside :func:`_band_statistics` and :func:`_band_histogram`.

    Args:
        bands: How much band measuring the caller asked for.
        dataset: The dataset to read from.
        index: Zero-based band index.

    Returns:
        The `statistics` / `histogram` entries that were requested *and* could
        be computed; empty when neither was asked for.
    """
    measured: dict[str, Any] = {}
    if bands.with_stats:
        stats = _band_statistics(dataset, index, bands.stats_approx_ok)
        if stats is not None:
            measured["statistics"] = stats
    if bands.with_histogram:
        histogram = _band_histogram(dataset, index, bands.histogram_bins)
        if histogram is not None:
            measured["histogram"] = histogram
    return measured


def _raster_bands(dataset: Any, bands: BandMetadata) -> list[dict[str, Any]]:
    """Build the ``raster:bands`` list for an asset.

    Always emits per-band `data_type` and (when set) `nodata`, plus `scale` /
    `offset` for a band whose CF packing is non-identity and publishable (see
    :func:`_packing_field` — a zero or non-finite scale is not). `statistics`
    and `histogram` are opt-in, since both ask GDAL to look at pixels.

    Args:
        dataset: The dataset whose bands are described.
        bands: How much band measuring the caller asked for.

    Returns:
        One dict per band, in band order.
    """
    metadata = _BandMetadata(dataset)
    # An explicit loop, not a comprehension: `_band_statistics` and
    # `_band_histogram` warn with a `stacklevel` counted in frames, and a
    # comprehension is a frame of its own before Python 3.12 inlined it.
    records: list[dict[str, Any]] = []
    for index in range(dataset.band_count):
        band = metadata.fields(index)
        band.update(_measure_band(bands, dataset, index))
        records.append(band)
    return records


def _resolve_footprint(
    spec: Footprint, dataset: Any, epsg: Any, native_bbox: list[float]
) -> tuple[dict[str, Any], list[float]]:
    """Build the item's EPSG:4326 geometry and bbox.

    The behaviour half of :class:`~pyramids.dataset.stac_options.Footprint`: the
    six geometry options live on the public dataclass, while the reprojection
    they describe stays here, beside :func:`_data_footprint_4326` and
    :func:`_footprint_4326`.

    Both footprints need an EPSG code to reach EPSG:4326, so a dataset whose CRS
    has no authority code declines `"data"` with a warning and takes the bbox
    path, which has its own world-extent fallback. Either way a footprint that
    crosses the antimeridian is split here — using the centre the chosen
    footprint carries, never the other mode's.

    Args:
        spec: How the geometry is derived and rounded.
        dataset: The dataset to footprint.
        epsg: The dataset's EPSG code, or a falsy value when it has none.
        native_bbox: The dataset's `[minx, miny, maxx, maxy]` in its own CRS.

    Returns:
        A `(geometry, bbox)` tuple in EPSG:4326, antimeridian-split when it
        crosses the seam.
    """
    if spec.mode == "data" and epsg:
        derived = _data_footprint_4326(
            dataset,
            int(epsg),
            spec.precision,
            band=spec.band,
            max_samples=spec.max_samples,
            simplify_tolerance=spec.simplify_tolerance,
            densify=spec.densify,
        )
    else:
        if spec.mode == "data":
            # Not silent: the caller asked for the valid-pixel footprint and
            # is about to get the world extent instead, which is the
            # geographic opposite of a narrow granule.
            warnings.warn(
                "footprint='data' needs an EPSG code to reproject the "
                "valid-pixel footprint to EPSG:4326, and this dataset's CRS "
                "has none; falling back to the bbox footprint.",
                RuntimeWarning,
                # Four frames out: this function, `to_stac_item`, and so the
                # caller of `to_stac_item`'s own call site.
                stacklevel=4,
            )
        # "bbox" mode, or a dataset with no EPSG code (which falls through to
        # the world-extent branch inside `_footprint_4326`).
        derived = _footprint_4326(native_bbox, epsg, spec.precision)
    return derived.split_antimeridian(int(epsg) if epsg else None, spec.precision)


def _datetime_properties(
    moment: Any, start_datetime: Any, end_datetime: Any
) -> dict[str, Any]:
    """Build the item's three datetime properties.

    A null `datetime` is only STAC-valid alongside a start/end range, so when
    the caller gives neither this defaults to "now" rather than silently
    emitting a null-datetime Feature.

    Args:
        moment: The item datetime — a `datetime` or an RFC 3339 string — or
            `None`.
        start_datetime: Optional range start, written when given.
        end_datetime: Optional range end, written when given.

    Returns:
        `{"datetime": ...}` plus whichever range bounds were given, in schema
        order.
    """
    if moment is None and not (start_datetime and end_datetime):
        moment = _datetime_cls.now(UTC)
    properties: dict[str, Any] = {"datetime": _to_iso(moment)}
    if start_datetime is not None:
        properties["start_datetime"] = _to_iso(start_datetime)
    if end_datetime is not None:
        properties["end_datetime"] = _to_iso(end_datetime)
    return properties


def to_stac_item(
    dataset: Any,
    item_id: str,
    *,
    asset_href: str,
    datetime: Any = None,
    start_datetime: Any = None,
    end_datetime: Any = None,
    asset_key: str = "data",
    asset_media_type: str | None = None,
    asset_roles: Sequence[str] = ("data",),
    bands: BandMetadata | None = None,
    footprint: Footprint | None = None,
    extensions: StacExtensions | None = None,
) -> dict[str, Any]:
    """Describe a pyramids :class:`~pyramids.dataset.Dataset` as a STAC Item dict.

    The inverse of :func:`from_stac`: emit a STAC-JSON Item (GeoJSON Feature)
    from a dataset's own metadata, with the `proj` and `raster` extensions
    populated. The footprint is the dataset's bounding rectangle reprojected to
    EPSG:4326 (the default footprint mode), or — with
    `footprint=Footprint(mode="data")` — the polygonised extent of its valid
    (non-nodata) pixels. Either way a footprint that crosses the antimeridian is
    split into a `MultiPolygon` and gets a `west > east` bbox. pystac is **not**
    required — a plain dict is returned, ready to serialise or feed back into
    :func:`from_stac`.

    The three option objects (`bands`, `footprint`, `extensions`) each default
    every field, so omitting one is the same as passing its all-defaults
    instance. The band-metadata and footprint options
    (:attr:`~pyramids.dataset.stac_options.BandMetadata.with_stats`,
    `with_histogram`, `with_eo`, `Footprint(mode="data")`,
    `simplify_tolerance`, `densify`) are all opt-in and add nothing unless
    passed. The **default** payload is not quite what earlier versions
    produced, though, in two ways:

    * `raster:bands` now carries `scale` / `offset` for a band whose CF packing
      is non-identity (a finite, non-zero, non-`1.0` scale; a finite, non-zero
      offset). Additive — a band with no packing is unchanged.
    * a non-finite no-data is now emitted as the string `"nan"` / `"inf"` /
      `"-inf"` rather than the float, because the float serialised to the
      invalid JSON literal `NaN`. This changes the **type** of an existing
      field (see :func:`_encode_nodata`).

    Args:
        dataset: A :class:`~pyramids.dataset.Dataset` (read via its public
            geo-properties: `epsg`, `geotransform`, `bbox`, `rows`, `columns`,
            `band_count`, `no_data_value`, `dtype`).
        item_id: The STAC Item id.
        asset_href: The href to record for the single data asset.
        datetime: The item datetime — a `datetime.datetime` or an RFC 3339
            string, emitted as `YYYY-MM-DDTHH:MM:SSZ`; a naive value is read as
            UTC and an aware one is normalised to it. When `None` **and** a
            `start_datetime`/`end_datetime` range is given, the `datetime`
            property is null and the range is written (the only STAC-valid way
            to have a null `datetime`). When `None` with no range, it defaults
            to the current UTC time so the Item is always valid.
        start_datetime: Optional range start (datetime or RFC 3339 string),
            written to `properties.start_datetime`.
        end_datetime: Optional range end, written to `properties.end_datetime`.
        asset_key: Key for the data asset (default `"data"`).
        asset_media_type: Optional media type for the asset (e.g.
            `"image/tiff; application=geotiff; profile=cloud-optimized"`).
        asset_roles: Roles for the asset (default `("data",)`).
        bands: How much per-band metadata the asset publishes — the `statistics`
            / `histogram` / `eo:bands` blocks that make GDAL look at the bands.
            See :class:`~pyramids.dataset.stac_options.BandMetadata`; `None`
            (default) measures nothing.
        footprint: How the Item's geometry and bbox are derived from the
            dataset's extent, and to how many decimals the result is rounded.
            See :class:`~pyramids.dataset.stac_options.Footprint`; `None`
            (default) is the bounding rectangle at 6 decimals.

            **`Footprint(mode="bbox")` samples only the rectangle's four
            corners**, so the emitted footprint is the straight lon/lat
            quadrilateral through them and cannot follow a projected CRS's
            curvature. For a polar scene that is a real loss: the four corners
            of an EPSG:3413 extent spanning the pole all reproject to latitude
            64.311742, so the emitted bbox has **zero height** and excludes the
            pole it contains. Use `Footprint(mode="data", densify=...)` (which
            subdivides the edges in native units before reprojection) when a
            polar scene's latitude span matters — the same extent then emits
            `[-180.0, 64.311742, 178.531199, 71.688607]`. The bbox ring is
            deliberately *not* densified: a densified ring that straddles the
            antimeridian fills the whole longitude range, which makes a genuine
            seam crossing indistinguishable from a wide ordinary extent.
        extensions: Which STAC extension blocks are stamped onto the Item. See
            :class:`~pyramids.dataset.stac_options.StacExtensions`; `None`
            (default) populates both `proj` and `raster`.

    Returns:
        A STAC Item as a dict (a GeoJSON Feature with `properties`, `assets`,
        `bbox`, `geometry`, and `stac_extensions`).

    Raises:
        ValueError: The `footprint`'s mode is neither `"bbox"` nor `"data"`
            (raised by :class:`~pyramids.dataset.stac_options.Footprint` itself,
            when it is constructed).

    Examples:
        - Round-trip a dataset to a STAC Item dict (via the Dataset method):
            ```python
            >>> import numpy as np  # doctest: +SKIP
            >>> from pyramids.dataset import Dataset, GeoReference  # doctest: +SKIP
            >>> ds = Dataset.from_array(  # doctest: +SKIP
            ...     np.ones((4, 4), "float32"),
            ...     geo_ref=GeoReference(
            ...         top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326
            ...     ),
            ... )
            >>> item = ds.to_stac_item("scene-1", asset_href="s3://b/scene.tif")  # doctest: +SKIP
            >>> item["properties"]["proj:code"]  # doctest: +SKIP
            'EPSG:4326'

            ```
    """
    # Lazy import: pyramids.stac.* pulls _loader -> pyramids.dataset, which would
    # cycle if imported at module load (see _resolve_asset_href above).
    from pyramids.stac._extensions import geotransform_to_affine

    band_options = BandMetadata() if bands is None else bands
    footprint_options = Footprint() if footprint is None else footprint
    extension_options = StacExtensions() if extensions is None else extensions

    # `dataset.epsg` is None for a real CRS with no EPSG authority code (e.g.
    # geostationary) and reports None for a raster with no
    # projection at all. Either way a falsy `epsg` here (empty `dataset.crs`, or a
    # WKT-only CRS whose `epsg` is None) makes the world-bbox branch fire and the
    # proj:epsg field be omitted; the WKT stays available on `dataset.crs`.
    epsg = dataset.epsg if dataset.crs else None
    native_bbox = list(dataset.total_bounds)
    geometry, bbox_4326 = _resolve_footprint(
        footprint_options, dataset, epsg, native_bbox
    )

    properties = _datetime_properties(datetime, start_datetime, end_datetime)
    stac_extensions: list[str] = []

    if extension_options.with_proj and epsg:
        properties.update(
            _proj_fields(dataset, epsg, native_bbox, geotransform_to_affine)
        )
        stac_extensions.append(
            "https://stac-extensions.github.io/projection/v1.1.0/schema.json"
        )

    asset: dict[str, Any] = {"href": asset_href, "roles": list(asset_roles)}
    if asset_media_type is not None:
        asset["type"] = asset_media_type

    if extension_options.with_raster:
        asset["raster:bands"] = _raster_bands(dataset, band_options)
        stac_extensions.append(
            "https://stac-extensions.github.io/raster/v1.1.0/schema.json"
        )

    if band_options.with_eo:
        asset["eo:bands"] = [{"name": name} for name in dataset.band_names]
        stac_extensions.append(
            "https://stac-extensions.github.io/eo/v1.1.0/schema.json"
        )

    return _item(
        item_id, geometry, bbox_4326, properties, {asset_key: asset}, stac_extensions
    )


def _item(
    item_id: str,
    geometry: dict[str, Any],
    bbox: list[float],
    properties: dict[str, Any],
    assets: dict[str, Any],
    stac_extensions: list[str],
) -> dict[str, Any]:
    """Assemble the STAC Item from its parts."""
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": item_id,
        "geometry": geometry,
        "bbox": bbox,
        "properties": properties,
        "assets": assets,
        "links": [],
        "stac_extensions": stac_extensions,
    }


def mesh_to_stac_item(
    mesh: Any,
    item_id: str,
    *,
    asset_href: str,
    datetime: Any = None,
    start_datetime: Any = None,
    end_datetime: Any = None,
    asset_key: str = "data",
    asset_media_type: str | None = None,
    asset_roles: Sequence[str] = ("data",),
    footprint: Footprint | None = None,
    variable_name: str | None = None,
) -> dict[str, Any]:
    """Describe a :class:`~pyramids.netcdf.ugrid.dataset.MeshDataset` as a STAC Item dict.

    See `mesh.io.to_stac_item`, which is how it is called.

    Args:
        mesh: The mesh to describe.
        item_id: The Item's id.
        asset_href: Where the mesh file can be read from.
        datetime: The Item's moment. Left out together with the range, the mesh's own
            dates are used when it has any.
        start_datetime: Start of the range the Item covers.
        end_datetime: End of the range the Item covers.
        asset_key: Key of the data asset.
        asset_media_type: Media type of the asset.
        asset_roles: Roles of the asset.
        footprint: How the geometry is derived and rounded.
        variable_name: The variable whose data `Footprint(mode="data")` outlines.

    Returns:
        The STAC Item as a dict.
    """
    spec = Footprint() if footprint is None else footprint
    epsg = mesh.epsg
    native_bbox = [float(edge) for edge in mesh.total_bounds]
    outline = None
    if spec.mode == "data" and epsg:
        table = _covered_at_any_step(mesh, variable_name).analysis.footprint(
            variable_name
        )
        outline = None if table is None else table.union_all()
    if outline is None:
        if spec.mode == "data":
            warnings.warn(
                "footprint='data' needs an EPSG code and a face that holds data; "
                "falling back to the bbox footprint.",
                RuntimeWarning,
                stacklevel=3,
            )
        derived = _footprint_4326(native_bbox, epsg, spec.precision)
    else:
        derived = _outline_footprint_4326(
            outline,
            int(epsg),
            spec.precision,
            simplify_tolerance=spec.simplify_tolerance,
            densify=spec.densify,
        )
    geometry, bbox = derived.split_antimeridian(epsg, spec.precision)

    if datetime is None and start_datetime is None and end_datetime is None:
        datetime, start_datetime, end_datetime = _mesh_moments(mesh)
    properties = _datetime_properties(datetime, start_datetime, end_datetime)
    stac_extensions = []
    if epsg:
        properties.update(
            {"proj:epsg": epsg, "proj:code": f"EPSG:{epsg}", "proj:bbox": native_bbox}
        )
        stac_extensions.append(
            "https://stac-extensions.github.io/projection/v1.1.0/schema.json"
        )
    asset: dict[str, Any] = {"href": asset_href, "roles": list(asset_roles)}
    if asset_media_type is not None:
        asset["type"] = asset_media_type
    return _item(
        item_id, geometry, bbox, properties, {asset_key: asset}, stac_extensions
    )


def _covered_at_any_step(mesh: Any, variable_name: str | None) -> Any:
    """The mesh to outline: itself, or a temporal variable reduced to its largest value.

    That value is a gap only where every step is one, so the outline is of the faces that hold
    data at any moment of the range the Item covers.
    """
    var = mesh._facade_variable("to_stac_item", variable_name)
    covered = mesh
    if var.has_time:
        covered = mesh.selection.subset(var.name).selection.reduce("max")
    return covered


def _mesh_moments(mesh: Any) -> tuple[str | None, str | None, str | None]:
    """The moment or the range a mesh's own steps cover.

    Args:
        mesh: The mesh to read.

    Returns:
        `(datetime, start, end)`: one moment for a single dated step, a range for several, and
        three `None` when the steps are not dates of the standard calendar.
    """
    stamps = mesh.time_stamp
    moments: tuple[str | None, str | None, str | None] = (None, None, None)
    if stamps and all(isinstance(stamp, np.datetime64) for stamp in stamps):
        first, last = (
            str(np.datetime_as_string(edge.astype("datetime64[s]"), timezone="UTC"))
            for edge in (min(stamps), max(stamps))
        )
        moments = (first, None, None) if len(stamps) == 1 else (None, first, last)
    return moments


__all__ = ["from_point", "from_stac", "to_stac_item"]
