"""
Dataset module.

raster contains python functions to handle raster data align them together based on a source raster, perform any
algebraic operation on cell's values.
"""

from __future__ import annotations

import logging
import operator
import warnings
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from numbers import Number, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Unpack, cast

import geopandas as gpd
import numpy as np
import pandas as pd
from osgeo import gdal

from pyramids import _io
from pyramids.base._axes import AXIS_NAMES, X_AXIS_NAMES, Y_AXIS_NAMES
from pyramids.base._dataframe_grid import (
    check_no_duplicate_index,
    column_array,
    frame_axes,
    reshape_to_grid,
    value_columns,
)
from pyramids.base._domain import INHERIT_NO_DATA, inherit_no_data
from pyramids.base._errors import (
    AlignmentError,
    ContainerRasterWarning,
    CRSError,
    FileFormatNotSupportedError,
)
from pyramids.base._plot_backends import (
    forward_kwargs,
    is_colorbar_spec,
    reject_mpl_only_params,
    render_via_backend,
)
from pyramids.base._utils import (
    DEFAULT_RESAMPLING,
    # Re-exported, not used here. The dtype catalogue was defined in this module's
    # import namespace before it moved down to `base`, and it is a public name in a
    # public module, so `from pyramids.dataset.dataset import DTYPE_CONVERSION_DF`
    # has to keep resolving for callers that already do it.
    DTYPE_CONVERSION_DF,  # noqa: F401
    RGB_CHANNEL_INTERPS,
    carry_band_packing,
    gdal_dtype_name,
    gdal_to_numpy_type,
    numpy_to_gdal_dtype,
    resolve_resampling,
)
from pyramids.base.crs import (
    PROJECTED_AXIS_UNITS,
    VERTICAL_AXIS_NAMES,
    cf_geographic_wkt,
    crs_spec,
    epsg_of_crs,
    sr_from_epsg,
    sr_from_user_input,
    within_lonlat_range,
)
from pyramids.base.georeference import GeoReference
from pyramids.base.remote import cloud_config_from_env, redact_credentials
from pyramids.dataset._driver import (
    MEMORY_DRIVER,
    copy_yields_writable,
    default_creation_options,
    resolve_output_driver,
)
from pyramids.dataset._drivers import (
    resolve_driver,
    select_driver,
    select_preempting_driver,
)
from pyramids.dataset._ogc_coverages import from_ogc_coverages as _from_ogc_coverages
from pyramids.dataset._plot_helpers import nonnull_group_kwargs
from pyramids.dataset._wcs import from_wcs as _from_wcs
from pyramids.dataset._wms import from_wms as _from_wms
from pyramids.dataset._wms import from_wmts as _from_wmts
from pyramids.dataset.abstract_dataset import (
    DEFAULT_NO_DATA_VALUE,
    RasterBase,
)
from pyramids.dataset.engines import (
    _COG,
    _IO,
    _Analysis,
    _Bands,
    _Cell,
    _Georef,
    _Glyph,
    _Spatial,
    _Terrain,
    _Vector,
)

# The engine's "derive the sentinel from the computed values" default. Imported
# so the `combine` facade can declare it rather than hide it behind `**kwargs`;
# the object itself is never constructed or compared outside the engine.
from pyramids.dataset.engines.analysis import _DERIVE_NO_DATA
from pyramids.dataset.ops._zarr import classify_zarr_store, is_zarr_store
from pyramids.dataset.ops.interpolate import grid_arrays, grid_points
from pyramids.dataset.ops.rasterize import rasterize_features
from pyramids.dataset.stac_options import BandMetadata, Footprint, StacExtensions
from pyramids.dataset.transform import GeoTransform
from pyramids.feature import FeatureCollection, create_polygon

# tuple of collaborator attribute names. Used by
# `Dataset.__init__` to wire the eight collaborators and by
# `_update_inplace` to re-bind their `_ds` back-references after
# `__dict__.update` (see audit §3.3).
_COLLABORATOR_ATTRS = (
    "io",
    "spatial",
    "bands",
    "analysis",
    "cell",
    "vectorize",
    "cog",
    "georef",
)

# Registry of third-party accessors registered via `register_dataset_accessor`
# (name -> accessor class), plus the set of names a registration must not shadow.
# `_RESERVED_ACCESSOR_NAMES` is seeded from the built-in engines. Engines are
# *instance* attributes (set in `__init__`), so they are invisible to
# `hasattr(Dataset, name)` — the reserved set is how a name clash with them is caught.
# The NetCDFBase-specific engine names are seeded here too so they are reserved even
# before `pyramids.netcdf` is imported (that module's circular-import carveout means
# importing `pyramids.dataset` alone does not pull it in); `pyramids.netcdf` re-adds
# them on import (idempotent), which also covers any names added there in future.
_ACCESSOR_REGISTRY: dict[str, type] = {}
_RESERVED_ACCESSOR_NAMES: set[str] = set(_COLLABORATOR_ATTRS)
_RESERVED_ACCESSOR_NAMES.update({"interop", "varops", "selection"})


class _CachedAccessor:
    """Descriptor that lazily builds and caches a registered Dataset accessor.

    Mirrors the pandas/xarray ``CachedAccessor``: a non-data descriptor (``__get__``
    only) so that once the accessor is cached in the instance ``__dict__`` every
    later lookup is a plain dict hit that never re-enters the descriptor. The
    accessor receives a :func:`weakref.proxy` of the owning Dataset (matching the
    engine layer's weak back-reference discipline) so the Dataset ↔ accessor graph
    stays acyclic and GDAL handles are released promptly.
    """

    def __init__(self, name: str, accessor_cls: type) -> None:
        self._name = name
        self._accessor_cls = accessor_cls

    def __get__(self, obj: Any, cls: type | None = None) -> Any:
        if obj is None:
            # Class access (e.g. `hasattr(Dataset, name)`) yields the accessor class.
            result = self._accessor_cls
        else:
            result = self._accessor_cls(weakref.proxy(obj))
            # Cache in the instance dict; being a non-data descriptor, the cached
            # value shadows this descriptor on every subsequent access.
            object.__setattr__(obj, self._name, result)
        return result


def _invalidate_cached_accessors(ds: Any) -> None:
    """Drop any cached registered accessors so they rebuild against the live raster.

    Called from ``_update_inplace`` (on both `Dataset` and `NetCDFBase`) after the
    ``__dict__.update`` swap: the merge would otherwise keep an accessor built
    against the *old* raster (the same stale-cache hazard handled for
    ``_cf_crs_cache``).
    """
    for name in _ACCESSOR_REGISTRY:
        ds.__dict__.pop(name, None)


def _flush_prior_handle(prev: gdal.Dataset | None, src: gdal.Dataset) -> None:
    """Best-effort flush of the GDAL handle an in-place swap is about to drop.

    Called by `_update_inplace` (on both `Dataset` and `NetCDFBase`) before its
    `__dict__.update` swap rebinds `self._raster` — first in the base method,
    and immediately before the swap in the NetCDFBase override (which builds its
    replacement and `preserved` snapshot first). It commits any writes buffered
    on the handle that is about to lose its last reference, instead of leaving
    that to refcounting/GC to finalize (issue #815).

    The flush is skipped when `prev` is `None` or is the very handle being
    swapped in (`prev is src`), so the live handle is never flushed and then
    reused — this is the `epsg` setter path, where the current raster (which is
    also the NetCDF variable's ``_store_raster``) is handed back as `src`.

    A `RuntimeError` from the flush is swallowed (debug-logged, not raised):
    the handle is being discarded and the operation's replacement raster is
    already valid, so a deferred write/commit failure on the dropped handle must
    not abort an otherwise-successful in-place op. This keeps #815 a no-behaviour
    -change hardening on CPython, where the same flush previously happened at GC
    with the error swallowed there.
    """
    if prev is None or prev is src:
        return
    try:
        prev.FlushCache()
    except RuntimeError as exc:
        logging.getLogger(__name__).debug(
            "FlushCache on the prior handle failed during an in-place swap; "
            "the handle is being discarded, so the op continues: %s",
            exc,
        )


def _accessor_name_conflict(name: str) -> bool:
    """Whether ``name`` would shadow an existing Dataset (or subclass) attribute.

    Rejects a name that is a reserved engine name (engines are *instance*
    attributes set in ``__init__``, so they are invisible to ``hasattr``), or that
    already exists as a class-level attribute/method/property on `Dataset` **or any
    of its imported subclasses**. The subclass walk is what catches names defined
    only on `NetCDFBase` / `Variable` / `NetCDF` (for example ``variable_names`` or
    ``get_variable``) once ``pyramids.netcdf`` has been imported — checking only
    `Dataset` would let such a name register and then shadow-split across the class
    hierarchy.
    """
    conflict = name in _RESERVED_ACCESSOR_NAMES
    if not conflict:
        # Walk Dataset's subclass DAG (Dataset -> NetCDFBase -> Variable/NetCDF, plus any
        # third-party subclass). `__subclasses__()` only yields more-derived classes, so
        # the walk always terminates without needing a visited set.
        classes = [Dataset]
        while classes:
            cls = classes.pop()
            if hasattr(cls, name):
                conflict = True
                break
            classes.extend(cls.__subclasses__())
    return conflict


def register_dataset_accessor(name: str) -> Callable[[type], type]:
    """Register a custom accessor on `Dataset` (and, by inheritance, `NetCDFBase`).

    An xarray/pandas-style extension hook: a third-party package attaches a custom
    namespace to every `Dataset` without subclassing or editing the built-in engine
    set. The decorated class is instantiated lazily on first access as
    ``accessor_cls(ds)`` — where ``ds`` is a transparent weak proxy of the Dataset —
    and cached on the instance, so repeated access returns the same object. Because
    registration is on the base `Dataset`, the accessor is available on `NetCDFBase`
    and its `Variable`/`NetCDF` subclasses too.

    Your ``__init__(self, ds)`` receives a weak proxy: read through it (for example
    ``self._ds.read_array()``); do not persist a strong reference to it.

    Args:
        name: The attribute name to expose on `Dataset`. It must not shadow an
            existing attribute, method, property, or engine name.

    Returns:
        A class decorator that registers ``accessor_cls`` and returns it unchanged.

    Raises:
        ValueError: ``name`` shadows an existing Dataset attribute, method, or
            engine (a name already registered is instead overwritten with a
            `UserWarning`, matching pandas/xarray).

    Examples:
        - Register a custom accessor and use it on any Dataset:
            ```python
            >>> import numpy as np
            >>> from pyramids.dataset import Dataset, GeoReference, register_dataset_accessor
            >>> @register_dataset_accessor("quicklook")
            ... class Quicklook:
            ...     def __init__(self, ds):
            ...         self._ds = ds
            ...     def describe(self):
            ...         return f"{self._ds.band_count}-band EPSG:{self._ds.epsg}"
            >>> ds = Dataset.from_array(
            ...     np.zeros((2, 3)),
            ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
            ... )
            >>> ds.quicklook.describe()
            '1-band EPSG:4326'
            >>> ds.quicklook is ds.quicklook  # built once, then cached per Dataset
            True
            >>> from pyramids.dataset.dataset import _ACCESSOR_REGISTRY
            >>> delattr(Dataset, "quicklook"); _ = _ACCESSOR_REGISTRY.pop("quicklook")

            ```
    """

    def decorator(accessor_cls: type) -> type:
        if name in _ACCESSOR_REGISTRY:
            warnings.warn(
                f"registration of accessor {accessor_cls!r} under name {name!r} is "
                f"overriding a preexisting accessor with the same name.",
                UserWarning,
                stacklevel=2,
            )
        elif _accessor_name_conflict(name):
            raise ValueError(
                f"cannot register accessor {name!r}: it shadows an existing Dataset "
                f"(or NetCDFBase) attribute, method, or engine."
            )
        setattr(Dataset, name, _CachedAccessor(name, accessor_cls))
        _ACCESSOR_REGISTRY[name] = accessor_cls
        return accessor_cls

    return decorator


# Default CRS for the ``bbox`` of the web-service readers (from_wcs / from_wms /
# from_wmts): lon/lat WGS 84.
_DEFAULT_CRS = "EPSG:4326"

# Default GTiff creation options for out-of-core allocation
# (`create_empty` / `empty_like`). TILED keeps windowed writes block-aligned
# so a `write_array(window=)` does not amplify into a full-row rewrite;
# SPARSE_OK lets never-written blocks cost no disk (they read back as the
# band no-data value, not 0); BIGTIFF is mandatory past the 4 GB
# classic-TIFF ceiling (a 2.7 B-cell float32 raster is ~10 GB) and must be
# set at creation, not switched mid-write. DEFLATE matches the COG-writer
# convention. Callers can override the whole list (e.g. to align
# BLOCKXSIZE/BLOCKYSIZE to a different tile size).
OUT_OF_CORE_CREATION_OPTIONS = [
    "TILED=YES",
    "BLOCKXSIZE=512",
    "BLOCKYSIZE=512",
    "SPARSE_OK=TRUE",
    "BIGTIFF=YES",
    "COMPRESS=DEFLATE",
]


class NoDataSentinelWarning(UserWarning):
    """Warns that a disk-backed sparse raster was allocated with no no-data sentinel.

    Emitted by :meth:`Dataset.create_empty` / :meth:`Dataset.empty_like` when the
    target is a sparse GTiff and ``no_data_value`` resolves to ``None``: with no
    sentinel, never-written blocks read back as ``0`` rather than no-data. Callers
    who intentionally build sentinel-free rasters can silence it precisely with
    ``warnings.filterwarnings("ignore", category=NoDataSentinelWarning)`` instead of
    muting every :class:`UserWarning`.
    """


def _read_via_driver(driver_class: Any, source: str, open_options: Any) -> Dataset:
    """Construct a raster-source driver, read ``source``, and validate it returned a Dataset.

    Args:
        driver_class: The registered `RasterDriver` class to dispatch into.
        source: The source string passed to the driver's `read`.
        open_options: The caller's ``open_options``, passed through to the driver uninterpreted
            (a dict, list, tuple, or None — never silently dropped).

    Returns:
        The dataset the driver read.

    Raises:
        TypeError: The driver's `read` returned something other than a `Dataset`.
    """
    result = driver_class().read(source, options=open_options)
    if not isinstance(result, Dataset):
        raise TypeError(
            f"raster driver {driver_class.name!r} returned {type(result).__name__}, not a Dataset"
        )
    return result


def _warn_ignored_gdal_args(
    driver_name: str, read_only: bool, file_i: int, vsi: Any, gdal_env: Any
) -> None:
    """Warn that GDAL-only `read_file` arguments are dropped when a plugin handles the source.

    Args:
        driver_name: The selected driver's name, for the message.
        read_only: The `read_file` ``read_only`` argument.
        file_i: The `read_file` ``file_i`` argument.
        vsi: The `read_file` ``vsi`` argument.
        gdal_env: The `read_file` ``gdal_env`` argument.
    """
    ignored = []
    if not read_only:
        ignored.append("read_only=False")
    if file_i:
        ignored.append(f"file_i={file_i}")
    if vsi is not None:
        ignored.append(f"vsi={vsi!r}")
    if gdal_env is not None:
        ignored.append("gdal_env")
    if ignored:
        warnings.warn(
            f"raster driver {driver_name!r} handles this source; the GDAL-only read_file "
            f"argument(s) {ignored} are ignored on the plugin path.",
            UserWarning,
            stacklevel=3,
        )


def _warn_ignored_zarr_args(
    read_only: bool,
    file_i: int,
    gdal_env: Any,
    *,
    warn_on_container: bool,
    options: Any,
) -> None:
    """Warn that GDAL-only `read_file` arguments are dropped when a `.zarr` routes to from_zarr.

    A single-raster GeoZarr store is read by :meth:`Dataset.from_zarr`, which takes none of the
    GDAL-path arguments, so any non-default one is flagged rather than silently ignored.

    Args:
        read_only: The `read_file` ``read_only`` argument.
        file_i: The `read_file` ``file_i`` argument.
        gdal_env: The `read_file` ``gdal_env`` argument.
        warn_on_container: The `read_file` ``warn_on_container`` argument.
        options: The `read_file` ``open_options`` argument (pre-normalization).
    """
    ignored = []
    if not read_only:
        ignored.append("read_only=False")
    if file_i:
        ignored.append(f"file_i={file_i}")
    if gdal_env is not None:
        ignored.append("gdal_env")
    if not warn_on_container:
        ignored.append("warn_on_container=False")
    if options:
        ignored.append("open_options")
    if ignored:
        warnings.warn(
            f"a GeoZarr store routes to Dataset.from_zarr; the GDAL-only read_file "
            f"argument(s) {ignored} are ignored. Use Dataset.from_zarr(...) for "
            f"zarr-specific options (level / chunks / storage_options).",
            UserWarning,
            stacklevel=3,
        )


def _route_zarr_store(
    cls: type[Dataset],
    path: str | Path,
    vsi: Any,
    *,
    read_only: bool,
    file_i: int,
    gdal_env: Any,
    warn_on_container: bool,
    open_options: Any,
) -> Dataset | None:
    """Route a ``.zarr`` path for :meth:`Dataset.read_file`, or ``None`` to fall through to GDAL.

    A single-raster pyramids GeoZarr store is read by :meth:`Dataset.from_zarr` (with a warning
    for any ignored GDAL-only argument); a pyramids cube raises a ``ValueError`` pointing at
    :meth:`DatasetCollection.from_zarr`; anything else -- an explicit ``vsi=`` opt-out, a
    non-``.zarr`` path, or a foreign / plain-file / credentialed-remote / zarr-less store -- returns
    ``None`` so ``read_file`` lets GDAL handle it.

    Args:
        cls: The :class:`Dataset` subclass to construct (``read_file``'s ``cls``).
        path: The source path passed to ``read_file``.
        vsi: ``read_file``'s ``vsi`` argument; a non-``None`` value opts out of routing.
        read_only: ``read_file``'s ``read_only`` argument (flagged if dropped).
        file_i: ``read_file``'s ``file_i`` argument (flagged if dropped).
        gdal_env: ``read_file``'s ``gdal_env`` argument (flagged if dropped).
        warn_on_container: ``read_file``'s ``warn_on_container`` argument (flagged if dropped).
        open_options: ``read_file``'s ``open_options`` argument (flagged if dropped).

    Returns:
        A routed :class:`Dataset` for a single-raster GeoZarr store, or ``None`` to fall through
        to GDAL.

    Raises:
        ValueError: When ``path`` is a pyramids cube store (open it with
            :meth:`DatasetCollection.from_zarr`).
    """
    if vsi is not None or not is_zarr_store(path):
        return None
    kind = classify_zarr_store(path)
    if kind == "cube":
        raise ValueError(
            f"{str(path)!r} is a cube Zarr store (time, band, y, x), not a single "
            "raster -- open it with DatasetCollection.from_zarr(...)."
        )
    if kind == "single":
        _warn_ignored_zarr_args(
            read_only,
            file_i,
            gdal_env,
            warn_on_container=warn_on_container,
            options=open_options,
        )
        return cls.from_zarr(path)
    return None


def _odim_h5_no_data_value(
    metadata: dict[str, str], description: str = ""
) -> float | None:
    """The no-data sentinel an ODIM_H5 granule declares in its own metadata.

    GDAL's generic HDF5 driver has no ODIM_H5 reader, so it never promotes
    `/datasetN/dataM/what`'s `nodata` attribute to the band's `NoDataValue`. It does
    flatten the attribute into dataset metadata as `datasetN_dataM_what_nodata`, which is
    what this reads, so a granule that declares a sentinel reports one (#1801).

    `Conventions` gates the lookup: ODIM_H5 (the EUMETNET OPERA radar interchange format)
    is the only convention that gives `what_nodata` this meaning, and a key of that shape
    in some other HDF5 product is none of our business.

    A multi-quantity or multi-elevation granule declares one sentinel per `datasetN`, and
    **every** subdataset's metadata carries **all** of them, so the keys alone cannot say
    which belongs to the open band. `description` resolves that: GDAL's subdataset
    description ends in the group path (`HDF5:"f.hdf5"://dataset1/data1/data`), whose
    leading groups map onto the `dataset1_data1_` key prefix, and a path that matches no
    declared key yields nothing rather than a guess.

    A description carrying no group path at all falls back to the single-key case. That is
    not what an ODIM file opened whole looks like: a one-quantity granule's `read_file`
    resolves to its only subdataset, so the description does carry `://dataset1/data1/data`,
    and a multi-quantity granule opened whole has no raster bands to ask about (it reports
    `ContainerRasterWarning` and an empty `no_data_value`). The fallback therefore serves a
    handle whose description names no subdataset, such as an in-memory raster.

    `what/undetect` is deliberately not consulted. ODIM_H5 separates "outside the measured
    area" (`nodata`) from "measured, no echo" (`undetect`); the latter is a real zero
    observation, not a gap, so folding it into `no_data_value` would discard data.

    Args:
        metadata: A GDAL dataset's metadata dictionary, as `GetMetadata()` returns it.
        description: The dataset's `GetDescription()`, used to pair one of several
            declared sentinels with the open subdataset. Defaults to `""`, which pairs
            nothing and so leaves several keys ambiguous.

    Returns:
        float | None: The declared sentinel, or `None` when the granule is not ODIM_H5,
            declares no `what_nodata`, declares several that `description` cannot
            disambiguate, or declares one that does not parse as a number.

    Examples:
        - With no description to pair on, one declared sentinel is unambiguous:

          ```python
          >>> from pyramids.dataset.dataset import _odim_h5_no_data_value
          >>> _odim_h5_no_data_value(
          ...     {"Conventions": "ODIM_H5/V2_3", "dataset1_data1_what_nodata": "65535"}
          ... )
          65535.0

          ```
        - A description still decides it, though: the same lone sentinel is not handed to a
          group that declares none, since `what/nodata` is optional per group:

          ```python
          >>> one = {"Conventions": "ODIM_H5/V2_3", "dataset1_data1_what_nodata": "65535"}
          >>> _odim_h5_no_data_value(one, 'HDF5:"f.hdf5"://dataset1/data1/data')
          65535.0
          >>> _odim_h5_no_data_value(one, 'HDF5:"f.hdf5"://dataset2/data1/data') is None
          True

          ```
        - A sentinel is paired by the open subdataset's group path:

          ```python
          >>> metadata = {
          ...     "Conventions": "ODIM_H5/V2_3",
          ...     "dataset1_data1_what_nodata": "65535",
          ...     "dataset2_data1_what_nodata": "255",
          ... }
          >>> _odim_h5_no_data_value(metadata, 'HDF5:"f.hdf5"://dataset2/data1/data')
          255.0

          ```
        - A non-ODIM file is left alone, matching key or not:

          ```python
          >>> _odim_h5_no_data_value(
          ...     {"Conventions": "CF-1.8", "dataset1_data1_what_nodata": "65535"}
          ... ) is None
          True

          ```
    """
    sentinel: float | None = None
    if str(metadata.get("Conventions", "")).startswith("ODIM_H5"):
        declared = {k: v for k, v in metadata.items() if k.endswith("_what_nodata")}
        raw: str | None = None
        if "://" in description:
            # The group path minus the trailing array name: `://dataset1/data1/data` keys on
            # `dataset1_data1_`. A path with no group segment joins to the unmatchable
            # `_what_nodata` (the filter above requires a leading underscore, so even a
            # root-level `what_nodata` is never collected), so it needs no separate guard.
            #
            # This runs BEFORE any single-key shortcut on purpose. `what/nodata` is optional
            # per group, so one declared key does not mean one array: a granule can expose
            # several subdatasets while flattening a single sentinel, and taking it for a
            # group that declares none would mask another quantity's values.
            groups = description.rsplit("://", 1)[1].strip("/").split("/")[:-1]
            raw = declared.get(f"{'_'.join(groups)}_what_nodata")
        elif len(declared) == 1:
            # No subdataset path in the description at all (an in-memory handle, say).
            # One declared sentinel is then unambiguous by elimination. Note this is NOT
            # the ODIM whole-file case: `read_file` on a one-quantity granule resolves to
            # its subdataset, and a multi-quantity granule opened whole has no bands.
            raw = next(iter(declared.values()))
        if raw is not None:
            try:
                sentinel = float(raw)
            except (TypeError, ValueError):
                sentinel = None
    return sentinel


def _derive_band_names(paths: list[str]) -> list[str]:
    """Derive band names from a list of single-band raster paths.

    For the common one-file-per-band layouts:

    * Earth Engine downloads — ``<assetSlug>.<bandName>.tif`` → ``<bandName>``
      (the part after the last dot in the file stem).
    * Landsat / Sentinel per-band files — ``..._SR_B4.TIF`` (no extra dots) →
      the whole stem ``..._SR_B4``.

    Duplicate names get a ``_<n>`` suffix so the result always has one unique
    name per input path.

    Args:
        paths: Resolved raster paths (already VSI-normalised).

    Returns:
        list[str]: One band name per input path, in order, all unique.
    """
    raw = []
    for path in paths:
        stem = Path(path).stem
        token = stem.rsplit(".", 1)[-1] if "." in stem else stem
        raw.append(token or stem)
    seen: dict[str, int] = {}
    names: list[str] = []
    for name in raw:
        if name in seen:
            seen[name] += 1
            names.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            names.append(name)
    return names


def _resolve_band_resampling(
    resampling: str | dict[str, str] | None,
    band_names: list[str],
) -> list[str]:
    """Expand a scalar / per-band `resampling` spec to one method name per band.

    Every method name is validated up front with
    :func:`~pyramids.base._utils.resolve_resampling`, so a typo is reported
    before any pixel is warped instead of silently falling back to a GDAL
    default. Bands a dict leaves out keep
    :data:`~pyramids.base._utils.DEFAULT_RESAMPLING`.

    Args:
        resampling: `None` (every band keeps the historical nearest-neighbour
            default), one method name applied to every band, or a mapping of
            band name to method name.
        band_names: The output band names, in band order — the keys a dict spec
            is matched against.

    Returns:
        list[str]: One resampling-method name per band, in band order.

    Raises:
        TypeError: `resampling` is neither a string, a mapping nor `None`.
        ValueError: A method name is not a supported algorithm, or a dict key
            does not name one of `band_names`.
    """
    if resampling is None:
        methods = [DEFAULT_RESAMPLING] * len(band_names)
    elif isinstance(resampling, str):
        resolve_resampling(resampling)
        methods = [resampling] * len(band_names)
    elif isinstance(resampling, Mapping):
        unknown = [key for key in resampling if key not in band_names]
        if unknown:
            raise ValueError(
                f"resampling keys {unknown!r} do not name any band; the bands are "
                f"{band_names!r}. Key the mapping by band name (the asset key, in "
                "from_stac)."
            )
        for method in resampling.values():
            resolve_resampling(method)
        methods = [resampling.get(name, DEFAULT_RESAMPLING) for name in band_names]
    else:
        raise TypeError(
            "resampling must be None, a method name (str), or a {band name: method} "
            f"mapping, got {type(resampling).__name__}."
        )
    return methods


def _remap_nodata_to(arr: np.ndarray, src_nd: Any, dst_nd: Any) -> np.typing.NDArray:
    """Replace ``src_nd`` cells in ``arr`` with ``dst_nd`` when the two differ.

    Used by :meth:`Dataset.from_band_files` (``align=True`` branch) so that
    each per-source aligned band's fringe — filled by GDAL with the source's
    own no-data sentinel — matches the resolved output no-data after the
    "first-source-wins" reconciliation. The ``np.nan == np.nan -> False``
    quirk is handled so float-NaN sentinels are treated as equal.

    Args:
        arr: The aligned-band array to remap in place semantically (a new
            array is returned; ``arr`` is not mutated).
        src_nd: No-data sentinel currently in ``arr`` (this band's source).
        dst_nd: No-data sentinel the output band will declare.

    Returns:
        np.ndarray: ``arr`` unchanged when ``src_nd == dst_nd`` (incl. the
        both-NaN case) or when either is ``None`` (no sentinel to remap);
        otherwise a copy with the source sentinel rewritten to ``dst_nd``.
    """
    if src_nd is None or dst_nd is None:
        return arr
    src_is_nan = isinstance(src_nd, float) and np.isnan(src_nd)
    dst_is_nan = isinstance(dst_nd, float) and np.isnan(dst_nd)
    if src_is_nan and dst_is_nan:
        return arr
    if not src_is_nan and not dst_is_nan and src_nd == dst_nd:
        return arr
    try:
        dst_typed = np.asarray(dst_nd, dtype=arr.dtype).item()
    except (ValueError, OverflowError):
        # Sentinel doesn't fit the array dtype; leave the array alone (the
        # UserWarning from from_band_files already flagged the disagreement).
        return arr
    mask = np.isnan(arr) if src_is_nan else (arr == src_nd)
    return np.where(mask, dst_typed, arr)


if TYPE_CHECKING:
    import dask.array as da
    from cleopatra.basemap.geo import Basemap
    from cleopatra.glyphs.gridded.array_glyph import (
        ArrayGlyph,
        PlotKwargs,
        PointOverlay,
    )
    from cleopatra.styling.colorbar import ColorBar
    from cleopatra.styling.params import CellValues, Contour, DataStyle
    from cleopatra.styling.scaling import ColorScaling
    from dask.delayed import Delayed
    from geopandas import GeoDataFrame
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


# Conventional coordinate-variable names, used as a fallback when a file
# declares no `<var>#axis` attributes. Units on these count as *axis* units,
# the only ones allowed to veto the CF geographic inference — except the
# vertical names above, which describe depth rather than the horizontal CRS.
# The X-ish and Y-ish halves of `_AXIS_VARIABLE_NAMES`, used to require that a
# veto comes from a PAIR of axes. Together they partition that list exactly, so
# the pairing rule introduces no new vocabulary.
# The shared vocabulary, not a local copy: the Zarr reader tells a
# coordinate from a data array with the same list, and its own shorter
# one made it return a `nav_lat` field as the raster.
_X_AXIS_NAMES = X_AXIS_NAMES
_Y_AXIS_NAMES = Y_AXIS_NAMES
_AXIS_VARIABLE_NAMES = AXIS_NAMES


# Identity transform: one unit per pixel, origin at (0, 0), north-up. Used when a
# caller allocates a raster without saying where it sits in space.
_IDENTITY_GEO = (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)


def _resolves_to_gtiff(path: str | Path | None) -> bool:
    """Whether a destination path selects the GTiff driver.

    The sparse / tiled / BigTIFF creation options and the unwritten-block
    no-data guarantee are GTiff-specific. Now that the driver comes from the
    extension rather than an explicit argument, "a path was given" no longer
    implies GTiff — a `.nc` destination really is netCDF — so the two have to
    be asked separately.

    Args:
        path: The destination, or `None` for an in-memory raster.

    Returns:
        bool: `True` only for a path whose extension resolves to GTiff.
    """
    return path is not None and resolve_output_driver(path) == "GTiff"


def _crs_wkt_from_epsg(epsg: str | int | None) -> str:
    """WKT for an EPSG code, or an empty string when the CRS is deliberately unset.

    Args:
        epsg: EPSG code, any CRS string GDAL accepts, or `None` to leave the
            raster without a CRS.

    Returns:
        str: The CRS as WKT, or `""` when `epsg` is falsy.
    """
    if not epsg:
        # A source can be genuinely ungeoreferenced. Propagate that rather than
        # stamping WGS 84 on it (ARC-26); SetProjection("") leaves it unset.
        wkt = ""
    else:
        try:
            # Keep the exact `sr_from_epsg` path for an EPSG int/numeric string;
            # anything else (e.g. a geostationary WKT with no EPSG) goes through
            # `sr_from_user_input` so it survives a rebuild instead of dying on
            # `int(None)` (#706).
            wkt = str(sr_from_epsg(int(epsg)).ExportToWkt())
        except (TypeError, ValueError):
            wkt = str(sr_from_user_input(epsg).ExportToWkt())
    return wkt


def _is_identity(op: Callable, scalar: Any) -> bool:
    """Whether applying `op` with `scalar` leaves every value unchanged.

    Four spellings qualify: adding zero, multiplying by one, subtracting zero, and
    raising to the first power. The first two are the commutative identities `sum()`
    and `math.prod()` seed with, absorbed from either side so the two spellings of one
    expression cannot disagree. `- 0` and `** 1` have no reflected twin — `0 - ds`
    negates and `1 ** ds` is all ones — but each is a no-op just the same, and the
    reason the others are short-circuited applies to them word for word: routed through
    `combine` it would drop the band's declared sentinel, because an integer result
    that masked nothing declares none, and a no-op must not strip the no-data tag off a
    raster on its way to disk. Only the *forward* `ds ** 1` reaches here; `1 ** ds`
    goes through `_reflected_arithmetic`, which never short-circuits, so it is not
    absorbed. `** 0` is *not* a no-op — it is one everywhere — so it is not here.

    **Division is deliberately not here.** `ds / 1` is not a no-op: true division
    widens an integer band to `float64`, as it does everywhere else in numpy, and a
    floating result declares `NaN`. Short-circuiting it would make `ds / 1` the one
    division that does not widen.

    Args:
        op: The operator about to be applied.
        scalar: The real, non-boolean scalar operand.

    Returns:
        bool: `True` when the operation cannot change any cell.

    Examples:
        - The four identities are recognised; any other operand computes:

          ```python
          >>> import operator
          >>> from pyramids.dataset.dataset import _is_identity
          >>> _is_identity(operator.add, 0), _is_identity(operator.mul, 1)
          (True, True)
          >>> _is_identity(operator.sub, 0), _is_identity(operator.pow, 1)
          (True, True)
          >>> _is_identity(operator.add, 1), _is_identity(operator.mul, 2)
          (False, False)
          >>> _is_identity(operator.pow, 0)
          False

          ```
        - Division keeps its widening, so its right identity is not absorbed:

          ```python
          >>> import operator
          >>> from pyramids.dataset.dataset import _is_identity
          >>> _is_identity(operator.truediv, 1)
          False

          ```

    See Also:
        Dataset._arithmetic: The caller, which answers with a `copy()` when this
            is `True`.
    """
    return (
        (op is operator.add and scalar == 0)
        or (op is operator.mul and scalar == 1)
        or (op is operator.sub and scalar == 0)
        or (op is operator.pow and scalar == 1)
    )


def _numeric_scalar(other: Real) -> Any:
    """Narrow a real scalar to one NumPy can put in a band.

    `numbers.Real` admits more than NumPy handles: a `fractions.Fraction` makes every
    arithmetic expression resolve to an **object**-dtype array, which
    `numpy_to_gdal_dtype` then rejects with a type table naming neither the operand nor
    the operator. Such an operand is converted to `float`; `int`, `float` and the NumPy
    scalar types are returned untouched, so `ds * 2` stays an integer multiply and does
    not widen to `float64` on its way through here.

    Args:
        other: The real, non-boolean scalar operand.

    Returns:
        The scalar itself, or its `float` value when NumPy cannot type it.

    Examples:
        - An `int` and a `float` pass through untouched, which is what keeps
          `ds * 2` an integer multiply:

          ```python
          >>> from pyramids.dataset.dataset import _numeric_scalar
          >>> _numeric_scalar(2), _numeric_scalar(0.5)
          (2, 0.5)

          ```
        - A `Fraction` is a `Real` that NumPy can only hold in an object array,
          so it is narrowed to the `float` it is worth:

          ```python
          >>> from fractions import Fraction
          >>> from pyramids.dataset.dataset import _numeric_scalar
          >>> _numeric_scalar(Fraction(3, 4))
          0.75

          ```

    See Also:
        pyramids.base._utils.numpy_to_gdal_dtype: The mapping an object-dtype
            result would fail, which is what this narrowing avoids.
    """
    ordinary = isinstance(other, (int, float, np.integer, np.floating))
    return other if ordinary else float(other)


class Dataset(RasterBase):
    """Single-band or multi-band raster dataset (GeoTIFF, etc.).

    Wraps a GDAL dataset with spatial operations (crop, reproject, align,
    mosaic), band-level I/O, and no-data handling. For NetCDF files use
    the :class:`~pyramids.netcdf.NetCDFBase` subclass; for temporal stacks of
    rasters use :class:`~pyramids.dataset.DatasetCollection`.

    The public-API families are exposed as collaborator instances
    (`ds.io`, `ds.spatial`, `ds.bands`, `ds.analysis`,
    `ds.cell`, `ds.vector`, `ds.cog`, `ds.georef`, `ds.terrain`) and via thin facade
    methods on the Dataset itself, so `ds.crop(mask)` and
    `ds.spatial.crop(mask)` are equivalent. Each collaborator holds a
    weakref proxy back to the Dataset; the proxy keeps GDAL handle
    release deterministic on Windows.
    """

    # Instance attributes assigned outside ``__init__`` — lazily by the io
    # engine (``_backend``), by warp/georef operations (``_warp_source``),
    # by the bytes/VSI round-trip (``_vsimem_path``), or on the base
    # ``Dataset`` that ``NetCDFBase`` produces for a flattened band axis (the
    # ``_band_dim_*`` / ``_variable_attrs`` group, also initialised in
    # ``NetCDFBase.__init__``). Declared here so the checker knows the surface;
    # the runtime values are set where each is produced.
    _backend: str
    # Strong reference to the *source GDAL raster* a warped VRT reads through, kept
    # so it outlives the VRT. It must not be the pyramids `Dataset`: engines reach
    # their parent through a `weakref.proxy`, so pinning that would keep nothing
    # alive. `NetCDFBase.warped_view` carries this across when it re-wraps a view.
    _warp_source: gdal.Dataset | None
    _vsimem_path: str
    _band_dim_name: str | None
    _band_dim_values: list[Any] | None
    _band_dim_names: tuple[str, ...]
    _band_dim_values_map: dict[str, list[Any] | None]
    _band_dim_sizes: tuple[int, ...]
    _variable_attrs: dict[str, Any]

    def __init__(
        self,
        src: gdal.Dataset,
        access: str = "read_only",
        *,
        gdal_env: dict[str, str] | None = None,
        open_options: tuple[str, ...] | list[str] | None = None,
    ):
        """Wrap an open ``gdal.Dataset`` as a :class:`Dataset`.

        A thin override of :meth:`RasterBase.__init__` that attaches a logger and
        forwards every argument unchanged; see the base for the full contract.
        Prefer :meth:`read_file` over constructing directly.

        Args:
            src: An open :class:`osgeo.gdal.Dataset` to wrap.
            access: The mode ``src`` was opened with — ``"read_only"`` (default)
                or ``"write"``.
            gdal_env: GDAL config captured for reopen paths; ``None`` captures
                nothing.
            open_options: GDAL open options captured for reopen paths; ``None``
                captures nothing (#1025).

        Notes:
            One band property is not taken from GDAL alone. For an ODIM_H5 granule
            -- the EUMETNET OPERA radar format -- the no-data sentinel lives in file
            metadata that GDAL's generic HDF5 driver never promotes to the band, so
            :attr:`no_data_value` is filled from there for any band GDAL left unset
            (#1801). See :func:`_odim_h5_no_data_value` for the gate; every other
            raster is untouched.
        """
        self.logger = logging.getLogger(__name__)
        super().__init__(
            src, access=access, gdal_env=gdal_env, open_options=open_options
        )

        self._no_data_value = [
            src.GetRasterBand(i).GetNoDataValue() for i in range(1, self.band_count + 1)
        ]
        if any(value is None for value in self._no_data_value):
            # An ODIM_H5 granule declares its sentinel in metadata and GDAL's generic HDF5
            # driver never promotes it to the band, so the band answers None for a gap the
            # file names explicitly (#1801).
            declared = _odim_h5_no_data_value(src.GetMetadata(), src.GetDescription())
            if declared is not None:
                # Fill BOTH halves -- the band and the attribute -- so the object cannot
                # disagree with itself. Everything that asks GDAL rather than `no_data_value`
                # (`analysis.stats`, the `CreateCopy` behind `io.to_file`, and the band reads
                # in the cog / spatial / vectorize / merge / _wms engines) would otherwise
                # treat the gap cells as data: measured on the fixture, stamping takes
                # `stats()` from min/max/mean all 65535 to 10/30/20, and makes an exported
                # GeoTIFF carry the sentinel instead of `None`. `SetNoDataValue` succeeds even
                # on a read-only `HDF5Image` handle (rc 0), which is what makes that possible.
                #
                # It also makes GDAL persist a PAM sidecar (`<granule>.hdf5.aux.xml`) beside
                # the granule. Accepted, not worked around: it cannot be suppressed from here
                # because PAM is decided when the dataset is *opened* and `src` already is,
                # and `analysis.stats()` writes the same sidecar for any raster today.
                #
                # Only bands GDAL left unset are written, so a value another holder of this
                # shared handle (`_io.read_file` uses `OpenShared`) set is never overwritten.
                for index, value in enumerate(self._no_data_value, start=1):
                    if value is None:
                        src.GetRasterBand(index).SetNoDataValue(declared)
                self._no_data_value = [
                    declared if value is None else value
                    for value in self._no_data_value
                ]
        self._band_names = self._get_band_names()
        self._band_units = [
            src.GetRasterBand(i).GetUnitType() for i in range(1, self.band_count + 1)
        ]

        # The engine accessors (ds.io, ds.spatial, …) are defined as properties below,
        # not stored here: each returns a fresh engine holding a strong reference to this
        # Dataset for the duration of a call. Storing them would create a ds <-> engine
        # cycle that delays GDAL handle release; a property keeps no cycle, so refcounting
        # frees the Dataset (and its handle) promptly, while the strong back-reference
        # keeps `Dataset.read_file(p).io.read_array()` chains alive for the call.

    @property
    def io(self) -> _IO:
        """I/O engine: read/write arrays, files, bytes, overviews, tiles (``ds.io``)."""
        return _IO(self)

    @property
    def spatial(self) -> _Spatial:
        """Spatial engine: crop, align, reproject, resample, warp (``ds.spatial``)."""
        return _Spatial(self)

    @property
    def bands(self) -> _Bands:
        """Bands engine: band add/select, metadata, units, scale/offset, palette (``ds.bands``)."""
        return _Bands(self)

    @property
    def analysis(self) -> _Analysis:
        """Analysis engine: stats, masks, value transforms, focal/zonal, resampling maths."""
        return _Analysis(self)

    @property
    def cell(self) -> _Cell:
        """Cell engine: cell geometry and pixel-index <-> map-coordinate conversions (``ds.cell``)."""
        return _Cell(self)

    @property
    def vector(self) -> _Vector:
        """Vector engine: raster-to-vector conversion -- polygons, contours, clusters (``ds.vector``)."""
        return _Vector(self)

    @property
    def cog(self) -> _COG:
        """COG engine: Cloud-Optimized GeoTIFF write/validate/inspect and decimated reads (``ds.cog``)."""
        return _COG(self)

    @property
    def georef(self) -> _Georef:
        """Georeferencing engine: GCPs, RPCs, geolocation arrays, orthorectify (``ds.georef``)."""
        return _Georef(self)

    @property
    def terrain(self) -> _Terrain:
        """Terrain engine: DEM derivatives -- slope, aspect, hillshade (``ds.terrain``)."""
        return _Terrain(self)

    @property
    def glyph(self) -> _Glyph:
        """Plotting engine (via cleopatra): plot, histogram, vector_field, animate (``ds.glyph``)."""
        return _Glyph(self)

    @property
    def vectorize(self) -> _Vector:
        """Deprecated alias for :attr:`vector`.

        The ``vectorize`` engine was renamed to ``vector`` for naming consistency (every
        other engine is a noun). Use ``ds.vector``; this alias will be removed in a future
        release.
        """
        warnings.warn(
            "`ds.vectorize` is deprecated and will be removed in a future release; use "
            "`ds.vector`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.vector

    def _read_array(self, *args, **kwargs):
        """Internal, non-deprecated polymorphic read.

        First-party code that may hold either a `Dataset` or a `NetCDFBase` must not call the
        deprecated `read_array` facade (it would warn) nor `io.read_array` directly (it would
        skip the `NetCDFBase.read_array` variable/dimension/lazy override). A plain `Dataset` reads
        through its io engine; `NetCDFBase` overrides this to route to its own `read_array`.
        """
        return self.io.read_array(*args, **kwargs)

    def _band_scale(self) -> list[float]:
        """Internal, non-deprecated band-scale read (`NetCDFBase` overrides for CF-packing)."""
        return self.bands.scale

    def _band_offset(self) -> list[float]:
        """Internal, non-deprecated band-offset read (`NetCDFBase` overrides for CF-packing)."""
        return self.bands.offset

    def _crop(self, *args, **kwargs):
        """Internal, non-deprecated crop (`NetCDFBase` overrides for multidim/curvilinear grids)."""
        return self.spatial.crop(*args, **kwargs)

    def _to_crs(self, *args, **kwargs):
        """Internal, non-deprecated reproject (`NetCDFBase` overrides to materialize a multidim view)."""
        return self.spatial.to_crs(*args, **kwargs)

    def _zonal_stats(self, *args, **kwargs):
        """Internal, non-deprecated zonal stats (`NetCDFBase` overrides with its container guard)."""
        return self.analysis.zonal_stats(*args, **kwargs)

    def _update_inplace(self, src: gdal.Dataset, access: str | None = None) -> None:
        """Swap internal state from a new GDAL dataset.

        Creates a fresh instance of `type(self)` and copies its
        internal state into `self`. Using `type(self)` rather
        than the literal `Dataset` is what keeps a NetCDFBase instance
        a NetCDFBase after any in-place op (set_crs, change_no_data_value,
        apply(inplace=True), to_file). Subclasses that carry extra
        state across the swap (e.g. NetCDFBase's variable-subset
        attributes) override this method.

        Before the swap, the prior handle (``self._raster``) is
        ``FlushCache``'d when it differs from ``src``, committing any
        buffered writes rather than relying on refcounting alone to
        finalize the handle once ``__dict__.update`` drops the last
        reference. The ``prev is not src`` guard skips the no-op case
        where the operation handed back the very handle it was given,
        so the live handle is never flushed and then reused. The flush
        is best-effort: a ``RuntimeError`` from it (a deferred
        write/commit failure on the discarded handle) is debug-logged,
        not raised, so it cannot abort an in-place op whose replacement
        raster is already valid — see :func:`_flush_prior_handle`.

        This is distinct from the flush in :mod:`pyramids.dataset.ops.io`
        ``_create_copy_and_reopen``, which flushes the *source* before
        ``CreateCopy`` so the copy reads committed data — a different
        purpose from finalizing a handle being dropped. On the
        ``to_file`` reopen path both run: that source is this method's
        ``prev`` (``reopened`` is ``src``), so the old handle is flushed
        there and then again here — an accepted idempotent no-op.

        after `__dict__.update`, the collaborators on
        `self` came from `new.__dict__` and point at the temporary
        `new` instance, not at `self`. Re-bind every collaborator's
        `_ds` to `self` so subsequent `self.spatial.crop(...)`
        calls reach back into `self`, not the discarded `new`.

        Why ``collab._ds = self_proxy`` works despite the slot:
            ``_Engine`` declares ``__slots__ = ("_ds",)`` (see
            :mod:`pyramids.dataset.engines._base`). Slots prevent
            adding *new* attributes to an instance, not reassigning
            existing ones, so direct rebinding of the single
            declared slot stays legal. The proxy is freshly built
            from ``self`` (not pulled from ``new``) so the engines
            point at the live Dataset after the swap.

        Args:
            src: The new ``gdal.Dataset`` whose state replaces the
                current one. If it is the same object as the current
                ``self._raster`` the prior handle is not flushed.
            access: Access mode for the rebuilt instance. Defaults to
                ``None``, which reuses the dataset's current
                ``self._access``.
        """
        # Flush the handle about to be dropped by the dict swap below (best-effort;
        # skipped when src is that same handle). See `_flush_prior_handle`.
        _flush_prior_handle(self._raster, src)
        new = type(self)(src, access=access or self._access)
        self.__dict__.update(new.__dict__)
        # `update` merges, so a lazily-set cache the fresh instance never
        # populated would survive the swap and describe the OLD raster. Drop the
        # inferred-CF-CRS memo explicitly.
        self.__dict__.pop("_cf_crs_cache", None)
        # Re-bind via `weakref.proxy` so the back-reference stays
        # weak after the dict swap (matches `_Engine.__init__`).
        # Direct slot reassignment is allowed because `_Engine`
        # declares `_ds` as its only slot — see method docstring.
        self_proxy = weakref.proxy(self)
        for attr in _COLLABORATOR_ATTRS:
            collab = self.__dict__.get(attr)
            if collab is not None:
                collab._ds = self_proxy
        # Drop cached registered accessors so they rebuild against the new raster
        # (the `__dict__.update` above would otherwise keep a stale one).
        _invalidate_cached_accessors(self)

    def focal_mean(
        self, radius: int = 1, *, chunks=None, band: int = 0
    ) -> np.ndarray | da.Array:
        """Facade — delegates to :meth:`Analysis.focal_mean <pyramids.dataset.engines.Analysis.focal_mean>`."""
        warnings.warn(
            "`ds.focal_mean` is deprecated and will be removed in a future release; use "
            "`ds.analysis.focal_mean`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.focal_mean(radius=radius, chunks=chunks, band=band)

    def focal_std(
        self, radius: int = 1, *, chunks=None, band: int = 0
    ) -> np.ndarray | da.Array:
        """Facade — delegates to :meth:`Analysis.focal_std <pyramids.dataset.engines.Analysis.focal_std>`."""
        warnings.warn(
            "`ds.focal_std` is deprecated and will be removed in a future release; use "
            "`ds.analysis.focal_std`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.focal_std(radius=radius, chunks=chunks, band=band)

    def focal_apply(
        self, func, radius: int = 1, *, chunks=None, band: int = 0
    ) -> np.ndarray | da.Array:
        """Facade — delegates to :meth:`Analysis.focal_apply <pyramids.dataset.engines.Analysis.focal_apply>`."""
        warnings.warn(
            "`ds.focal_apply` is deprecated and will be removed in a future release; use "
            "`ds.analysis.focal_apply`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.focal_apply(func, radius=radius, chunks=chunks, band=band)

    def slope(
        self, *, chunks=None, band: int = 0, units: str = "degrees"
    ) -> np.ndarray | da.Array:
        """Facade — delegates to :meth:`Terrain.slope <pyramids.dataset.engines.Terrain.slope>`."""
        warnings.warn(
            "`ds.slope` is deprecated and will be removed in a future release; use "
            "`ds.terrain.slope`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.terrain.slope(chunks=chunks, band=band, units=units)

    def aspect(self, *, chunks=None, band: int = 0) -> np.ndarray | da.Array:
        """Facade — delegates to :meth:`Terrain.aspect <pyramids.dataset.engines.Terrain.aspect>`."""
        warnings.warn(
            "`ds.aspect` is deprecated and will be removed in a future release; use "
            "`ds.terrain.aspect`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.terrain.aspect(chunks=chunks, band=band)

    def hillshade(
        self,
        *,
        azimuth: float = 315.0,
        altitude: float = 45.0,
        chunks=None,
        band: int = 0,
    ) -> np.ndarray | da.Array:
        """Facade — delegates to :meth:`Terrain.hillshade <pyramids.dataset.engines.Terrain.hillshade>`."""
        warnings.warn(
            "`ds.hillshade` is deprecated and will be removed in a future release; use "
            "`ds.terrain.hillshade`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.terrain.hillshade(
            azimuth=azimuth, altitude=altitude, chunks=chunks, band=band
        )

    def get_cell_coords(self, *args, **kwargs):
        """Facade — delegates to :meth:`Cell.get_cell_coords <pyramids.dataset.engines.Cell.get_cell_coords>`."""
        warnings.warn(
            "`ds.get_cell_coords` is deprecated and will be removed in a future release; use "
            "`ds.cell.get_cell_coords`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cell.get_cell_coords(*args, **kwargs)

    def cell_area(self, *args, **kwargs):
        """Facade — delegates to :meth:`Cell.cell_area <pyramids.dataset.engines.Cell.cell_area>`."""
        warnings.warn(
            "`ds.cell_area` is deprecated and will be removed in a future release; use "
            "`ds.cell.cell_area`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cell.cell_area(*args, **kwargs)

    def nearest_cell(self, points: Any) -> np.typing.NDArray:
        """Deprecated alias — use :meth:`Cell.rowcol <pyramids.dataset.engines.Cell.rowcol>`.

        Points straight at `cell.rowcol` (not the also-deprecated `cell.nearest_cell`)
        so only one DeprecationWarning fires per call (#1693). The parameter keeps the
        name it aliases, so a `points=` keyword call still works.

        Args:
            points: A point `FeatureCollection` / `GeoDataFrame`, or a `DataFrame` with
                `x` and `y` columns.

        Returns:
            np.ndarray: An `(N, 2)` array of `[row, col]` indices.
        """
        warnings.warn(
            "`ds.nearest_cell` is deprecated and will be removed in 0.90.0; use "
            "`ds.cell.rowcol(points, clip=True)`.",
            DeprecationWarning,
            stacklevel=2,
        )
        # A point table always takes `rowcol`'s table branch, which returns the
        # (N, 2) array; narrow its declared union for this alias's annotation.
        return cast("np.typing.NDArray", self.cell.rowcol(points, clip=True))

    def map_to_array_coordinates(self, points: Any) -> np.typing.NDArray:
        """Deprecated alias — use :meth:`Cell.rowcol <pyramids.dataset.engines.Cell.rowcol>`.

        Args:
            points: A point `FeatureCollection` / `GeoDataFrame`, or a `DataFrame` with
                `x` and `y` columns.

        Returns:
            np.ndarray: An `(N, 2)` array of `[row, col]` indices.
        """
        warnings.warn(
            "`map_to_array_coordinates` is deprecated and will be removed in 0.90.0; "
            "use `ds.cell.rowcol(points, clip=True)`.",
            DeprecationWarning,
            stacklevel=2,
        )
        # A point table always takes `rowcol`'s table branch, which returns the
        # (N, 2) array; narrow its declared union for this alias's annotation.
        return cast("np.typing.NDArray", self.cell.rowcol(points, clip=True))

    def to_cog(self, *args, **kwargs):
        """Facade — delegates to :meth:`COG.to_cog <pyramids.dataset.engines.COG.to_cog>`."""
        warnings.warn(
            "`ds.to_cog` is deprecated and will be removed in a future release; use "
            "`ds.cog.to_cog`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cog.to_cog(*args, **kwargs)

    @property
    def is_cog(self) -> bool:
        """Facade — delegates to :attr:`COG.is_cog <pyramids.dataset.engines.COG.is_cog>`."""
        warnings.warn(
            "`ds.is_cog` is deprecated and will be removed in a future release; use "
            "`ds.cog.is_cog`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cog.is_cog

    def validate_cog(self, *args, **kwargs):
        """Facade — delegates to :meth:`COG.validate_cog <pyramids.dataset.engines.COG.validate_cog>`."""
        warnings.warn(
            "`ds.validate_cog` is deprecated and will be removed in a future release; use "
            "`ds.cog.validate_cog`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cog.validate_cog(*args, **kwargs)

    def cog_info(self, *args, **kwargs):
        """Facade — delegates to :meth:`COG.info <pyramids.dataset.engines.COG.info>`."""
        warnings.warn(
            "`ds.cog_info` is deprecated and will be removed in a future release; use "
            "`ds.cog.info`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cog.info(*args, **kwargs)

    def to_cog_bytes(self, *args, **kwargs):
        """Facade — delegates to :meth:`COG.to_cog_bytes <pyramids.dataset.engines.COG.to_cog_bytes>`."""
        warnings.warn(
            "`ds.to_cog_bytes` is deprecated and will be removed in a future release; use "
            "`ds.cog.to_cog_bytes`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cog.to_cog_bytes(*args, **kwargs)

    def read_part(
        self, *args, **kwargs
    ) -> (
        np.typing.NDArray
        | tuple[np.typing.NDArray, tuple[float, float, float, float, float, float]]
    ):
        """Facade — delegates to :meth:`COG.read_part <pyramids.dataset.engines.COG.read_part>`.

        Typed with the engine's union return -- a bare array, or an
        `(array, geotransform)` tuple when `return_transform=True` -- so the
        public entry point stays type-safe instead of erasing to `Any` through
        the `*args, **kwargs` passthrough. The per-flag narrowing lives on
        `COG.read_part`; duplicating its `@overload` stubs here bought the facade
        nothing over this union and only tripped the duplication gate.
        """
        warnings.warn(
            "`ds.read_part` is deprecated and will be removed in a future release; use "
            "`ds.cog.read_part`.",
            DeprecationWarning,
            stacklevel=2,
        )
        # `*args`/`**kwargs` are `Any`, so the overloaded engine call resolves to
        # `Any`; cast back to the declared union to keep the facade type-safe.
        return cast(
            "np.typing.NDArray"
            " | tuple[np.typing.NDArray, tuple[float, float, float, float, float, float]]",
            self.cog.read_part(*args, **kwargs),
        )

    def preview(self, *args, **kwargs):
        """Facade — delegates to :meth:`COG.preview <pyramids.dataset.engines.COG.preview>`."""
        warnings.warn(
            "`ds.preview` is deprecated and will be removed in a future release; use "
            "`ds.cog.preview`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cog.preview(*args, **kwargs)

    def point(self, *args, **kwargs):
        """Facade — delegates to :meth:`COG.point <pyramids.dataset.engines.COG.point>`."""
        warnings.warn(
            "`ds.point` is deprecated and will be removed in a future release; use "
            "`ds.cog.point`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cog.point(*args, **kwargs)

    def read_tile(self, *args, **kwargs):
        """Facade — delegates to :meth:`COG.read_tile <pyramids.dataset.engines.COG.read_tile>`."""
        warnings.warn(
            "`ds.read_tile` is deprecated and will be removed in a future release; use "
            "`ds.cog.read_tile`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cog.read_tile(*args, **kwargs)

    def to_geodataframe(self, *args, **kwargs):
        """Facade — delegates to :meth:`Vectorize.to_geodataframe <pyramids.dataset.engines.Vectorize.to_geodataframe>`."""
        warnings.warn(
            "`ds.to_geodataframe` is deprecated and will be removed in a future release; use "
            "`ds.vector.to_geodataframe`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.vector.to_geodataframe(*args, **kwargs)

    def contour(self, *args, **kwargs):
        """Facade — delegates to :meth:`Vectorize.contour <pyramids.dataset.engines.Vectorize.contour>`."""
        warnings.warn(
            "`ds.contour` is deprecated and will be removed in a future release; use "
            "`ds.vector.contour`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.vector.contour(*args, **kwargs)

    def translate(self, *args, **kwargs):
        """Facade — delegates to :meth:`Vectorize.translate <pyramids.dataset.engines.Vectorize.translate>`."""
        warnings.warn(
            "`ds.translate` is deprecated and will be removed in a future release; use "
            "`ds.vector.translate`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.vector.translate(*args, **kwargs)

    def cluster(self, *args, **kwargs):
        """Facade — delegates to :meth:`Vectorize.cluster <pyramids.dataset.engines.Vectorize.cluster>`."""
        warnings.warn(
            "`ds.cluster` is deprecated and will be removed in a future release; use "
            "`ds.vector.cluster`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.vector.cluster(*args, **kwargs)

    def to_polygons(self, *args, **kwargs):
        """Facade — delegates to :meth:`Vectorize.to_polygons <pyramids.dataset.engines.Vectorize.to_polygons>`."""
        warnings.warn(
            "`ds.to_polygons` is deprecated and will be removed in a future release; use "
            "`ds.vector.to_polygons`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.vector.to_polygons(*args, **kwargs)

    def cluster2(self, *args, **kwargs):
        """Deprecated alias for :meth:`to_polygons` — delegates to
        :meth:`Vectorize.cluster2 <pyramids.dataset.engines.Vectorize.cluster2>`."""
        warnings.warn(
            "`ds.cluster2` is deprecated and will be removed in a future release; use "
            "`ds.vector.cluster2`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.vector.cluster2(*args, **kwargs)

    def stats(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.stats <pyramids.dataset.engines.Analysis.stats>`."""
        warnings.warn(
            "`ds.stats` is deprecated and will be removed in a future release; use "
            "`ds.analysis.stats`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.stats(*args, **kwargs)

    def domain_area(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.domain_area <pyramids.dataset.engines.Analysis.domain_area>`."""
        warnings.warn(
            "`ds.domain_area` is deprecated and will be removed in a future release; use "
            "`ds.analysis.domain_area`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.domain_area(*args, **kwargs)

    def count_domain_cells(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.count_domain_cells <pyramids.dataset.engines.Analysis.count_domain_cells>`."""
        warnings.warn(
            "`ds.count_domain_cells` is deprecated and will be removed in a future release; use "
            "`ds.analysis.count_domain_cells`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.count_domain_cells(*args, **kwargs)

    def data_extent(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.data_extent <pyramids.dataset.engines.Analysis.data_extent>`."""
        warnings.warn(
            "`ds.data_extent` is deprecated and will be removed in a future release; use "
            "`ds.analysis.data_extent`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.data_extent(*args, **kwargs)

    def apply(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.apply <pyramids.dataset.engines.Analysis.apply>`.

        For `inplace=True` the collaborator returns the bound dataset (its strong
        `self._ds`, which is this `self`), so the facade's
        `return self if result is None else result` hands back the same object and
        `result is ds` holds.
        """
        warnings.warn(
            "`ds.apply` is deprecated and will be removed in a future release; use "
            "`ds.analysis.apply`.",
            DeprecationWarning,
            stacklevel=2,
        )
        result = self.analysis.apply(*args, **kwargs)
        return self if result is None else result

    def combine(
        self,
        other: Dataset,
        func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        band: int | None = None,
        no_data_value: Any = _DERIVE_NO_DATA,
    ) -> Dataset:
        """Facade — delegates to :meth:`Analysis.combine <pyramids.dataset.engines.Analysis.combine>`.

        Spelled out rather than `*args, **kwargs` like its neighbours: `combine`
        has keyword-only options and a `no_data_value` default that is neither
        `None` nor a value, so a bare forwarding signature tells an IDE or mypy
        user nothing — and a typo like `no_data=` would reach the engine as an
        unexpected keyword instead of being caught here.

        Args:
            other: The second operand, on this dataset's grid.
            func: Binary callable applied to the operands' matching cells.
            band: Zero-based band to combine, or `None` for every band.
            no_data_value: Sentinel for the result, as documented on the engine
                method. Left unset it is derived from the computed values.

        Returns:
            Dataset: The combined raster, on this dataset's grid.
        """
        warnings.warn(
            "`ds.combine` is deprecated and will be removed in a future release; use "
            "`ds.analysis.combine`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.combine(
            other, func, band=band, no_data_value=no_data_value
        )

    def calc(self, expr: str, *others: Dataset, dtype: str | None = None) -> Dataset:
        """Facade — delegates to :meth:`Analysis.calc <pyramids.dataset.engines.Analysis.calc>`.

        Evaluate a string band-algebra expression (``self`` bound to ``A``, each of
        ``others`` to ``B``, ``C``, ...) and return the result as a new dataset on
        this one's grid/CRS. The Python counterpart of the ``pyramids raster calc`` CLI; see
        the engine method for the allowed grammar and alignment rules.

        Args:
            expr: The band-algebra expression, e.g. ``"(B - A) / (B + A)"`` for NDVI.
            *others: Additional rasters bound to ``B``, ``C``, ...; each on this grid.
            dtype: Optional NumPy dtype string to cast the result to.

        Returns:
            Dataset: A new dataset on this one's grid/CRS holding the evaluated array.

        Raises:
            ValueError: More than 26 inputs total, an unknown name, or a disallowed
                expression element.
            SyntaxError: ``expr`` is not a valid Python expression.
            AlignmentError: An operand does not share this dataset's grid.
        """
        warnings.warn(
            "`ds.calc` is deprecated and will be removed in a future release; use "
            "`ds.analysis.calc`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.calc(expr, *others, dtype=dtype)

    def fill_domain(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.fill_domain <pyramids.dataset.engines.Analysis.fill_domain>`.

        Writes `value` to the cells that already hold data (the domain) and leaves
        the gaps alone -- the opposite of :meth:`fillna`. For `inplace=True` the
        collaborator returns the bound dataset; see :meth:`apply` for the rationale.
        """
        warnings.warn(
            "`ds.fill_domain` is deprecated and will be removed in a future release; use "
            "`ds.analysis.fill_domain`.",
            DeprecationWarning,
            stacklevel=2,
        )
        result = self.analysis.fill_domain(*args, **kwargs)
        return self if result is None else result

    def normalize(self) -> np.ndarray:
        """Facade — delegates to :meth:`Analysis.normalize <pyramids.dataset.engines.Analysis.normalize>`.

        Linearly rescale the raster's values into the `0.0`-`1.0` range,
        excluding no-data. Each band's physical no-data cells are masked to
        `NaN` first, so they neither pollute the global min/max nor appear as
        data, and they stay `NaN` in the result. A multi-band raster is
        normalised against one global min/max across every band.

        Returns:
            numpy.ndarray: The raster's values rescaled to `0.0`-`1.0`, with
                no-data cells returned as `NaN`.
        """
        warnings.warn(
            "`ds.normalize` is deprecated and will be removed in a future release; use "
            "`ds.analysis.normalize`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.normalize()

    def fill(self, *args, **kwargs):
        """Deprecated alias for :meth:`fill_domain`."""
        warnings.warn(
            "`fill` is deprecated and will be removed in a future release; use "
            "`fill_domain` (it writes the data cells, not the gaps -- `fillna` writes the gaps).",
            DeprecationWarning,
            stacklevel=2,
        )
        # The engine returns the bound dataset for inplace=True; the facade's
        # pass-through hands it back so `ds.fill(v, inplace=True)` returns it.
        result = self.analysis.fill_domain(*args, **kwargs)
        return self if result is None else result

    def where(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.where <pyramids.dataset.engines.Analysis.where>`.

        Keeps the cells a condition selects and masks the rest — the inverse of
        :meth:`fill`, which writes to the cells that are data rather than deciding which
        ones stay data.
        """
        warnings.warn(
            "`ds.where` is deprecated and will be removed in a future release; use "
            "`ds.analysis.where`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.where(*args, **kwargs)

    def fillna(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.fillna <pyramids.dataset.engines.Analysis.fillna>`.

        Writes to the **gaps**, where :meth:`fill` writes to the cells that already hold
        data. One letter apart, opposite effects.
        """
        warnings.warn(
            "`ds.fillna` is deprecated and will be removed in a future release; use "
            "`ds.analysis.fillna`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.fillna(*args, **kwargs)

    def isnull(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.isnull <pyramids.dataset.engines.Analysis.isnull>`."""
        warnings.warn(
            "`ds.isnull` is deprecated and will be removed in a future release; use "
            "`ds.analysis.isnull`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.isnull(*args, **kwargs)

    def equals(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.equals <pyramids.dataset.engines.Analysis.equals>`.

        Value equality, which :meth:`same_grid` does not provide: that says two rasters
        *could* be combined, this says they agree.
        """
        warnings.warn(
            "`ds.equals` is deprecated and will be removed in a future release; use "
            "`ds.analysis.equals`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.equals(*args, **kwargs)

    def identical(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.identical <pyramids.dataset.engines.Analysis.identical>`.

        :meth:`equals` with the attributes read too.
        """
        warnings.warn(
            "`ds.identical` is deprecated and will be removed in a future release; use "
            "`ds.analysis.identical`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.identical(*args, **kwargs)

    def clip(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.clip <pyramids.dataset.engines.Analysis.clip>`."""
        warnings.warn(
            "`ds.clip` is deprecated and will be removed in a future release; use "
            "`ds.analysis.clip`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.clip(*args, **kwargs)

    def round(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.round <pyramids.dataset.engines.Analysis.round>`."""
        warnings.warn(
            "`ds.round` is deprecated and will be removed in a future release; use "
            "`ds.analysis.round`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.round(*args, **kwargs)

    def astype(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.astype <pyramids.dataset.engines.Analysis.astype>`."""
        warnings.warn(
            "`ds.astype` is deprecated and will be removed in a future release; use "
            "`ds.analysis.astype`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.astype(*args, **kwargs)

    def isin(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.isin <pyramids.dataset.engines.Analysis.isin>`."""
        warnings.warn(
            "`ds.isin` is deprecated and will be removed in a future release; use "
            "`ds.analysis.isin`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.isin(*args, **kwargs)

    def notnull(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.notnull <pyramids.dataset.engines.Analysis.notnull>`."""
        warnings.warn(
            "`ds.notnull` is deprecated and will be removed in a future release; use "
            "`ds.analysis.notnull`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.notnull(*args, **kwargs)

    def extract(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.extract <pyramids.dataset.engines.Analysis.extract>`."""
        warnings.warn(
            "`ds.extract` is deprecated and will be removed in a future release; use "
            "`ds.analysis.extract`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.extract(*args, **kwargs)

    def sample(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.sample <pyramids.dataset.engines.Analysis.sample>`."""
        warnings.warn(
            "`ds.sample` is deprecated and will be removed in a future release; use "
            "`ds.analysis.sample`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.sample(*args, **kwargs)

    def transect(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.transect <pyramids.dataset.engines.Analysis.transect>`."""
        warnings.warn(
            "`ds.transect` is deprecated and will be removed in a future release; use "
            "`ds.analysis.transect`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.transect(*args, **kwargs)

    def sieve(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.sieve <pyramids.dataset.engines.Analysis.sieve>`."""
        warnings.warn(
            "`ds.sieve` is deprecated and will be removed in a future release; use "
            "`ds.analysis.sieve`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.sieve(*args, **kwargs)

    def proximity(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.proximity <pyramids.dataset.engines.Analysis.proximity>`."""
        warnings.warn(
            "`ds.proximity` is deprecated and will be removed in a future release; use "
            "`ds.analysis.proximity`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.proximity(*args, **kwargs)

    def pan_sharpen(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.pan_sharpen <pyramids.dataset.engines.Analysis.pan_sharpen>`."""
        warnings.warn(
            "`ds.pan_sharpen` is deprecated and will be removed in a future release; use "
            "`ds.analysis.pan_sharpen`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.pan_sharpen(*args, **kwargs)

    def match_histogram(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.match_histogram <pyramids.dataset.engines.Analysis.match_histogram>`."""
        warnings.warn(
            "`ds.match_histogram` is deprecated and will be removed in a future release; use "
            "`ds.analysis.match_histogram`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.match_histogram(*args, **kwargs)

    def percentile_stretch(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.percentile_stretch <pyramids.dataset.engines.Analysis.percentile_stretch>`."""
        warnings.warn(
            "`ds.percentile_stretch` is deprecated and will be removed in a future release; use "
            "`ds.analysis.percentile_stretch`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.percentile_stretch(*args, **kwargs)

    def overlay(self, classes_map, band: int = 0, exclude_value=None):
        """Deprecated alias of :meth:`zonal_stats`.

        .. deprecated::
            Use ``ds.zonal_stats(classes_map, raw_values=True)`` and read its ``raw_values`` column. This alias
            still returns the old ``dict[class, list]`` and will be removed in 0.90.0.
        """
        warnings.warn(
            "`overlay` is deprecated and will be removed in 0.90.0; use "
            "`zonal_stats(classes_map, raw_values=True)` and read its `raw_values` column.",
            DeprecationWarning,
            stacklevel=2,
        )
        gdf = self.analysis.zonal_stats(
            classes_map,
            stats=("count",),
            band=band,
            exclude_value=exclude_value,
            raw_values=True,
        )
        return {
            key: list(vals)
            for key, vals in zip(gdf.index, gdf["raw_values"])
            if len(vals)
        }

    def get_mask(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.get_mask <pyramids.dataset.engines.Analysis.get_mask>`."""
        warnings.warn(
            "`ds.get_mask` is deprecated and will be removed in a future release; use "
            "`ds.analysis.get_mask`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.get_mask(*args, **kwargs)

    def mask_flags(self, *args, **kwargs):
        """Facade — :meth:`Analysis.mask_flags <pyramids.dataset.engines.Analysis.mask_flags>`."""
        warnings.warn(
            "`ds.mask_flags` is deprecated and will be removed in a future release; use "
            "`ds.analysis.mask_flags`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.mask_flags(*args, **kwargs)

    def read_masks(self, *args, **kwargs):
        """Facade — :meth:`Analysis.read_masks <pyramids.dataset.engines.Analysis.read_masks>`."""
        warnings.warn(
            "`ds.read_masks` is deprecated and will be removed in a future release; use "
            "`ds.analysis.read_masks`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.read_masks(*args, **kwargs)

    def create_mask_band(self, *args, **kwargs):
        """Facade — :meth:`Analysis.create_mask_band <pyramids.dataset.engines.Analysis.create_mask_band>`."""
        warnings.warn(
            "`ds.create_mask_band` is deprecated and will be removed in a future release; use "
            "`ds.analysis.create_mask_band`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.create_mask_band(*args, **kwargs)

    def footprint(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.footprint <pyramids.dataset.engines.Analysis.footprint>`."""
        warnings.warn(
            "`ds.footprint` is deprecated and will be removed in a future release; use "
            "`ds.analysis.footprint`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.footprint(*args, **kwargs)

    def get_histogram(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.get_histogram <pyramids.dataset.engines.Analysis.get_histogram>`."""
        warnings.warn(
            "`ds.get_histogram` is deprecated and will be removed in a future release; use "
            "`ds.analysis.get_histogram`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.get_histogram(*args, **kwargs)

    def plot_histogram(self, *args, **kwargs):
        """Facade — delegates to :meth:`Glyph.histogram <pyramids.dataset.engines.Glyph.histogram>`."""
        warnings.warn(
            "`ds.plot_histogram` is deprecated and will be removed in a future release; use "
            "`ds.glyph.histogram`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.glyph.histogram(*args, **kwargs)

    def to_image(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.to_image <pyramids.dataset.engines.Analysis.to_image>`."""
        warnings.warn(
            "`ds.to_image` is deprecated and will be removed in a future release; use "
            "`ds.analysis.to_image`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.to_image(*args, **kwargs)

    def plot_vector_field(self, *args, **kwargs):
        """Facade — delegates to :meth:`Glyph.vector_field <pyramids.dataset.engines.Glyph.vector_field>`."""
        warnings.warn(
            "`ds.plot_vector_field` is deprecated and will be removed in a future release; use "
            "`ds.glyph.vector_field`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.glyph.vector_field(*args, **kwargs)

    def _resolve_plot_band(
        self, band: int | None, rgb: list[int] | None
    ) -> tuple[int, list[int] | None]:
        """Resolve which band index (and effective ``rgb`` list) to render for :meth:`plot`.

        Applies the GeoTIFF / Sentinel-imagery band-resolution policy that used to live
        inside :meth:`Analysis.plot`. The rules, in order, are:

        1. If ``band`` is explicitly provided, it is returned as-is (and ``rgb`` passes
           through untouched).
        2. If the dataset has fewer than 3 bands, return ``(0, rgb)``.
        3. If the dataset has 3+ bands but **no** band is tagged as an RGB channel
           (``red``/``green``/``blue``), return ``(0, rgb)``. This is the D-1 fix:
           ``band_count >= 3`` alone is not a sufficient signal that the data is an RGB
           image — multi-band scalar cubes (e.g. time series stacked into one GeoTIFF)
           also have ``band_count >= 3`` and must not be misinterpreted as RGB. Only the
           three RGB-channel interpretations count; ``palette_index``, ``gray_index`` and
           the other single-channel tags are rendered as single bands, not RGB (see #910).
        4. Otherwise, treat the dataset as RGB imagery. If ``rgb`` was supplied, its
           first entry is the red band. If it was not supplied, resolve red/green/blue
           via :meth:`get_band_by_color`; fall back to ``[2, 1, 0]`` (the default
           Sentinel-2 band order) only when one or more colour channels can't be
           identified.

        Args:
            band: User-supplied band index, or ``None`` to trigger the heuristic.
            rgb: User-supplied ``[r, g, b]`` band index list, or ``None``.

        Returns:
            tuple[int, list[int] | None]: The resolved single-band index and the
                effective ``rgb`` list to forward to :meth:`Analysis.plot`. The ``rgb``
                element is ``None`` when no RGB rendering should happen.

        Examples:
            - Explicit ``band`` is always returned untouched (rule 1):

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> arr = np.random.rand(4, 8, 8).astype(np.float32)
              >>> ds = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.1, epsg=4326),
              ... )
              >>> ds._resolve_plot_band(band=2, rgb=None)
              (2, None)

              ```

            - Single-band raster falls back to band ``0`` (rule 2):

              ```python
              >>> single = np.random.rand(6, 6).astype(np.float32)
              >>> ds_1band = Dataset.from_array(
              ...     single,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.1, epsg=4326),
              ... )
              >>> ds_1band._resolve_plot_band(band=None, rgb=None)
              (0, None)

              ```

            - Multi-band dataset with no ``ColorInterpretation`` defaults to band ``0``
              (rule 3, the D-1 fix). ``Dataset.from_array`` produces a multi-band
              MEM raster whose bands all report ``undefined`` colour interpretation —
              asserted explicitly here so this doctest fails loudly if that ever changes:

              ```python
              >>> list(ds.bands.band_color.values())
              ['undefined', 'undefined', 'undefined', 'undefined']
              >>> ds._resolve_plot_band(band=None, rgb=None)
              (0, None)

              ```

            - Explicit ``rgb`` passes through alongside an explicit ``band``:

              ```python
              >>> ds._resolve_plot_band(band=1, rgb=[2, 1, 0])
              (1, [2, 1, 0])

              ```

            - A ``palette_index`` band is not an RGB channel, so it does not trigger
              the RGB branch — the raster resolves to the paletted band so its GDAL
              colour table renders (#913; band ``0`` here). A fresh dataset is built
              here so the example is independent of the tags set above:

              ```python
              >>> paletted = np.random.rand(3, 8, 8).astype(np.float32)
              >>> ds_pal = Dataset.from_array(
              ...     paletted,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.1, epsg=4326),
              ... )
              >>> ds_pal.bands.band_color = {0: 'palette_index'}
              >>> ds_pal._resolve_plot_band(band=None, rgb=None)
              (0, None)

              ```
        """
        if band is not None:
            # Coerce to a plain ``int`` here too (the RGB branch already
            # does) so the return type matches the ``tuple[int, ...]``
            # docstring even when the caller passed e.g. a ``numpy.int64``.
            resolved_band = int(band)
            resolved_rgb = rgb
        elif self.band_count < 3:
            resolved_band = 0
            resolved_rgb = rgb
        else:
            resolved_band, resolved_rgb = self._resolve_multiband_plot(rgb)
        return resolved_band, resolved_rgb

    def _resolve_multiband_plot(
        self, rgb: list[int] | None
    ) -> tuple[int, list[int] | None]:
        """Resolve ``(band, rgb)`` for a raster with ``band_count >= 3``.

        Only a true RGB channel (``red``/``green``/``blue``) marks the raster as
        RGB imagery; ``undefined``, ``palette_index``, ``gray_index`` and the
        other single-channel/paletted interpretations do not -- otherwise a
        multi-band raster carrying any of them is mis-resolved as a false-colour
        RGB composite (see #910). A non-RGB raster renders a single band:
        ``rgb[0]`` when an explicit ``rgb`` is supplied, else the first
        ``palette_index`` band so its GDAL colour table renders (#913), else
        band 0. The downstream ``exclude_value`` nodata mask keys off the same
        band the render uses.
        """
        band_colors = list(self.bands.band_color.values())
        has_rgb_interp = any(c in RGB_CHANNEL_INTERPS for c in band_colors)
        if not has_rgb_interp:
            resolved_rgb = rgb
            if rgb is not None:
                resolved_band = int(rgb[0])
            else:
                # Prefer a paletted band so its colour table renders (#913),
                # otherwise fall back to band 0.
                palette_bands = [
                    i for i, c in enumerate(band_colors) if c == "palette_index"
                ]
                resolved_band = palette_bands[0] if palette_bands else 0
        else:
            resolved_rgb = rgb if rgb is not None else self._infer_rgb_band_order()
            resolved_band = int(resolved_rgb[0])
        return resolved_band, resolved_rgb

    def _infer_rgb_band_order(self) -> list[int]:
        """Infer the ``[r, g, b]`` band-index order from the bands' colour tags.

        Resolves red/green/blue via :meth:`get_band_by_color`; falls back to the
        Sentinel-2 default ``[2, 1, 0]`` (emitting a :class:`DeprecationWarning`)
        when any channel cannot be identified from the tags.
        """
        candidate: list[int | None] = [
            self.bands.get_band_by_color("red"),
            self.bands.get_band_by_color("green"),
            self.bands.get_band_by_color("blue"),
        ]
        if None in candidate:
            warnings.warn(
                "The implicit Sentinel-2 RGB band order [2, 1, 0] used "
                "when colour-interpretation is absent is deprecated and "
                "will be removed: it is a remote-sensing sensor "
                "assumption, not a generic raster default. Pass an "
                "explicit rgb=[...] (e.g. via rgb_options) instead.",
                DeprecationWarning,
                stacklevel=5,
            )
            resolved_rgb = [2, 1, 0]
        else:
            # None NOT in candidate here, so every element is a
            # plain int -- mypy does not narrow list contents from
            # an `in` check.
            resolved_rgb = [int(v) for v in cast("list[int]", candidate)]
        return resolved_rgb

    # The override is deliberate: it narrows the base's open **kwargs to cleopatra's
    # typed PlotKwargs. The fig/ax pair itself matches the RasterBase contract.
    def animate(
        self,
        bands: list[int] | None = None,
        animation_axis_values: Any = None,
        exclude_value: Any | None = None,
        basemap: bool | str | dict[str, Any] | Basemap | None = None,
        interval: int = 200,
        fig: Figure | None = None,
        ax: Axes | None = None,
        *,
        backend: str = "matplotlib",
        **kwargs: Any,
    ) -> Any:
        """Animate the raster's bands as successive frames (issue #1380).

        Facade for :meth:`pyramids.dataset.engines.analysis.Analysis.animate`, which documents
        the arguments and the frame conventions.

        Args:
            bands: Which bands become frames, in order. ``None`` takes every band.
            animation_axis_values: Frame labels. ``None`` labels by band index.
            exclude_value: An extra value to mask, beside the band's no-data.
            basemap: Tile backdrop, as :meth:`plot` takes it.
            interval: Milliseconds between frames.
            fig: Existing figure to draw on.
            ax: Existing axes to draw on.
            backend: Renderer backend. ``"matplotlib"`` (default) animates through cleopatra;
                any other name routes to a ``pyramids.plot_backends`` plugin (in practice
                ``digitalearth``) with ``animate=True`` and returns that backend's own object.
                ``fig`` / ``ax`` do not apply off matplotlib. Requires the backend's package.
            **kwargs: Forwarded to cleopatra's animate path.

        Returns:
            cleopatra.glyphs.gridded.array_glyph.ArrayGlyph: The glyph, whose ``anim``
            attribute is the :class:`matplotlib.animation.FuncAnimation` — save with
            ``glyph.anim.save("out.gif")``. Note this differs from
            :meth:`MeshDataset.animate`, which returns the ``FuncAnimation`` itself: the two
            cleopatra glyph families return different objects and pyramids passes each through
            rather than wrapping one to look like the other. **Keep a reference to it** —
            matplotlib warns and stops an animation held only as a temporary.

        Raises:
            ValueError: Fewer than two frames, an out-of-range band, or a label count that
                does not match the frames.

        See Also:
            plot: One band, statically.
            NetCDFBase.animate: Along a cube's own dimension rather than bands.
        """
        if backend != "matplotlib":
            forwarded = forward_kwargs(
                bands=bands,
                animation_axis_values=animation_axis_values,
                exclude_value=exclude_value,
                basemap=basemap,
                # interval defaults to 200 ms; forward it only when the user changed it, so a
                # backend keeps its own default frame interval.
                interval=None if interval == 200 else interval,
            )
            return render_via_backend(
                self, backend, animate=True, **forwarded, **kwargs
            )
        return self.analysis.animate(
            bands=bands,
            animation_axis_values=animation_axis_values,
            exclude_value=exclude_value,
            basemap=basemap,
            interval=interval,
            fig=fig,
            ax=ax,
            **kwargs,
        )

    def plot(  # type: ignore[override]
        self,
        band: int | None = None,
        exclude_value: Any | None = None,
        overview: bool | None = False,
        overview_index: int | None = 0,
        basemap: bool | str | dict[str, Any] | Basemap | None = None,
        colorbar: bool | ColorBar | None = None,
        points: np.ndarray | PointOverlay | None = None,
        kind: str = "auto",
        title: str | None = None,
        color: ColorScaling | None = None,
        contour: Contour | None = None,
        cells: CellValues | None = None,
        data_style: DataStyle | None = None,
        rgb_options: dict | None = None,
        *,
        backend: str = "matplotlib",
        fig: Figure | None = None,
        ax: Axes | None = None,
        **kwargs: Unpack[PlotKwargs],
    ) -> ArrayGlyph:
        """Plot the values/overviews of a band.

        Facade for :meth:`Analysis.plot <pyramids.dataset.engines.Analysis.plot>`. Resolves
        the band index via :meth:`_resolve_plot_band` (GeoTIFF/Sentinel semantics) and then
        forwards the call to the generic rendering engine.

        When ``band`` is ``None`` and the dataset looks like an RGB image — i.e. it has
        at least 3 bands **and** at least one band is tagged as an RGB channel
        (``red``/``green``/``blue``) — the red band is auto-selected (either from
        ``rgb[0]`` or by resolving the colour tags). A ``palette_index``, ``gray_index``
        or other non-RGB interpretation does **not** count as RGB imagery. Otherwise the
        facade defaults to band ``0``. See :meth:`Analysis.plot` for the full kwargs
        surface.

        The four satellite-imagery options (``rgb``, ``surface_reflectance``, ``cutoff``,
        ``percentile``) are passed through the single ``rgb_options=`` dict.

        Args:
            band (int, optional):
                Band index to render. When ``None``, the index is resolved by
                :meth:`_resolve_plot_band`.
            exclude_value (Any, optional):
                Pixel value to mask out before plotting. Default is ``None``.
            overview (bool, optional):
                If ``True``, plot the overview pyramid level instead of the full-resolution
                array. Default is ``False``.
            overview_index (int, optional):
                Index of the overview level to plot when ``overview=True``. Default is ``0``.
            basemap (bool, str, or Basemap, optional):
                Reference layer, dispatched by type. ``True`` or a tile-provider string
                (e.g. ``"CartoDB.Positron"``) overlays a pyramids web-tile basemap. A
                ``pyramids.plot.Basemap(relief=..., features=...)``
                draws a shaded-relief / coastline layer instead. Passing a ``dict`` here is
                a deprecated alias for ``Basemap`` (emits a ``DeprecationWarning``). Default
                is ``None``. Requires the ``[viz]`` extra.
            colorbar (bool or ColorBar, optional):
                Colour-bar spec. A ``pyramids.plot.ColorBar(label=…, length=…,
                orientation=…, …)`` draws a configured bar. The loose ``cbar_*`` /
                ``ticks_spacing`` kwargs it replaces were removed — passing one now raises a
                :class:`ValueError` pointing here. ``False`` hides the bar, ``None`` uses
                cleopatra's default. Default is ``None``.
            points (np.ndarray or PointOverlay, optional):
                Point overlay. A 3-column array ``(value, row, col)`` draws unstyled
                points; pass a ``pyramids.plot.PointOverlay(points, color=…, size=…, …)``
                to style them. Default is ``None``.
            kind (str, optional):
                Renderer to use. ``"auto"`` (default) picks per data; otherwise one of
                ``"imshow"`` / ``"pcolormesh"`` / ``"contour"`` / ``"contourf"``.
            title (str, optional):
                Axes title. Default is ``None`` (cleopatra's default title).
            color (ColorScaling, optional):
                Colour-scale spec ``pyramids.plot.ColorScaling`` (linear / power / sym-log /
                boundary / midpoint norm), e.g. ``ColorScaling.power(gamma=0.7)`` or
                ``ColorScaling.boundary(bounds=[0, 0.5, 1])``. Default ``None``.
            contour (Contour, optional):
                Contour-line spec ``pyramids.plot.Contour(levels=…, labels=…, label_kw=…)``.
                Default ``None``.
            cells (CellValues, optional):
                Per-cell value annotation ``pyramids.plot.CellValues(show=…, size=…,
                background_threshold=…)``. Default ``None``.
            data_style (DataStyle, optional):
                Data-style / relief spec ``pyramids.plot.DataStyle(style=…, hillshade=…)``.
                Default ``None``.
            rgb_options (dict, optional):
                Grouped Sentinel-imagery options for a true-colour composite. Accepted
                keys: ``"rgb"`` (3- or 4-element band-index list ``[r, g, b(, a)]``, only
                honoured when the dataset has >= 3 bands and a colour interpretation),
                ``"surface_reflectance"`` (reflectance scale factor, e.g. ``10000`` for
                Sentinel-2), ``"cutoff"`` (per-band clip values), ``"percentile"``
                (percentile stretch). Default is ``None``.
            backend (str, optional):
                Renderer backend. ``"matplotlib"`` (default) draws through cleopatra and
                returns an ``ArrayGlyph``. Any other name (e.g. ``"interactive"`` / ``"3d"`` /
                ``"web"``) is routed to a registered ``pyramids.plot_backends`` plugin — in
                practice ``digitalearth`` — and returns that backend's own object. The params
                that only apply to the matplotlib read/render path (``overview`` /
                ``overview_index`` and the ``color`` / ``contour`` / ``cells`` / ``data_style`` /
                ``points`` / ``ColorBar`` render groups) then raise a :class:`ValueError` if set,
                and ``fig`` / ``ax`` do not apply. Requires the backend's package installed.
            fig (matplotlib.figure.Figure, optional):
                Draw into this figure instead of creating one. Pass it alongside ``ax``;
                supplying ``fig`` on its own currently raises inside cleopatra
                (serapeum-org/cleopatra#326). Default is ``None``. Matplotlib backend only.
            ax (matplotlib.axes.Axes, optional):
                Draw into these axes instead of creating them. This is what lets several
                rasters share one figure — a ``plt.subplots`` grid of side-by-side panels —
                while every panel keeps the georeferenced extent and nodata masking that
                ``plot`` applies. An axes already carries its figure, so ``ax`` on its own
                is sufficient. A shared colour range across panels is then applied through
                the returned glyph, whose colour bar tracks its mappable
                (``glyph.cbar.mappable is glyph.im``), e.g. ``glyph.im.set_clim(0, vmax)``.
                Default is ``None``.

                ```python
                >>> import matplotlib.pyplot as plt  # doctest: +SKIP
                >>> fig, axes = plt.subplots(1, 3)  # doctest: +SKIP
                >>> panels = [ds.plot(fig=fig, ax=a) for a in axes]  # doctest: +SKIP

                ```
            **kwargs:
                Additional keyword arguments forwarded verbatim to
                :meth:`Analysis.plot`. See that method for the full kwargs surface
                (figure size, color scale, color bar, basemap, etc.). Notably
                ``add_colorbar`` (``bool``, default ``True``) is a cleopatra
                pass-through: set ``add_colorbar=False`` to suppress the
                auto-generated colorbar (the returned glyph's ``cbar`` is then
                ``None``).

        Returns:
            ArrayGlyph: A cleopatra ``ArrayGlyph`` wrapping the rendered figure.
                Use it to drop down to raw matplotlib:

                - ``glyph.fig`` / ``glyph.ax`` — the :class:`matplotlib.figure.Figure`
                  and :class:`matplotlib.axes.Axes`.
                - ``glyph.im`` — the colour-mapped mappable (populated for every
                  ``kind=``: imshow/pcolormesh/contour/contourf). Use it to tweak
                  colour limits after the fact, e.g. ``glyph.im.set_clim(0, 100)``.
                - ``glyph.cbar`` — the auto-created :class:`matplotlib.colorbar.Colorbar`,
                  or ``None`` when ``add_colorbar=False`` (or for RGB renders).

                ```python
                >>> glyph = dataset.plot(band=0, kind="pcolormesh")  # doctest: +SKIP
                >>> glyph.im.set_clim(0, 100)  # doctest: +SKIP
                >>> _ = glyph.cbar.set_label("elevation [m]")  # doctest: +SKIP

                ```

        Examples:
            - Render the first band of a single-band MEM raster. Tagged ``+SKIP`` because
              the call requires the optional ``[viz]`` extra (cleopatra + matplotlib):

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> arr = np.random.rand(8, 8).astype(np.float32)
              >>> ds = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.1, epsg=4326),
              ... )
              >>> cleo = ds.plot()  # doctest: +SKIP
              >>> cleo.fig          # doctest: +SKIP
              <Figure size 800x800 with 2 Axes>

              ```

            - Override the resolved band index. The facade forwards ``band=1`` straight
              to the engine without consulting the heuristic:

              ```python
              >>> cleo = ds.plot(band=1)  # doctest: +SKIP

              ```

            - Render a multi-band raster as a true-colour composite via the
              recommended ``rgb_options=`` group:

              ```python
              >>> arr3 = np.random.rand(3, 8, 8).astype(np.float32)
              >>> rgb_ds = Dataset.from_array(
              ...     arr3,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.1, epsg=4326),
              ... )
              >>> cleo = rgb_ds.plot(  # doctest: +SKIP
              ...     rgb_options={"rgb": [0, 1, 2], "surface_reflectance": 255},
              ... )

              ```
        """
        if backend != "matplotlib":
            reject_mpl_only_params(
                backend,
                color=color,
                contour=contour,
                cells=cells,
                data_style=data_style,
                points=points,
                overview=overview or None,
                overview_index=overview_index or None,
                colorbar=colorbar if is_colorbar_spec(colorbar) else None,
            )
            forwarded = forward_kwargs(
                band=band,
                exclude_value=exclude_value,
                rgb_options=rgb_options,
                basemap=basemap,
                colorbar=None if is_colorbar_spec(colorbar) else colorbar,
                title=title,
                kind=None if kind == "auto" else kind,
            )
            return cast(
                "ArrayGlyph", render_via_backend(self, backend, **forwarded, **kwargs)
            )
        rgb, surface_reflectance, cutoff, percentile = self._unpack_rgb_options(
            rgb_options
        )
        resolved_band, resolved_rgb = self._resolve_plot_band(band, rgb)
        # Spread the explicitly-set cleopatra render groups as their own ``**`` (not merged
        # into the typed ``**kwargs``, whose PlotKwargs TypedDict has no group keys); the
        # unset ones are dropped so they do not override cleopatra's backend default for
        # that group.
        group_kwargs = nonnull_group_kwargs(
            color=color, contour=contour, cells=cells, data_style=data_style
        )
        return self.analysis.plot(
            band=resolved_band,
            exclude_value=exclude_value,
            rgb=resolved_rgb,
            surface_reflectance=surface_reflectance,
            cutoff=cutoff,
            overview=overview,
            overview_index=overview_index,
            percentile=percentile,
            basemap=basemap,
            colorbar=colorbar,
            points=points,
            kind=kind,
            title=title,
            fig=fig,
            ax=ax,
            **group_kwargs,
            **kwargs,
        )

    @staticmethod
    def _unpack_rgb_options(
        rgb_options: dict | None,
    ) -> tuple[list[int] | None, int | None, list | None, int | None]:
        """Unpack the ``rgb_options`` group into the four Sentinel-imagery values.

        Args:
            rgb_options: Grouped Sentinel-imagery options, or ``None``. Accepted keys:
                ``"rgb"``, ``"surface_reflectance"``, ``"cutoff"``, ``"percentile"``.

        Returns:
            tuple: ``(rgb, surface_reflectance, cutoff, percentile)`` — each the value from
                ``rgb_options`` or ``None`` when absent.

        Raises:
            ValueError: If ``rgb_options`` contains a key outside the accepted set.

        Examples:
            - Unpack the grouped form (``None`` yields an all-``None`` tuple):

                ```python
                >>> from pyramids.dataset import Dataset
                >>> Dataset._unpack_rgb_options(
                ...     {"rgb": [2, 1, 0], "surface_reflectance": 10000}
                ... )
                ([2, 1, 0], 10000, None, None)
                >>> Dataset._unpack_rgb_options(None)
                (None, None, None, None)

                ```

            - An unknown key raises :class:`ValueError`:

                ```python
                >>> Dataset._unpack_rgb_options(  # doctest: +IGNORE_EXCEPTION_DETAIL
                ...     {"unknown": 1}
                ... )
                Traceback (most recent call last):
                    ...
                ValueError: Unknown keys in `rgb_options`: ['unknown']...

                ```
        """
        accepted = ("rgb", "surface_reflectance", "cutoff", "percentile")
        opts = rgb_options or {}
        unknown = set(opts) - set(accepted)
        if unknown:
            raise ValueError(
                f"Unknown keys in `rgb_options`: {sorted(unknown)}. "
                f"Accepted: {sorted(accepted)}."
            )
        return (
            opts.get("rgb"),
            opts.get("surface_reflectance"),
            opts.get("cutoff"),
            opts.get("percentile"),
        )

    def _spend_packing(self) -> None:
        """Forget the packing once a compute has replaced the values with physical ones.

        Called after an in-place compute (`apply(inplace=True)`, `fill(inplace=True)`),
        once `_update_inplace` has swapped the computed raster in. That raster holds
        physical values and declares no packing on its bands, so for a plain `Dataset`
        there is nothing left to forget and this does nothing. `NetCDFBase` overrides it,
        because a variable also carries the recipe in Python -- which `_update_inplace`
        preserves -- and `_effective_packing` would otherwise apply it to the
        already-physical values on the next read.
        """

    def _effective_packing(self, band: int = 0) -> tuple[Any, Any]:
        """The `(scale, offset)` a read of `band` applies, as this class resolves it.

        The resolver every path that applies packing shares -- `read_array` and the reads
        built on it (`point`, `read_part`, `preview`, `get_tile`, the overview reads),
        `stats`, `get_histogram`, `plot_histogram`, the domain reads behind `apply` and
        `combine`, `stream_transform`, `map_blocks`, `zonal_stats`, the sentinel
        conversion in `_Analysis._physical_no_data`, and the writers that carry or spend
        the recipe (`to_zarr`, `DatasetCollection.to_netcdf`, `NetCDFBase.set_variable`) --
        so they cannot resolve it differently and report the same band in different
        units. For a plain raster the band's own `GetScale` / `GetOffset` are the whole
        story; `NetCDFBase` overrides this because a variable can also carry the pair in
        Python, and the two can disagree. The public `scale` / `offset` properties are
        not this: they report the band's slots, normalised.

        Args:
            band: Zero-based band index. Defaults to `0`.

        Returns:
            tuple: `(scale, offset)` as GDAL answers them. Either may be `None` for
                "unset" -- unlike the normalising `scale` / `offset` properties, which
                report `1.0` / `0` -- and both are `None` when no raster is open.

        Examples:
            - An unpacked band answers `None` for both slots, where `scale` says `1.0`:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.array([[100, 200]], dtype="int16"),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ... )
                >>> ds._effective_packing(0), ds.bands.scale
                ((None, None), [1.0])

                ```
            - A packed band answers the pair the default read applies:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.array([[100, 200]], dtype="int16"),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ... )
                >>> ds.bands.scale = [0.01]
                >>> ds.bands.offset = [1.5]
                >>> ds._effective_packing(0)
                (0.01, 1.5)
                >>> ds.io.read_array().tolist()
                [[2.5, 3.5]]

                ```
        """
        raster = self._raster
        if raster is None:
            return None, None
        gdal_band = raster.GetRasterBand(band + 1)
        return gdal_band.GetScale(), gdal_band.GetOffset()

    def crop(self, *args, **kwargs):
        """Facade — delegates to :meth:`Spatial.crop <pyramids.dataset.engines.Spatial.crop>`."""
        warnings.warn(
            "`ds.crop` is deprecated and will be removed in a future release; use "
            "`ds.spatial.crop`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.spatial.crop(*args, **kwargs)

    def to_crs(self, *args, **kwargs):
        """Facade — delegates to :meth:`Spatial.to_crs <pyramids.dataset.engines.Spatial.to_crs>`."""
        warnings.warn(
            "`ds.to_crs` is deprecated and will be removed in a future release; use "
            "`ds.spatial.to_crs`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.spatial.to_crs(*args, **kwargs)

    def set_gcps(self, *args, **kwargs):
        """Facade — delegates to :meth:`Georef.set_gcps <pyramids.dataset.engines.Georef.set_gcps>`."""
        warnings.warn(
            "`ds.set_gcps` is deprecated and will be removed in a future release; use "
            "`ds.georef.set_gcps`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.set_gcps(*args, **kwargs)

    def georeference(self, *args, **kwargs):
        """Facade — :meth:`Georef.georeference <pyramids.dataset.engines.Georef.georeference>`."""
        warnings.warn(
            "`ds.georeference` is deprecated and will be removed in a future release; use "
            "`ds.georef.georeference`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.georeference(*args, **kwargs)

    @property
    def gcps(self):
        """Facade — :attr:`Georef.gcps <pyramids.dataset.engines.Georef.gcps>`."""
        warnings.warn(
            "`ds.gcps` is deprecated and will be removed in a future release; use "
            "`ds.georef.gcps`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.gcps

    @property
    def gcp_count(self):
        """Facade — :attr:`Georef.gcp_count <pyramids.dataset.engines.Georef.gcp_count>`."""
        warnings.warn(
            "`ds.gcp_count` is deprecated and will be removed in a future release; use "
            "`ds.georef.gcp_count`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.gcp_count

    @property
    def gcp_projection(self):
        """Facade — :attr:`Georef.gcp_projection <pyramids.dataset.engines.Georef.gcp_projection>`."""
        warnings.warn(
            "`ds.gcp_projection` is deprecated and will be removed in a future release; use "
            "`ds.georef.gcp_projection`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.gcp_projection

    @property
    def has_gcps(self):
        """Facade — :attr:`Georef.has_gcps <pyramids.dataset.engines.Georef.has_gcps>`."""
        warnings.warn(
            "`ds.has_gcps` is deprecated and will be removed in a future release; use "
            "`ds.georef.has_gcps`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.has_gcps

    @property
    def rpcs(self):
        """Facade — :attr:`Georef.rpcs <pyramids.dataset.engines.Georef.rpcs>`."""
        warnings.warn(
            "`ds.rpcs` is deprecated and will be removed in a future release; use "
            "`ds.georef.rpcs`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.rpcs

    @property
    def has_rpcs(self):
        """Facade — :attr:`Georef.has_rpcs <pyramids.dataset.engines.Georef.has_rpcs>`."""
        warnings.warn(
            "`ds.has_rpcs` is deprecated and will be removed in a future release; use "
            "`ds.georef.has_rpcs`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.has_rpcs

    def set_rpcs(self, *args, **kwargs):
        """Facade — :meth:`Georef.set_rpcs <pyramids.dataset.engines.Georef.set_rpcs>`."""
        warnings.warn(
            "`ds.set_rpcs` is deprecated and will be removed in a future release; use "
            "`ds.georef.set_rpcs`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.set_rpcs(*args, **kwargs)

    def orthorectify(self, *args, **kwargs):
        """Facade — :meth:`Georef.orthorectify <pyramids.dataset.engines.Georef.orthorectify>`."""
        warnings.warn(
            "`ds.orthorectify` is deprecated and will be removed in a future release; use "
            "`ds.georef.orthorectify`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.orthorectify(*args, **kwargs)

    @property
    def geolocation(self):
        """Facade — :attr:`Georef.geolocation <pyramids.dataset.engines.Georef.geolocation>`."""
        warnings.warn(
            "`ds.geolocation` is deprecated and will be removed in a future release; use "
            "`ds.georef.geolocation`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.geolocation

    @property
    def has_geolocation(self):
        """Facade — :attr:`Georef.has_geolocation <pyramids.dataset.engines.Georef.has_geolocation>`."""
        warnings.warn(
            "`ds.has_geolocation` is deprecated and will be removed in a future release; use "
            "`ds.georef.has_geolocation`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.has_geolocation

    def geolocate(self, *args, **kwargs):
        """Facade — :meth:`Georef.geolocate <pyramids.dataset.engines.Georef.geolocate>`."""
        warnings.warn(
            "`ds.geolocate` is deprecated and will be removed in a future release; use "
            "`ds.georef.geolocate`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.georef.geolocate(*args, **kwargs)

    def _geolocation_source(self) -> Dataset:
        """The Dataset whose GDAL handle carries the ``GEOLOCATION`` domain.

        A base raster carries its geolocation arrays on its own handle, so the
        default is ``self``. ``NetCDFBase`` overrides this to reopen the classic GDAL
        handle, on which the domain is exposed (the multidimensional view drops it).
        """
        return self

    def warped_view(self, *args, **kwargs):
        """Facade — delegates to :meth:`Spatial.warped_view <pyramids.dataset.engines.Spatial.warped_view>`."""
        warnings.warn(
            "`ds.warped_view` is deprecated and will be removed in 0.90.0; use "
            "`ds.spatial.to_crs(crs, ..., multithread=True)` (warped_view is itself deprecated).",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.spatial._warped_view_impl(*args, **kwargs)

    def set_crs(self, *args, **kwargs):
        """Facade — delegates to :meth:`Spatial.set_crs <pyramids.dataset.engines.Spatial.set_crs>`."""
        warnings.warn(
            "`ds.set_crs` is deprecated and will be removed in a future release; use "
            "`ds.spatial.set_crs`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.spatial.set_crs(*args, **kwargs)

    def wrap_longitude(self, *args, **kwargs):
        """Facade — delegates to :meth:`Spatial.wrap_longitude <pyramids.dataset.engines.Spatial.wrap_longitude>`."""
        warnings.warn(
            "`ds.wrap_longitude` is deprecated and will be removed in a future release; use "
            "`ds.spatial.wrap_longitude`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.spatial.wrap_longitude(*args, **kwargs)

    def resample(self, *args, **kwargs):
        """Facade — delegates to :meth:`Spatial.resample <pyramids.dataset.engines.Spatial.resample>`."""
        warnings.warn(
            "`ds.resample` is deprecated and will be removed in a future release; use "
            "`ds.spatial.resample`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.spatial.resample(*args, **kwargs)

    def align(self, *args, **kwargs):
        """Facade — delegates to :meth:`Spatial.align <pyramids.dataset.engines.Spatial.align>`."""
        warnings.warn(
            "`ds.align` is deprecated and will be removed in a future release; use "
            "`ds.spatial.align`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.spatial.align(*args, **kwargs)

    def same_grid(self, other: Dataset, *, compare_crs: bool = True) -> bool:
        """Facade — delegates to :meth:`Spatial.same_grid <pyramids.dataset.engines.Spatial.same_grid>`.

        Spelled out for the same reason as :meth:`combine`, whose contract it
        states: the keyword-only `compare_crs` is invisible in a bare forwarding
        signature.

        Args:
            other: Dataset to compare against this one.
            compare_crs: Whether the CRSes must agree too. Default `True`.

        Returns:
            bool: `True` iff both rasters occupy the same pixel grid.
        """
        warnings.warn(
            "`ds.same_grid` is deprecated and will be removed in a future release; use "
            "`ds.spatial.same_grid`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.spatial.same_grid(other, compare_crs=compare_crs)

    def fill_gaps(self, *args, **kwargs):
        """Facade — delegates to :meth:`Spatial.fill_gaps <pyramids.dataset.engines.Spatial.fill_gaps>`."""
        warnings.warn(
            "`ds.fill_gaps` is deprecated and will be removed in a future release; use "
            "`ds.spatial.fill_gaps`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.spatial.fill_gaps(*args, **kwargs)

    def read_array(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.read_array <pyramids.dataset.engines.IO.read_array>`."""
        warnings.warn(
            "`ds.read_array` is deprecated and will be removed in a future release; use "
            "`ds.io.read_array`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.read_array(*args, **kwargs)

    @property
    def _copy_source(self) -> gdal.Dataset:
        """The backing raster, made window-readable first, for a `CreateCopy`.

        `CreateCopy` reads the source block by block, so it hits the same
        partial-window restriction every other eager read does: a NetCDFBase
        variable subset backed by a reversed multidimensional view raises
        `arrayStartIdx[...] + (count-1)*arrayStep >= <dim>` part-way through
        the copy. Reading through this property instead of `self._raster`
        materialises the view first, exactly as the windowed read paths do.

        Note that materialisation mutates this dataset in place -- that is what
        :meth:`_materialize_md_view` has always done -- so the caller's own
        raster is the materialised one afterwards.

        Returns:
            gdal.Dataset: The backing raster, safe to hand to `CreateCopy`.
        """
        self._materialize_md_view()
        return self._raster

    def _materialize_md_view(self) -> None:
        """Make the backing raster window-readable. No-op for an ordinary raster.

        Hook overridden by :class:`pyramids.netcdf.NetCDFBase`, whose variable subsets are backed by a
        GDAL multidimensional ``AsClassicDataset`` view that GDAL >= 3.13 cannot read with a partial
        window (it raises ``arrayStartIdx[...] >= <dim>``). The override replaces that view with a
        materialised in-memory raster. A plain :class:`Dataset` is already window-readable, so this
        does nothing.
        """
        return None

    def read_windows(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.read_windows <pyramids.dataset.engines.IO.read_windows>`."""
        warnings.warn(
            "`ds.read_windows` is deprecated and will be removed in a future release; use "
            "`ds.io.read_windows`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.read_windows(*args, **kwargs)

    def write_array(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.write_array <pyramids.dataset.engines.IO.write_array>`."""
        warnings.warn(
            "`ds.write_array` is deprecated and will be removed in a future release; use "
            "`ds.io.write_array`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.write_array(*args, **kwargs)

    def to_file(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.to_file <pyramids.dataset.engines.IO.to_file>`."""
        warnings.warn(
            "`ds.to_file` is deprecated and will be removed in a future release; use "
            "`ds.io.to_file`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.to_file(*args, **kwargs)

    def to_bytes(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.to_bytes <pyramids.dataset.engines.IO.to_bytes>`."""
        warnings.warn(
            "`ds.to_bytes` is deprecated and will be removed in a future release; use "
            "`ds.io.to_bytes`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.to_bytes(*args, **kwargs)

    def to_raster(self, *args, **kwargs):
        """Deprecated alias of :meth:`to_file` (use ``to_file``; emits a ``DeprecationWarning``)."""
        warnings.warn(
            "`to_raster` is deprecated and will be removed in a future release; use `to_file`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.to_file(*args, **kwargs)

    def get_block_arrangement(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.get_block_arrangement <pyramids.dataset.engines.IO.get_block_arrangement>`."""
        warnings.warn(
            "`ds.get_block_arrangement` is deprecated and will be removed in a future release; use "
            "`ds.io.get_block_arrangement`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.get_block_arrangement(*args, **kwargs)

    def get_tile(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.get_tile <pyramids.dataset.engines.IO.get_tile>`."""
        warnings.warn(
            "`ds.get_tile` is deprecated and will be removed in a future release; use "
            "`ds.io.get_tile`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.get_tile(*args, **kwargs)

    def map_blocks(self, *args, **kwargs):
        """Facade — delegates to :meth:`Analysis.map_blocks <pyramids.dataset.engines.Analysis.map_blocks>`."""
        warnings.warn(
            "`ds.map_blocks` is deprecated and will be removed in a future release; use "
            "`ds.analysis.map_blocks`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.map_blocks(*args, **kwargs)

    def to_xyz(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.to_xyz <pyramids.dataset.engines.IO.to_xyz>`."""
        warnings.warn(
            "`ds.to_xyz` is deprecated and will be removed in a future release; use "
            "`ds.io.to_xyz`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.to_xyz(*args, **kwargs)

    def to_terrain_rgb(self, *args, **kwargs):
        """Facade — delegates to
        :meth:`IO.to_terrain_rgb <pyramids.dataset.engines.IO.to_terrain_rgb>`."""
        warnings.warn(
            "`ds.to_terrain_rgb` is deprecated and will be removed in a future release; use "
            "`ds.io.to_terrain_rgb`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.to_terrain_rgb(*args, **kwargs)

    @property
    def overview_count(self):
        """Facade — delegates to :attr:`IO.overview_count <pyramids.dataset.engines.IO.overview_count>`."""
        warnings.warn(
            "`ds.overview_count` is deprecated and will be removed in a future release; use "
            "`ds.io.overview_count`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.overview_count

    def create_overviews(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.create_overviews <pyramids.dataset.engines.IO.create_overviews>`."""
        warnings.warn(
            "`ds.create_overviews` is deprecated and will be removed in a future release; use "
            "`ds.io.create_overviews`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.create_overviews(*args, **kwargs)

    def recreate_overviews(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.recreate_overviews <pyramids.dataset.engines.IO.recreate_overviews>`."""
        warnings.warn(
            "`ds.recreate_overviews` is deprecated and will be removed in a future release; use "
            "`ds.io.recreate_overviews`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.recreate_overviews(*args, **kwargs)

    def get_overview(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.get_overview <pyramids.dataset.engines.IO.get_overview>`."""
        warnings.warn(
            "`ds.get_overview` is deprecated and will be removed in a future release; use "
            "`ds.io.get_overview`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.get_overview(*args, **kwargs)

    def get_overview_dataset(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.get_overview_dataset <pyramids.dataset.engines.IO.get_overview_dataset>`."""
        warnings.warn(
            "`ds.get_overview_dataset` is deprecated and will be removed in a future release; use "
            "`ds.io.get_overview_dataset`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.get_overview_dataset(*args, **kwargs)

    def read_overview_array(self, *args, **kwargs):
        """Facade — delegates to :meth:`IO.read_overview_array <pyramids.dataset.engines.IO.read_overview_array>`."""
        warnings.warn(
            "`ds.read_overview_array` is deprecated and will be removed in a future release; use "
            "`ds.io.read_overview_array`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.read_overview_array(*args, **kwargs)

    def _read_block(self, *args, **kwargs):
        """Facade — concrete override of the abstract :meth:`RasterBase._read_block`."""
        return self.io._read_block(*args, **kwargs)

    def get_attribute_table(self, *args, **kwargs):
        """Facade — delegates to :meth:`Bands.get_attribute_table <pyramids.dataset.engines.Bands.get_attribute_table>`."""
        warnings.warn(
            "`ds.get_attribute_table` is deprecated and will be removed in a future release; use "
            "`ds.bands.get_attribute_table`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.get_attribute_table(*args, **kwargs)

    def set_attribute_table(self, *args, **kwargs):
        """Facade — delegates to :meth:`Bands.set_attribute_table <pyramids.dataset.engines.Bands.set_attribute_table>`."""
        warnings.warn(
            "`ds.set_attribute_table` is deprecated and will be removed in a future release; use "
            "`ds.bands.set_attribute_table`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.set_attribute_table(*args, **kwargs)

    def add_band(self, *args, **kwargs):
        """Facade — delegates to :meth:`Bands.add_band <pyramids.dataset.engines.Bands.add_band>`."""
        warnings.warn(
            "`ds.add_band` is deprecated and will be removed in a future release; use "
            "`ds.bands.add_band`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.add_band(*args, **kwargs)

    def get_band_by_color(self, *args, **kwargs):
        """Facade — delegates to :meth:`Bands.get_band_by_color <pyramids.dataset.engines.Bands.get_band_by_color>`."""
        warnings.warn(
            "`ds.get_band_by_color` is deprecated and will be removed in a future release; use "
            "`ds.bands.get_band_by_color`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.get_band_by_color(*args, **kwargs)

    def select_bands(self, *args, **kwargs):
        """Facade — delegates to :meth:`Bands.select <pyramids.dataset.engines.Bands.select>`."""
        warnings.warn(
            "`ds.select_bands` is deprecated and will be removed in a future release; use "
            "`ds.bands.select`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.select(*args, **kwargs)

    def checksum(self, band: int | None = None) -> list[int] | int:
        """Facade — delegates to :meth:`Bands.checksum <pyramids.dataset.engines.Bands.checksum>`.

        Typed with the engine's union return -- a list of per-band checksums, or a
        single checksum when `band` is given -- so the public entry point stays
        type-safe instead of erasing to `Any` through a `*args, **kwargs`
        passthrough. The per-arg narrowing lives on `Bands.checksum`; duplicating
        its `@overload` stubs here would only trip the duplication gate.
        """
        warnings.warn(
            "`ds.checksum` is deprecated and will be removed in a future release; use "
            "`ds.bands.checksum`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.checksum(band)

    def change_no_data_value(self, *args, **kwargs):
        """Facade — concrete override of the abstract :meth:`RasterBase.change_no_data_value`.

        For the `inplace=True` path the collaborator returns the bound dataset
        (this `self`); the facade passes it through, matching :meth:`apply` and
        :meth:`fill`.
        """
        warnings.warn(
            "`ds.change_no_data_value` is deprecated and will be removed in a future release; use "
            "`ds.bands.change_no_data_value`.",
            DeprecationWarning,
            stacklevel=2,
        )
        result = self.bands.change_no_data_value(*args, **kwargs)
        return self if result is None else result

    @property
    def band_color(self):
        """Facade — delegates to :attr:`Bands.band_color <pyramids.dataset.engines.Bands.band_color>`."""
        warnings.warn(
            "`ds.band_color` is deprecated and will be removed in a future release; use "
            "`ds.bands.band_color`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.band_color

    @band_color.setter
    def band_color(self, values):
        """Facade setter.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk (a bare
                `SetColorInterpretation` would otherwise silently spill a PAM sidecar).
        """
        warnings.warn(
            "`ds.band_color` is deprecated and will be removed in a future release; use "
            "`ds.bands.band_color`.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._require_writable("set band colors")
        self.bands.band_color = values

    def set_color_ramp(
        self,
        band: int = 1,
        *,
        start_value: int,
        end_value: int,
        start_color: str | None = None,
        end_color: str | None = None,
        colormap: str | None = None,
    ) -> None:
        """Facade — delegates to :meth:`Glyph.set_color_ramp <pyramids.dataset.engines.Glyph.set_color_ramp>`.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk (writing the palette
                would otherwise silently spill a PAM sidecar).
        """
        warnings.warn(
            "`ds.set_color_ramp` is deprecated and will be removed in a future release; use "
            "`ds.glyph.set_color_ramp`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.glyph.set_color_ramp(
            band,
            start_value=start_value,
            end_value=end_value,
            start_color=start_color,
            end_color=end_color,
            colormap=colormap,
        )

    @property
    def color_table(self):
        """Facade — delegates to :attr:`Bands.color_table <pyramids.dataset.engines.Bands.color_table>`."""
        warnings.warn(
            "`ds.color_table` is deprecated and will be removed in a future release; use "
            "`ds.bands.color_table`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.color_table

    @color_table.setter
    def color_table(self, df):
        """Facade setter.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk (a bare
                `SetColorTable` would otherwise silently spill a PAM sidecar).
        """
        warnings.warn(
            "`ds.color_table` is deprecated and will be removed in a future release; use "
            "`ds.bands.color_table`.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._require_writable("set the color table")
        self.bands.color_table = df

    def _check_no_data_value(self, *args, **kwargs):
        """Facade — concrete override of the abstract :meth:`RasterBase._check_no_data_value`."""
        return self.bands._check_no_data_value(*args, **kwargs)

    def _set_no_data_value(self, *args, **kwargs):
        """Facade — concrete override of the abstract :meth:`RasterBase._set_no_data_value`."""
        return self.bands._set_no_data_value(*args, **kwargs)

    def _calculate_bbox(self) -> list:
        """Concrete override of :meth:`RasterBase._calculate_bbox`.

        Direct on Dataset (not via the Bands collaborator) because the
        `bbox` / `bounds` properties are reachable before the
        collaborator is wired during `Dataset.__init__`.
        """
        # `transform.extent` projects and reduces all four corners, so it returns a
        # normalised [min_x, min_y, max_x, max_y] for a south-up (gt[5] > 0), east-left
        # (gt[1] < 0) or rotated grid alike -- the same derivation merge/cog_info use,
        # rather than a fourth hand-rolled copy that assumed a north-up, west-left grid
        # and inverted the box otherwise. Non-square cells are honoured (separate gt[1],
        # gt[5]). A no-op for the usual north-up, west-left grid.
        min_x, min_y, max_x, max_y = self.transform.extent(self.columns, self.rows)
        return [min_x, min_y, max_x, max_y]

    def _calculate_bounds(self):
        """Concrete override of :meth:`RasterBase._calculate_bounds`."""
        x_min, y_min, x_max, y_max = self._calculate_bbox()
        coords = [(x_min, y_max), (x_min, y_min), (x_max, y_min), (x_max, y_max)]
        poly = create_polygon(coords)
        gdf = gpd.GeoDataFrame(geometry=[poly])
        gdf.set_crs(crs_spec(self.epsg, self.crs), inplace=True)
        return gdf

    def _get_band_names(self) -> list[str]:
        """Concrete override of :meth:`RasterBase._get_band_names`.

        Defined directly on Dataset (not via the bands collaborator)
        because `Dataset.__init__` calls `self._get_band_names()`
        before the `Bands` collaborator is wired up. Mirrors
        :meth:`_Bands._get_band_names`.
        """
        names: list[str] = []
        for i in range(1, self.band_count + 1):
            band = self.raster.GetRasterBand(i)
            if band.GetDescription():
                names.append(band.GetDescription())
            else:
                band_name = f"Band_{band.GetBand()}"
                metadata = band.GetDataset().GetMetadata_Dict()
                if band_name in metadata and metadata[band_name]:
                    names.append(metadata[band_name])
                else:
                    names.append(band_name)
        return names

    def _get_crs(self) -> str:
        """Concrete override of :meth:`RasterBase._get_crs`.

        Defined directly on Dataset rather than as a facade because
        `RasterBase.__init__` calls `_get_epsg()` (which calls
        `_get_crs()`) before `Dataset.__init__` has a chance to wire
        up the Spatial collaborator. The Spatial collaborator's
        `_Spatial._get_crs` returns the projection as GDAL reports it; this
        override adds the CF inference on top, so the two bodies differ.
        """
        crs = str(self.raster.GetProjection())
        cached: str | None = getattr(self, "_cf_crs_cache", None)
        if not crs and cached is not None:
            # Memoised: the scan below walks the whole metadata dict, and `.crs`
            # is read on every spatial operation. Keyed to the current raster —
            # `_update_inplace` drops it.
            crs = cached
        elif not crs:
            crs = self._infer_cf_crs()
            self._cf_crs_cache = crs
        return crs

    def _infer_cf_crs(self) -> str:
        """WGS 84 WKT when CF metadata says this is a lat/lon grid, else ``""``.

        A CF NetCDFBase opened through the *classic* driver reports no projection but
        exposes its coordinate metadata as ``<var>#units`` / ``<var>#axis``.
        Degrees east/north on a coordinate there mean a geographic grid by CF
        convention, so read it as WGS 84 rather than as ungeoreferenced (ARC-26).
        Any other unprojected raster still reports no CRS.

        The multidim equivalent is :meth:`pyramids.netcdf.NetCDFBase._cf_geographic_crs`,
        which reads the same evidence off the GDAL group API instead of off
        flattened metadata keys.

        Returns:
            str: WGS 84 WKT when the evidence says geographic, otherwise ``""``.
        """
        metadata = self.raster.GetMetadata() or {}
        evidence_names, axis_names, vertical_names = self._classify_cf_variables(
            metadata
        )
        units = self._units_of(metadata, evidence_names, set())
        axis_units = self._paired_axis_units(metadata, axis_names, vertical_names)
        crs = cf_geographic_wkt(units, axis_units)
        # Last check, on the geometry rather than the metadata: a grid whose own
        # coordinates fall outside the lon/lat range is not lat/lon, no matter
        # which variable supplied the degrees.
        if crs and not within_lonlat_range(self._own_extent()):
            crs = ""
        return crs

    @staticmethod
    def _classify_cf_variables(
        metadata: dict,
    ) -> tuple[set[str], set[str], set[str]]:
        """Split CF variable names into evidence, veto and vertical sets.

        Three distinct roles, easy to conflate:

        * **Evidence** — variables whose degrees units may imply a geographic
          grid. Only plausible coordinates qualify: one that declares
          `axis: X|Y`, one named in a `coordinates` attribute (how CF identifies
          a curvilinear grid's 2-D lat/lon, which declare no `axis`), or one
          carrying a conventional coordinate name. A wind direction in
          `degrees_east` is a data variable and is not evidence.
        * **Veto** — variables whose projected units mean the grid is not
          lat/lon. The declared axes are *unioned* with the name list rather than
          replacing it: a file may declare `axis` on some variables (the
          near-universal `time#axis = "T"`) while leaving its projected x/y
          undeclared, and keying on the declarations alone then misses the veto
          entirely. Only `axis: X|Y` counts as a declared horizontal axis — a
          declared `T` is not one.
        * **Vertical** — declared `axis: Z`, plus the conventional names. A depth
          or height in metres says nothing about the horizontal frame, so it must
          never veto.

        Args:
            metadata: GDAL metadata dict, with flattened `<var>#attr` keys.

        Returns:
            tuple[set[str], set[str], set[str]]: `(evidence, veto, vertical)`
            variable names, lower-cased.
        """
        coordinate_refs: set[str] = set()
        declared_horizontal: set[str] = set()
        declared_vertical: set[str] = set()
        for key, value in metadata.items():
            if not isinstance(value, str):
                continue
            lowered = key.lower()
            if lowered.endswith("#coordinates"):
                coordinate_refs.update(name.lower() for name in value.split())
            elif lowered.endswith("#axis"):
                name = key.rsplit("#", 1)[0].rsplit("/", 1)[-1].lower()
                role = value.strip().upper()
                if role == "Z":
                    declared_vertical.add(name)
                elif role in ("X", "Y"):
                    declared_horizontal.add(name)
        evidence = declared_horizontal | coordinate_refs | _AXIS_VARIABLE_NAMES
        veto = declared_horizontal | _AXIS_VARIABLE_NAMES
        return evidence, veto, set(VERTICAL_AXIS_NAMES) | declared_vertical

    @staticmethod
    def _paired_axis_units(
        metadata: dict, include: set[str], exclude: set[str]
    ) -> set[str]:
        """Projected units, but only when both an X and a Y axis carry them.

        A real projected grid always has *both* horizontal axes in projected
        units. One variable named `x` in metres beside `lon` / `lat` in degrees
        is a data variable — a ROMS bathymetry, a sea-surface height — and must
        not strip a geographic grid's CRS; `east` **and** `north`, or `rlon`
        **and** `rlat`, is a grid and must. Requiring the pair is what lets the
        name-based veto stay strict without destroying the CRS of a file that
        merely contains a similarly-named data variable.

        Args:
            metadata: GDAL metadata dict, with flattened `<var>#attr` keys.
            include: Candidate axis names.
            exclude: Names to skip (the vertical set).

        Returns:
            set[str]: The projected units when an X/Y pair carries them,
            otherwise an empty set.
        """
        per_axis: dict[str, str] = {}
        for key, value in metadata.items():
            if not isinstance(value, str) or not key.lower().endswith("#units"):
                continue
            name = key.rsplit("#", 1)[0].rsplit("/", 1)[-1].lower()
            if name in include and name not in exclude:
                per_axis[name] = value.strip().lower()
        projected = {
            name: unit
            for name, unit in per_axis.items()
            if unit in PROJECTED_AXIS_UNITS
        }
        has_x = any(name in _X_AXIS_NAMES for name in projected)
        has_y = any(name in _Y_AXIS_NAMES for name in projected)
        return set(projected.values()) if has_x and has_y else set()

    @staticmethod
    def _units_of(metadata: dict, include: set[str], exclude: set[str]) -> set[str]:
        """Lower-cased ``#units`` values of the named variables.

        Args:
            metadata: GDAL metadata dict, with flattened ``<var>#attr`` keys.
            include: Variable names to collect units from.
            exclude: Variable names to skip even when they are in `include`.

        Returns:
            set[str]: The matching unit strings.
        """
        collected = set()
        for key, value in metadata.items():
            if not isinstance(value, str) or not key.lower().endswith("#units"):
                continue
            name = key.rsplit("#", 1)[0].rsplit("/", 1)[-1].lower()
            if name in include and name not in exclude:
                collected.add(value.strip().lower())
        return collected

    def _own_extent(self) -> tuple[float, float, float, float] | None:
        """Corner-to-corner extent in the raster's own coordinates, or ``None``.

        Read straight off the GDAL handle rather than through :attr:`bounds`,
        because this runs from :meth:`_get_crs` during ``RasterBase.__init__``,
        before the Spatial collaborator exists.

        Returns:
            ``(min_x, min_y, max_x, max_y)``, or ``None`` when the raster carries
            no real geotransform (GDAL's identity default) and its extent
            therefore says nothing.
        """
        result: tuple[float, float, float, float] | None = None
        try:
            geotransform = self.raster.GetGeoTransform()
            columns, rows = self.raster.RasterXSize, self.raster.RasterYSize
        except (RuntimeError, AttributeError):
            geotransform = None
        # GDAL hands back the identity transform for a raster that has none; its
        # "extent" is then pixel indices, which must not veto anything.
        if geotransform and tuple(geotransform) != (0.0, 1.0, 0.0, 0.0, 0.0, 1.0):
            # All four corners: with a rotated geotransform (non-zero gt[2] /
            # gt[4]) the two diagonal corners do not bound the other two, and
            # under a symmetric rotation they coincide -- collapsing the extent
            # to a point, which silently disables the range check.
            corners = [(0, 0), (columns, 0), (0, rows), (columns, rows)]
            xs = [
                geotransform[0] + col * geotransform[1] + row * geotransform[2]
                for col, row in corners
            ]
            ys = [
                geotransform[3] + col * geotransform[4] + row * geotransform[5]
                for col, row in corners
            ]
            result = (min(xs), min(ys), max(xs), max(ys))
        return result

    def _get_epsg(self) -> int | None:
        """Concrete override of :meth:`RasterBase._get_epsg`.

        Defined directly on Dataset for the same reason as
        :meth:`_get_crs`.

        Returns `None` for a raster with no CRS, honouring the documented
        `int | None` contract of :attr:`epsg` — a missing georeference must not
        be reported as WGS 84.
        """
        return epsg_of_crs(self._get_crs())

    def zonal_stats(
        self,
        zones: FeatureCollection | Dataset,
        *,
        stats: Sequence[str] = ("mean",),
        method: str = "rasterize",
        band: int = 0,
        exclude_value: float | None = None,
        raw_values: bool = False,
    ) -> GeoDataFrame:
        """Group this dataset's values by polygon or raster-category zones and reduce them per zone.

        Thin forwarder to :func:`pyramids.dataset.ops._zonal.zonal_stats`; see that function for the full
        contract. The zones come from **either** a polygon
        :class:`~pyramids.feature.FeatureCollection` **or** an aligned categorical raster
        :class:`~pyramids.dataset.Dataset` (each distinct pixel value is a zone). The statistics are in physical
        units (a CF-packed band is unpacked), and the band's no-data cells, found in its stored values, are left
        out. Returns a :class:`geopandas.GeoDataFrame` — one row per zone, carrying the zone geometry.

        Args:
            zones: A polygon :class:`~pyramids.feature.FeatureCollection` sharing this dataset's CRS, or a
                categorical raster :class:`~pyramids.dataset.Dataset` aligned with this one.
            stats: Sequence of stat names (`"mean"`, `"sum"`, `"min"`, `"max"`, `"std"`, `"var"`, `"count"`).
            method: `"rasterize"` is the only supported value today; an area-weighted `"fractional"` method is
                planned.
            band: Zero-based band index.
            exclude_value: A physical value to drop from the inputs before reducing, or `None`.
            raw_values: When `True`, add a `raw_values` object column holding each zone's extracted values as an
                `ndarray` (in-memory only; does not export to file formats). Off by default.

        Returns:
            geopandas.GeoDataFrame: One row per zone with the zone `geometry`, one column per stat, and
            optionally `raw_values`. Indexed by `fc.index` for polygon zones, or by the class value
            (`index.name="class"`) for raster zones.
        """
        warnings.warn(
            "`ds.zonal_stats` is deprecated and will be removed in a future release; use "
            "`ds.analysis.zonal_stats`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.analysis.zonal_stats(
            zones,
            stats=stats,
            method=method,
            band=band,
            exclude_value=exclude_value,
            raw_values=raw_values,
        )

    def to_zarr(
        self,
        store: str | Path,
        *,
        compute: bool = True,
        mode: str = "w",
        chunks: int | dict[str, int] | None = None,
        storage_options: dict | None = None,
        compressor: Any = "auto",
        overview_factors: list | None = None,
        overview_resampling: str = "average",
    ) -> None | Delayed:
        """Serialise this Dataset to a Zarr store (parallel writes per chunk).

        Thin forwarder to
        :func:`pyramids.dataset.ops._zarr.write_dataset_to_zarr`; see
        that function for the full argument contract. Zarr is the
        only raster output format where pyramids can write in true
        parallel — each dask chunk becomes an independent Zarr chunk
        file. Requires the `pyramids-lazy` backend, and a dataset backed
        by a file the chunk reader can reopen.

        The values written are the physical ones `read_array` returns, and
        pyramids' Zarr metadata has no `scale_factor` / `add_offset`, so a
        CF-packed source is written materialised: the store's `data` array
        holds `float64` values, its `dtype` attribute says so, and its no-data
        is the sentinel in physical units (`-9999` at `scale=0.5` is recorded
        as `-4999.5`). Read back, it declares no packing.

        Args:
            store: Target store (path / fsspec URL / zarr.Store).
            compute: `True` writes immediately; `False` returns a
                :class:`dask.delayed.Delayed`.
            mode: Zarr open mode, usually `"w"` or `"a"`.
            chunks: Chunk spec forwarded to :meth:`read_array`.
                `None` defaults to `"auto"` via the zarr helper.
            storage_options: fsspec options for cloud stores.
            compressor: Zarr codec(s) for the `data` array. `"auto"` (default)
                keeps zarr's default codec; pass a zarr-v3 codec or list of them
                (e.g. `zarr.codecs.BloscCodec(cname="zstd")`) to override, or
                `None` for an uncompressed array.
            overview_factors: Optional downsample factors (e.g. `[2, 4, 8]`) to
                also write decimated multiscale pyramid levels as `data_<factor>`
                arrays plus a `multiscales` attribute. Requires `compute=True`.
                Read a level back with `Dataset.from_zarr(store, level=factor)`.
            overview_resampling: GDAL resampling for the pyramid levels
                (`"average"` default, `"nearest"`, `"bilinear"`, ...).

        Returns:
            `None` when `compute=True`; a :class:`dask.delayed.Delayed` that
            performs the write when `compute=False`.

        Raises:
            OptionalPackageDoesNotExist: No lazy compute backend is installed. Zarr writing
                dispatches to pyramids-lazy; install it with `pip install pyramids-lazy`. This
                check runs first, so it precedes the argument checks below.
            OverviewTargetError: `overview_factors` was given and this dataset cannot
                hold overviews — a plain VRT whose description is not a path: an empty
                one, a blank one, or inline VRT XML. The levels are built through
                `create_overviews`, which refuses that shape, so the target is checked
                pre-flight and no store is written at all. The check runs *before* the
                `compute` one, so a call that is wrong in both ways reports this rather
                than the `ValueError` below — passing `compute=True` would still leave
                the dataset refused. Save it with `to_file(path)` and write the Zarr
                from the saved raster.
            ValueError: `overview_factors` was given with `compute=False`; the pyramid
                levels are written eagerly.

        Examples:
            - A packed raster is stored as its physical values, with the sentinel in the
              same units, and reads back declaring no packing:
                ```python
                >>> import os, tempfile
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> folder = tempfile.mkdtemp()
                >>> source = Dataset.from_array(
                ...     np.array([[100, -9999], [300, 400]], dtype="int16"),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ...     no_data_value=-9999,
                ...     path=os.path.join(folder, "packed.tif"),
                ... )
                >>> source.bands.scale = [0.5]
                >>> source.close()
                >>> packed = Dataset.read_file(os.path.join(folder, "packed.tif"))
                >>> packed.io.to_zarr(os.path.join(folder, "packed.zarr"))  # doctest: +SKIP
                >>> store = Dataset.from_zarr(os.path.join(folder, "packed.zarr"))  # doctest: +SKIP
                >>> store.io.read_array().tolist(), store.dtype, store.bands.scale  # doctest: +SKIP
                ([[50.0, -4999.5], [150.0, 200.0]], ['float64'], [1.0])
                >>> float(store.no_data_value[0])  # doctest: +SKIP
                -4999.5

                ```
        """
        warnings.warn(
            "`ds.to_zarr` is deprecated and will be removed in a future release; use "
            "`ds.io.to_zarr`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.to_zarr(
            store,
            compute=compute,
            mode=mode,
            chunks=chunks,
            storage_options=storage_options,
            compressor=compressor,
            overview_factors=overview_factors,
            overview_resampling=overview_resampling,
        )

    @classmethod
    def from_zarr(
        cls,
        store: str | Path,
        *,
        chunks: int | dict[str, int] | None = None,
        storage_options: dict | None = None,
        level: int = 1,
        data_name: str | None = None,
    ) -> Dataset:
        """Load a pyramids-written Zarr store into a new :class:`Dataset`.

        Thin forwarder to
        :func:`pyramids.dataset.ops._zarr.read_dataset_from_zarr`.

        Args:
            store: Input store (path / fsspec URL / zarr.Store).
            chunks: If non-None, the loaded Dataset is flagged as
                dask-backed so downstream `read_array` calls return
                lazy arrays.
            storage_options: fsspec options for cloud stores.
            level: Pyramid downsample factor to read (`1` = full resolution).
                Pass a factor written via `to_zarr(overview_factors=...)` to read
                that decimated overview level.
            data_name: Explicit name of the data array. ``None`` (default)
                auto-detects; pass an explicit name to read a specific variable
                from a foreign GeoZarr store whose auto-detect picks the wrong
                array.
        """
        # Dispatch to the lazy compute backend (pyramids-lazy); raises the branded
        # OptionalPackageDoesNotExist when no backend is installed.
        from pyramids.base._compute_backend import require_compute_backend

        return cast(
            "Dataset",
            require_compute_backend().read_dataset_from_zarr(
                store,
                chunks=chunks,
                storage_options=storage_options,
                level=level,
                data_name=data_name,
            ),
        )

    def __str__(self) -> str:
        """Human-readable multi-line summary, or a `<Dataset: closed>` sentinel.

        `repr()` / `str()` run in debuggers, logging, and pytest introspection, so a
        closed dataset returns a sentinel rather than raising (a raising `__repr__`
        would mask the surrounding error). Reads that must fail loudly use
        `_require_open` instead.
        """
        message = "<Dataset: closed>"
        if self._raster is not None:
            message = f"""
            Top Left Corner: {self.top_left_corner}
            Cell size: {self.cell_size}
            Dimension: {self.rows} * {self.columns}
            EPSG: {self.epsg}
            Number of Bands: {self.band_count}
            Band names: {self.band_names}
            Band colors: {self.bands.band_color}
            Band units: {self.bands.band_units}
            Scale: {self.bands.scale}
            Offset: {self.bands.offset}
            Mask: {self.no_data_value[0]}
            Data type: {self.dtype[0]}
            File: {self.file_name}
        """
        return message

    def __repr__(self) -> str:
        """GDAL info string, or a `<Dataset: closed>` sentinel on a closed dataset.

        The info string's ``Files:`` section lists every source a VRT
        references, and for a mosaic built by
        :func:`pyramids.stac.build_vrt_from_stac` with a bearer signer those
        paths carry the live token — so the text goes through
        :func:`~pyramids.base.remote.redact_credentials` first. ``repr`` is
        called far more often than deliberately: pytest prints it for every
        operand of a failing assertion, ``logging.error("%r", ds)`` is idiomatic,
        and a notebook auto-displays it.
        """
        info = "<Dataset: closed>"
        if self._raster is not None:
            info = redact_credentials(str(gdal.Info(self.raster)))
        return info

    # numpy would otherwise treat a Dataset as an opaque object and broadcast
    # over it, so `np.array([0.0]) + ds` came back as an object array of raster
    # copies instead of refusing. `None` tells numpy this type has no ufunc
    # protocol, so every such expression is a TypeError. The two sides word it
    # differently: `ds + np.array([1.0])` says "operand 'Dataset' does not
    # support ufuncs", while `np.array([1.0]) + ds` comes out of numpy's own
    # dispatch as "Concatenation operation is not implemented for NumPy
    # arrays" -- unhelpful, but an error rather than a silent wrong answer.
    __array_ufunc__ = None

    def _combine_layout_source(self, other: Any, band: int | None) -> Any:
        """Check two operands' band layouts before `_Analysis._combine` computes, and name the source.

        A hook: `_Analysis._combine` calls it on the left operand after the grid and band-count
        checks, and hands what it returns to `_label_combined`. A plain raster has no band
        dimensions, so it checks nothing and names no source; `NetCDFBase` overrides it.

        Args:
            other: The right operand, or `None` when `_Analysis._fold` combines this raster with
                itself.
            band: The single band being combined, or `None` for all of them.

        Returns:
            Any: `None` for a plain raster.
        """

    def _label_combined(self, result: Any, source: Any) -> None:
        """Label a combined result with its operands' band layout, after `_Analysis._combine`.

        A hook, paired with `_combine_layout_source`. A plain raster has no layout to carry;
        `NetCDFBase` overrides it.

        Args:
            result: The combined raster.
            source: What `_combine_layout_source` returned.
        """

    def _arithmetic(self, other: Any, op: Callable) -> Any:
        """Route a binary operator to :meth:`combine`, or decline the operand.

        Shared by the arithmetic operators and the comparisons — a comparison
        is just a `combine` whose `func` returns booleans, which GDAL has no
        band type for, so the result is stored as Byte: `1` where the test
        holds, `0` where it does not, `255` wherever either operand was
        no-data.

        A second raster or a real scalar is handled here; anything else yields
        `NotImplemented`, so Python raises its own `TypeError` naming both
        operand types.

        A scalar takes the **same** route as a raster operand — `combine`'s
        machinery, with the constant folded into the callable and this raster read
        once rather than twice (:meth:`_Analysis._fold`) — so `ds * 2` agrees with
        `ds * other` on band count, dtype and sentinel. It does *not* always
        agree with `ds.apply(lambda v: v * 2)`: :meth:`apply` transforms one
        band and keeps the source's sentinel, while :meth:`combine` spans every
        band and derives one (`NaN` for a floating result). The two are
        different tools and the operator can only match one of them; it matches
        the operator family, because `ds * 2` and `ds * other` are the same
        syntax and should not mean different things. Reach for :meth:`apply`
        when you want its single-band, sentinel-preserving contract.

        The scalar's own type is kept where NumPy can hold it, so `ds * 2` on an
        `int16` band stays `int16` rather than widening to `float64`; only an
        exotic `numbers.Real` such as a `fractions.Fraction` is narrowed, to
        `float` — see :func:`_numeric_scalar`. `ds + 0`, `ds * 1`, `ds - 0` and
        `ds ** 1` short-circuit to :meth:`copy`: the commutative two from either side
        of the operator, `ds - 0` and `ds ** 1` from the right only, since `0 - ds`
        negates and `1 ** ds` is all ones. A no-op therefore cannot widen the dtype or
        drop the band's declared sentinel.
        `ds / 1` is deliberately not one of them — true division widens an integer
        band to `float64` everywhere else, and absorbing it would make this the one
        division that does not. The short-circuit also runs before anything reads a
        band, so a NetCDFBase root container answers `c + 0` with a copy where `c * 2`
        raises its container guard — see :func:`_is_identity`.

        `bool` is declined deliberately: `True` is a `Real` equal to `1`, and
        `ds * True` silently succeeding reads as a caller's bug. So is a complex
        scalar — no band holds an imaginary part.

        A comparison — `<`, `<=`, `>`, `>=` — is the same journey with a
        callable that returns booleans. GDAL has no boolean band type, so the
        result is stored as Byte: `1` where the test holds, `0` where it does
        not, and `255` wherever either operand was no-data. The mask always
        declares `255`, whether or not anything was masked; it cannot collide
        with `0`/`1`, and it leaves a marker for a later crop or warp fringe.
        A cell holding `NaN` is compared rather than excluded unless `NaN` is
        that band's declared sentinel — `NaN >= x` is `False`, so it reads as
        `0` rather than as a gap; declare `no_data_value=np.nan` on the operand
        when NaN should mean "missing".

        `__eq__` and `__ne__` are deliberately *not* routed through here.
        Python gives every object a working identity-based equality, the
        codebase and its tests rely on it, and replacing it with something that
        returns a raster would break `in`, `dict`, `assert a == b` and hashing
        all at once. Ask for `a.combine(b, np.equal)` when you want that mask.

        Args:
            other: The right-hand operand — another raster, or a real,
                non-boolean scalar. Anything else is declined.
            op: The two-argument operator to apply cell by cell.

        Returns:
            Dataset | NotImplemented: The combined raster — a :meth:`copy` when
            `op` and `other` form an identity — or `NotImplemented` when `other`
            is neither a raster nor a real, non-boolean scalar, which makes
            Python raise its own `TypeError` naming both operand types.

        Raises:
            AlignmentError: `other` is a raster that does not share this one's
                grid and CRS. :meth:`combine` refuses rather than resampling;
                :meth:`align` is the explicit step.
            ValueError: `other` is a raster whose band count neither agrees with
                this one's nor broadcasts against it (a single band does), or the
                values `op` produced have a dtype GDAL has no band type for —
                both raised by :meth:`combine`.

        See Also:
            Analysis.combine: The engine method every non-identity operand goes
                through, and the source of the dtype and sentinel rules.
            Analysis.apply: The single-band, sentinel-preserving alternative for
                a one-raster transform.
        """
        result: Any = NotImplemented
        if isinstance(other, RasterBase):
            # `RasterBase`, matching `Analysis.combine`'s own guard: were the two
            # to differ, `ds - x` would decline an operand `ds.combine(x, ...)`
            # accepts. `cast` because `RasterBase` is the ABC the engine checks
            # while `combine` is typed for the concrete raster.
            result = self.analysis.combine(cast("Dataset", other), op)
        elif isinstance(other, Real) and not isinstance(other, bool):
            scalar = _numeric_scalar(other)
            if _is_identity(op, scalar):
                # `ds + 0` and `ds * 1` are no-ops, so they answer with the raster
                # unchanged -- the same short-circuit `__radd__` and `__rmul__` apply
                # from the left. It runs before anything touches a band, so a NetCDFBase
                # root container answers with a copy where `c * 2` raises its
                # container guard: `sum([container])` has always worked that way, and
                # absorbing from one side only is what this exists to prevent.
                # Without it the two spellings of one commutative
                # expression disagree: `combine` would widen `ds + 0.0` from `int16` to
                # `float64` where `0.0 + ds` is a byte-identical copy, and `ds + 0`
                # would *drop* the band's declared sentinel, because an integer result
                # that masked nothing declares none. A no-op must not strip the no-data
                # tag off a raster on its way to disk.
                result = self.copy()
            else:
                # The scalar is folded into the callable and `self` is passed as the
                # second operand, so the grid and band count match by construction and
                # every rule `combine` already enforces -- band span, dtype width,
                # sentinel derivation -- applies unchanged. The second array is ignored
                # on purpose; it is there to satisfy `combine`'s two-operand shape.
                result = self.analysis._fold(lambda values: op(values, scalar))
        return result

    def _reflected_arithmetic(self, other: Any, op: Callable) -> Any:
        """Route a *reflected* binary operator — the scalar is the left operand.

        `2 - ds` is not `ds - 2`, so subtraction and division need the operands in
        the order the caller wrote them. Addition and multiplication commute and
        reuse :meth:`_arithmetic` directly, which is how `0 + ds` and `1 * ds` reach
        the same identity short-circuit their left-hand spellings take.

        Nothing short-circuits *here*: the operators that land on this method have no
        left identity to absorb — `0 - ds` negates and `1 / ds` is a reciprocal — so
        every call computes. It does so through :meth:`_Analysis._fold`, one read of
        this raster with the scalar folded into the callable, which is what keeps
        `2 - ds` agreeing with `ds - 2` on band span, dtype and derived sentinel.

        Args:
            other: The left-hand operand, which reached here because its own
                operator declined this dataset.
            op: The two-argument operator to apply cell by cell.

        Returns:
            Dataset | NotImplemented: The computed raster, or `NotImplemented`
            when `other` is not a real, non-boolean scalar, which makes Python raise
            its own `TypeError` naming both operand types.

        Raises:
            ValueError: The values `op` produced have a dtype GDAL has no band type
                for, or an integer result masked something and no candidate sentinel
                is free to mark it — both raised by the machinery behind
                :meth:`combine`.

        See Also:
            Dataset._arithmetic: The left-hand form, and the identity short-circuit
                the commutative operators share with it.
            _Analysis._fold: The single-read path the computed result comes back
                through.
        """
        result: Any = NotImplemented
        if isinstance(other, Real) and not isinstance(other, bool):
            scalar = _numeric_scalar(other)
            result = self.analysis._fold(lambda values: op(scalar, values))
        return result

    def __add__(self, other: Any) -> Any:
        """Add another raster, or a real scalar, cell by cell.

        Routed through :meth:`_arithmetic`, so both operand kinds land in
        :meth:`combine` and agree on band span, dtype and derived sentinel.
        `ds + 0` is the one exception: it short-circuits to :meth:`copy`, which
        is why a no-op keeps the band's declared no-data value where a computed
        integer result that masked nothing declares none.

        Args:
            other: Another raster on this one's grid, or a real, non-boolean
                scalar.

        Returns:
            Dataset | NotImplemented: The summed raster, or `NotImplemented` for
            any other operand, which makes Python raise its own `TypeError`.

        Raises:
            AlignmentError: `other` is a raster on a different grid or CRS.

        Examples:
            - Add two aligned rasters, then a constant to one of them:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> rain = Dataset.from_array(np.full((3, 3), 30.0, "float32"), geo_ref=geo_ref)
              >>> melt = Dataset.from_array(np.full((3, 3), 22.0, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray((rain + melt).io.read_array()).mean())
              52.0

              ```
            - A constant keeps an integer band integer, and the computed result
              declares no sentinel because it masked nothing:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> counts = Dataset.from_array(np.full((3, 3), 10, "int16"), geo_ref=geo_ref)
              >>> (counts + 5).dtype
              ['int16']
              >>> int(np.asarray((counts + 5).io.read_array())[0, 0])
              15
              >>> (counts + 5).no_data_value
              (None,)

              ```
            - Adding zero is a no-op, so it hands back a copy that still carries
              the source's no-data value:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> counts = Dataset.from_array(np.full((3, 3), 10, "int16"), geo_ref=geo_ref)
              >>> (counts + 0).no_data_value == counts.no_data_value
              True

              ```
            - A non-numeric operand is declined, so Python reports the pair:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> Dataset.from_array(np.full((3, 3), 1.0, "float32"), geo_ref=geo_ref) + "2"
              Traceback (most recent call last):
                  ...
              TypeError: unsupported operand type(s) for +: 'Dataset' and 'str'

              ```

        See Also:
            Dataset._arithmetic: The shared router, with the full operand rules.
            Analysis.combine: The engine method that does the work.
        """
        return self._arithmetic(other, operator.add)

    def __sub__(self, other: Any) -> Any:
        """Subtract another raster, or a real scalar, cell by cell.

        Routed through :meth:`_arithmetic` into :meth:`combine`. Subtraction has
        no identity to short-circuit on this side, so every operand computes;
        `100 - ds` is the reflected spelling and lives in :meth:`__rsub__`.

        Args:
            other: Another raster on this one's grid, or a real, non-boolean
                scalar.

        Returns:
            Dataset | NotImplemented: The difference raster, or `NotImplemented`
            for any other operand.

        Raises:
            AlignmentError: `other` is a raster on a different grid or CRS.

        Examples:
            - Difference two aligned surfaces — a canopy height model:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> surface = Dataset.from_array(np.full((3, 3), 30.0, "float32"), geo_ref=geo_ref)
              >>> bare = Dataset.from_array(np.full((3, 3), 22.0, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray((surface - bare).io.read_array()).mean())
              8.0

              ```
            - Subtract a constant offset from every cell:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> gauge = Dataset.from_array(np.full((3, 3), 20.0, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray((gauge - 5).io.read_array()).mean())
              15.0

              ```

        See Also:
            Dataset.__rsub__: The reflected form, `scalar - ds`.
            Analysis.combine: The engine method that does the work.
        """
        return self._arithmetic(other, operator.sub)

    def __mul__(self, other: Any) -> Any:
        """Multiply by another raster, or by a real scalar, cell by cell.

        Routed through :meth:`_arithmetic` into :meth:`combine`. A scalar keeps
        its own NumPy type, so scaling an integer band by an integer stays in
        that band's dtype; `ds * 1` short-circuits to :meth:`copy`.

        Args:
            other: Another raster on this one's grid, or a real, non-boolean
                scalar.

        Returns:
            Dataset | NotImplemented: The product raster, or `NotImplemented`
            for any other operand.

        Raises:
            AlignmentError: `other` is a raster on a different grid or CRS.

        Examples:
            - Scale an integer band by a constant without widening its dtype:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> counts = Dataset.from_array(np.full((3, 3), 10, "int16"), geo_ref=geo_ref)
              >>> (counts * 2).dtype
              ['int16']
              >>> int(np.asarray((counts * 2).io.read_array())[0, 0])
              20

              ```
            - A scalar spans every band, unlike :meth:`apply`, which transforms one:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> stack = np.stack(
              ...     [np.full((3, 3), 1.0, "float32"), np.full((3, 3), 2.0, "float32")]
              ... )
              >>> scaled = Dataset.from_array(stack, geo_ref=geo_ref) * 3
              >>> scaled.shape
              (2, 3, 3)
              >>> [float(band.mean()) for band in np.asarray(scaled.io.read_array())]
              [3.0, 6.0]

              ```
            - Weight one raster by another, cell by cell:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> depth = Dataset.from_array(np.full((3, 3), 3.0, "float32"), geo_ref=geo_ref)
              >>> weight = Dataset.from_array(np.full((3, 3), 0.5, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray((depth * weight).io.read_array()).mean())
              1.5

              ```
            - A `bool` is declined on purpose, so `ds * True` does not quietly
              succeed:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> Dataset.from_array(np.full((3, 3), 1.0, "float32"), geo_ref=geo_ref) * True
              Traceback (most recent call last):
                  ...
              TypeError: unsupported operand type(s) for *: 'Dataset' and 'bool'

              ```

        See Also:
            Dataset._arithmetic: The shared router, with the full operand rules.
            Analysis.apply: The single-band, sentinel-preserving alternative.
        """
        return self._arithmetic(other, operator.mul)

    def __truediv__(self, other: Any) -> Any:
        """Divide by another raster, or by a real scalar, cell by cell.

        Routed through :meth:`_arithmetic` into :meth:`combine`. A true divide
        always produces a floating result, so the sentinel :meth:`combine`
        derives is `NaN`; a division by zero stores an infinity as a **value**
        rather than masking it, and numpy's own `RuntimeWarning` reaches the
        caller — only `0/0`, which is `NaN`, reads back as a gap.

        Args:
            other: Another raster on this one's grid, or a real, non-boolean
                scalar.

        Returns:
            Dataset | NotImplemented: The quotient raster, or `NotImplemented`
            for any other operand.

        Raises:
            AlignmentError: `other` is a raster on a different grid or CRS.

        Warns:
            RuntimeWarning: numpy's own `divide by zero` / `invalid value`
                warning, raised where a divisor cell holds zero. The infinity
                (or `NaN`) it produces is stored, so mask the zeros first if that
                is not what you want downstream.

        Examples:
            - Turn a count raster into a rate by dividing by a constant:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> counts = Dataset.from_array(np.full((3, 3), 3.0, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray((counts / 0.5).io.read_array()).mean())
              6.0

              ```
            - A band ratio between two aligned rasters, and the `NaN` sentinel a
              floating result declares:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> nir = Dataset.from_array(np.full((3, 3), 3.0, "float32"), geo_ref=geo_ref)
              >>> red = Dataset.from_array(np.full((3, 3), 0.5, "float32"), geo_ref=geo_ref)
              >>> ratio = nir / red
              >>> float(np.asarray(ratio.io.read_array()).mean())
              6.0
              >>> float(ratio.no_data_value[0])
              nan

              ```

        See Also:
            Dataset.__rtruediv__: The reflected form, `scalar / ds`.
            Analysis.combine: The engine method that derives the sentinel.
        """
        return self._arithmetic(other, operator.truediv)

    def __pow__(self, other: Any) -> Any:
        """Raise each cell to a power — another raster's, or a real scalar's.

        Routed through :meth:`_arithmetic` into :meth:`combine`, so it inherits the same
        operand rules, no-data domain, band-dimension labelling and dtype behaviour as
        `*` and `/`: `ds ** 2` on an `int16` band stays `int16`, and a scalar spans every
        band. A fractional power follows NumPy's own casting — `int16 ** 0.5` widens to
        `float64` — and where NumPy yields a non-finite cell (a negative base raised to a
        fractional power, or a zero raised to a negative power) that value is stored as-is
        and NumPy's `RuntimeWarning` reaches the caller. The one power NumPy refuses
        outright is a negative integer power of an integer band, which raises `ValueError`;
        cast the band to a floating dtype first. `** 1` is the exception to the widening
        rule: it is a no-op, absorbed to a `copy()` that keeps the source dtype and
        sentinel (like `* 1`), so `int16 ** 1.0` stays `int16` where `int16 ** 2.0`
        widens to `float64`.

        Args:
            other: Another raster on this one's grid, or a real, non-boolean scalar.

        Returns:
            Dataset | NotImplemented: The powered raster, or `NotImplemented` for any
            other operand.

        Raises:
            AlignmentError: `other` is a raster on a different grid or CRS.
            ValueError: numpy refuses a negative integer power of an integer band
                (`Integers to negative integer powers are not allowed`); cast the band to a
                floating dtype first.

        Warns:
            RuntimeWarning: numpy's own `invalid value` / `divide by zero` warning, raised
                where a power yields a non-finite cell — a negative base to a fractional
                power, or a zero to a negative power. The non-finite value is stored, not
                masked.

        Examples:
            - Square a band, the common use — its dtype is kept:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> ds = Dataset.from_array(np.full((3, 3), 3, "int16"), geo_ref=geo_ref)
              >>> squared = ds ** 2
              >>> int(np.asarray(squared.io.read_array())[0, 0]), squared.dtype
              (9, ['int16'])

              ```
            - A negative integer power of an integer band is refused by numpy; give it a
              floating band (or use a floating power) to get the reciprocal instead:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> Dataset.from_array(np.full((3, 3), 4, "int16"), geo_ref=geo_ref) ** -1
              Traceback (most recent call last):
                  ...
              ValueError: Integers to negative integer powers are not allowed.
              >>> recip = Dataset.from_array(np.full((3, 3), 4.0, "float32"), geo_ref=geo_ref) ** -1
              >>> float(np.asarray(recip.io.read_array())[0, 0])
              0.25

              ```

        See Also:
            Dataset.__rpow__: The reflected form, `scalar ** ds`.
            Dataset._arithmetic: The shared router, with the full operand rules.
        """
        return self._arithmetic(other, operator.pow)

    def __radd__(self, other: Any) -> Any:
        """Add from the right, so a list of rasters can be `sum()`-ed.

        `sum()` seeds its accumulator with the integer `0` and only then
        starts adding, so `0 + ds` has to succeed for a list of rasters to be
        summable at all. Zero is the additive identity, so the answer is this
        dataset's values — returned as a copy, not as `self`. Otherwise
        `sum([one])` would hand back the very raster it was given while
        `sum([a, b])` hands back a fresh one, and an in-place write to "the
        total" would reach into the input in the one-element case only. numpy
        makes the same choice: `sum([arr]) is arr` is `False`.

        Zero is absorbed from **either** side — `ds + 0` is the same copy — so
        the two spellings of one commutative expression cannot disagree. Every
        other real scalar computes through :meth:`combine`, so `1 + ds` is
        `ds + 1`. `False + ds` still raises (a bool is not a numeric seed) and
        so does `0j + ds` (no band holds an imaginary part).

        Two wrinkles worth knowing. `sum()` of a **single** raster never reaches
        :meth:`combine`, so it returns that raster's values and sentinel
        verbatim, while `sum()` of two or more goes through `combine` and takes
        `combine`'s derived sentinel (`NaN` for a floating result) — a fold over
        a glob can therefore report a different no-data value depending on how
        many files matched. And the one-element answer is a :meth:`copy`, so it
        carries whatever `copy` carries: the grid, CRS, band names and sentinel,
        but not derived products such as overviews. Pass `no_data_value=` to
        :meth:`combine <pyramids.dataset.engines.Analysis.combine>` and rebuild
        overviews explicitly when either matters.

        Args:
            other: The left-hand operand, which reached here because its own
                `__add__` declined this dataset.

        Returns:
            Dataset | NotImplemented: A copy of this dataset when `other` is
            zero, the computed raster for any other real scalar, else
            `NotImplemented` so Python raises its own `TypeError`.

        Examples:
            - Fold a list of aligned rasters into their total:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> rasters = [
              ...     Dataset.from_array(np.full((4, 4), value, "float32"), geo_ref=geo_ref)
              ...     for value in (1.0, 2.0, 3.0)
              ... ]
              >>> float(np.asarray(sum(rasters).io.read_array()).mean())
              6.0

              ```

            - A scalar on the left computes the same raster as one on the right,
              because addition commutes:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> ds = Dataset.from_array(np.full((3, 3), 4.0, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray((10 + ds).io.read_array()).mean())
              14.0

              ```

        See Also:
            Dataset.__add__: The same router from the other side.
            Analysis.combine: The engine method every non-zero seed goes through.
        """
        # Addition commutes, so this is `ds + other` outright. `_arithmetic` owns both
        # halves of what used to be duplicated here: the `Real`-and-not-`bool` guard
        # that turns away `False` and `0j`, and the zero short-circuit to `copy()` --
        # which it applies from either side, so the two spellings cannot disagree.
        return self._arithmetic(other, operator.add)

    def __rmul__(self, other: Any) -> Any:
        """Multiply from the right, so `math.prod()` folds a list of rasters.

        The multiplicative twin of :meth:`__radd__`: `math.prod` seeds its
        accumulator with the integer `1`, so `1 * ds` has to succeed for a list
        of rasters to be multipliable at all. One is the multiplicative
        identity, so the answer is this dataset's values, as a copy — for the
        aliasing reason :meth:`__radd__` gives.

        Args:
            other: The left-hand operand, which reached here because its own
                `__mul__` declined this dataset.

        Returns:
            Dataset | NotImplemented: A copy of this dataset when `other` is a
            real numeric one, the computed raster for any other real scalar,
            else `NotImplemented`.

        Examples:
            - Fold a list of aligned rasters into their product:

              ```python
              >>> import math
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> rasters = [
              ...     Dataset.from_array(np.full((3, 3), value, "float32"), geo_ref=geo_ref)
              ...     for value in (2.0, 3.0)
              ... ]
              >>> float(np.asarray(math.prod(rasters).io.read_array()).mean())
              6.0

              ```
            - Multiplying by one is a no-op, so it hands back a copy that still
              carries the source's no-data value:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> counts = Dataset.from_array(np.full((3, 3), 10, "int16"), geo_ref=geo_ref)
              >>> (1 * counts).no_data_value == counts.no_data_value
              True

              ```

        See Also:
            Dataset.__radd__: The additive twin, and the aliasing reason both
                return a copy rather than `self`.
        """
        # `ds * other`, for the reason `__radd__` gives: multiplication commutes and
        # `_arithmetic` already short-circuits the multiplicative identity to `copy()`.
        return self._arithmetic(other, operator.mul)

    def __rsub__(self, other: Any) -> Any:
        """Subtract this raster from a scalar — `100 - ds`, not `ds - 100`.

        Subtraction does not commute, so this cannot defer to :meth:`__sub__`; the
        operands keep the order the caller wrote them in.

        Args:
            other: The left-hand operand, which reached here because its own
                `__sub__` declined this dataset.

        Returns:
            Dataset | NotImplemented: The computed raster, or `NotImplemented` when
            `other` is not a real, non-boolean scalar.

        Examples:
            - Invert a normalised band, the common use for a reflected subtraction:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> ds = Dataset.from_array(np.full((3, 3), 0.25, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray((1 - ds).io.read_array()).mean())
              0.75

              ```
        """
        return self._reflected_arithmetic(other, operator.sub)

    def __rtruediv__(self, other: Any) -> Any:
        """Divide a scalar by this raster — `1000 / ds`, not `ds / 1000`.

        Division does not commute, so this cannot defer to :meth:`__truediv__`.

        A cell holding zero divides to an infinity, and that infinity is **stored as a
        value**, not masked: :meth:`combine` derives `NaN` as the result's sentinel but
        has no non-finite handling, so only a `0/0` — which is `NaN` — reads as a gap.
        numpy's own `RuntimeWarning: divide by zero` reaches the caller. Mask the zeros
        first, or post-process with :meth:`apply`, if an infinity is not what you want
        downstream.

        Args:
            other: The left-hand operand, which reached here because its own
                `__truediv__` declined this dataset.

        Returns:
            Dataset | NotImplemented: The computed raster, or `NotImplemented` when
            `other` is not a real, non-boolean scalar.

        Warns:
            RuntimeWarning: numpy's own `divide by zero` / `invalid value`
                warning, raised where a cell of this raster holds zero.

        Examples:
            - Turn a rate into its reciprocal:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> ds = Dataset.from_array(np.full((3, 3), 4.0, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray((1 / ds).io.read_array()).mean())
              0.25

              ```
        """
        return self._reflected_arithmetic(other, operator.truediv)

    def __rpow__(self, other: Any) -> Any:
        """Raise a scalar to this raster's cells — `2 ** ds`, not `ds ** 2`.

        Exponentiation does not commute, so this cannot defer to :meth:`__pow__`; the
        operands keep the order the caller wrote them in, computed through
        :meth:`_Analysis._fold` (one read of this raster). `2 ** ds` takes whatever dtype
        NumPy makes of the base and the cells, exactly as `ds ** other` does.

        Args:
            other: The left-hand operand, which reached here because its own `__pow__`
                declined this dataset.

        Returns:
            Dataset | NotImplemented: The computed raster, or `NotImplemented` when
            `other` is not a real, non-boolean scalar.

        Raises:
            ValueError: The base is an integer and this raster is an integer band
                holding a negative cell — `2 ** int16(-3)` — which numpy forbids, as
                `ds ** other` does.

        Warns:
            RuntimeWarning: numpy's own warning where the result is non-finite — a
                negative base to a fractional cell gives `nan` (`(-2.0) ** ds`), stored
                as-is, exactly as on `__pow__`.

        Examples:
            - Two raised to an exponent field:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> ds = Dataset.from_array(np.full((3, 3), 3.0, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray((2 ** ds).io.read_array())[0, 0])
              8.0

              ```
        """
        return self._reflected_arithmetic(other, operator.pow)

    def __neg__(self) -> Any:
        """Negate every cell, `-ds`, keeping gaps and band dimensions.

        A one-operand transform run through :meth:`_Analysis._fold`, so it inherits the
        same no-data domain, band-dimension labelling and dtype behaviour as the binary
        operators: a masked cell stays masked, every band is negated, and a signed band
        keeps its dtype.

        On an **unsigned** band `-ds` wraps modulo the dtype range — `-uint8(3)` is
        `253`, not `-3` — matching numpy and `0 - ds` (its arithmetic equal, folded the
        same way), and unlike `ds * -1`, whose scalar path rejects `-1` as out of range
        for the band. Negate a signed or float band if a true sign flip is wanted.

        Returns:
            Dataset: The negated raster, on this one's grid.

        Examples:
            - Flip the sign of a band:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> ds = Dataset.from_array(np.full((3, 3), 2.5, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray((-ds).io.read_array())[0, 0])
              -2.5

              ```

        See Also:
            Dataset.__abs__: The magnitude, the other unary transform.
            _Analysis._fold: The single-read path the result comes back through.
        """
        return self.analysis._fold(operator.neg)

    def __abs__(self) -> Any:
        """Take the magnitude of every cell, `abs(ds)`, keeping gaps and band dimensions.

        A one-operand transform run through :meth:`_Analysis._fold`, so it inherits the
        same no-data domain, band-dimension labelling and dtype behaviour as the binary
        operators: a masked cell stays masked and every band is folded.

        Two numpy-native edges to know: on an unsigned band `abs(ds)` is a no-op (every
        value is already non-negative), and the magnitude of a signed dtype's minimum
        overflows and stays negative — `abs(int16(-32768))` is `-32768`, since `32768`
        does not fit `int16`. Cast to a wider or float band first if that matters.

        Returns:
            Dataset: The magnitude raster, on this one's grid.

        Examples:
            - The magnitude of a signed band:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> ds = Dataset.from_array(np.full((3, 3), -4.0, "float32"), geo_ref=geo_ref)
              >>> float(np.asarray(abs(ds).io.read_array())[0, 0])
              4.0

              ```

        See Also:
            Dataset.__neg__: The sign flip, the other unary transform.
            _Analysis._fold: The single-read path the result comes back through.
        """
        return self.analysis._fold(operator.abs)

    def __lt__(self, other: Any) -> Any:
        """Cell-by-cell `<` against another raster or a real scalar — see :meth:`_arithmetic`."""
        return self._arithmetic(other, operator.lt)

    def __le__(self, other: Any) -> Any:
        """Cell-by-cell `<=` against another raster or a real scalar — see :meth:`_arithmetic`."""
        return self._arithmetic(other, operator.le)

    def __gt__(self, other: Any) -> Any:
        """Cell-by-cell `>` against another raster or a real scalar — see :meth:`_arithmetic`."""
        return self._arithmetic(other, operator.gt)

    def __ge__(self, other: Any) -> Any:
        """Cell-by-cell `>=` against another raster or a real scalar, as a Byte mask.

        See :meth:`_arithmetic` for the mask's dtype, sentinel and NaN rules.

        Examples:
            - Where does the surface stand at least as high as the bare earth:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> surface = Dataset.from_array(np.full((3, 3), 30.0, "float32"), geo_ref=geo_ref)
              >>> bare = Dataset.from_array(np.full((3, 3), 22.0, "float32"), geo_ref=geo_ref)
              >>> mask = surface >= bare
              >>> np.asarray(mask.io.read_array()).dtype.name, int(mask.no_data_value[0])
              ('uint8', 255)
              >>> bool((np.asarray(mask.io.read_array()) == 1).all())
              True

              ```
        """
        return self._arithmetic(other, operator.ge)

    def __bool__(self) -> bool:
        """Refuse to collapse a raster into a single true/false.

        `if surface >= bare:` reads like a question, but a comparison between
        two rasters is a *raster* — one answer per cell — so there is no honest
        single truth value to give back. `sorted`, `min`, `max` and `bisect`
        compare and then reduce the same way, and before the comparison
        operators existed they raised `TypeError` on a list of rasters. Letting
        them quietly return the wrong element instead would be strictly worse
        than raising.

        The refusal is class-wide rather than scoped to comparison results,
        which is the choice numpy, pandas and xarray all make. A scoped version
        was tried: mark the raster a comparison produced and refuse only that.
        It fails in both directions — the mark is lost by `copy`, `crop`,
        `to_crs`, `align`, `resample`, a `to_file`/`read_file` round trip and
        pickling, so the hazard returns after one operation; and it survives
        `apply(inplace=True)` and `write_array`, so a raster holding ordinary
        measurements starts refusing. A property that cannot be carried
        correctly is not worth carrying.

        Use `ds is not None` for a presence check, and reduce a comparison
        explicitly — `bool(np.asarray((a >= b).read_array()).all())` — for a
        yes/no.

        Returns:
            bool: Never returns; the annotation is what `__bool__` must declare.

        Raises:
            ValueError: Always.

        Examples:
            - A comparison has to be reduced before it can be a condition:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> a = Dataset.from_array(np.ones((3, 3), "float32"), geo_ref=geo_ref)
              >>> b = Dataset.from_array(np.zeros((3, 3), "float32"), geo_ref=geo_ref)
              >>> bool(a >= b)
              Traceback (most recent call last):
                  ...
              ValueError: the truth value of a Dataset is ambiguous ...
              >>> bool(np.asarray((a >= b).io.read_array()).all())
              True

              ```
        """
        raise ValueError(
            "the truth value of a Dataset is ambiguous — a raster holds one "
            "value per cell, and a comparison between two rasters is itself a "
            "raster. Reduce it, e.g. "
            "`bool(np.asarray((a >= b).read_array()).all())`; use "
            "`ds is not None` for a presence check. This is also why `sorted`, "
            "`min` and `max` refuse a list of rasters"
        )

    @property
    def access(self) -> str:
        """
        Access mode.

        Returns:
            str:
                The access mode of the dataset (read_only/write).
        """
        return str(super().access)

    @property
    def raster(self) -> gdal.Dataset:
        """Base GDAL Dataset (read-only)."""
        return super().raster

    @property
    def rows(self) -> int:
        """Number of rows in the raster array."""
        return int(self._rows)

    @property
    def columns(self) -> int:
        """Number of columns in the raster array."""
        return int(self._columns)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape (bands, rows, columns)."""
        return self.band_count, self.rows, self.columns

    @property
    def epsg(self) -> int | None:
        """EPSG number, or ``None``.

        ``None`` means either the raster has **no CRS at all** — pyramids does
        not assume WGS 84 for an unprojected grid (ARC-26) — or its CRS carries
        no EPSG authority code (a geostationary fixed-grid projection, say).
        Read :attr:`crs` to tell the two apart: it is empty in the first case and
        a WKT string in the second.
        """
        return self._epsg

    @epsg.setter
    def epsg(self, value: int):
        """EPSG number.

        Raises:
            ReadOnlyError: The dataset is opened read-only.
        """
        self._require_writable("set the EPSG code")
        sr = sr_from_epsg(value)
        self.raster.SetProjection(sr.ExportToWkt())
        self._update_inplace(self._raster)

    @property
    def crs(self) -> str:
        """Coordinate reference system.

        Returns:
            str:
                the coordinate reference system of the dataset.

        See Also:
            Dataset.set_crs : Set the Coordinate Reference System (CRS).
            Dataset.to_crs : Reproject the dataset to any projection.
            Dataset.epsg : epsg number of the dataset coordinate reference system.
        """
        return self._get_crs()

    @crs.setter
    def crs(self, value: str):
        """Coordinate reference system.

        Args:
            value (str):
                WellKnownText (WKT) string.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk (setting the CRS
                would otherwise silently spill a PAM sidecar).

        See Also:
            - Dataset.set_crs: Set the Coordinate Reference System (CRS).
            - Dataset.to_crs: Reproject the dataset to any projection.
            - Dataset.epsg: EPSG number of the dataset coordinate reference system.
        """
        self.spatial.set_crs(value)

    @property
    def cell_size(self) -> float:
        """Cell size."""
        return float(self._cell_size)

    @property
    def band_count(self) -> int:
        """Number of bands in the raster."""
        return int(self._band_count)

    @property
    def band_names(self) -> list[str]:
        """Band names."""
        return self._get_band_names()

    @band_names.setter
    def band_names(self, name_list: list):
        """Band names setter.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk (a bare
                `SetDescription` would otherwise silently spill a PAM sidecar).
        """
        self._require_writable("set band names")
        self.bands._set_band_names(name_list)

    @property
    def band_units(self) -> list[str]:
        """Facade — delegates to :attr:`Bands.band_units <pyramids.dataset.engines.Bands.band_units>`."""
        warnings.warn(
            "`ds.band_units` is deprecated and will be removed in a future release; use "
            "`ds.bands.band_units`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.band_units

    @band_units.setter
    def band_units(self, value: list[str]):
        """Facade setter.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk.
        """
        warnings.warn(
            "`ds.band_units` is deprecated and will be removed in a future release; use "
            "`ds.bands.band_units`.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.bands.band_units = value

    def convert_units(self, target: str, band: int | None = None) -> Dataset:
        """Convert band values to ``target`` units, returning a new Dataset.

        Unlike the :attr:`band_units` setter — which only relabels bands — this
        actually transforms the values using a small affine conversion table
        (see :func:`pyramids.dataset.ops.units.convert_array`) and records the new
        unit on the result. The output is a new in-memory `float64` Dataset; the
        source is left untouched.

        The values converted are the physical ones `read_array` returns, so a
        CF-packed band (`scale_factor` / `add_offset`) is unpacked first and the
        result, holding computed values, declares no packing. No-data cells are
        found in the stored values, where the sentinel lives, and keep the declared
        `no_data_value` unchanged rather than being converted as if they were data.

        Args:
            target: Target unit label (e.g. ``"celsius"``, ``"hPa"``, ``"knots"``).
            band: Zero-based band index to convert. ``None`` (default) converts every
                band; bands already in ``target`` units are passed through unchanged.

        Returns:
            A new :class:`Dataset` with converted values and updated
            :attr:`band_units`.

        Raises:
            ValueError: ``band`` is out of range, a converted band has no source unit
                set, or the ``(source, target)`` pair is unsupported.

        Examples:
            - Convert a Kelvin raster to Celsius and read the new values:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.array([[273.15, 283.15], [293.15, 303.15]]),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ... )
                >>> ds.bands.band_units = ["K"]
                >>> converted = ds.bands.convert_units("celsius")
                >>> converted.io.read_array().tolist()
                [[0.0, 10.0], [20.0, 30.0]]
                >>> converted.bands.band_units
                ['celsius']

                ```
            - An unsupported target raises a clear error:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset
                >>> ds = Dataset.from_array(
                ...     np.array([[273.15]]),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ... )
                >>> ds.bands.band_units = ["K"]
                >>> try:
                ...     ds.bands.convert_units("furlongs")
                ... except ValueError as exc:
                ...     print("No unit conversion" in str(exc))
                True

                ```
            - A packed band is converted from its physical values, and its gap keeps
              the sentinel:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> packed = Dataset.from_array(
                ...     np.array([[10, -9999]], dtype="int16"),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ...     no_data_value=-9999,
                ... )
                >>> packed.bands.offset = [273.15]
                >>> packed.bands.band_units = ["K"]
                >>> converted = packed.bands.convert_units("celsius")
                >>> [round(value, 6) for value in converted.io.read_array().ravel().tolist()]
                [10.0, -9999.0]
                >>> converted.bands.scale, converted.bands.offset
                ([1.0], [0])

                ```
        """
        warnings.warn(
            "`ds.convert_units` is deprecated and will be removed in a future release; use "
            "`ds.bands.convert_units`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.convert_units(target, band=band)

    @property
    def no_data_value(self) -> tuple:
        """Per-band nodata markers as an immutable tuple.

        Returns a `tuple` (not a `list`) to make the read-only
        contract explicit — assign through the setter to change
        values; mutating the returned object never propagates to
        the underlying state.

        **The entries are numbers, not necessarily Python `int`s.** No dtype
        fabricates a sentinel on a caller's behalf: a `NaN` asked of an integer
        band is reported back as `NaN` and an **unset** no-data as `None`,
        whatever the dtype, rather than being answered with a number the band's
        real data may already hold. Writing such a sentinel to the band is the
        step that refuses — `change_no_data_value(None)` on any integer raster
        raises `NoDataValueError`, since there is nothing storable to write.

        A sentinel that is set still round-trips through GDAL's
        `SetNoDataValue`, which takes a C double, so a `uint16` band asked for
        `65535` reports `(np.float64(65535.0),)`. Compare with `==` rather than
        `is`, and call `float(...)` / `int(...)` before anything that needs a
        builtin (JSON, `%` formatting of an `int`). `uint64` is the one row
        that stays a numpy *integer*, since its maximum has no exact float64:
        it reports `np.uint64(2**64 - 1)`. See `docs/migration.md`,
        dataset / unreleased.

        **One source other than the band.** An entry is normally whatever
        `GetNoDataValue` reports, so a band GDAL leaves unset reads back `None`.
        The exception is an ODIM_H5 granule, which declares its sentinel in file
        metadata that GDAL's generic HDF5 driver never promotes to the band: there
        the entry is the declared value and the band still reports nothing (#1801).
        Nothing is fabricated either way -- the value is one the file states.

        For that one case the band is **stamped with the same value as this attribute**
        while the dataset is built, so the two never disagree: `io.read_array
        (masked=True)` and `plot` honour the sentinel through the attribute, and
        `analysis.stats()` and the `CreateCopy` behind `io.to_file` honour it through the
        band. The cost of that consistency is a GDAL PAM sidecar
        (`<granule>.hdf5.aux.xml`) appearing beside an ODIM granule the first time it is
        read -- the same artifact `analysis.stats()` already writes for any raster.

        Returns:
            tuple: One entry per band, in band order -- a number, or `None` for
            a band that declares no sentinel.

        Examples:
            - A band created with a sentinel reports it, through GDAL's C
              double:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
                >>> raster = Dataset.from_array(
                ...     np.ones((4, 4), "float32"), geo_ref=geo_ref, no_data_value=-9999.0
                ... )
                >>> raster.no_data_value
                (np.float64(-9999.0),)

                ```
            - An integer band asked for `NaN` reports `NaN`, not a fabricated
              maximum, so nothing in it is marked absent:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
                >>> raster = Dataset.create(
                ...     rows=4, columns=4, bands=1, dtype="uint16",
                ...     no_data_value=np.nan, geo_ref=geo_ref,
                ... )
                >>> bool(np.isnan(raster.no_data_value[0]))
                True

                ```
            - One entry per band, so a two-band raster reports a pair:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
                >>> raster = Dataset.from_array(
                ...     np.ones((2, 4, 4), "float32"), geo_ref=geo_ref, no_data_value=0.0
                ... )
                >>> len(raster.no_data_value)
                2

                ```

        See Also:
            change_no_data_value: Rewrites the cells as well as the
                declaration, and refuses a sentinel the band cannot store.
        """
        return tuple(self._no_data_value)

    @no_data_value.setter
    def no_data_value(self, value: list | tuple | np.ndarray | Number):
        """Set the no_data_value marker on every band.

        Args:
            value: Either a scalar (broadcast to all bands) or a
                sequence (`list`, `tuple`, or 1-D :class:`numpy.ndarray`)
                with `len == band_count` providing one value per band.
                A 0-D ndarray is treated as a scalar.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk (a bare
                `SetNoDataValue` would otherwise silently mutate only the
                in-memory attribute, persisting nothing).
            ValueError: When `value` is a sequence whose length
                differs from `band_count`, or a multi-dimensional
                ndarray (only 0-D scalars and 1-D sequences are
                accepted).

        Notes:
            - The setter does not change the values of the cells to the new no_data_value, it only changes the
            `no_data_value` attribute.
            - Use this method to change the `no_data_value` attribute to match the value that is stored in the cells.
            - To change the values of the cells, to the new no_data_value, use the `change_no_data_value` method.

        See Also:
            - Dataset.change_no_data_value: Change the No Data Value.
        """
        self._require_writable("set the no-data value")
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                value = value.item()
            elif value.ndim == 1:
                value = value.tolist()
            else:
                raise ValueError(
                    f"no_data_value ndarray must be 0-D (scalar) or 1-D "
                    f"(per-band sequence); got ndim={value.ndim}"
                )
        if isinstance(value, (list, tuple)):
            if len(value) != self.band_count:
                raise ValueError(
                    f"no_data_value sequence length {len(value)} does "
                    f"not match band_count {self.band_count}"
                )
            for i, val in enumerate(value):
                self.bands._change_no_data_value_attr(i, val)
        else:
            for i in range(self.band_count):
                self.bands._change_no_data_value_attr(i, value)

    @property
    def metadata(self):
        """Dataset-level GDAL metadata (default domain)."""
        return super().metadata

    @metadata.setter
    def metadata(self, value: dict[str, str]):
        """Set dataset-level GDAL metadata (default domain).

        Raises:
            ReadOnlyError: The dataset is opened read-only.
        """
        self._require_writable("set metadata")
        for key, val in value.items():
            self._raster.SetMetadataItem(key, val)
        # The CF geographic inference reads this metadata (axis units), so the
        # memoised answer is stale once it changes -- and `_epsg` was memoised
        # from it during __init__, so re-derive that too. Dropping only the WKT
        # cache left `.crs` reporting WGS 84 while `.epsg` reported None, a
        # combination documented to mean "a CRS with no EPSG authority".
        self.__dict__.pop("_cf_crs_cache", None)
        self._epsg = self._get_epsg()

    @property
    def meta_data(self):
        """Deprecated alias for :attr:`metadata`."""
        warnings.warn(
            "`meta_data` is deprecated and will be removed in a future release; use `metadata`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.metadata

    @meta_data.setter
    def meta_data(self, value: dict[str, str]):
        """Deprecated alias for the :attr:`metadata` setter."""
        warnings.warn(
            "`meta_data` is deprecated and will be removed in a future release; use `metadata`.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.metadata = value

    def set_meta_data(
        self, value: dict[str, str] | list[str], domain: str = ""
    ) -> None:
        """Deprecated alias for :meth:`set_metadata`."""
        warnings.warn(
            "`set_meta_data` is deprecated and will be removed in a future release; "
            "use `set_metadata`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.set_metadata(value, domain)

    def set_metadata(self, value: dict[str, str] | list[str], domain: str = "") -> None:
        """Replace a *named* GDAL metadata domain.

        Writes ``value`` into ``domain`` with ``SetMetadata`` — a **replace**, not a
        merge (the replace semantics match the band-level
        :meth:`Bands.set_metadata <pyramids.dataset.engines.Bands.set_metadata>`;
        unlike it, this method **refuses the default domain** — see below). Assigning
        ``{}`` (or ``[]``) empties the domain's keys, though the domain name itself may
        still be listed by :attr:`meta_data_domains`.

        Most domains take a ``KEY=VALUE`` mapping; an ``xml:*`` domain instead takes a
        single-element ``list[str]`` of one XML document, mirroring what
        :meth:`get_meta_data` returns for it (passing a ``dict`` to an ``xml:*`` domain
        is a mistake — GDAL flattens it to ``["KEY=VALUE"]``).

        The **default** domain (``""``) is deliberately rejected: it holds
        GDAL/CF-managed keys — ``AREA_OR_POINT`` and the CF axis metadata that drives
        CRS inference — and a whole-domain replace would silently drop them (and the
        CRS/EPSG caches would then re-derive from the corrupted state). Use the
        :attr:`meta_data` setter for the default domain; it merges per key and
        refreshes those caches.

        Args:
            value: The metadata to write into ``domain`` — a ``dict[str, str]``
                mapping for a ``KEY=VALUE`` domain, or a single-element ``list[str]``
                for an ``xml:*`` domain.
            domain: The named GDAL metadata domain to write (for example
                ``"IMAGE_STRUCTURE"``, ``"RPC"``, or a custom domain). The empty
                default domain is not accepted.

        Raises:
            ValueError: ``domain`` is the empty default domain — use the
                :attr:`meta_data` setter instead.
            ReadOnlyError: The dataset is a read-only on-disk file.
        """
        if not domain:
            raise ValueError(
                "set_meta_data writes named domains only; use the `meta_data` setter "
                "for the default domain (it merges per key and refreshes CRS caches)."
            )
        self._require_writable("set metadata")
        self._raster.SetMetadata(value, domain)

    def open_subdataset(self, key: int | str) -> Dataset:
        """Open one of this container's subdatasets, carrying its open context.

        Resolves ``key`` against :attr:`subdatasets` and reopens the chosen nested
        raster with this dataset's access mode, GDAL environment, and open options.

        The result is a **base** :class:`Dataset`: a subdataset connection string is
        a classic-mode raster reference, so it is opened as an ordinary raster
        (unlike :meth:`SubDataset.open`, this carries the parent's access mode, GDAL
        env, and open options). The parent's open options are reapplied verbatim to
        the child open. If the parent is open in update mode the child is opened in
        update mode too; not every driver supports updating a subdataset connection
        string, so a write-mode open can fail for some containers. For a ``NetCDFBase``
        container, use
        :meth:`~pyramids.netcdf.netcdf.NetCDFBase.get_variable` / ``NetCDFBase.variables``
        instead when you want the multidimensional, ``NetCDFBase``-preserving view of a
        variable — those handle the multidim open a raw subdataset string cannot.

        Args:
            key: An index into :attr:`subdatasets` (0-based; negative indices count
                from the end, per Python list semantics), or a subdataset's full
                ``name`` (its GDAL connection string).

        Returns:
            Dataset: The opened subdataset as a base ``Dataset``.

        Raises:
            TypeError: ``key`` is neither an ``int`` index nor a ``str`` name.
            IndexError: ``key`` is an out-of-range index.
            ValueError: ``key`` is a name that is not among this container's
                subdatasets.
        """
        subs = self.subdatasets
        if isinstance(key, bool):
            raise TypeError(
                f"key must be an int index or a str name, not bool: {key!r}"
            )
        if isinstance(key, int):
            name = subs[key].name  # negative indices follow Python list semantics
        elif isinstance(key, str):
            if key not in {sub.name for sub in subs}:
                # Connection strings can embed credentials (signed URLs, SAS tokens);
                # redact before echoing them in the error.
                available = [redact_credentials(sub.name) for sub in subs]
                raise ValueError(
                    f"{redact_credentials(key)!r} is not a subdataset of this "
                    f"dataset; available: {available}"
                )
            name = key
        else:
            raise TypeError(
                f"key must be an int index or a str name, got {type(key).__name__}"
            )
        # Open the classic-mode subdataset string as a base Dataset. read_file both
        # installs the captured GDAL env around the open (so remote credentials apply)
        # and re-attaches it to the result, so no separate context/attach is needed.
        # warn_on_container=False: the caller deliberately drilled into a subdataset, so
        # a container warning here (if the target is itself a nested container) is noise.
        return Dataset.read_file(
            name,
            read_only=self.access == "read_only",
            gdal_env=self._gdal_env or None,
            open_options=list(self._open_options) or None,
            warn_on_container=False,
        )

    @property
    def band_metadata(self) -> list[dict[str, str]]:
        """Per-band metadata, one mapping per band, in band order.

        The per-band sibling of :attr:`metadata`. Facade — delegates to
        :attr:`Bands.metadata <pyramids.dataset.engines.Bands.metadata>`; see it for
        the empty-band and default-domain conventions.

        Returns:
            list[dict[str, str]]: One mapping per band (0-based, band order); an empty
            ``dict`` for a band with no metadata.
        """
        warnings.warn(
            "`ds.band_metadata` is deprecated and will be removed in a future release; use "
            "`ds.bands.metadata`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.metadata

    @band_metadata.setter
    def band_metadata(self, value: list[dict[str, str]]) -> None:
        """Replace each band's metadata (one mapping per band).

        Facade setter — delegates to
        :attr:`Bands.metadata <pyramids.dataset.engines.Bands.metadata>`, which
        replaces (does not merge) each band's default-domain metadata.

        Raises:
            ReadOnlyError: The dataset is a read-only on-disk file.
            ValueError: ``value`` does not carry exactly one mapping per band.
        """
        warnings.warn(
            "`ds.band_metadata` is deprecated and will be removed in a future release; use "
            "`ds.bands.metadata`.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.bands.metadata = value

    @property
    def band_meta_data(self) -> list[dict[str, str]]:
        """Deprecated alias for :attr:`band_metadata`."""
        warnings.warn(
            "`band_meta_data` is deprecated and will be removed in a future release; "
            "use `band_metadata`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.metadata

    @band_meta_data.setter
    def band_meta_data(self, value: list[dict[str, str]]) -> None:
        """Deprecated alias for the :attr:`band_metadata` setter."""
        warnings.warn(
            "`band_meta_data` is deprecated and will be removed in a future release; "
            "use `band_metadata`.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.bands.metadata = value

    @property
    def file_name(self) -> str:
        """File name."""
        return super().file_name

    @property
    def driver_type(self):
        """Driver Type."""
        return super().driver_type

    @property
    def scale(self) -> list[float]:
        """Facade — delegates to :attr:`Bands.scale <pyramids.dataset.engines.Bands.scale>`.

        The CF packing factor: how the real-world values are **stored**, not what the
        values you hold already mean. `real = stored * scale + offset`.

        Since #1124 a read applies it, so :meth:`read_array` hands back real-world values
        and this stays the recipe describing the file. The two must not be applied twice:
        an array that has already been unpacked belongs in a dataset that declares no
        packing (`scale == 1`), which is what :meth:`apply` and
        :meth:`from_array` produce. An operation that copies the *stored* bytes --
        :meth:`copy`, a `CreateCopy` write -- carries the recipe along with them instead,
        and stays consistent that way.

        This reports each GDAL band's own slot. `NetCDFBase` overrides it to report the
        variable's own `_scale` when it carries one, since a read applies that ahead of
        the band's (see `_effective_packing`) -- so on every class the property names the
        factor the values are actually unpacked with.

        Returns:
            list[float]: One factor per band; `1.0` where a band is not packed.
        """
        warnings.warn(
            "`ds.scale` is deprecated and will be removed in a future release; use "
            "`ds.bands.scale`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.scale

    @scale.setter
    def scale(self, value: list[float]):
        """Facade setter.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk.
        """
        warnings.warn(
            "`ds.scale` is deprecated and will be removed in a future release; use "
            "`ds.bands.scale`.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.bands.scale = value

    @property
    def offset(self) -> list[float]:
        """Facade — delegates to :attr:`Bands.offset <pyramids.dataset.engines.Bands.offset>`.

        The additive half of the CF packing, `real = stored * scale + offset`. See
        :attr:`scale` for how the stored form and the values' meaning are kept apart;
        like it, `NetCDFBase` reports the variable's own `_offset` when it carries one.

        Returns:
            list[float]: One offset per band; `0` where a band is not packed.
        """
        warnings.warn(
            "`ds.offset` is deprecated and will be removed in a future release; use "
            "`ds.bands.offset`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.bands.offset

    @offset.setter
    def offset(self, value: list[float]):
        """Facade setter.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk.
        """
        warnings.warn(
            "`ds.offset` is deprecated and will be removed in a future release; use "
            "`ds.bands.offset`.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.bands.offset = value

    @property
    def top_left_corner(self):
        """Top left corner coordinates.

        See Also:
            - Dataset.geotransform: Dataset geotransform.
        """
        return super().top_left_corner

    @property
    def bounds(self) -> GeoDataFrame:
        """Bounds - the bounding box as a geodataframe with a polygon geometry.

        See Also:
            - Dataset.total_bounds: Dataset bounding box as a NumPy array.
        """
        return self._calculate_bounds()

    @property
    def bbox(self) -> list:
        """Deprecated alias for :attr:`total_bounds`.

        Returns the same ``[xmin, ymin, xmax, ymax]`` map-space box as
        :attr:`total_bounds` — always normalised min-before-max on each axis,
        whatever the geotransform's orientation — but as a plain ``list``.
        :attr:`total_bounds` is the canonical member and returns the box as a
        NumPy array (matching ``GeoDataFrame.total_bounds`` and
        :class:`pyramids.feature.FeatureCollection`); use it instead.

        Examples:
            - Still returns the box (shown with the deprecation warning silenced):
                ```python
                >>> import warnings
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.zeros((2, 3)),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=3857),
                ... )
                >>> with warnings.catch_warnings():
                ...     warnings.simplefilter("ignore", DeprecationWarning)
                ...     ds.bbox
                [0.0, 0.0, 3.0, 2.0]

                ```

        See Also:
            - Dataset.total_bounds: The canonical bounding box (NumPy array).
            - Dataset.bounds: Dataset bounding polygon.
        """
        warnings.warn(
            "`bbox` is deprecated and will be removed in a future release; use `total_bounds` "
            "(it returns the same box as a NumPy array).",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._calculate_bbox()

    def to_stac_item(
        self,
        item_id: str,
        *,
        asset_href: str,
        datetime: str | None = None,
        start_datetime: str | None = None,
        end_datetime: str | None = None,
        asset_key: str = "data",
        asset_media_type: str | None = None,
        asset_roles: Sequence[str] = ("data",),
        bands: BandMetadata | None = None,
        footprint: Footprint | None = None,
        extensions: StacExtensions | None = None,
    ) -> dict:
        """Describe this raster as a STAC Item dict (proj + raster extensions).

        Thin forwarder to :func:`pyramids.dataset._stac.to_stac_item` — the
        inverse of :meth:`DatasetCollection.from_stac`. Returns a plain
        STAC-JSON dict (pystac not required); the footprint is this dataset's
        bounding rectangle reprojected to EPSG:4326, or the polygonised extent
        of its valid pixels with `footprint=Footprint(mode="data")`.

        Args:
            item_id: The STAC Item id.
            asset_href: Href to record for the single data asset.
            datetime: Item datetime (`datetime.datetime` or RFC 3339 string).
                `None` with no range defaults to the current UTC time; `None`
                with `start_datetime`/`end_datetime` writes a null `datetime`
                plus the range (the STAC-valid null-datetime form).
            start_datetime: Optional range start, written to
                `properties.start_datetime`.
            end_datetime: Optional range end, written to
                `properties.end_datetime`.
            asset_key: Key for the data asset (default `"data"`).
            asset_media_type: Optional media type for the asset.
            asset_roles: STAC `roles` for the asset (default `("data",)`).
            bands: How much per-band metadata the asset publishes — the
                `statistics` / `histogram` / `eo:bands` blocks that make GDAL
                look at the bands. See
                :class:`~pyramids.dataset.stac_options.BandMetadata`; `None`
                (default) measures nothing.
            footprint: How the Item's geometry and bbox are derived from this
                dataset's extent, and to how many decimals the result is
                rounded. See
                :class:`~pyramids.dataset.stac_options.Footprint`; `None`
                (default) is the bounding rectangle at 6 decimals.
            extensions: Which STAC extension blocks are stamped onto the Item.
                See :class:`~pyramids.dataset.stac_options.StacExtensions`;
                `None` (default) populates both `proj` and `raster`.

        Returns:
            dict: The STAC Item (a GeoJSON Feature).

        Examples:
            - Describe an in-memory raster: the Item is a GeoJSON Feature whose bbox is
              the dataset's extent in EPSG:4326, and both extensions are stamped on:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"),
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
                ... )
                >>> item = ds.io.to_stac_item(
                ...     "scene-1", asset_href="scene.tif", datetime="2023-06-01T00:00:00Z"
                ... )
                >>> item["type"], item["id"]
                ('Feature', 'scene-1')
                >>> item["bbox"]
                [0.0, 0.0, 2.0, 2.0]
                >>> item["properties"]["proj:epsg"], item["properties"]["proj:shape"]
                (4326, [2, 2])
                >>> item["assets"]["data"]["href"]
                'scene.tif'

                ```
            - Name the asset and its media type, and give it extra roles:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"),
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
                ... )
                >>> item = ds.io.to_stac_item(
                ...     "scene-1",
                ...     asset_href="red.tif",
                ...     datetime="2023-06-01T00:00:00Z",
                ...     asset_key="red",
                ...     asset_media_type="image/tiff; application=geotiff",
                ...     asset_roles=("data", "reflectance"),
                ... )
                >>> sorted(item["assets"])
                ['red']
                >>> item["assets"]["red"]["type"]
                'image/tiff; application=geotiff'
                >>> item["assets"]["red"]["roles"]
                ['data', 'reflectance']

                ```
            - A datetime range with no instant writes the STAC-valid null `datetime`
              plus the range:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"),
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
                ... )
                >>> item = ds.io.to_stac_item(
                ...     "scene-1",
                ...     asset_href="scene.tif",
                ...     start_datetime="2023-06-01T00:00:00Z",
                ...     end_datetime="2023-06-02T00:00:00Z",
                ... )
                >>> item["properties"]["datetime"] is None
                True
                >>> item["properties"]["start_datetime"], item["properties"]["end_datetime"]
                ('2023-06-01T00:00:00Z', '2023-06-02T00:00:00Z')

                ```

        See Also:
            - pyramids.dataset.stac_options.BandMetadata: the opt-in band blocks.
            - pyramids.dataset.stac_options.Footprint: how the geometry is derived.
            - pyramids.dataset.stac_options.StacExtensions: which extensions are stamped on.
            - DatasetCollection.from_stac: the inverse — Items back into a cube.
        """
        warnings.warn(
            "`ds.to_stac_item` is deprecated and will be removed in a future release; use "
            "`ds.io.to_stac_item`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return cast(
            "dict",
            self.io.to_stac_item(
                item_id,
                asset_href=asset_href,
                datetime=datetime,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                asset_key=asset_key,
                asset_media_type=asset_media_type,
                asset_roles=asset_roles,
                bands=bands,
                footprint=footprint,
                extensions=extensions,
            ),
        )

    @property
    def total_bounds(self) -> np.typing.NDArray:
        """Bounding box `[minx, miny, maxx, maxy]` as a NumPy array.

        This property was introduced so that `Dataset` and
        :class:`pyramids.feature.FeatureCollection` expose the same
        shape (`GeoDataFrame.total_bounds` is the geopandas name
        for exactly this array), letting both classes satisfy the
        :class:`pyramids.base.protocols.SpatialObject` protocol. The
        deprecated :attr:`bbox` returns the same box as a plain `list`.
        """
        return np.asarray(self._calculate_bbox())

    @property
    def lon(self) -> np.typing.NDArray:
        """Longitude / x cell-centre coordinates.

        Uses the geotransform's pixel width (``geotransform[1]``) so the axis is
        correct even when cells are not square (pixel width != pixel height). Reads the
        cached ``_geotransform`` (like :attr:`top_left_corner`) rather than the
        ``geotransform`` property, so subclasses that derive ``geotransform`` from
        ``lon``/``lat`` (e.g. :class:`~pyramids.netcdf.NetCDFBase`) do not recurse.

        Examples:
            - Read the column-centre longitudes of a small raster:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.zeros((2, 3)),
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=0.5, epsg=4326),
                ... )
                >>> ds.lon.tolist()
                [0.25, 0.75, 1.25]

                ```

        See Also:
            - Dataset.x: Dataset x coordinates.
            - Dataset.lat: Dataset latitude.
        """
        # Built from the cached `_geotransform` (not the `geotransform` property) so
        # a subclass that derives `geotransform` from `lon`/`lat` does not recurse.
        # `x_axis` reads the signed pixel width (`geotransform[1]`), ignoring rotation.
        return GeoTransform(*self._geotransform).x_axis(self.columns)

    @property
    def lat(self) -> np.typing.NDArray:
        """Latitude / y cell-centre coordinates.

        Uses the geotransform's **signed** pixel height (``geotransform[5]``) rather
        than :attr:`cell_size` (which only tracks pixel width), so the axis is correct
        for non-square cells and honours the step's sign — a north-up raster (negative
        ``geotransform[5]``) descends from north to south and a south-up one (positive
        ``geotransform[5]``) ascends, mirroring how :attr:`lon` honours
        ``geotransform[1]``. Reads the cached ``_geotransform`` (like
        :attr:`top_left_corner`) rather than the ``geotransform`` property, so
        subclasses that derive ``geotransform`` from ``lon``/``lat`` (e.g.
        :class:`~pyramids.netcdf.NetCDFBase`) do not recurse.

        Examples:
            - A north-up raster's row-centre latitudes decrease from north to south:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.zeros((2, 3)),
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=0.5, epsg=4326),
                ... )
                >>> ds.lat.tolist()
                [-0.25, -0.75]

                ```
            - A south-up raster (positive ``geotransform[5]``) ascends instead:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.zeros((2, 3)),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 0.0, 0.0, 1.0), epsg=3857),
                ... )
                >>> ds.lat.tolist()
                [0.5, 1.5]

                ```
            - With non-square cells the latitude axis uses the pixel height, not the
              pixel width:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset
                >>> ds = Dataset.from_array(
                ...     np.zeros((2, 3)),
                ...     geo_ref=GeoReference(geo=(10.0, 2.0, 0.0, 50.0, 0.0, -1.0), epsg=4326),
                ... )
                >>> ds.lat.tolist()
                [49.5, 48.5]

                ```

        See Also:
            - Dataset.x: Dataset x coordinates.
            - Dataset.y: Dataset y coordinates.
            - Dataset.lon: Dataset longitude.
        """
        # Built from the cached `_geotransform` (not the `geotransform` property) so
        # a subclass that derives `geotransform` from `lon`/`lat` does not recurse.
        # `y_axis` reads the signed pixel height (`geotransform[5]`), so a north-up
        # grid descends and a south-up one ascends.
        return GeoTransform(*self._geotransform).y_axis(self.rows)

    @property
    def x(self) -> np.typing.NDArray:
        """X cell-centre coordinates (alias of :attr:`lon`).

        Examples:
            - x mirrors lon for the same raster:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.zeros((2, 3)),
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=0.5, epsg=4326),
                ... )
                >>> ds.x.tolist()
                [0.25, 0.75, 1.25]

                ```

        See Also:
            - Dataset.lon: the longitude axis this property aliases.
            - Dataset.y: Dataset y coordinates.
        """
        return self.lon

    @property
    def y(self) -> np.typing.NDArray:
        """Y cell-centre coordinates (alias of :attr:`lat`).

        Examples:
            - y mirrors lat for the same raster:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.zeros((2, 3)),
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=0.5, epsg=4326),
                ... )
                >>> ds.y.tolist()
                [-0.25, -0.75]

                ```

        See Also:
            - Dataset.lat: the latitude axis this property aliases.
            - Dataset.x: Dataset x coordinates.
        """
        return self.lat

    @property
    def gdal_dtype(self):
        """Data Type."""
        return [
            self.raster.GetRasterBand(i).DataType for i in range(1, self.band_count + 1)
        ]

    @property
    def numpy_dtype(self) -> list[type]:
        """List of the numpy data Type of each band, the data type is a numpy function."""
        return [gdal_to_numpy_type(code) for code in self.gdal_dtype]

    @property
    def dtype(self) -> list[str]:
        """The data type of each band, as a string.

        numpy's spelling wherever numpy has one -- so a Byte band reports
        `uint8`, which is what STAC's `raster:bands[].data_type` wants and what
        this branch changed it to. GDAL's complex-integer and complex-half
        types have no numpy name (numpy's narrowest complex is a pair of
        float32), so those keep the catalog's own spelling rather than all
        collapsing onto `complex64` and losing which type the band is.

        Returns:
            list[str]: One name per band, in band order.

        See Also:
            gdal_dtype: The raw GDAL type constants these are derived from.
            pyramids.base._utils.gdal_dtype_name: The per-code mapping.
        """
        return [gdal_dtype_name(code) for code in self.gdal_dtype]

    @classmethod
    def read_file(
        cls,
        path: str | Path,
        read_only=True,
        file_i: int = 0,
        *,
        driver: str | None = None,
        vsi: str | None = None,
        gdal_env: dict[str, str] | None = None,
        open_options: dict[str, str] | list[str] | tuple[str, ...] | None = None,
        warn_on_container: bool = True,
    ) -> Dataset:
        """Open a raster from a path, URL, or archive member.

        Plain local paths, ``/vsi*`` paths, and URL schemes
        (``http(s)://``, ``s3://``, ``gs://``, ``az://``, ``abfs://`` / ``abfss://``,
        ``file://``) are all accepted — URLs are transparently rewritten to
        GDAL's virtual filesystem (GDAL fetches via HTTP range requests for
        ``http(s)``). Compressed archives are detected from the extension; pass
        ``vsi=`` to be explicit about it (e.g. an archive with an unusual
        extension, or to open a specific member by index).

        Args:
            path (str | Path):
                Path or URL of the file to open.
            read_only (bool):
                File mode; set to ``False`` to open in update mode.
            file_i (int):
                Which member to open when ``path`` is (or is forced to be) a
                multi-file archive. Default ``0``. Counts *file* members only,
                in archive order, so a directory entry does not consume an
                index and a member inside a subdirectory has one. It counts
                them the same way whether the archive was recognised by its
                extension or forced with ``vsi=``: those two used to select
                from differently built lists, so one index named two different
                members of one archive. A negative index is refused rather
                than given Python's from-the-end meaning: it names a member of
                an archive the caller has not listed, so it is far more likely
                a bug than an intent. Zip and tar used to answer ``-1`` with
                the last member while gzip refused it.
            driver (str | None):
                Force a specific third-party raster driver registered in the
                ``pyramids.raster_drivers`` entry-point group (see
                :mod:`pyramids.dataset._drivers`), bypassing GDAL — e.g. to read
                an Earth Engine asset or a Sentinel product a plugin provides.
                ``None`` (default) opens through GDAL, with two exceptions that
                still reach a plugin on the bare path: a driver that *pre-empts*
                GDAL for this source (declares the source's suffix/scheme in its
                ``preempts`` and confirms it via ``can_open``) is tried **before**
                GDAL, and a driver whose ``can_open`` claims the source is tried
                **after** GDAL fails to recognise it. The pre-empt check consults
                the driver registry, so a bare install does one cached entry-point
                scan (finding nothing, then reused for every later read) rather
                than none — it never pays per-read discovery, and with no drivers
                registered nothing pre-empts. Raises
                :class:`~pyramids.base._errors.DriverNotExistError` when the named
                driver is not installed.
            vsi (str | None):
                Treat ``path`` as an archive of this kind and open member
                ``file_i`` from inside it: ``"zip"``, ``"tar"`` (also
                ``"tar.gz"`` / ``"tgz"``), ``"gzip"`` (also ``"gz"``), or
                ``"auto"`` (infer from the extension). Default ``None`` —
                ``path`` is opened directly / extension-sniffed as before.
                Works for archives reachable locally or over the network
                (``/vsizip//vsicurl/…`` is built automatically) **provided the
                file name carries a recognised archive extension** — GDAL's
                archive handlers key off the extension, so an extension-less
                download URL must first be fetched and saved with a ``.zip``
                name (or written to ``/vsimem/<name>.zip`` via
                :func:`osgeo.gdal.FileFromMemBuffer`).
            gdal_env (dict[str, str] | None):
                Optional GDAL config (cloud credentials, HTTP knobs) installed
                for this open **and captured on the returned dataset**, so it is
                re-installed around its reads. Needed by the read paths that
                open the file again instead of reusing this handle:
                ``threadsafe=True`` per-thread handles, lazy ``chunks=`` reads
                inside dask tasks, and unpickling on a worker.
                :func:`pyramids.stac.load_asset` passes a signer's
                ``gdal_env()`` here. It does **not** reach a VRT's source opens
                — GDAL ignores the thread-local config there, so
                :func:`pyramids.stac.build_vrt_from_stac` puts those credentials
                in the source path instead. Default ``None`` — no extra config,
                nothing captured.
            open_options:
                GDAL open options as a mapping
                (``{"GEOREF_SOURCES": "INTERNAL"}``) or GDAL's native
                ``["KEY=VALUE"]`` list. Forwarded to the driver and captured on
                the returned :class:`Dataset`, so the paths that reopen the file
                (``threadsafe=True`` handles, lazy ``chunks=`` reads, unpickle on
                a worker) reopen with the same options. Default ``None``.
            warn_on_container:
                When the path opens to a *container* — a raster with no bands of
                its own whose payload is a set of nested subdatasets (NetCDF/HDF/
                Zarr, GRIB, WMS/WMTS, a Sentinel product) — emit a
                :class:`~pyramids.errors.ContainerRasterWarning` naming the
                subdatasets, instead of silently returning a 0-band dataset. Use
                :attr:`subdatasets` to list them and :meth:`open_subdataset` to open
                one. Set ``False`` to open a container quietly (callers that open
                containers on purpose). Default ``True``.

        Returns:
            Dataset:
                Opened dataset instance.

        Notes:
            A single-raster ``.zarr`` store written by :meth:`to_zarr` is a GeoZarr store;
            ``read_file`` routes it to :meth:`from_zarr` so its CRS, geotransform and band
            roles are recovered (GDAL's generic Zarr driver drops that metadata, returning a
            georeferenceless raster). A cube store written by
            :meth:`pyramids.dataset.DatasetCollection.to_zarr` is a 4-D ``(time, band, y,
            x)`` stack, not a single raster, so ``read_file`` raises ``ValueError`` pointing
            at :meth:`pyramids.dataset.DatasetCollection.from_zarr`. Only pyramids-written
            GeoZarr stores are claimed: any other ``.zarr`` -- a foreign / xarray-written
            store, a plain file that merely ends in ``.zarr``, or a remote store needing
            credentials this call cannot forward -- falls through to GDAL and is read exactly
            as before. Because a GeoZarr store is read by :meth:`from_zarr`, the GDAL-only
            arguments (``read_only`` / ``file_i`` / ``open_options`` / ``gdal_env``) do not
            apply on that path and a non-default one warns; pass ``driver=`` or ``vsi=`` to
            bypass the routing and open through GDAL directly.

        See Also:
            - :meth:`read_array`: read the values stored in a dataset band.
            - :meth:`from_bytes`: open a raster held in memory.
            - :meth:`from_zarr`: open a single-raster GeoZarr store (what a ``.zarr`` path
              routes to, with control over ``level`` / ``chunks`` / ``storage_options``).
            - :attr:`gdal_env`: the config captured by ``gdal_env=``.
            - :meth:`pyramids.dataset.DatasetCollection.from_archive`: open
              *every* member of an archive as a temporal stack.
        """
        # An explicit driver= routes straight to that registered third-party raster
        # driver, bypassing GDAL (resolve_driver raises DriverNotExistError if unknown).
        # open_options is passed through to the driver uninterpreted (all of dict / list /
        # tuple / None survive), and the driver's read must return a Dataset.
        if driver is not None:
            selected = resolve_driver(driver)
            _warn_ignored_gdal_args(selected.name, read_only, file_i, vsi, gdal_env)
            return _read_via_driver(selected, str(path), open_options)
        # A registered driver that declares `preempts` for this source's suffix/scheme (and whose
        # can_open confirms it) gets first refusal, *before* GDAL — so a plugin that reads a format
        # better than GDAL's generic container (a Sentinel-2 .SAFE, say) wins the bare path. This
        # is opt-in: a driver with no `preempts` is not consulted, so GDAL-first stays the default
        # and a bare install (which registers no drivers) scans nothing. An explicit `vsi=` is a
        # deliberate "open member N of this archive" intent that outranks pre-emption, so the scan
        # is skipped then (as `driver=` short-circuits above); the first registered pre-empting
        # driver wins a tie, and a debug log records which driver took the read.
        preempting = None if vsi is not None else select_preempting_driver(str(path))
        if preempting is not None:
            logging.getLogger(__name__).debug(
                "read_file: driver %r pre-empted GDAL for %s",
                preempting.name,
                str(path),
            )
            _warn_ignored_gdal_args(preempting.name, read_only, file_i, vsi, gdal_env)
            return _read_via_driver(preempting, str(path), open_options)
        # A single-raster `.zarr` GeoZarr store routes to `from_zarr` so its CRS / geotransform /
        # band roles survive GDAL's generic Zarr driver (#1457); a cube store errors with a
        # pointer, and anything else (foreign / plain-file / credentialed-remote / zarr-less) falls
        # through to the GDAL path below. Extracted into `_route_zarr_store` to keep read_file's
        # cognitive complexity in budget (python:S3776).
        routed = _route_zarr_store(
            cls,
            path,
            vsi,
            read_only=read_only,
            file_i=file_i,
            gdal_env=gdal_env,
            warn_on_container=warn_on_container,
            open_options=open_options,
        )
        if routed is not None:
            return routed
        # Normalize once here so the value captured on the instance below is the
        # KEY=VALUE list form (a raw dict would lose its values when the base
        # __init__ tuple-ifies it). _io.read_file re-normalizes idempotently for
        # its own direct callers — the double pass is intentional and harmless.
        options = _io.normalize_open_options(open_options)
        try:
            with cloud_config_from_env(gdal_env, path=str(path)):
                src = _io.read_file(
                    path,
                    read_only=read_only,
                    file_i=file_i,
                    vsi=vsi,
                    open_options=options,
                )
        except (FileFormatNotSupportedError, FileNotFoundError, RuntimeError):
            # GDAL could not open the source. For a source with a suffix/scheme the pre-empt scan
            # above already warmed the discovery cache; for a tokenless source this failed read is
            # what warms it. Either way, give a *claiming* registered driver a chance
            # (an ``ee://`` asset id, a ``.SAFE`` directory, an FCI ``.nat`` granule); the scan
            # routes only to a driver whose can_open claims the source. ``ee://`` / ``s3://``
            # surface as a bare RuntimeError from GDAL, which is why RuntimeError is caught — a
            # claimed source is handed to its driver even then, so a driver's can_open should
            # stay specific. A source no driver claims re-raises GDAL's own error unchanged (a
            # missing file stays FileNotFoundError, a corrupt raster keeps its read error), so
            # read_file's error contract does not depend on whether a plugin is installed.
            fallback = select_driver(str(path), None)
            if fallback is None:
                raise
            _warn_ignored_gdal_args(fallback.name, read_only, file_i, vsi, gdal_env)
            return _read_via_driver(fallback, str(path), open_options)
        dataset = cls(
            src,
            access="read_only" if read_only else "write",
            gdal_env=gdal_env,
            open_options=options,
        )
        if warn_on_container and not dataset.band_count:
            subdatasets = dataset.subdatasets
            if subdatasets:
                count = len(subdatasets)
                # Cap the preview so a many-variable container (tens of NetCDF/HDF
                # variables) does not produce an unbounded warning string.
                shown = [redact_credentials(sub.name) for sub in subdatasets[:10]]
                if count > len(shown):
                    shown.append(f"… and {count - 10} more")
                warnings.warn(
                    f"{redact_credentials(str(path))!r} is a container raster with no "
                    f"bands of its own; it has {count} subdataset(s). Use "
                    f".subdatasets to list them and .open_subdataset(<index or name>) "
                    f"to open one. Available: {shown}",
                    ContainerRasterWarning,
                    stacklevel=2,
                )
        return dataset

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        suffix: str = ".tif",
        name: str | None = None,
        read_only: bool = True,
    ) -> Dataset:
        """Open a raster held in memory as a byte string.

        Writes ``data`` to a temporary GDAL ``/vsimem/`` path and opens
        it — no on-disk temp file needed. Useful for HTTP response
        bodies (``requests.get(url).content``), object-store
        ``get_object`` payloads, database blobs, and test fixtures.

        This is **not** a URL helper. Reading from a URL is already
        supported by :meth:`read_file`, which rewrites ``http(s)://``,
        ``s3://``, ``gs://``, ``az://``, ``abfs://`` / ``abfss://`` and ``file://``
        to GDAL ``/vsi*`` paths. Use ``from_bytes`` only when you
        already hold the bytes.

        The ``/vsimem/`` entry is removed automatically when the
        returned :class:`Dataset` is garbage-collected
        (:func:`weakref.finalize`); :meth:`close` does not need to be
        called for cleanup. Note that an in-memory dataset is **not
        picklable** — :meth:`__reduce__` raises ``TypeError`` for
        ``/vsimem/`` paths; call :meth:`to_file` first to anchor it to
        disk before sending it to another process.

        Args:
            data: Raw bytes of a raster (GeoTIFF, ASCII grid, ...). For
                NetCDFBase bytes use :meth:`pyramids.netcdf.NetCDFBase.from_bytes`.
            suffix: Extension hint for GDAL's driver detection. Needed
                only for headerless formats (e.g. ESRI ASCII grid:
                ``suffix=".asc"``); GDAL sniffs anything with a magic
                header regardless. Defaults to ``".tif"``.
            name: Optional label recorded as the dataset's
                :attr:`file_name` (cosmetic only — it is still an
                in-memory dataset). Defaults to ``None``.
            read_only: Open the dataset read-only. Defaults to ``True``.

        Returns:
            Dataset: The opened in-memory dataset.

        Raises:
            TypeError: ``data`` is not a bytes-like object.
            ValueError: GDAL could not open the bytes (corrupt /
                truncated payload, or a headerless format without a
                ``suffix`` hint).

        Examples:
            - Open the bytes of a downloaded GeoTIFF and inspect it (the
              bytes here come from a file, but they could just as well be
              ``requests.get(url).content``):
                ```python
                >>> from pathlib import Path
                >>> from pyramids.dataset import Dataset
                >>> data = Path("tests/data/acc4000.tif").read_bytes()
                >>> ds = Dataset.from_bytes(data, name="downloaded-scene")
                >>> ds.band_count
                1
                >>> ds.shape
                (1, 13, 14)
                >>> ds.epsg
                32618
                >>> ds.file_name
                'downloaded-scene'
                >>> ds.close()

                ```
            - The bytes path yields the same data as opening the file directly:
                ```python
                >>> from pathlib import Path
                >>> from pyramids.dataset import Dataset
                >>> data = Path("tests/data/acc4000.tif").read_bytes()
                >>> from_bytes = Dataset.from_bytes(data)
                >>> from_file = Dataset.read_file("tests/data/acc4000.tif")
                >>> from_bytes.shape == from_file.shape
                True
                >>> from_bytes.epsg == from_file.epsg
                True

                ```
            - An in-memory dataset cannot be pickled — anchor it to disk first:
                ```python
                >>> import pickle
                >>> from pathlib import Path
                >>> from pyramids.dataset import Dataset
                >>> data = Path("tests/data/acc4000.tif").read_bytes()
                >>> try:
                ...     pickle.dumps(Dataset.from_bytes(data))
                ... except TypeError as exc:
                ...     print("to_file" in str(exc))
                True

                ```

        See Also:
            - :meth:`read_file`: open a raster from a path or URL.
            - :meth:`to_file`: write an in-memory dataset to disk.
            - :meth:`pyramids.netcdf.NetCDFBase.from_bytes`: the NetCDFBase variant.
        """
        src, vsi_path = _io.bytes_to_gdal(data, suffix=suffix, read_only=read_only)
        try:
            obj = cls(src, access="read_only" if read_only else "write")
        except Exception as e:
            src = None
            _io.silent_unlink(vsi_path)
            raise ValueError(
                "could not open the supplied bytes as a raster dataset "
                f"(the data may be corrupt or truncated): {e}"
            ) from e
        obj._vsimem_path = vsi_path
        weakref.finalize(obj, _io.silent_unlink, vsi_path)
        if name is not None:
            obj._file_name = str(name)
        return obj

    @classmethod
    def from_wcs(
        cls,
        endpoint: str,
        *,
        coverage: str,
        bbox: tuple[float, float, float, float],
        crs: str = _DEFAULT_CRS,
        output_crs: str | None = None,
        resolution: float | tuple[float, float] | None = None,
        version: str | None = None,
        coverage_crs: str | None = None,
        wcs_format: str | None = None,
        output: str | Path | None = None,
        resample: str = "nearest",
        auth: tuple[str, str] | None = None,
        timeout: float = 60.0,
        extra_params: dict[str, str] | None = None,
        direct: bool = False,
        subset_axes: tuple[str, str] | None = None,
    ) -> Dataset:
        """Read a coverage subset from an OGC Web Coverage Service (WCS).

        Fetches a windowed subset of a coverage from a WCS server and returns it
        as a :class:`Dataset`. The transport is GDAL's native WCS driver, so the
        WCS ``1.0.0`` vs ``2.0.x`` dialect fork — ``bbox`` + ``resx/resy`` versus
        named-axis ``subsets`` + ``scaling`` — is handled inside GDAL; the caller
        always supplies a single lon/lat ``bbox`` (plus optional ``resolution``
        and ``output_crs``).

        Two things GDAL does **not** do for every server, which this method adds:

        * **CRS shim.** Some servers advertise a coverage CRS under an authority
          code absent from the local PROJ database (notably ISRIC SoilGrids'
          ``EPSG:152160``, a custom Interrupted Goode Homolosine). GDAL then opens
          the coverage without a spatial reference and cannot place the request
          window. Pass ``coverage_crs`` with the coverage's real CRS and it is
          attached client-side.
        * **bbox reprojection.** ``bbox`` is given in ``crs`` (lon/lat by
          default) and transformed into the coverage's native CRS with ``pyproj``
          before the request, so subsetting lands on the correct pixels even when
          the server only honours its native CRS.

        For a **``GetCoverage``-only endpoint** — a "WCS shim" that returns
        ``502``/``400`` for ``GetCapabilities``/``DescribeCoverage`` but serves
        ``GetCoverage`` (e.g. Copernicus EDO/GDO) — pass ``direct=True``. That skips
        both discovery steps and issues a KVP ``GetCoverage`` built straight from
        ``coverage`` / ``crs`` / ``bbox`` / ``wcs_format`` / ``extra_params``, so the
        caller owns correctness (no capabilities check). For WCS ``2.0.x`` the
        ``SUBSET`` axis labels default to ``("Long", "Lat")`` for a geographic
        ``crs`` — override with ``subset_axes`` if the server names its axes
        differently.

        A non-conformant shim may also reject the spec KVP spellings themselves: the
        Copernicus EDO/GDO MapServer ``500``s on the uppercase ``COVERAGEID`` key and
        on ``SUBSETTINGCRS=`` (it wants a lowercase ``coverageID`` and the WCS-1.x
        ``CRS=``). In direct mode ``extra_params`` can override a built-in KVP by key,
        so pass ``extra_params={"coverageID": <id>, "CRS": <crs>}`` to hand such a
        server its exact spelling — the override replaces the built-in rather than
        duplicating it.

        Args:
            endpoint: The WCS service URL, including any server-specific query
                prefix (e.g. ``"https://maps.isric.org/mapserv?map=/map/nitrogen.map"``).
                Catalog / coverage-name routing belongs in the calling layer, not
                here.
            coverage: The coverage identifier as advertised by
                ``GetCapabilities`` (e.g. ``"nitrogen_0-5cm_mean"``). A value the
                server does not advertise raises :class:`ValueError`.
            bbox: ``(minx, miny, maxx, maxy)`` in ``crs`` order (lon/lat for the
                default ``"EPSG:4326"``). ``minx > maxx`` reads as a window crossing
                the antimeridian, the same wrap :meth:`crop` accepts: it is fetched
                as two ``GetCoverage`` requests either side of the 180 degree seam
                and concatenated into one raster whose longitude runs on past it
                (``170 .. 180`` then ``180 .. 190``). Both halves are read off a
                single open connection, so they come from the same source lattice
                and stitch without resampling, and a half that misses the coverage
                is skipped rather than requested. ``output_crs``, ``resolution`` and
                ``output`` are applied once, to the merged raster. In ``direct``
                mode there is no shared connection: the halves are two separate
                ``GetCoverage`` requests, snapped to ``resolution`` so they land on
                one lattice. Pass a ``resolution`` for a wrapping ``direct`` read —
                without one nothing constrains the server to grid the two halves
                alike, and a mismatch is refused rather than stitched.
            crs: CRS of ``bbox``. Defaults to ``"EPSG:4326"``.
            output_crs: Optional CRS to reproject the result into (any form
                :meth:`to_crs` accepts). ``None`` (default) keeps the coverage's
                native CRS.
            resolution: Output pixel size in the units of ``output_crs`` (or the
                native CRS when ``output_crs`` is ``None``). A scalar gives square
                pixels; an ``(x_res, y_res)`` pair gives non-square pixels.
                ``None`` (default) keeps the coverage's native resolution.
            version: Force a WCS protocol version (``"1.0.0"``, ``"2.0.1"``, …).
                ``None`` (default) lets GDAL negotiate from the server's
                capabilities. Note that some MapServer builds silently downgrade a
                requested ``2.0.x`` to ``1.0.0``.
            coverage_crs: The coverage's CRS, used only when the server's
                advertised CRS does not resolve in PROJ (see the CRS-shim note).
                Any proj4 / WKT / authority string ``pyproj`` understands.
            wcs_format: Optional GDAL ``PreferredFormat`` for the ``GetCoverage``
                response (e.g. ``"GEOTIFF_INT16"``). ``None`` lets GDAL pick from
                the coverage's advertised formats.
            output: Optional path to also write the result to as a GeoTIFF. The
                method still returns the :class:`Dataset`.
            resample: Resampling method for the ``output_crs`` / ``resolution``
                warp. Defaults to ``"nearest"``.
            auth: Optional ``(username, password)`` for Basic-authed services.
            timeout: HTTP timeout in seconds for the metadata / coverage
                requests. Defaults to ``60.0``.
            extra_params: Optional extra ``GetCoverage`` query parameters folded
                into the request (a workaround hook for server quirks). In direct
                mode a key that matches a built-in KVP (case-insensitively, with the
                cross-version pairs ``CRS``/``SUBSETTINGCRS`` and
                ``COVERAGE``/``COVERAGEID`` each treated as one) *overrides* it with
                the given spelling and value — e.g. ``{"coverageID": "spaST"}`` sends
                a lowercase key, ``{"CRS": "EPSG:4326"}`` sends the WCS-1.x CRS token
                instead of ``SUBSETTINGCRS``. Non-matching keys are appended in caller
                order (e.g. a ``TIME`` axis). The fixed protocol keys ``SERVICE`` /
                ``VERSION`` / ``REQUEST`` / ``SUBSET`` cannot be overridden and raise
                :class:`ValueError`; because ``SUBSET`` is locked, an additional
                WCS-2.0 ``SUBSET`` axis (e.g. a temporal subset) cannot be added in
                direct mode — use discovery mode for that. Two keys targeting the
                same built-in parameter (e.g. both ``CRS`` and ``SUBSETTINGCRS``) also
                raise.
            direct: When ``True``, skip ``GetCapabilities``/``DescribeCoverage`` and
                issue a KVP ``GetCoverage`` directly — for shim servers that only
                implement ``GetCoverage``. Defaults to ``False`` (full handshake).
            subset_axes: Direct mode, WCS ``2.0.x`` only — the ``(x, y)`` ``SUBSET``
                axis labels. ``None`` (default) derives them from ``crs``
                (``("Long", "Lat")`` for geographic, ``("X", "Y")`` otherwise). These
                defaults are a best-effort guess — direct mode skips the
                ``DescribeCoverage`` that would reveal the coverage's real (case-
                sensitive) axis labels — so MapServer-family shims often need
                ``subset_axes=("x", "y")`` or the server's exact axis names.

        Returns:
            Dataset: The fetched coverage subset.

        Raises:
            ValueError: ``bbox`` is malformed — an inverted *latitude* range still
                counts, since there is no seam in latitude — ``coverage`` is not
                advertised (discovery mode), ``coverage_crs`` cannot be interpreted,
                the requested window exceeds the pixel ceiling
                (:data:`~pyramids.base._coverage.MAX_PX`; a native-resolution read
                over a wide ``bbox`` — pass a coarser ``resolution`` or a smaller
                ``bbox`` to bound it), or (direct mode) the WCS version is
                unsupported, ``1.0.0`` lacks a ``resolution``, or an ``extra_params``
                key targets a locked protocol parameter.
            pyramids.errors.WCSError: The server could not be reached or returned
                an error / a non-raster (``<ows:ExceptionReport>``) body.

        Examples:
            Read a Netherlands subset of SoilGrids nitrogen (its native CRS needs
            the ``coverage_crs`` shim):

            ```python
            >>> ds = Dataset.from_wcs(  # doctest: +SKIP
            ...     "https://maps.isric.org/mapserv?map=/map/nitrogen.map",
            ...     coverage="nitrogen_0-5cm_mean",
            ...     bbox=(5.0, 51.0, 6.0, 52.0),
            ...     coverage_crs="+proj=igh +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +no_defs",
            ... )

            ```

            Direct mode for a ``GetCoverage``-only endpoint (Copernicus EDO/GDO),
            whose ``GetCapabilities``/``DescribeCoverage`` return ``502``/``400``.
            EDO also rejects the spec KVP spellings, so override the coverage key and
            CRS token via ``extra_params`` to send the lowercase ``coverageID`` and
            the WCS-1.x ``CRS=`` it accepts:

            ```python
            >>> ds = Dataset.from_wcs(  # doctest: +SKIP
            ...     "https://drought.emergency.copernicus.eu/api/wcs?map=DO_WCS",
            ...     coverage="spaST",
            ...     bbox=(10.0, 45.0, 15.0, 48.0),
            ...     crs="EPSG:4326",
            ...     version="2.0.0",
            ...     wcs_format="GEOTIFF",
            ...     direct=True,
            ...     extra_params={
            ...         "coverageID": "spaST",
            ...         "CRS": "EPSG:4326",
            ...         "TIME": "2023-06-01",
            ...         "SELECTED_TIMESCALE": "01",
            ...     },
            ... )

            ```

        See Also:
            - :meth:`read_file`: open a raster from a path or URL.
            - :meth:`from_bytes`: open a raster already held in memory.
        """
        return _from_wcs(
            cls,
            endpoint,
            coverage=coverage,
            bbox=bbox,
            crs=crs,
            output_crs=output_crs,
            resolution=resolution,
            version=version,
            coverage_crs=coverage_crs,
            wcs_format=wcs_format,
            output=output,
            resample=resample,
            auth=auth,
            timeout=timeout,
            extra_params=extra_params,
            direct=direct,
            subset_axes=subset_axes,
        )

    @classmethod
    def from_wms(
        cls,
        endpoint: str,
        *,
        layers: str | list[str] | tuple[str, ...],
        bbox: tuple[float, float, float, float],
        crs: str = _DEFAULT_CRS,
        size: tuple[int, int] | None = None,
        resolution: float | tuple[float, float] | None = None,
        image_format: str = "image/png",
        version: str = "1.3.0",
        bands: int = 3,
        output_crs: str | None = None,
        output: str | Path | None = None,
        resample: str = "nearest",
        auth: tuple[str, str] | None = None,
        timeout: float = 60.0,
    ) -> Dataset:
        """Render a WMS ``GetMap`` window into a :class:`Dataset`.

        Fetches a server-rendered map image for ``bbox`` from an OGC Web Map
        Service via GDAL's native WMS driver, and returns it as a georeferenced
        raster. Because WMS renders in the requested ``crs``, the ``bbox`` is the
        request window directly — no client-side reprojection is needed.

        The result is **rendered imagery** (RGB / RGBA pixels), not data values: a
        WMS styles the data server-side. Use :meth:`from_wcs` /
        :meth:`from_ogc_coverages` when you need the underlying coverage values.

        Args:
            endpoint: The WMS base URL, ending with ``?`` or ``&`` so GDAL can
                append the ``GetMap`` query (e.g.
                ``"https://ows.terrestris.de/osm/service?"``). Layer catalogs and
                auth routing belong in the calling layer, not here.
            layers: One layer name, or several to composite, as advertised by the
                service ``GetCapabilities`` (joined with commas for the request).
            bbox: ``(minx, miny, maxx, maxy)`` in ``crs`` order (lon/lat for the
                default ``"EPSG:4326"``). ``minx > maxx`` reads as a window crossing
                the antimeridian, the same wrap :meth:`crop` accepts:
                ``(170, -10, -170, 10)`` is the 20 degrees around Fiji, not the 340
                the corners subtract to. It is served as two ``GetMap`` requests
                either side of the 180 degree seam and stitched into one raster whose
                longitude runs on past it (``170 .. 180`` then ``180 .. 190``);
                ``size`` is the width of the whole result, divided between the halves
                at one shared resolution so the pixel size does not change across the
                seam. Only a geographic ``crs`` has such a seam, so a wrapping bbox
                with a projected one is refused rather than read as inverted.
            crs: CRS of ``bbox`` and of the rendered request. Defaults to
                ``"EPSG:4326"`` (GDAL handles the WMS 1.3.0 lat/lon axis order).
            size: Output image size ``(width, height)`` in pixels. Mutually
                exclusive with ``resolution``; exactly one is required.
            resolution: Output pixel size in ``crs`` units — a scalar (square) or
                ``(x_res, y_res)`` pair — divided into the bbox extent to size the
                image. Mutually exclusive with ``size``. The derived size is capped
                at :data:`~pyramids.base._coverage.MAX_PX` per axis; ``size``
                itself is not, since a number the caller states cannot be amplified
                by a mistake in ``bbox`` the way a derived one can.
            image_format: WMS ``FORMAT`` MIME type. Defaults to ``"image/png"``.
            version: WMS protocol version. Defaults to ``"1.3.0"``.
            bands: Number of bands to request (``3`` RGB, ``4`` RGBA). Defaults to
                ``3``.
            output_crs: Optional CRS to reproject the result into (any form
                :meth:`to_crs` accepts). ``None`` keeps ``crs``.
            output: Optional path to also write the result to as a GeoTIFF.
            resample: Resampling method for the ``output_crs`` warp. Defaults to
                ``"nearest"``.
            auth: Optional ``(username, password)`` for Basic-authed services.
            timeout: HTTP timeout in seconds. Defaults to ``60.0``.

        Returns:
            Dataset: The rendered map window.

        Raises:
            ValueError: ``bbox`` is malformed, ``layers`` is empty, ``size`` /
                ``resolution`` was not given exactly once, or ``resolution`` over
                this ``bbox`` exceeds
                :data:`~pyramids.base._coverage.MAX_PX` on either axis. A wrapping
                ``bbox`` is malformed when ``crs`` is projected, or when a corner
                falls outside ``-180 .. 180`` and "west of the seam" stops meaning
                anything.
            pyramids.errors.WMSError: The server could not be reached or returned a
                non-raster body.

        Examples:
            Render a small OSM window as a 512-px-wide PNG raster:

            ```python
            >>> ds = Dataset.from_wms(  # doctest: +SKIP
            ...     "https://ows.terrestris.de/osm/service?",
            ...     layers="OSM-WMS",
            ...     bbox=(5.0, 51.0, 6.0, 52.0),
            ...     size=(512, 512),
            ... )

            ```

        See Also:
            - :meth:`from_wmts`: the tiled (WMTS) sibling.
            - :meth:`from_wcs`: read coverage *data values* instead of imagery.
        """
        return _from_wms(
            cls,
            endpoint,
            layers=layers,
            bbox=bbox,
            crs=crs,
            size=size,
            resolution=resolution,
            image_format=image_format,
            version=version,
            bands=bands,
            output_crs=output_crs,
            output=output,
            resample=resample,
            auth=auth,
            timeout=timeout,
        )

    @classmethod
    def from_wmts(
        cls,
        endpoint: str,
        *,
        layer: str,
        bbox: tuple[float, float, float, float],
        crs: str = _DEFAULT_CRS,
        tile_matrix_set: str | None = None,
        resolution: float | tuple[float, float] | None = None,
        layer_crs: str | None = None,
        output_crs: str | None = None,
        output: str | Path | None = None,
        resample: str = "nearest",
        auth: tuple[str, str] | None = None,
        timeout: float = 60.0,
    ) -> Dataset:
        """Crop a WMTS tile-pyramid layer to ``bbox`` into a :class:`Dataset`.

        Opens a Web Map Tile Service layer as a full georeferenced tile pyramid
        via GDAL's native WMTS driver, then crops ``bbox`` out of it (reprojecting
        the bbox into the layer's native CRS with ``pyproj``, mirroring
        :meth:`from_wcs`). The result is **rendered imagery** (RGB / RGBA), not data
        values.

        Args:
            endpoint: The WMTS ``GetCapabilities`` URL (e.g.
                ``"https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/1.0.0/WMTSCapabilities.xml"``).
            layer: The layer identifier as advertised by the capabilities document.
                A value the service does not advertise raises :class:`ValueError`
                (with the available layers listed).
            bbox: ``(minx, miny, maxx, maxy)`` in ``crs`` order. ``minx > maxx``
                reads as a window crossing the antimeridian and is read as two crops
                either side of the 180 degree seam, stitched into one raster whose
                longitude continues past it. The seam offset is *measured* in the
                layer's native CRS rather than assumed, so a layer tiled in Web
                Mercator crosses as cleanly as a lon/lat one; a wrapping bbox in a
                projected ``crs`` is still refused, since only lon/lat has the seam.
            crs: CRS of ``bbox``. Defaults to ``"EPSG:4326"``.
            tile_matrix_set: Optional tile-matrix-set id to pin. ``None`` lets GDAL
                pick the layer's default.
            resolution: Output pixel size in the layer's native CRS units — GDAL
                reads from the matching overview level. ``None`` (default) uses the
                finest level, which can be **very large** for a wide bbox; pass
                ``resolution`` to coarsen a large area.
            layer_crs: The layer's CRS, used only when the WMTS layer opens without
                a resolvable spatial reference (any proj4 / WKT / authority string).
            output_crs: Optional CRS to reproject the result into. ``None`` keeps
                the layer's native CRS.
            output: Optional path to also write the result to as a GeoTIFF.
            resample: Resampling method for the crop / warp. Defaults to
                ``"nearest"``.
            auth: Optional ``(username, password)`` for Basic-authed services.
            timeout: HTTP timeout in seconds. Defaults to ``60.0``.

        Returns:
            Dataset: The cropped WMTS window.

        Raises:
            ValueError: ``bbox`` is malformed -- including a wrapping ``bbox`` with
                a projected ``crs`` or a corner outside ``-180 .. 180`` -- ``layer``
                is not advertised, ``layer_crs`` cannot be interpreted, or the
                requested window exceeds the pixel ceiling
                (:data:`~pyramids.base._coverage.MAX_PX`; a finest-level read over a
                wide ``bbox`` — pass a coarser ``resolution`` or a smaller ``bbox``
                to bound it).
            pyramids.errors.WMSError: The server could not be reached or the tile
                read failed.

        Examples:
            Crop a NASA GIBS true-colour window (coarsened to ~0.01° pixels):

            ```python
            >>> ds = Dataset.from_wmts(  # doctest: +SKIP
            ...     "https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/1.0.0/WMTSCapabilities.xml",
            ...     layer="MODIS_Terra_CorrectedReflectance_TrueColor",
            ...     bbox=(5.0, 51.0, 6.0, 52.0),
            ...     resolution=0.01,
            ... )

            ```

        See Also:
            - :meth:`from_wms`: the untiled (WMS ``GetMap``) sibling.
            - :meth:`from_wcs`: read coverage *data values* instead of imagery.
        """
        return _from_wmts(
            cls,
            endpoint,
            layer=layer,
            bbox=bbox,
            crs=crs,
            tile_matrix_set=tile_matrix_set,
            resolution=resolution,
            layer_crs=layer_crs,
            output_crs=output_crs,
            output=output,
            resample=resample,
            auth=auth,
            timeout=timeout,
        )

    @classmethod
    def from_ogc_coverages(
        cls,
        endpoint: str,
        *,
        coverage: str,
        bbox: tuple[float, float, float, float],
        output_crs: str | None = None,
        resolution: float | tuple[float, float] | None = None,
        coverage_crs: str | None = None,
        output: str | Path | None = None,
        resample: str = "nearest",
        auth: tuple[str, str] | None = None,
        timeout: float = 60.0,
    ) -> Dataset:
        """Read a coverage subset from an **OGC API – Coverages** service.

        Fetches a windowed subset of a coverage from an OGC API – Coverages
        service and returns it as a :class:`Dataset`. OGC API – Coverages is the
        modern REST/JSON successor to WCS: a landing page links to
        ``/collections`` and each coverage exposes ``/collections/{id}/coverage``
        with format negotiation. The transport is GDAL's native ``OGCAPI`` driver,
        so discovery, GeoTIFF negotiation and the windowed read happen inside GDAL;
        the caller supplies a single lon/lat ``bbox`` (plus optional ``resolution``
        and ``output_crs``). The driver exposes the coverage as an unbounded virtual
        raster, so the ``bbox`` is applied at read time as a native-CRS ``projWin``
        window (not passed through as a service-side ``bbox`` subset). This is the
        OGC-API-era sibling of :meth:`from_wcs`.

        A ``bbox`` is **required**. The driver exposes the coverage as an unbounded
        virtual raster, so a windowless read is impossible; pyramids projects the
        lon/lat ``bbox`` into the coverage's native CRS and reads it with an
        explicit output-size cap so the fetch always stays bounded.

        The ``coverage`` is validated against a (cached) ``/collections`` document
        so an unadvertised coverage fails fast with a clear :class:`ValueError`
        rather than an opaque driver error.

        Args:
            endpoint: The OGC API landing-page / base URL (e.g.
                ``"https://maps.gnosis.earth/ogcapi"``). Catalog / coverage-name
                routing belongs in the calling layer, not here.
            coverage: The coverage identifier as advertised by ``/collections``
                (e.g. ``"SRTM_ViewFinderPanorama"``). A value the service does not
                advertise raises :class:`ValueError`.
            bbox: **Required** ``(minx, miny, maxx, maxy)`` spatial subset in
                **lon/lat (CRS84)**. It is projected into the coverage's native CRS
                and read as a bounded, size-capped window; an unbounded full read is
                not supported (the virtual raster spans the whole coverage).
                ``minx > maxx`` reads as a subset crossing the antimeridian, as in
                :meth:`from_wcs`, and is read as two windows either side of the 180
                degree seam. With no ``resolution`` the two are sized *together* —
                the combined span is capped once and the resulting pixel size
                applied to both — because sizing each half against the cap on its
                own gives them different pixel sizes and row counts, which cannot be
                concatenated at all.
            output_crs: Optional CRS to reproject the result into (any form
                :meth:`to_crs` accepts). ``None`` (default) keeps the coverage's
                native CRS.
            resolution: Approximate pixel size of the read window, in the units of
                the coverage's **native CRS** (CRS84 degrees by default). A scalar
                gives square pixels; an ``(x_res, y_res)`` pair gives non-square
                pixels; every axis must be strictly positive (:class:`ValueError`
                otherwise). The window size is ``round(span / resolution)`` per
                axis, so the realised cell size equals ``resolution`` exactly only
                when ``span / resolution`` is integral and is otherwise the nearest
                whole-pixel fit. ``None`` (default) caps the longer side of the
                window at 1024 px (preserving the bbox aspect ratio). A window
                larger than 25000 px on either side is rejected with
                :class:`ValueError`. When ``output_crs`` is set, ``resolution``
                sizes the native-CRS read; the reprojected output's pixel size is
                then chosen by the warp.
            coverage_crs: The coverage's CRS, used only when the service's
                advertised CRS does not resolve in PROJ so GDAL opens the coverage
                with no spatial reference. Any proj4 / WKT / authority string
                ``pyproj`` understands. ``None`` (default) relies on the CRS the
                service advertises. Mirrors :meth:`from_wcs`.
            output: Optional path to also write the result to as a GeoTIFF. The
                method still returns the :class:`Dataset`.
            resample: Resampling method for the ``output_crs`` reprojection.
                Defaults to ``"nearest"``.
            auth: Optional ``(username, password)`` for Basic-authed services.
            timeout: HTTP timeout in seconds for the metadata / coverage requests
                (whole seconds; a value below 1 is clamped to 1). Defaults to
                ``60.0``.

        Returns:
            Dataset: The fetched coverage subset.

        Raises:
            ValueError: ``bbox`` is malformed — an inverted *latitude* range
                still counts, since there is no seam in latitude — ``coverage`` is
                not advertised, or ``coverage_crs`` cannot be interpreted.
            pyramids.errors.OGCAPIError: The service could not be reached or
                returned an error / a non-raster body.

        Examples:
            Read a small bbox subset of a public coverage (network call — skipped
            in doctests):

            ```python
            >>> ds = Dataset.from_ogc_coverages(  # doctest: +SKIP
            ...     "https://maps.gnosis.earth/ogcapi",
            ...     coverage="SRTM_ViewFinderPanorama",
            ...     bbox=(5.0, 51.0, 6.0, 52.0),
            ... )

            ```

        See Also:
            - :meth:`from_wcs`: the classic WCS sibling.
            - :meth:`pyramids.feature.FeatureCollection.from_ogc_features`: the OGC
              API – Features (vector) sibling.
            - :meth:`read_file`: open a raster from a path or URL.
        """
        return _from_ogc_coverages(
            cls,
            endpoint,
            coverage=coverage,
            bbox=bbox,
            output_crs=output_crs,
            resolution=resolution,
            coverage_crs=coverage_crs,
            output=output,
            resample=resample,
            auth=auth,
            timeout=timeout,
        )

    def copy(self, path: str | Path | None = None) -> Dataset:
        """Deep copy.

        Args:
            path (str, optional):
                Destination for the copy. `None` (default) copies into memory
                with the `MEM` driver. Otherwise the extension alone selects
                the output format (`.tif` -> GTiff, `.nc` -> netCDF,
                `.png` -> PNG, …), so `copy` doubles as a format conversion
                and is not GeoTIFF-only. The copy is made with `CreateCopy`,
                so a write-by-copy-only format such as PNG or JPEG is accepted
                here even though the `Create`-based constructors
                (`from_array`, `create_empty`) refuse it.

        Returns:
            Dataset: An independent copy. Access mode of the returned
            Dataset:

            * `path is None` (in-memory copy) → `"write"`. The copy is a
                fresh MEM raster that nothing else references, so refusing
                writes on it protects nothing: the source file is untouched
                either way. Propagating the source's mode instead meant a
                `copy()` taken specifically to get a mutable working copy of
                a read-only file could not be written to, and the resulting
                `ReadOnlyError` advised reopening the *source* with
                `read_only=False`, which is not what the caller wanted.
            * `path is not None` and the format supports `Create`
                (GTiff, netCDF, HFA, …) → `"write"`, because the caller
                has just made a new file they presumably want to
                populate.
            * `path is not None` and the format is write-by-copy only
                (`.png`, `.jpg` / `.jpeg`, `.jp2` / `.j2k`, `.asc`) →
                `"read_only"`. `CreateCopy` hands back a read-only
                dataset for those, so claiming otherwise would let a
                write fail inside GDAL instead of raising
                :class:`~pyramids.errors.ReadOnlyError` here.

        Raises:
            DriverNotExistError: `path` has no extension, or one the driver
                catalog does not know.
            FileFormatNotSupportedError: `path` names a format that writes a
                reference rather than a self-contained raster (`.vrt`), which
                would produce a file GDAL cannot reopen.

        Examples:
            - Copy into memory and edit the copy without touching the source:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> src = Dataset.from_array(
                ...     np.zeros((3, 4), dtype="int16"),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ... )
                >>> clone = src.copy()
                >>> clone.io.write_array(np.full((3, 4), 7, dtype="int16"))
                >>> int(clone.io.read_array().max()), int(src.io.read_array().max())
                (7, 0)

                ```
            - The destination extension picks the format, so a copy can convert:
                ```python
                >>> import os, tempfile
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> src = Dataset.from_array(
                ...     np.arange(12, dtype="uint8").reshape(3, 4),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ...     no_data_value=None,
                ... )
                >>> out = os.path.join(tempfile.mkdtemp(), "converted.png")
                >>> png = src.copy(out)
                >>> png.raster.GetDriver().ShortName
                'PNG'
                >>> png.close()

                ```
        """
        if path is None:
            path = ""
            driver = MEMORY_DRIVER
            # A MEM copy is a fresh buffer nothing else holds, so it is always
            # writable. Carrying the source's read-only flag over made the copy
            # useless for the case it exists to serve: getting a mutable working
            # copy of a read-only file.
            new_access = "write"
        else:
            # From the extension, not hardcoded: `copy(path="x.nc")` produced a
            # GTiff carrying a netCDF name. `for_copy` because this writes
            # with CreateCopy, which copy-only formats support.
            driver = resolve_output_driver(path, for_copy=True)
            # A copy-only driver returns a read-only handle, so claiming
            # "write" here meant `write_array` leaked a raw GDAL error past
            # the package's own ReadOnlyError guard.
            new_access = "write" if copy_yields_writable(driver) else "read_only"

        src = gdal.GetDriverByName(driver).CreateCopy(str(path), self._raster)
        return Dataset(src, access=new_access)

    def close(self) -> None:
        """Close the dataset.

        Safe to call multiple times — subsequent calls after the first are no-ops.

        Also releases the per-thread file manager created by
        ``read_array(threadsafe=True)``: the calling thread's handle is
        closed eagerly and the manager reference is dropped, so handles
        held by other (finished) threads are released with it. Without
        this, lingering read-only handles would keep the file locked on
        Windows after ``close()``.
        """
        if self._raster is not None:
            self._raster.FlushCache()
            self._raster = None
        manager = getattr(self, "_thread_manager", None)
        if manager is not None:
            manager.close()
            self._thread_manager = None

    @staticmethod
    def _create_dataset(
        cols: int,
        rows: int,
        bands: int,
        dtype: int,
        path: str | Path | None = None,
        options: list[str] | None = None,
    ) -> gdal.Dataset:
        """Create a GDAL driver.

            creates a driver and save it to disk and in memory if the path is not given.

        Args:
            cols (int):
                Number of columns.
            rows (int):
                Number of rows.
            bands (int):
                Number of bands.
            dtype:
                GDAL data type.
            path (str):
                Destination, which alone selects the driver: `None` builds in
                memory (MEM), otherwise the extension decides via
                :func:`~pyramids.dataset._driver.resolve_output_driver`.
            options (list[str] | None):
                GDAL creation options for the disk driver (e.g.
                ``["TILED=YES", "SPARSE_OK=TRUE", "BIGTIFF=YES"]``). When
                `None` (default), GTiff falls back to ``["COMPRESS=LZW"]`` —
                the historical behaviour — and every other disk driver gets an
                empty list. Must not be given without a `path`: the MEM driver
                takes no creation options, so they would be silently dropped.

        Returns:
            gdal.Dataset: The freshly allocated GDAL dataset — in memory when
            `path` is `None`, otherwise created on disk by the driver the
            extension selected.

        Raises:
            ValueError: `options` is given without a `path`.
            DriverNotExistError: `path` has no extension, or one the driver
                catalog does not know.
            FileFormatNotSupportedError: `path`'s extension maps to a
                write-by-copy-only format, which has no working `Create`.
        """
        if path is None and options is not None:
            raise ValueError(
                "creation options need a path to write to; pass path='out.tif' for a "
                "disk-backed raster, or drop the options for an in-memory one (the "
                "MEM driver takes none, so they would be silently dropped)."
            )
        driver = resolve_output_driver(path)
        if path is None:
            dataset = gdal.GetDriverByName(driver).Create("", cols, rows, bands, dtype)
        else:
            if options is not None:
                # Callers that need tiled / sparse / BigTIFF output (e.g.
                # create_empty) pass their own options.
                creation_options = options
            else:
                creation_options = default_creation_options(driver)
            dataset = gdal.GetDriverByName(driver).Create(
                str(path), cols, rows, bands, dtype, creation_options
            )
        return dataset

    @classmethod
    def _concrete_cls(cls) -> type[Dataset]:
        """The concrete class to instantiate when wrapping a newly built GDAL dataset.

        A creation entry point (`create`, `empty_like`, `from_features`, …) builds a raw
        GDAL handle and wraps it with this class. `Dataset` wraps it as itself; `NetCDFBase`
        overrides this to return `NetCDF`, so the inherited constructors yield the
        concrete type the API-1 split (#614) promises rather than a bare `NetCDFBase` — which
        would also trip the "directly constructing NetCDFBase" deprecation (#1754).
        """
        return cls

    @classmethod
    def _build_dataset(
        cls,
        cols: int,
        rows: int,
        bands: int,
        dtype: int,
        geo: tuple,
        crs: str,
        no_data_value: Any | None = DEFAULT_NO_DATA_VALUE,
        path: str | Path | None = None,
        access: str = "write",
        array: np.ndarray | None = None,
        options: list[str] | None = None,
    ) -> Dataset:
        """Build a Dataset: allocate, set geo/CRS, optionally fill no-data, optionally write.

        Single canonical factory for raster construction. Consolidates the
        ``_create_dataset + SetGeoTransform + SetProjection + wrap +
        _set_no_data_value (+ WriteArray)` pattern that `create``,
        `from_array`, `dataset_like`, and the per-op factories
        across `Spatial` / `Analysis` all need.

        Args:
            cols: Number of columns.
            rows: Number of rows.
            bands: Number of bands.
            dtype: GDAL data type code.
            geo: Geotransform tuple
                `(top_left_x, pixel_w, row_skew, top_left_y, col_skew,
                pixel_h)`.
            crs: Projection as WKT string.
            no_data_value: No-data value. Scalar (broadcast to all bands)
                or list (one per band). Pass `None` to skip the
                `_set_no_data_value` call so bands have no no-data
                sentinel — the same behaviour the public `create`
                factory exposes.
            path: Destination, which alone selects the driver. `None`
                (default) keeps the dataset in memory (MEM); otherwise the
                extension decides.
            access: Access mode for the Dataset wrapper. Default `"write"`.
                Note: MEM driver datasets can be written to regardless
                of access mode since the access flag is enforced at the
                pyramids level, not by GDAL.
            array: Optional numpy array to write into the bands after
                construction. When the array is 2-D it goes to band 1;
                when 3-D, `array[i, :, :]` goes to band `i+1`. The
                caller is responsible for matching `array.shape` to
                `bands x rows x cols` (or `rows x cols` for a
                single-band array). Default `None` (allocate but
                don't write).
            options: GDAL creation options forwarded to
                :meth:`_create_dataset` for disk drivers (e.g. the
                tiled / sparse / BigTIFF set used by :meth:`create_empty`).
                `None` (default) keeps the historical ``["COMPRESS=LZW"]``
                for GTiff and is ignored by the MEM driver.

        Returns:
            Dataset: A fully configured Dataset object.
        """
        dst = cls._create_dataset(cols, rows, bands, dtype, path=path, options=options)
        dst.SetGeoTransform(geo)
        dst.SetProjection(crs)
        dst_obj = cls._concrete_cls()(dst, access=access)
        if no_data_value is not None:
            dst_obj._set_no_data_value(no_data_value=no_data_value)
        if array is not None:
            if array.ndim == 2:
                dst_obj.raster.GetRasterBand(1).WriteArray(array)
            else:
                for i in range(bands):
                    dst_obj.raster.GetRasterBand(i + 1).WriteArray(array[i, :, :])
            dst_obj._raster.FlushCache()
        return dst_obj

    @classmethod
    def create(
        cls,
        rows: int,
        columns: int,
        dtype: str = "float32",
        bands: int = 1,
        *,
        geo_ref: GeoReference | None = None,
        no_data_value: Any = DEFAULT_NO_DATA_VALUE,
        path: str | Path | None = None,
        options: list[str] | None = None,
    ) -> Dataset:
        """Allocate a new raster from explicit dimensions.

        The single dimensions-first factory (``create_empty`` is a deprecated alias of this
        method). A never-written cell reads back as ``no_data_value``: the sentinel is stamped
        on every band at creation, and with a ``.tif`` path the file is **tiled, sparse, and
        BigTIFF** (see :data:`OUT_OF_CORE_CREATION_OPTIONS`), so a 50 000 x 50 000 float32
        raster is allocated in O(1) RAM, never-written blocks cost no disk, and writes past the
        4 GB classic-TIFF ceiling succeed. Scatter result windows in with
        ``write_array(array, window=Window(col_off, row_off, cols, rows))``.

        Args:
            rows: Number of rows.
            columns: Number of columns.
            dtype: NumPy dtype name for the bands (e.g. ``"float32"``, ``"int16"``). Default
                ``"float32"``.
            bands: Number of bands. Default 1.
            geo_ref: How the raster maps to space — an affine ``geo`` transform, or a
                ``top_left_corner`` + ``cell_size``, plus the ``epsg``. Optional: `None`
                (default) — or a reference carrying *no* transform at all, such as
                ``GeoReference(epsg=3857)`` — keeps the identity transform
                ``(0.0, 1.0, 0.0, 0.0, 0.0, -1.0)``. A **partially** specified reference (a
                ``top_left_corner`` without a ``cell_size`` or the reverse) raises rather than
                silently discarding the supplied half. ``epsg`` itself defaults to 4326.
            no_data_value: No-data sentinel stamped on every band at creation. Default
                :data:`DEFAULT_NO_DATA_VALUE`, so unwritten blocks read back as no-data rather
                than 0. Passing ``None`` skips the fill and stamps no sentinel, which opts out
                of that guarantee (a sparse GTiff's unwritten blocks then read back as **0**);
                a GTiff target then emits a :class:`NoDataSentinelWarning`.
            path: Destination, which alone decides the driver. `None` (default) builds an
                in-memory ``"MEM"`` raster; otherwise the extension selects the format
                (``.tif`` -> GTiff, ``.nc`` -> netCDF, …). The sparse / tiled / BigTIFF
                defaults apply only when the path resolves to GTiff.
            options: GDAL creation options. `None` (default) uses
                :data:`OUT_OF_CORE_CREATION_OPTIONS` for GTiff. Forwarded to whichever disk
                driver the extension selects; passing `options` without a `path` raises rather
                than silently dropping them.

        Returns:
            Dataset: A new raster whose bands read back as `no_data_value` before any write.

        Raises:
            ValueError: ``options`` is given without a ``path``; or `geo_ref` is partially
                specified (one half of the ``top_left_corner`` / ``cell_size`` pair).
            DriverNotExistError: `path` has no extension, or one the driver catalog does not
                know.
            FileFormatNotSupportedError: `path`'s extension maps to a write-by-copy-only format
                such as PNG, which cannot be built with ``Create``.

        Examples:
            - Create a raster and read its stamped no-data back:
                ```python
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.create(
                ...     3, 4,
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 3.0, 0.0, -1.0)),
                ...     no_data_value=-9999.0,
                ... )
                >>> (ds.rows, ds.columns, ds.band_count)
                (3, 4, 1)
                >>> float(ds.io.read_array()[0, 0])
                -9999.0

                ```
            - Place it with a corner and a cell size instead of a transform:
                ```python
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.create(
                ...     2, 2, "int16", 1,
                ...     geo_ref=GeoReference(
                ...         top_left_corner=(10.0, 50.0), cell_size=0.5, epsg=4326
                ...     ),
                ... )
                >>> tuple(ds.geotransform)
                (10.0, 0.5, 0.0, 50.0, 0.0, -0.5)
                >>> ds.epsg
                4326

                ```

        See Also:
            - :meth:`empty_like`: Allocate a raster shaped like an existing template.
            - :meth:`from_array`: Build a raster around an array you already have.
        """
        # Creation options apply only to a disk driver (path given); the MEM driver takes none.
        # Reject explicit options that would be dropped rather than silently ignoring them.
        if options is not None and path is None:
            raise ValueError(
                "create received `options` but no `path`: GDAL creation options apply only "
                "to a disk driver. Pass a `path`, or drop `options` for the in-memory MEM "
                "raster."
            )
        # Only a sparse GTiff reads back 0 (not no-data) for a never-written block, so the
        # opt-out warning is specific to that target.
        if no_data_value is None and _resolves_to_gtiff(path):
            warnings.warn(
                "create(no_data_value=None) on a GTiff target stamps no no-data sentinel, so "
                "unwritten sparse blocks read back as 0, not no-data. Pass a no_data_value to "
                "keep the 'unwritten == no-data' guarantee.",
                NoDataSentinelWarning,
                stacklevel=2,
            )
        gdal_dtype = numpy_to_gdal_dtype(dtype)
        # A geo_ref carrying no transform at all keeps the identity one rather than raising; a
        # half-filled pair is left to resolve_geotransform() to reject (see from_array).
        geo_ref = geo_ref if geo_ref is not None else GeoReference()
        if (
            geo_ref.geo is None
            and geo_ref.top_left_corner is None
            and geo_ref.cell_size is None
        ):
            geo_ref = replace(geo_ref, geo=_IDENTITY_GEO)
        crs_wkt = _crs_wkt_from_epsg(geo_ref.epsg)
        geotransform = geo_ref.resolve_geotransform()
        # The tiled / sparse / BigTIFF defaults are GTiff-specific.
        if options is None and _resolves_to_gtiff(path):
            options = list(OUT_OF_CORE_CREATION_OPTIONS)
        return cls._build_dataset(
            columns,
            rows,
            bands,
            gdal_dtype,
            geotransform,
            crs_wkt,
            no_data_value,
            path=path,
            options=options,
            array=None,
        )

    @classmethod
    def create_empty(
        cls,
        rows: int,
        cols: int,
        *,
        bands: int = 1,
        dtype: str = "float32",
        geo_ref: GeoReference | None = None,
        no_data_value: Any = DEFAULT_NO_DATA_VALUE,
        path: str | Path | None = None,
        options: list[str] | None = None,
    ) -> Dataset:
        """Allocate an empty, header-only raster (deprecated).

        .. deprecated::
            Use :meth:`create` instead — it is now the single dimensions-first factory with
            the identical behaviour (a stamped no-data sentinel, out-of-core sparse/tiled/
            BigTIFF GTiff defaults, and an optional ``geo_ref``). This method forwards to it
            and will be removed in a future release. The only spelling difference is ``cols``
            here vs ``columns`` on :meth:`create`.

        Args:
            rows: Number of rows.
            cols: Number of columns (``create`` spells this ``columns``).
            bands: Number of bands. Default 1.
            dtype: NumPy dtype name for the bands. Default ``"float32"``.
            geo_ref: Optional georeferencing; see :meth:`create`.
            no_data_value: No-data sentinel. Default :data:`DEFAULT_NO_DATA_VALUE`.
            path: Destination; `None` (default) builds an in-memory raster.
            options: GDAL creation options (requires a `path`).

        Returns:
            Dataset: The raster built by :meth:`create`.

        See Also:
            - :meth:`create`: The replacement factory this forwards to.
            - :meth:`empty_like`: Allocate a raster shaped like an existing template.
        """
        warnings.warn(
            "Dataset.create_empty is deprecated and will be removed in a future release; use "
            "Dataset.create(rows, columns, ...) instead (identical behaviour; `cols` is "
            "spelled `columns` there).",
            DeprecationWarning,
            stacklevel=2,
        )
        return cls.create(
            rows,
            cols,
            bands=bands,
            dtype=dtype,
            geo_ref=geo_ref,
            no_data_value=no_data_value,
            path=path,
            options=options,
        )

    @classmethod
    def empty_like(
        cls,
        template: Dataset,
        *,
        dtype: str | None = None,
        bands: int | None = None,
        no_data_value: Any = INHERIT_NO_DATA,
        path: str | Path | None = None,
        options: list[str] | None = None,
    ) -> Dataset:
        """Allocate an empty raster aligned to a template's geo / epsg / shape / nodata.

        The header-only sibling of :meth:`dataset_like` — same spatial
        footprint as `template` (geotransform, CRS, rows, columns, no-data),
        but **no array is written**, so it can allocate an out-of-core output
        the size of an input DEM without materialising it. The driver comes
        from `path`: MEM when it is `None`, otherwise whatever the extension
        selects. A `.tif` destination additionally gets the tiled / sparse /
        BigTIFF defaults in :data:`OUT_OF_CORE_CREATION_OPTIONS`.

        Args:
            template: Source raster whose geotransform, CRS, shape, and
                no-data value the output copies.
            dtype: NumPy dtype name for the output bands. `None` (default)
                reuses the template's dtype.
            bands: Number of output bands. `None` (default) reuses the
                template's band count.
            no_data_value: No-data sentinel for the output. Default inherits
                from the template: when the band count is unchanged and every
                template band has a sentinel, the **per-band** no-data values
                are preserved; otherwise (a `bands` override, or a template
                band with no sentinel) the template's first-band value is used.
                Pass an explicit scalar or per-band list to override. If this
                resolves to ``None`` (passed explicitly, or inherited from a
                template with no no-data set), no sentinel is stamped and a
                sparse GTiff's unwritten blocks read back as **0**, not no-data;
                a path that resolves to GTiff emits a
                :class:`NoDataSentinelWarning` (the in-RAM MEM result and the
                other, non-sparse disk drivers do not warn).
            path: Destination, which alone decides the driver. `None`
                (default) keeps the raster in memory (MEM); otherwise the
                extension selects the format (`.tif` -> GTiff, `.nc` ->
                netCDF, ...).
            options: GDAL creation options forwarded to the disk driver.
                `None` (default) uses :data:`OUT_OF_CORE_CREATION_OPTIONS`,
                but only when the path resolves to GTiff — those options are
                GTiff-specific, so any other disk driver gets none. Passing
                `options` without a `path` raises rather than silently
                dropping them.

        Returns:
            Dataset: An empty raster matching the template's footprint.

        Raises:
            ValueError: `options` is given without a `path` (creation
                options apply only to a disk driver).
            DriverNotExistError: `path` has no extension, or one the driver
                catalog does not know.
            FileFormatNotSupportedError: `path`'s extension maps to a
                write-by-copy-only format, which cannot be allocated with
                `Create`.

        Examples:
            - Allocate an empty raster shaped like an existing one, with a
              different dtype:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> template = Dataset.from_array(
                ...     np.ones((3, 4, 5), dtype="float32"),
                ...     no_data_value=-9999.0,
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 10.0), cell_size=0.5, epsg=4326),
                ... )
                >>> out = Dataset.empty_like(template, dtype="int16")
                >>> (out.rows, out.columns, out.band_count, out.epsg)
                (4, 5, 3, 4326)
                >>> out.geotransform == template.geotransform
                True

                ```
            - Reduce the band count and inherit the template's no-data value,
              then confirm the empty output reads back as no-data:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> template = Dataset.from_array(
                ...     np.ones((3, 4, 4), dtype="float32"),
                ...     no_data_value=-9999.0,
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 10.0), cell_size=1.0, epsg=4326),
                ... )
                >>> out = Dataset.empty_like(template, bands=1)
                >>> out.band_count
                1
                >>> float(out.no_data_value[0])
                -9999.0

                ```

        See Also:
            - :meth:`create_empty`: Allocate an empty raster from explicit
              dimensions / CRS instead of copying a template.
            - :meth:`dataset_like`: The array-writing sibling — copies the
              template footprint *and* writes a supplied array.
            - :meth:`write_array`: Scatter a window into the allocated raster.
        """
        if options is not None and path is None:
            raise ValueError(
                "empty_like received `options` but no `path`: GDAL creation options "
                "apply only to a disk driver. Pass a `path`, or drop "
                "`options` for the in-memory MEM raster."
            )
        gdal_dtype = (
            template.gdal_dtype[0] if dtype is None else numpy_to_gdal_dtype(dtype)
        )
        n_bands = template.band_count if bands is None else bands
        if no_data_value is not INHERIT_NO_DATA:
            nodata = no_data_value
        else:
            template_nd = template.no_data_value
            # Preserve the template's per-band sentinels when the band count is
            # unchanged and every band actually has one; otherwise (band-count
            # override, or a band with no sentinel) fall back to band 0's value.
            if bands is None and all(v is not None for v in template_nd):
                nodata = list(template_nd)
            else:
                nodata = template_nd[0]
        # Warn only for a GTiff target, the only one whose unwritten sparse
        # blocks read back as 0 when no sentinel is stamped. An in-RAM MEM
        # result (no path) is dense, and the other disk drivers are not sparse,
        # so the stated reason would not apply to them.
        if nodata is None and _resolves_to_gtiff(path):
            warnings.warn(
                "empty_like produced a GTiff raster with no no-data sentinel "
                "(no_data_value resolved to None, explicitly or inherited from a "
                "template with no no-data), so unwritten sparse blocks read back as "
                "0, not no-data. Pass no_data_value to keep the 'unwritten == "
                "no-data' guarantee.",
                NoDataSentinelWarning,
                stacklevel=2,
            )
        # The tiled / sparse / BigTIFF defaults are GTiff-specific, so apply them
        # only when the path actually resolves to GTiff — matching `create_empty`.
        # Hardcoding "GTiff for any path" was harmless while the driver was
        # passed down explicitly; now that it comes from the extension, a `.nc`
        # destination really is netCDF and must not be handed GTiff options.
        if options is None and _resolves_to_gtiff(path):
            options = list(OUT_OF_CORE_CREATION_OPTIONS)
        return cls._build_dataset(
            template.columns,
            template.rows,
            n_bands,
            gdal_dtype,
            template.geotransform,
            template.crs,
            nodata,
            path=path,
            options=options,
            array=None,
        )

    @classmethod
    def from_features(
        cls,
        features: FeatureCollection,
        *,
        cell_size: Any | None = None,
        template: Dataset | None = None,
        snap_to_template: bool = False,
        column_name: str | list[str] | None = None,
    ) -> Dataset:
        """Rasterize a :class:`FeatureCollection` into a new :class:`Dataset`.

        Burns the values from `column_name` (or every attribute
        column if `None`) into a single-band or multi-band raster.
        When a `template` Dataset is given, the output adopts its
        geotransform, cell size, row/column count, and no-data value —
        the vector is burned onto the template's fixed grid, so features
        outside it are clipped. With `snap_to_template=True` the template
        supplies only the cell size and grid alignment while the extent is
        cropped to the features (snapped onto the template's grid lines),
        giving a small raster co-registered with the template. Otherwise
        `cell_size` controls the resolution and the extent is derived from
        :attr:`FeatureCollection.total_bounds`.

        Args:
            features (FeatureCollection):
                The vector to rasterize.
            cell_size (int | float | None):
                Cell size for the new raster. Required unless
                `template` is given.
            template (Dataset | None):
                Optional template raster. When supplied, the output
                inherits its geotransform and no-data value. Features
                that fall entirely outside the template extent, or an
                empty FeatureCollection, produce an all-nodata raster
                and emit a `UserWarning` (#46); use `cell_size` instead
                to size the output to the features.
            snap_to_template (bool):
                When `True` (requires `template`), keep the template's
                cell size and grid alignment but size the output to the
                features' bounds snapped outward onto the template's grid
                lines — a small raster that still co-registers with the
                template pixel-for-pixel (#46). Requires a square,
                axis-aligned template and features with valid (non-NaN)
                geometry bounds. The output is sized to the features, so a
                fine-celled template with far-apart features can allocate a
                large raster.
            column_name (str | list[str] | None):
                Attribute column(s) to burn as band values. `None`
                burns every non-geometry column as a separate band.
                Mixed-dtype column lists are promoted to the smallest
                numpy dtype that holds every selected column without
                lossy cast (numpy result-type rules).

        Returns:
            Dataset: The burned raster.

        Raises:
            ValueError: `cell_size` missing or non-positive,
                `column_name` empty or referencing missing columns,
                `snap_to_template` set without a `template`, or (in snap
                mode) a rotated / non-square template or features with no
                valid (non-NaN) geometry bounds.
            TypeError: `template` is not a Dataset, or
                `column_name` is not `str` / `list` / `None`.
            CRSError: `features.epsg` is `None`, or
                `template.epsg!= features.epsg`.

        Examples:
            - `cell_size` sizes the output to the feature bounds:

              ```python
              >>> import geopandas as gpd
              >>> from shapely.geometry import box
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> from pyramids.feature import FeatureCollection
              >>> gdf = gpd.GeoDataFrame(
              ...     {"class_id": [7]},
              ...     geometry=[box(0.0, 0.0, 3.0, 3.0)],
              ...     crs="EPSG:4326",
              ... )
              >>> raster = Dataset.from_features(
              ...     FeatureCollection(gdf), cell_size=1.0, column_name="class_id"
              ... )
              >>> (raster.rows, raster.columns)
              (3, 3)
              >>> int(raster.io.read_array().max())
              7

              ```

            - A `template` burns onto its fixed grid, so the output adopts the template's
              shape (features outside it would warn and yield all-nodata — see #46):

              ```python
              >>> import numpy as np
              >>> template = Dataset.from_array(
              ...     np.zeros((5, 5), dtype="int32"),
              ...     geo_ref=GeoReference(top_left_corner=(0.0, 5.0), cell_size=1.0, epsg=4326),
              ... )
              >>> inside = FeatureCollection(
              ...     gpd.GeoDataFrame(
              ...         {"class_id": [7]},
              ...         geometry=[box(1.0, 1.0, 4.0, 4.0)],
              ...         crs="EPSG:4326",
              ...     )
              ... )
              >>> burned = Dataset.from_features(
              ...     inside, template=template, column_name="class_id"
              ... )
              >>> (burned.rows, burned.columns)
              (5, 5)

              ```

            - `snap_to_template=True` keeps the template's grid but crops to the features,
              so the output is small yet co-registered (its origin is on the template's
              grid lines):

              ```python
              >>> snapped = Dataset.from_features(
              ...     inside,
              ...     template=template,
              ...     snap_to_template=True,
              ...     column_name="class_id",
              ... )
              >>> (snapped.rows, snapped.columns)
              (3, 3)
              >>> snapped.top_left_corner
              (1.0, 4.0)

              ```
        """
        return rasterize_features(
            features,
            cls,
            cell_size=cell_size,
            template=template,
            snap_to_template=snap_to_template,
            column_name=column_name,
        )

    @classmethod
    def from_points(
        cls,
        points: FeatureCollection,
        value_column: str,
        *,
        algorithm: str = "invdist:power=2.0:smoothing=0.0",
        cell_size: float | None = None,
        width: int | None = None,
        height: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        epsg: Any | None = None,
    ) -> Dataset:
        """Interpolate scattered point samples onto a regular grid (``gdal.Grid``).

        The GDAL-native equivalent of ``gdal_grid`` — turns an irregular point
        layer (gauge readings, soundings, station observations) into a
        continuous single-band raster. The output extent defaults to the points'
        bounding box and the resolution is set by ``cell_size`` (or an explicit
        ``width``/``height``).

        Args:
            points (FeatureCollection):
                A point :class:`FeatureCollection` carrying ``value_column``.
            value_column (str):
                Numeric attribute column to interpolate (the Z field).
            algorithm (str):
                A ``gdal.Grid`` algorithm string. Defaults to inverse-distance
                weighting (``"invdist:power=2.0:smoothing=0.0"``). Other options
                include ``"invdistnn"``, ``"nearest"``, ``"linear"``, and
                ``"average"``.
            cell_size (float | None):
                Output pixel size in the points' CRS units. Required unless both
                ``width`` and ``height`` are given.
            width (int | None):
                Output width in pixels. Overrides ``cell_size`` on the x axis.
            height (int | None):
                Output height in pixels. Overrides ``cell_size`` on the y axis.
            bbox (tuple[float, float, float, float] | None):
                ``(minx, miny, maxx, maxy)`` output extent. Defaults to the
                points' total bounds.
            epsg (int | None):
                Output EPSG code. Defaults to the points' CRS.

        Returns:
            Dataset: A single-band raster of the interpolated surface.

        Raises:
            ValueError: ``value_column`` missing, output bounds degenerate, or
                neither ``cell_size`` nor ``width``+``height`` provided.
            FailedToSaveError: ``gdal.Grid`` produced no dataset.

        Examples:
            - Inverse-distance interpolate four corner readings onto a 1-degree
              grid and read back the surface shape:
                ```python
                >>> from shapely.geometry import Point
                >>> from geopandas import GeoDataFrame
                >>> from pyramids.feature import FeatureCollection
                >>> from pyramids.dataset import Dataset
                >>> gdf = GeoDataFrame(
                ...     {"rain": [10.0, 20.0, 30.0, 40.0]},
                ...     geometry=[Point(0, 0), Point(10, 0), Point(0, 10), Point(10, 10)],
                ...     crs="EPSG:4326",
                ... )
                >>> ds = Dataset.from_points(FeatureCollection(gdf), "rain", cell_size=1.0)
                >>> (ds.rows, ds.columns, ds.band_count)
                (10, 10, 1)

                ```
            - Use nearest-neighbour with an explicit output size:
                ```python
                >>> from shapely.geometry import Point
                >>> from geopandas import GeoDataFrame
                >>> from pyramids.feature import FeatureCollection
                >>> from pyramids.dataset import Dataset
                >>> gdf = GeoDataFrame(
                ...     {"z": [1.0, 2.0, 3.0, 4.0]},
                ...     geometry=[Point(0, 0), Point(5, 0), Point(0, 5), Point(5, 5)],
                ...     crs="EPSG:4326",
                ... )
                >>> ds = Dataset.from_points(
                ...     FeatureCollection(gdf), "z", algorithm="nearest", width=5, height=5
                ... )
                >>> ds.columns
                5

                ```
        """
        return grid_points(
            points,
            value_column,
            cls._concrete_cls(),
            algorithm=algorithm,
            cell_size=cell_size,
            width=width,
            height=height,
            bbox=bbox,
            epsg=epsg,
        )

    @classmethod
    def from_point_arrays(
        cls,
        x: Any,
        y: Any,
        z: Any,
        *,
        algorithm: str = "invdist:power=2.0:smoothing=0.0",
        cell_size: float | None = None,
        width: int | None = None,
        height: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        crs: Any = None,
        epsg: int | None = None,
    ) -> Dataset:
        """Interpolate raw coordinate arrays onto a grid — no geometry built.

        The array-native sibling of :meth:`from_points`. Where ``from_points``
        takes a point :class:`~pyramids.feature.FeatureCollection` (a shapely
        geometry per point), this takes raw ``x`` / ``y`` / ``z`` arrays straight
        into ``gdal.Grid`` through an in-memory CSV, so a large sample table
        (bathymetric soundings, a dense gauge network, a CSV of readings) never
        materialises a geometry object. Both share one gridding core, so the two
        differ only in how the points arrive.

        ``gdal.Grid`` does not reproject: ``crs`` / ``epsg`` only label the output.
        The grid is computed in the coordinates' own space, so ``cell_size`` and
        ``bbox`` are in those units.

        This is the low-level array entry, and like :meth:`from_points` it does not
        enforce the minimum-point-count or column-dtype policy that the higher-level
        :meth:`~pyramids.feature.FeatureCollection.interpolate_to_raster` applies --
        gridding a single point is allowed. It does reject the inputs ``gdal.Grid``
        cannot use: non-finite coordinates or ``bbox`` raise, non-finite values are
        dropped as missing readings, and an all-non-finite value array raises.

        Args:
            x (Any):
                Point x-coordinates (anything :func:`numpy.asarray` reads as a 1-D
                float array).
            y (Any):
                Point y-coordinates, the same length as ``x``.
            z (Any):
                The value to interpolate at each point, the same length as ``x``.
            algorithm (str):
                A ``gdal.Grid`` algorithm string. Defaults to inverse-distance
                weighting (``"invdist:power=2.0:smoothing=0.0"``); other options
                include ``"invdistnn"``, ``"nearest"``, ``"linear"`` and
                ``"average"``.
            cell_size (float | None):
                Output pixel size in the coordinates' units. Required unless both
                ``width`` and ``height`` are given.
            width (int | None):
                Output width in pixels. With ``height``, overrides ``cell_size``.
            height (int | None):
                Output height in pixels. With ``width``, overrides ``cell_size``.
            bbox (tuple[float, float, float, float] | None):
                ``(minx, miny, maxx, maxy)`` output extent. Defaults to the arrays'
                own min/max.
            crs (Any):
                CRS the coordinates are in, to stamp on the output (any form
                :func:`~pyramids.base.crs.sr_from_user_input` accepts), or ``None``.
                Mutually informative with ``epsg``; ``epsg`` wins if both are given.
            epsg (int | None):
                Output EPSG code. Takes precedence over ``crs``.

        Returns:
            Dataset: A single-band raster of the interpolated surface.

        Raises:
            ValueError: ``x`` / ``y`` / ``z`` are not 1-D of equal length, are
                empty, a coordinate (``x`` or ``y``) or ``bbox`` is non-finite,
                every ``z`` value is non-finite (nothing to interpolate), the bounds
                are degenerate, ``cell_size`` is not positive, or neither
                ``cell_size`` nor ``width`` + ``height`` was given.
            FailedToSaveError: ``gdal.Grid`` produced no dataset.

        Examples:
            - Grid four corner readings onto a 1-degree grid straight from arrays:
                ```python
                >>> from pyramids.dataset import Dataset
                >>> x = [0.0, 10.0, 0.0, 10.0]
                >>> y = [0.0, 0.0, 10.0, 10.0]
                >>> z = [10.0, 20.0, 30.0, 40.0]
                >>> ds = Dataset.from_point_arrays(x, y, z, cell_size=1.0, epsg=4326)
                >>> (ds.rows, ds.columns, ds.band_count)
                (10, 10, 1)
                >>> ds.epsg
                4326

                ```
            - Nearest-neighbour with an explicit output size and a wider extent:
                ```python
                >>> from pyramids.dataset import Dataset
                >>> ds = Dataset.from_point_arrays(
                ...     [0.0, 5.0, 0.0, 5.0], [0.0, 0.0, 5.0, 5.0],
                ...     [1.0, 2.0, 3.0, 4.0],
                ...     algorithm="nearest", width=8, height=8, bbox=(-2, -2, 7, 7),
                ... )
                >>> (ds.rows, ds.columns)
                (8, 8)
                >>> round(ds.geotransform[0])
                -2

                ```

        See Also:
            - :meth:`from_points`: the same gridding from a point
              :class:`~pyramids.feature.FeatureCollection`.
            - :meth:`pyramids.feature.FeatureCollection.from_xyz`: build a point
              layer from arrays when you want the vector model, not a raster.
        """
        output_srs: str | None = None
        if epsg is not None:
            output_srs = f"EPSG:{int(epsg)}"
        elif crs is not None:
            output_srs = sr_from_user_input(crs).ExportToWkt()
        return grid_arrays(
            x,
            y,
            z,
            cls,
            algorithm=algorithm,
            cell_size=cell_size,
            width=width,
            height=height,
            bbox=bbox,
            output_srs=output_srs,
        )

    def to_dataframe(
        self, *, bands: int | Sequence[int] | None = None, dropna: bool = False
    ) -> pd.DataFrame:
        """Hand the raster to pandas, one row per cell on a ``(band, y, x)`` MultiIndex.

        The inverse of :meth:`from_dataframe`. Each row is a cell; the single ``values``
        column holds that cell's value; the ``MultiIndex`` names ``band`` (0-based,
        outermost), then the row (``y``) and column (``x``) cell-centre coordinates — the
        order the array is laid out, so ``df["values"].to_numpy().reshape(bands, rows, cols)``
        is the array back, with nodata as ``NaN``. The frame is coordinate-keyed and carries
        **no geometry or CRS**; for a geometry-per-cell ``GeoDataFrame`` (points or polygons,
        optionally with the band values) use :meth:`to_geodataframe`, and to read values at
        scattered points use :meth:`sample` / :meth:`extract`.

        The ``band`` level is always present, even for a one-band raster (value ``[0]``);
        ``df["values"].unstack("band")`` gives the wide, one-column-per-band view.

        Args:
            bands: Which band(s) become rows, zero-based. ``None`` (default) takes every band;
                a single ``int`` takes that one; a sequence takes them in the given order. The
                ``band`` index level holds these positional indices.
            dropna: Drop rows whose ``values`` is ``NaN`` (the no-data / gap cells). ``False``
                (default) keeps the full grid, which is what makes the round trip with
                :meth:`from_dataframe` reproduce the raster; ``True`` returns only the cells
                that carry data.

        Returns:
            pandas.DataFrame: ``prod(len(bands), rows, cols)`` rows, one ``values`` column,
            every value ``float64`` whatever the raster's own dtype, gaps as ``NaN``,
            north-up (``y`` descending, ``x`` ascending). Integer values above ``2**53`` are
            not exactly representable once coerced to ``float64``.

        Raises:
            ValueError: A requested band index is out of range for the raster, or ``bands=``
                is an empty selection (pass ``bands=None`` for every band).
            TypeError: ``bands=`` is a boolean (``bool`` subclasses ``int``, so it is refused
                rather than silently selecting band 0 / 1).

        Examples:
            - A one-band 2x2 raster as pandas sees it (the ``band`` level is kept):

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> ds = Dataset.from_array(
              ...     np.array([[1.0, 2.0], [3.0, 4.0]]),
              ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
              ... )
              >>> ds.io.to_dataframe()["values"].tolist()
              [1.0, 2.0, 3.0, 4.0]
              >>> list(ds.io.to_dataframe().index.names)
              ['band', 'y', 'x']

              ```
        """
        warnings.warn(
            "`ds.to_dataframe` is deprecated and will be removed in a future release; use "
            "`ds.io.to_dataframe`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.io.to_dataframe(bands=bands, dropna=dropna)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        crs: str | int | None = None,
        x: str | None = None,
        y: str | None = None,
        no_data_value: Any = np.nan,
        path: str | Path | None = None,
    ) -> Dataset:
        """Rebuild a raster from a ``(band, y, x)`` MultiIndex DataFrame — inverse of ``to_dataframe``.

        The frame is indexed by its axes: the innermost two index levels are the ``(y, x)``
        grid and an optional outer level is the positional ``band`` axis, so
        ``Dataset.from_dataframe(ds.to_dataframe(), crs=ds.epsg)`` reproduces ``ds``'s values,
        band count/order, grid and CRS (the geotransform is recovered by differencing cell
        centres); gaps come back as ``NaN`` unless ``no_data_value=`` restores a specific
        sentinel. A frame with no band level (a plain ``(y, x)`` MultiIndex) builds a single-band
        raster. A DataFrame carries no georeferencing, so the geotransform is inferred from
        the ``x`` / ``y`` cell centres (a regular grid is required; a single-row or
        single-column axis is refused) and the CRS is taken from ``crs``. The result is always
        north-up.

        A raster's bands are positional, so — unlike
        :meth:`pyramids.netcdf.NetCDFBase.from_dataframe` — this takes a **single** value column
        (the band axis lives in the index); a multi-column frame is refused with a pointer to
        ``NetCDFBase.from_dataframe``.

        Args:
            df: A DataFrame on a ``pandas.MultiIndex`` of at least two named levels — the
                innermost two the row (``y``) and column (``x``) axes (unless ``x`` / ``y``
                name them), an optional outer level the ``band`` axis — and exactly one value
                column. A tidy frame on a plain index is refused.
            crs: The CRS for the result, an EPSG code or a CRS string. ``None`` (default)
                leaves it unset — a DataFrame carries none, so a full round trip needs
                ``crs=ds.epsg`` to recover it.
            x: The index level holding the column (x) coordinates; defaults to the innermost.
            y: The index level holding the row (y) coordinates; defaults to the
                second-innermost.
            no_data_value: Sentinel stamped on gaps (``NaN`` cells and cells absent from the
                frame). Defaults to ``np.nan``, so gaps stay ``NaN`` and the rebuilt raster
                declares ``NaN`` as its nodata; pass e.g. ``no_data_value=ds.no_data_value[0]``
                to restore a specific sentinel and its dtype.
            path: Destination — ``None`` (default) builds in memory; otherwise the extension
                selects the driver, exactly as :meth:`from_array`.

        Returns:
            Dataset: The rebuilt raster on the inferred grid.

        Raises:
            ValueError: The frame is not a MultiIndex of at least two named levels; a named
                ``x`` / ``y`` level is missing or the two coincide; there is not exactly one
                value column; more than one band index level is present; the index has
                duplicate rows; or the ``x`` / ``y`` axis is irregular or single-celled.

        Examples:
            - Round-trip a two-band raster through pandas and back:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> ds = Dataset.from_array(
              ...     np.arange(8.0).reshape(2, 2, 2),
              ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
              ... )
              >>> back = Dataset.from_dataframe(ds.io.to_dataframe(), crs=ds.epsg)
              >>> back.io.read_array().tolist()
              [[[0.0, 1.0], [2.0, 3.0]], [[4.0, 5.0], [6.0, 7.0]]]
              >>> back.band_count
              2

              ```
        """
        columns = value_columns(df, None)
        if len(columns) != 1:
            raise ValueError(
                "Dataset.from_dataframe() expects a single value column — a raster's bands "
                f"live in the index, not in columns — but the frame has {columns}. For a "
                "multi-variable table use NetCDFBase.from_dataframe()."
            )
        band_names, row_name, col_name = frame_axes(df, x, y)
        if len(band_names) > 1:
            raise ValueError(
                "Dataset.from_dataframe() expects at most one band index level (band, y, x), "
                f"but got band levels {band_names}. For several band dimensions use "
                "NetCDFBase.from_dataframe()."
            )
        check_no_duplicate_index(df)
        _band_coords, _y_coords, _x_coords, geo, ordered, shape = reshape_to_grid(
            df, band_names, row_name, col_name
        )
        arr = column_array(ordered, columns[0], shape)
        arr = np.where(np.isnan(arr), no_data_value, arr)
        return cls.from_array(
            arr,
            geo_ref=GeoReference(geo=geo, epsg=crs),
            no_data_value=no_data_value,
            path=path,
        )

    @classmethod
    def from_array(
        cls,
        arr: np.ndarray,
        *,
        geo_ref: GeoReference,
        no_data_value: Any | list = DEFAULT_NO_DATA_VALUE,
        path: str | Path | None = None,
    ) -> Dataset:
        """Create a new dataset from an array.

        Args:
            arr (np.ndarray):
                Numpy array.
            geo_ref (GeoReference):
                How the array maps to space — an affine ``geo`` transform, or a
                ``top_left_corner`` + ``cell_size``, plus the ``epsg``. Required;
                a raster has to be placed somewhere. An ``epsg`` of `None` (or
                `0`) creates an ungeoreferenced raster that reports no CRS,
                rather than one silently stamped WGS 84.
            no_data_value (Any, optional):
                No data value to mask the cells out of the domain. The default is -9999.
            path (str, optional):
                Destination. `None` (default) builds the raster in memory;
                otherwise the extension selects the driver (``.tif`` -> GTiff,
                ``.nc`` -> netCDF, …). A ``.nc`` destination here writes a
                *classic* single-variable netCDF through the plain GDAL raster
                API; for a multi-variable, CF-attributed store use
                :meth:`pyramids.netcdf.NetCDFBase.from_array`, which goes through
                the multidimensional path.

        Returns:
            Dataset:
                Dataset object will be returned.

        Raises:
            ValueError: `geo_ref` carries neither a ``geo`` nor a complete
                ``top_left_corner`` + ``cell_size`` pair.
            DriverNotExistError: `path` has no extension, or one the driver
                catalog does not know.
            FileFormatNotSupportedError: `path`'s extension maps to a
                write-by-copy-only format such as PNG, which cannot be built
                with ``Create``.

        Examples:
            - Wrap a 2-D array, then read it back:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> arr = np.arange(6, dtype="float32").reshape(2, 3)
                >>> ds = Dataset.from_array(
                ...     arr, geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0))
                ... )
                >>> ds.io.read_array().tolist()
                [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
                >>> (ds.rows, ds.columns, ds.band_count)
                (2, 3, 1)

                ```
            - A leading axis becomes bands:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> stack = np.ones((3, 2, 2), dtype="int16")
                >>> ds = Dataset.from_array(
                ...     stack,
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0),
                ... )
                >>> ds.band_count
                3

                ```
            - `epsg=None` builds an ungeoreferenced raster rather than
              silently claiming WGS 84:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.zeros((2, 2), dtype="float32"),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=None),
                ... )
                >>> ds.crs
                ''

                ```

        See Also:
            - :meth:`dataset_like`: Reuse another dataset's georeferencing
              instead of stating it.
            - :meth:`create`: Allocate a raster filled with the no-data value
              when there is no array yet.
        """
        geo = geo_ref.resolve_geotransform()
        epsg = geo_ref.epsg

        if arr.ndim == 2:
            bands = 1
            rows = int(arr.shape[0])
            cols = int(arr.shape[1])
        else:
            bands = arr.shape[0]
            rows = int(arr.shape[1])
            cols = int(arr.shape[2])

        # The shared helper owns the CRS rules — the `sr_from_epsg` path for an
        # EPSG int/numeric string, the `sr_from_user_input` fallback that carries
        # a no-EPSG CRS such as geostationary through as WKT (#706), and the
        # empty-string result that leaves a deliberately ungeoreferenced raster
        # unprojected rather than stamping a default (ARC-26).
        crs_wkt = _crs_wkt_from_epsg(epsg)

        return cls._build_dataset(
            cols,
            rows,
            bands,
            numpy_to_gdal_dtype(arr),
            geo,
            crs_wkt,
            no_data_value,
            path=path,
            array=arr,
        )

    @classmethod
    def dataset_like(
        cls,
        src: Dataset,
        array: np.ndarray,
        path: str | Path | None = None,
    ) -> Dataset:
        """Create a new dataset like another dataset.

        dataset_like method creates a Dataset from an array like another source dataset. The new dataset
        will have the same `projection`, `coordinates` or the `top left corner` of the original dataset,
        `cell size`, `no_data_velue`, and number of `rows` and `columns`.
        the array and the source dataset should have the same number of columns and rows

        Args:
            src (Dataset):
                source raster to get the spatial information
            array (ndarray):
                data to store in the new dataset.
            path (str, optional):
                path to save the new dataset, if not given, the method will return in-memory dataset.

        Returns:
            Dataset:
                if the `path` is given, the method will save the new raster to the given path, else the
                method will return an in-memory dataset.
        """
        if not isinstance(array, np.ndarray):
            raise TypeError("array should be of type numpy array")

        bands = 1 if array.ndim == 2 else array.shape[0]
        return cls._build_dataset(
            src.columns,
            src.rows,
            bands,
            numpy_to_gdal_dtype(array),
            src.geotransform,
            src.crs,
            src.no_data_value[0],
            path=path,
            array=array,
        )

    @classmethod
    def from_band_files(
        cls,
        files: Sequence[str | Path],
        *,
        band_names: list[str] | None = None,
        align: bool = False,
        resampling: str | dict[str, str] | None = None,
        no_data_value: Any = INHERIT_NO_DATA,
        path: str | Path | None = None,
    ) -> Dataset:
        """Stack N single-band rasters into one multi-band :class:`Dataset`.

        Each input file becomes one band, in order, with its name preserved.
        This is the natural target for an Earth Engine default download
        (`<assetSlug>.<bandName>.tif` — one file per band), a Landsat
        Collection-2 scene (per-band `.TIF`), or a Sentinel-2 SAFE
        (per-band JP2s).

        By default all inputs must already share the same grid and CRS;
        pass `align=True` to resample mismatched rasters onto the first
        file's grid (nearest-neighbour, via :meth:`align`) — or
        `resampling=` to pick the algorithm, globally or per band. When the
        inputs have different numpy dtypes the output dtype is the smallest
        type that holds every input without a lossy cast.

        Stacking copies the stores rather than computing anything: each band
        holds its source's stored values, and each source's CF packing
        (`scale_factor` / `add_offset`) is carried onto its band, so a packed
        input still reads back in physical units from the stack.

        Args:
            files: Paths (or URLs / `/vsi*` strings) of the single-band
                rasters to stack. Order is preserved as band order.
            band_names: Explicit band names, one per file. When `None`
                (default) names are derived from the file names
                (`<slug>.<band>.tif` → `<band>`; dotless stems are kept
                whole; duplicates get a `_<n>` suffix).
            align: When `False` (default), a grid/CRS mismatch among the
                inputs raises :class:`AlignmentError`. When `True`, every
                input is resampled onto `files[0]`'s grid first.
            resampling: Which algorithm that alignment uses (`align=True`
                only). `None` (default) keeps the historical nearest-neighbour
                behaviour for every band. A method name (`"bilinear"`,
                `"cubic"`, `"average"`, … — any key of
                :data:`~pyramids.base._utils.INTERPOLATION_METHODS`) applies to
                every band, and a `{band name: method}` mapping sets it per
                band, so a continuous band can be interpolated while a
                categorical one (a cloud mask, a class map) stays on nearest.
                Bands a mapping leaves out keep nearest. Names are validated up
                front, and a band whose grid already matches `files[0]` skips
                the warp entirely, so its method is moot. Passing anything but
                `None` with `align=False` raises, rather than being silently
                ignored.
            no_data_value: No-data value stamped on the output bands. When
                omitted, it is inherited from the source rasters (a warning
                is issued if they disagree, and the first file's value
                wins; if no source declares one, the output has none). Pass
                an explicit value (including `None` for "no no-data
                sentinel") to override.
            path: Output path, whose extension selects the driver as it does
                for every other factory (`.tif` -> GTiff, `.nc` ->
                netCDF, …). When `None` (default) the result is an
                in-memory dataset.

                Write-by-copy-only formats (`.png`, `.jp2`) are refused. One
                of the two internal write paths could produce them --
                aligned, same-dtype inputs go through a VRT and
                `CreateCopy` -- but which path runs depends on `align` and
                on whether the sources share a dtype, neither of which says
                anything about the destination format. Accepting `.png` only
                sometimes would make the destination's legality depend on an
                unrelated argument, so both paths answer alike.

        Returns:
            Dataset: A multi-band dataset with `band_count == len(files)`
            and `band_names` set.

        Raises:
            ValueError: `files` is empty, `band_names` length does not
                match `files`, an input has more than one band, or
                `resampling` names an unsupported algorithm / a band that is
                not being stacked.
            TypeError: `resampling` is neither a string, a mapping nor `None`.
            AlignmentError: `align=False` and the inputs do not share a
                grid/CRS.
            CRSError: An input raster has no CRS.
            DriverNotExistError: `path` has no extension, or one the driver
                catalog does not know.
            FileFormatNotSupportedError: `path`'s extension maps to a
                write-by-copy-only format, whichever write path the inputs
                take.

        Examples:
            - Stack three per-band GeoTIFFs into one 3-band dataset; band
              names come from the file names:
                ```python
                >>> import numpy as np
                >>> import tempfile, os
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> d = tempfile.mkdtemp()
                >>> paths = []
                >>> triples = [("scene.B2.tif", 2), ("scene.B3.tif", 3), ("scene.B4.tif", 4)]
                >>> for name, val in triples:
                ...     p = os.path.join(d, name)
                ...     _ = Dataset.from_array(
                ...         np.full((4, 5), val, dtype="int16"),
                ...         geo_ref=GeoReference(
                ...             top_left_corner=(0, 0), cell_size=1.0, epsg=4326
                ...         ),
                ...         path=p,
                ...     ).close()
                ...     paths.append(p)
                >>> ds = Dataset.from_band_files(paths)
                >>> ds.band_count
                3
                >>> ds.band_names
                ['B2', 'B3', 'B4']
                >>> [int(ds.io.read_array(band=i).flat[0]) for i in range(3)]
                [2, 3, 4]

                ```
            - Override the band names explicitly:
                ```python
                >>> ds = Dataset.from_band_files(paths, band_names=["blue", "green", "red"])
                >>> ds.band_names
                ['blue', 'green', 'red']

                ```
            - Mismatched grids are rejected unless `align=True`:
                ```python
                >>> odd = os.path.join(d, "odd.tif")
                >>> _ = Dataset.from_array(
                ...     np.zeros((8, 9), dtype="int16"),
                ...     geo_ref=GeoReference(
                ...         top_left_corner=(0, 0), cell_size=0.5, epsg=4326
                ...     ),
                ...     path=odd,
                ... ).close()
                >>> try:
                ...     Dataset.from_band_files([paths[0], odd])
                ... except AlignmentError as exc:
                ...     print("align=True" in str(exc))
                True
                >>> aligned = Dataset.from_band_files([paths[0], odd], align=True)
                >>> aligned.band_count
                2
                >>> (aligned.rows, aligned.columns) == (
                ...     Dataset.read_file(paths[0]).rows,
                ...     Dataset.read_file(paths[0]).columns,
                ... )
                True

                ```
            - Pick the resampling per band — interpolate the mismatched band
              while everything else stays on nearest:
                ```python
                >>> mixed = Dataset.from_band_files(
                ...     [paths[0], odd], align=True, resampling={"odd": "bilinear"}
                ... )
                >>> mixed.band_names
                ['B2', 'odd']

                ```

        See Also:
            - :meth:`align`: resample one dataset onto another's grid.
            - :meth:`from_array`: build a dataset from a numpy array.
            - :meth:`pyramids.dataset.DatasetCollection.from_files`: stack
              rasters along *time* instead of along *bands*.
        """
        resolved_paths = [str(_io._parse_path(str(p))) for p in files]
        if not resolved_paths:
            raise ValueError("from_band_files requires at least one file")

        datasets = [cls.read_file(p) for p in resolved_paths]
        for p, ds in zip(resolved_paths, datasets):
            if ds.band_count != 1:
                raise ValueError(
                    f"{p!r} has {ds.band_count} bands; from_band_files expects exactly "
                    "one band per file"
                )
            if not ds.crs:
                raise CRSError(f"{p!r} has no CRS; cannot stack rasters without a CRS")

        template = datasets[0]

        if band_names is not None:
            out_names = list(band_names)
            if len(out_names) != len(resolved_paths):
                raise ValueError(
                    f"band_names has {len(out_names)} entries but {len(resolved_paths)} "
                    "files were given"
                )
        else:
            out_names = _derive_band_names(resolved_paths)

        if resampling is not None and not align:
            raise ValueError(
                "resampling only applies to the align=True path, which is what "
                "resamples mismatched inputs onto the first file's grid; with "
                "align=False a mismatch raises instead. Pass align=True, or drop "
                "resampling."
            )
        band_methods = _resolve_band_resampling(resampling, out_names)

        if no_data_value is INHERIT_NO_DATA:
            resolved_nd: Any | None = inherit_no_data(
                [ds.no_data_value[0] for ds in datasets]
            )
        else:
            resolved_nd = no_data_value

        if not align:
            for p, ds in zip(resolved_paths[1:], datasets[1:]):
                if not template.spatial.same_grid(ds):
                    raise AlignmentError(
                        f"{p!r} does not share the grid/CRS of {resolved_paths[0]!r}; "
                        "pass align=True to resample mismatched rasters onto the first "
                        "file's grid"
                    )

        # gdal.BuildVRT(separate=True) does not promote dtypes (it truncates the
        # wider bands) — take that low-memory band-by-band path only when the
        # grids already match and every input shares one dtype. Otherwise read
        # the (possibly resampled) band arrays and let numpy pick the common dtype.
        uniform_dtype = len({ds.gdal_dtype[0] for ds in datasets}) == 1

        if align or not uniform_dtype:
            # Resolve the common output dtype up front so the output can be
            # allocated once and written band-by-band, instead of reading every
            # band, np.stacking them into a second full-cube copy, and writing the
            # lot — peak drops from ~O(N·grid) to one band + the output (ARC-50).
            target_np_dtype = np.result_type(*(ds.numpy_dtype[0] for ds in datasets))
            grid_template = None
            if align:
                # Resample every input onto the first file's grid in the promoted
                # dtype. Dataset.align adopts the alignment source's dtype, so cast
                # the template first to avoid truncating wider inputs (e.g. a float
                # band onto an int template).
                # `Dataset.from_array`, not `cls.from_array`: same reason as
                # `convert_units`. On a NetCDFBase subclass the override returns a
                # bandless NetCDF, and this template is then read band-wise.
                grid_template = Dataset.from_array(
                    template._read_array(band=0, unpack=False).astype(
                        target_np_dtype, copy=False
                    ),
                    # epsg is None only for a no-EPSG CRS reported as such (a NetCDFBase
                    # geostationary grid); from_array raises CRSError on None, so
                    # fall back to the WKT. No-op for a plain Dataset (#706).
                    geo_ref=GeoReference(
                        geo=template.geotransform,
                        epsg=crs_spec(template.epsg, template.crs),
                    ),
                    no_data_value=resolved_nd,
                )
            obj = cls._build_dataset(
                template.columns,
                template.rows,
                len(resolved_paths),
                numpy_to_gdal_dtype(target_np_dtype),
                template.geotransform,
                template.crs,
                resolved_nd,
                path=path,
                array=None,
            )
            for band_i, ds_i in enumerate(datasets):
                # `unpack=False` throughout: this branch stacks the sources' stored
                # bands into one raster and carries each band's packing over below, which
                # is what the `BuildVRT` branch gets for free from `CreateCopy`. Reading
                # physical values instead would truncate them back into the promoted
                # *stored* dtype -- an int16 stack of packed inputs losing everything
                # after the point -- and leave the two branches disagreeing.
                if align and not template.spatial.same_grid(ds_i):
                    assert (
                        grid_template is not None
                    )  # set above whenever `align` is true
                    arr = ds_i.spatial.align(
                        grid_template, method=band_methods[band_i]
                    )._read_array(band=0, unpack=False)
                else:
                    # Same grid (or the non-align mixed-dtype path): just cast to
                    # the promoted dtype, which is lossless.
                    arr = ds_i._read_array(band=0, unpack=False).astype(
                        target_np_dtype, copy=False
                    )
                if align:
                    # Dataset.align fills the warp fringe with the SOURCE's sentinel;
                    # when sources disagree on nodata (first-wins resolved_nd + a
                    # UserWarning) remap so the array matches the band's declared
                    # nodata. A same-grid source skips the warp and is lossless.
                    arr = _remap_nodata_to(arr, ds_i.no_data_value[0], resolved_nd)
                obj.raster.GetRasterBand(band_i + 1).WriteArray(arr)
                carry_band_packing(
                    ds_i.raster.GetRasterBand(1),
                    obj.raster.GetRasterBand(band_i + 1),
                )
                del arr
            obj._raster.FlushCache()
        else:
            vrt = gdal.BuildVRT("", resolved_paths, separate=True)
            if (
                vrt is None
            ):  # pragma: no cover - BuildVRT returns None only on bad input
                raise AlignmentError(
                    f"gdal.BuildVRT could not stack {resolved_paths!r}"
                )
            if path is not None:
                # Resolve the driver from the extension like every other
                # factory. Hardcoding GTiff here is what forced the `.tif`-only
                # guard above: without it a `.nc` destination produced a GTiff
                # carrying a netCDF name, a file whose extension lies about its
                # contents. LZW is GTiff-specific, so it is applied only there.
                # Deliberately NOT `for_copy`, though this branch does use
                # `CreateCopy`. Which branch runs depends on `align` and on
                # whether the sources share a dtype -- things the caller cannot
                # easily predict -- so accepting `.png` here and refusing it on
                # the `Create` branch would make the destination's legality
                # depend on an unrelated argument. That is the same defect this
                # branch removed from `merge_rasters`; one gate for both paths.
                driver = resolve_output_driver(path)
                options = default_creation_options(driver)
                dst = gdal.GetDriverByName(driver).CreateCopy(
                    str(path), vrt, strict=1, options=options
                )
            else:
                dst = gdal.GetDriverByName(MEMORY_DRIVER).CreateCopy("", vrt, strict=1)
            vrt = None
            # BuildVRT(separate=True) carries each source band's no-data through;
            # honour an explicit override (including ``None`` = drop it).
            for i in range(dst.RasterCount):
                band = dst.GetRasterBand(i + 1)
                if resolved_nd is None:
                    band.DeleteNoDataValue()
                else:
                    band.SetNoDataValue(float(resolved_nd))
            obj = cls(dst, access="write")

        obj.band_names = out_names
        obj._raster.FlushCache()
        return obj

    @classmethod
    def from_archive(
        cls,
        url_or_path: str | Path,
        *,
        kind: str = "auto",
        member_glob: str = "*",
        band_names: list[str] | None = None,
        align: bool = False,
        no_data_value: Any = INHERIT_NO_DATA,
        path: str | Path | None = None,
    ) -> Dataset:
        """Open every raster in an archive and merge them into one multi-band Dataset.

        Lists the archive's members (locally or over the network — a remote ZIP
        is read via the chained ``/vsizip//vsicurl/…`` path) and hands them to
        :meth:`from_band_files`. For "one Dataset per member" (a temporal stack)
        use :meth:`pyramids.dataset.DatasetCollection.from_archive` instead.

        GDAL driver ``open_options`` are **not** threaded through this
        band-stacking entry point; if a member needs a driver option, open it
        directly with :meth:`read_file` (which accepts ``open_options=``).

        The archive's file name must carry a recognised extension (``.zip`` /
        ``.tar`` / ``.tar.gz`` / ``.gz``) — GDAL's archive handlers key off the
        extension. An extension-less download URL (e.g. an Earth Engine
        ``getDownloadURL`` ending in ``:getPixels``) must first be fetched and
        saved with a ``.zip`` name (or written to ``/vsimem/<name>.zip`` via
        :func:`osgeo.gdal.FileFromMemBuffer`) before calling this.

        Args:
            url_or_path: Path or URL of the archive (``.zip`` / ``.tar`` /
                ``.tar.gz`` / ``.gz``).
            kind: Archive kind — ``"zip"``, ``"tar"`` (also ``"tar.gz"`` /
                ``"tgz"``), ``"gzip"`` (also ``"gz"``), or ``"auto"`` (default,
                infer from the extension).
            member_glob: :mod:`fnmatch` pattern selecting which members to stack.
                Default ``"*"`` (all top-level members, sorted by name). Pass e.g.
                ``"*.tif"`` for an archive that also ships sidecar files.
            band_names: Explicit per-band names; ``None`` derives them from the
                member names (see :meth:`from_band_files`).
            align: When ``True``, resample mismatched members onto the first
                member's grid instead of raising :class:`AlignmentError`.
            no_data_value: No-data value for the output bands; omitted means
                "inherit from the members".
            path: Output ``.tif`` path; ``None`` keeps the result in memory.

        Returns:
            Dataset: A multi-band dataset, one band per matching archive member.

        Raises:
            FileFormatNotSupportedError: ``kind="auto"`` and the extension is
                not recognised, or the archive could not be listed.
            FileNotFoundError: No member matched ``member_glob``.
            ValueError / AlignmentError / CRSError: As for :meth:`from_band_files`.

        Examples:
            - Stack the raster members of a local ZIP into one multi-band dataset
              (band names come from the member names):
                ```python
                >>> import os, tempfile, zipfile
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> d = tempfile.mkdtemp()
                >>> members = []
                >>> pairs = [("scene.B2.tif", 2), ("scene.B3.tif", 3)]
                >>> for name, val in pairs:
                ...     p = os.path.join(d, name)
                ...     _ = Dataset.from_array(
                ...         np.full((4, 5), val, dtype="int16"),
                ...         geo_ref=GeoReference(
                ...             top_left_corner=(0, 0), cell_size=1.0, epsg=4326
                ...         ),
                ...         path=p,
                ...     ).close()
                ...     members.append(p)
                >>> zip_path = os.path.join(d, "download.zip")
                >>> with zipfile.ZipFile(zip_path, "w") as zf:
                ...     for m in members:
                ...         zf.write(m, arcname=os.path.basename(m))
                >>> ds = Dataset.from_archive(zip_path, member_glob="*.tif")
                >>> ds.band_count
                2
                >>> ds.band_names
                ['B2', 'B3']
                >>> [int(ds.io.read_array(band=i).flat[0]) for i in range(2)]
                [2, 3]

                ```

        See Also:
            - :meth:`from_band_files`: stack a known list of single-band rasters.
            - :meth:`pyramids.dataset.DatasetCollection.from_archive`: open each
              member as a separate timestep instead of merging them into bands.
        """
        dir_vsi = _io._archive_dir_vsi(url_or_path, kind)
        members = _io._archive_members(dir_vsi, member_glob)
        member_paths = [f"{dir_vsi}/{m}" for m in members]
        return cls.from_band_files(
            member_paths,
            band_names=band_names,
            align=align,
            no_data_value=no_data_value,
            path=path,
        )
