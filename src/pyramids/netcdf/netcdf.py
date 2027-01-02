"""
netcdf module.

netcdf contains python functions to handle netcdf data. gdal class: https://gdal.org/api/index.html#python-api.
"""

from __future__ import annotations

import functools
import gc
import itertools
import logging
import math
import os
import re
import sys
import threading
import warnings
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TextIO, TypeVar, Unpack, cast

import numpy as np
import pandas as pd
from osgeo import gdal, osr

from pyramids import _io
from pyramids.base._axes import (
    AXIS_NAMES,
    X_AXIS_NAMES_ORDERED,
    Y_AXIS_NAMES_ORDERED,
)
from pyramids.base._band_axes import BandAxes
from pyramids.base._bbox import Bbox
from pyramids.base._cf_history import (
    CFHistoryMixin,
    history_as_text,
    stamps_history,
)
from pyramids.base._compute_backend import require_compute_backend
from pyramids.base._deprecation import renamed_arguments
from pyramids.base._domain import _DERIVE_NO_DATA
from pyramids.base._dtypes import (
    gdal_to_numpy_dtype,
    numpy_to_gdal_dtype,
)
from pyramids.base._engine_path import resolve_operation
from pyramids.base._file_manager import discard_path_handles
from pyramids.base._grid import cell_step
from pyramids.base._packing import (
    _is_identity_packing,
    apply_unpack,
    carry_band_packing,
    carry_packing,
)
from pyramids.base._plot_backends import (
    forward_kwargs,
    is_colorbar_spec,
    reject_mpl_only_params,
    render_via_backend,
)
from pyramids.base._reductions import gaps_as_nan
from pyramids.base._resampling import (
    DEFAULT_RESAMPLING,
)
from pyramids.base._stacklevel import _caller_stacklevel
from pyramids.base._summary import DEFAULT_METRICS, variable_summary
from pyramids.base._timeseries import (
    DEFAULT_HARMONIC_PERIOD,
    DEFAULT_MANN_KENDALL_ALPHA,
)
from pyramids.base.crs import (
    VERTICAL_AXIS_NAMES,
    VERTICAL_STANDARD_NAMES,
    cf_geographic_wkt,
    crs_spec,
    sr_from_epsg,
    sr_from_user_input,
    sr_from_wkt,
    within_lonlat_range,
)
from pyramids.base.georeference import GeoReference
from pyramids.base.protocols import ArrayLike
from pyramids.base.remote import is_remote, redact_credentials
from pyramids.dataset import Dataset
from pyramids.dataset._exclude import require_frame_interval
from pyramids.dataset._mask import counted_cells
from pyramids.dataset._plot_helpers import nonnull_group_kwargs
from pyramids.dataset._read_window import resolve_read_window
from pyramids.dataset.abstract_dataset import DEFAULT_NO_DATA_VALUE
from pyramids.dataset.dataset import (
    _COLLABORATOR_ATTRS,
    _RESERVED_ACCESSOR_NAMES,
    _flush_prior_handle,
    _invalidate_cached_accessors,
)
from pyramids.dataset.engines.analysis import _Analysis
from pyramids.dataset.engines.glyph import _Glyph
from pyramids.dataset.engines.io import _IO
from pyramids.dataset.transform import GeoTransform
from pyramids.netcdf import dict_io as _dict_io
from pyramids.netcdf._axis import (
    add_coordinate_attributes,
    band_axes_named_like_the_map,
    band_axis_attributes,
    coordinate_attributes,
    detect_axis_indices,
    evenly_spaced,
    labels_of_kept_cells,
    map_axes,
    names_a_map_axis,
    restore_coordinate_attributes,
    same_cells,
)
from pyramids.netcdf._lazy import mask_no_data
from pyramids.netcdf._mdim import (
    GEOSTATIONARY_PROJECTION,
    axis_flips,
    dataset_is_geostationary,
    home_of,
    is_ordered,
    needs_x_flip,
    needs_y_flip,
    no_data_value_of,
    open_mdarray,
    repeated_dimension,
    scalar_no_data,
    scaled_axis_ascends,
    strip_netcdf_subdataset_prefix,
    unflatten_band_axes,
    unordered_coordinates,
    warn_of_unordered,
    x_axis_is_right_to_left,
    y_axis_is_bottom_up,
)
from pyramids.netcdf._plot import NetCDFPlot
from pyramids.netcdf.array_options import (
    CFAttributes,
    Encoding,
    ExtraDimensions,
)
from pyramids.netcdf.cf import (
    CF_CONVENTIONS_WRITTEN,
    _apply_md_array_attrs,
    build_coordinate_attrs,
    detect_axis,
    write_attributes_to_md_array,
    write_single_attr,
)
from pyramids.netcdf.engines import interop as _interop
from pyramids.netcdf.engines import variables as _variables
from pyramids.netcdf.engines._along_dim import _read_no_data, _reduces_as_a_variable
from pyramids.netcdf.engines.combine import concat as _concat
from pyramids.netcdf.engines.combine import merge as _merge
from pyramids.netcdf.engines.interop import _Interop
from pyramids.netcdf.engines.selection import (
    _SPATIAL_AXIS_NAMES,
    CumulativeAccessor,
    _curvilinear_coords_2d,
    _refuse_a_container,
    _Selection,
)
from pyramids.netcdf.engines.variables import _Variables
from pyramids.netcdf.labeled import LabeledArray
from pyramids.netcdf.metadata import get_metadata
from pyramids.netcdf.models import (
    MAX_DISPLAY_VARIABLES,
    NetCDFMetadata,
    VariableInfo,
)
from pyramids.netcdf.plot_options import CoordinateSpec, FacetSpec, Selectors
from pyramids.netcdf.utils import (
    _WITH_SCALARS,
    _has_scalars,
    _is_scalar,
    _make_room,
    _read_attributes,
    _scalar_names,
    create_time_conversion_func,
    is_cf_time_units,
    read_cf_attributes,
    same_time_axis,
)

if TYPE_CHECKING:
    from cleopatra.basemap.geo import Basemap
    from cleopatra.glyphs.gridded.array_glyph import (
        ArrayGlyph,
        PlotKwargs,
        PointOverlay,
    )
    from cleopatra.styling.colorbar import ColorBar
    from cleopatra.styling.params import CellValues, Contour, DataStyle
    from cleopatra.styling.scaling import ColorScaling
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    # The lazy cube lives in the pyramids-lazy backend now; typing-only import (mypy treats it as
    # Any via ignore_missing_imports), used for the `chunk()` return annotation.
    from pyramids_lazy import LazyNetCDF

_SPATIAL_DIM_NAMES = _SPATIAL_AXIS_NAMES
"""Dimension names that are a horizontal axis rather than a band one.

An alias of `engines.selection`'s set rather than a second copy built from the same two
sources, so there is one definition to keep in step. Both this name and its only reader,
`_resolvable_time_dim_names`, arrived with the calendar members."""

# Guards the per-container `_lazy_managers` WeakSet against a concurrent lazy `read_array` (which adds)
# and `close()` (which snapshots) on the same container from different threads.
_LAZY_MANAGERS_LOCK = threading.Lock()

# GDAL integer dtype codes, used to pick the right typed Attribute.Write* call
# when copying variable attributes (numeric tuples can't go through Write/WriteRaw).
_GDAL_INTEGER_DTYPES = {
    gdal.GDT_Byte,
    gdal.GDT_Int16,
    gdal.GDT_UInt16,
    gdal.GDT_Int32,
    gdal.GDT_UInt32,
    gdal.GDT_Int64,
    gdal.GDT_UInt64,
}
if hasattr(gdal, "GDT_Int8"):
    _GDAL_INTEGER_DTYPES.add(gdal.GDT_Int8)

# Attribute names of the NetCDFBase-specific engine collaborators (issue #615,
# STR-1). Kept distinct from the eight inherited `Dataset` engines in
# `_COLLABORATOR_ATTRS` so wiring them in `NetCDFBase.__init__` never clobbers an
# inherited engine. `_update_inplace` re-binds these alongside the Dataset ones
# after the `__dict__` swap.
_NETCDF_COLLABORATOR_ATTRS = ("interop", "varops", "selection")

# The NetCDFBase engine names are also instance attributes, so they must be reserved
# against `register_dataset_accessor` clashes once `pyramids.netcdf` is imported.
_RESERVED_ACCESSOR_NAMES.update(_NETCDF_COLLABORATOR_ATTRS)


# How deep the sub-group walk descends. netCDF-4 cannot express a group cycle
# and nothing sane nests this far, so the cap never fires on a real store --
# it is here so a malformed or hostile one cannot turn enumeration into an
# unbounded walk.
_MAX_GROUP_DEPTH = 32


_CF_DIMENSION_REFERENCING_ATTRIBUTES = frozenset(
    {"cell_methods", "cell_method", "coordinates", "bounds"}
)
"""CF attributes whose *value* names dimensions or axis arrays, so a rename must reach inside.

Copied verbatim, `cell_methods = 'time: mean (interval: 1 month)'` stayed behind in a store that
no longer has a `time`, which a CF-aware reader resolves against nothing. Only whole-word matches
are rewritten, so a bounds variable (`time_bnds`) — which the rebuild does not rename — is left
alone. `standard_name` is deliberately absent: the renamed axis is still the time axis.
"""


# Module-level logger, matching `pyramids.netcdf.metadata`: the summary helpers swallow
# every exception so `str()` stays total for debuggers and logging, and a swallowed error
# that logs nothing is one nobody can diagnose. Both handlers report through this at DEBUG.
logger = logging.getLogger(__name__)

_X_AXIS_VARIABLE_NAMES = ("lon", "longitude", "x")
"""The spellings :attr:`NetCDFBase.lon` accepts for the column axis, most specific first.

A rebuilt store carries the source's own name for its grid, so `longitude` reaches this
lookup as readily as `x` does; a store that spells it neither way has no 1-D coordinate
array for the axis, and the geotransform is taken from the store instead.
"""

_Y_AXIS_VARIABLE_NAMES = ("lat", "latitude", "y")
""":data:`_X_AXIS_VARIABLE_NAMES` for the row axis."""


class _LazyVariableDict(dict):
    """Dict that loads NetCDF variables on first access per key.

    Avoids the cost of calling `get_variable()` (which does
    `AsClassicDataset` + Y-flip) for every variable upfront.
    Only the variables actually accessed are loaded.

    An entry is whatever `get_variable` answers for that name, so the values are
    not of one type: a `NetCDFBase` subset for a raster variable, a `LabeledArray`
    for one with no raster plane (a 1-D array of any dtype, or a non-numeric one
    of any rank). A `LabeledArray` entry is frozen before it is cached (see
    `LabeledArray.freeze`), because every later lookup hands out that same
    object; `get_variable` itself returns a fresh, writeable one each call.

    **Read-through, never written to.** Every mutating entry point `dict` offers is refused
    with a `TypeError` from :meth:`_refuse` — `__setitem__`, `__delitem__`, `update`,
    `setdefault`, `pop`, `popitem`, `clear` and `|=`. Overriding the first two was not
    enough: CPython implements the rest in C against the underlying storage, so each reaches
    the load cache without passing through either override, and every door has to be closed
    by name. `|` is left alone, because it builds a new plain `dict` rather than mutating
    this one. The internal cache fill calls `dict.__setitem__` directly and so is unaffected.

    Note:
        This class is **not thread-safe**. Concurrent access from
        multiple threads may cause `get_variable()` to be called
        more than once for the same key. Use external locking if
        thread-safety is required.
    """

    def __init__(self, nc: NetCDFBase) -> None:
        super().__init__()
        self._nc = nc
        self._names: list[str] = nc.variable_names

    def __getitem__(self, key: str) -> NetCDFBase | LabeledArray:
        """Load `key` on first access and cache it; see the class docstring for the types.

        Args:
            key: A data-variable name, as `variable_names` lists it.

        Returns:
            NetCDFBase | LabeledArray: The cached entry -- the same object on every
            lookup, frozen when it is a `LabeledArray`.

        Raises:
            KeyError: `key` is not one of the data variables this mapping was
                built over. The message names `get_variable` when the store holds
                the array anyway, as a non-data variable.
        """
        if not dict.__contains__(self, key):
            if key not in self._names:
                raise KeyError(self._refusal(key))
            entry = self._nc.get_variable(key)
            if isinstance(entry, LabeledArray):
                # This entry is handed to every later `variables[key]`, so it is
                # shared in a way `get_variable`'s fresh result is not. Left
                # mutable, one `values += 1` made this mapping answer
                # `[11, 21, 31]` while `get_variable` and `read_array` still said
                # `[10, 20, 30]` -- and locking only the array still let
                # `.unit = "m"` or a new attribute stick in the cache the same
                # way. So the array, the fields and the attribute mapping are all
                # locked -- shallowly; `LabeledArray.freeze` says what is not --
                # and `.copy()` gives a caller one of their own.
                entry.freeze()
            dict.__setitem__(self, key, entry)
        # The cast this used to carry claimed every entry was a `NetCDFBase`, which
        # suppressed exactly the error a caller needs to see: a variable with no
        # raster plane is a `LabeledArray` here, as it is from `get_variable`.
        return cast("NetCDFBase | LabeledArray", dict.__getitem__(self, key))

    def _refusal(self, key: str) -> str:
        """Word the `KeyError`, saying so when the name is merely not a data variable.

        This mapping enumerates the *data* variables, while the accessor behind
        it reads more than those: on a curvilinear container `get_variable`
        resolves `lat_rho` and this mapping does not carry it. A bare
        `KeyError('lat_rho')` on a name the file plainly contains reads as a
        missing variable, so the two cases are told apart here.

        Args:
            key: The name that was not found.

        Returns:
            str: The message to raise, naming `get_variable` when the variable
                exists but is not a data variable.
        """
        if key in self._nc._readable_variable_names():
            message = (
                f"{key!r} is not a data variable, so it is not a key of `variables`; "
                f"read it with `get_variable({key!r})`."
            )
        else:
            message = str(key)
        return message

    def get(self, key: str, default: Any = None) -> NetCDFBase | Any:
        if key in self._names:
            return self[key]
        return default

    def __contains__(self, key: object) -> bool:
        return key in self._names

    def __len__(self) -> int:
        return len(self._names)

    def __iter__(self):
        return iter(self._names)

    def _refuse(self, verb: str) -> TypeError:
        """The refusal every mutating method raises.

        Args:
            verb: What the caller was trying to do, for the message.

        Returns:
            TypeError: To be raised by the caller.
        """
        return TypeError(
            f"{type(self).__name__} is a read-through view of the store's variables, not "
            f"a writable mapping, so {verb} is refused: it would reach the load cache "
            f"while `_names` — what `in`, `len` and iteration all answer from — knew "
            f"nothing about it, leaving the container disagreeing with itself. Add or "
            f"replace a variable with variables.add() / variables.set(), and drop one "
            f"with variables.remove()."
        )

    def __setitem__(self, key: str, value: Any) -> None:
        """Refuse. The mapping reads the store; it does not write to it.

        It subclasses `dict` to cache what it has loaded, which made a write land in that
        cache while `_names` knew nothing about it: `nc["X"]` returned the injected value
        while `"X" in nc` was `False` and `list(nc)` did not mention it.

        The internal cache fill calls `dict.__setitem__` directly and so is unaffected.

        Args:
            key: Ignored.
            value: Ignored.

        Raises:
            TypeError: Always.
        """
        raise self._refuse(f"assigning {key!r}")

    def __delitem__(self, key: str) -> None:
        """Refuse, for the reason :meth:`__setitem__` gives.

        Args:
            key: Ignored.

        Raises:
            TypeError: Always.
        """
        raise self._refuse(f"deleting {key!r}")

    # Overriding `__setitem__` and `__delitem__` is not enough. CPython implements the rest
    # of `dict`'s mutators in C against the underlying storage, so `update`, `setdefault`,
    # `pop`, `popitem`, `clear` and `|=` all reach the cache without passing through either
    # override — `nc.variables.update({"GHOST": ...})` made `nc["GHOST"]` resolve while
    # `"GHOST" in nc` stayed `False`, which is the exact inconsistency the refusal exists
    # to prevent. Every door has to be closed by name.
    def update(self, *args: Any, **kwargs: Any) -> None:
        """Refuse, for the reason :meth:`__setitem__` gives.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            TypeError: Always.
        """
        raise self._refuse("update()")

    def setdefault(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse, for the reason :meth:`__setitem__` gives.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            TypeError: Always.
        """
        raise self._refuse("setdefault()")

    def pop(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse, for the reason :meth:`__delitem__` gives.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            TypeError: Always.
        """
        raise self._refuse("pop()")

    def popitem(self) -> Any:
        """Refuse, for the reason :meth:`__delitem__` gives.

        Raises:
            TypeError: Always.
        """
        raise self._refuse("popitem()")

    def clear(self) -> None:
        """Refuse, for the reason :meth:`__delitem__` gives.

        Nothing would go *missing*: `_names` is what `in`, `len` and iteration answer from,
        so an emptied cache still reports every variable and reloads each on next access.
        What breaks is identity — `variables["x"] is variables["x"]` stops holding — and that
        is the guarantee a frozen `LabeledArray` entry exists to provide: a caller holding the
        object it was handed would be comparing against one the mapping has since replaced.

        Raises:
            TypeError: Always.
        """
        raise self._refuse("clear()")

    # `dict.__or__` is inherited and returns a plain `dict`, which a checker reads as
    # incompatible with refusing `|=` here. The mismatch is the point: `|` builds a new
    # dict and is harmless, `|=` mutates this one and is not.
    def __ior__(self, other: Any) -> _LazyVariableDict:  # type: ignore[misc]
        """Refuse, for the reason :meth:`__setitem__` gives.

        The annotation deliberately does **not** line up with the inherited `dict.__or__`,
        which returns a plain `dict`. mypy reports `Signatures of "__ior__" and "__or__" are
        incompatible  [misc]` for that, and the `type: ignore[misc]` on the signature is what
        silences it — the mismatch is the point, since `|` is harmless and `|=` is not.
        Nothing is ever returned either way, because this always raises.

        Args:
            other: Ignored.

        Returns:
            _LazyVariableDict: Never returns.

        Raises:
            TypeError: Always.
        """
        raise self._refuse("|=")

    # This lazy view returns materialized lists rather than live dict
    # views (callers iterate variable names/datasets, not a changing
    # mapping), so the return types deliberately diverge from dict/Mapping.
    def keys(self) -> list[str]:  # type: ignore[override]
        """The data-variable names, in store order. Reads nothing.

        A **copy**: `_names` is what `__iter__`, `__len__`, `__contains__`, `values`
        and `items` are all driven from, so handing the list itself out would let
        `nc.variables.keys().append(...)` corrupt every one of them at once.
        """
        return list(self._names)

    def values(self) -> list[NetCDFBase | LabeledArray]:  # type: ignore[override]
        """Every variable, loading each: a `NetCDFBase` per raster variable, a `LabeledArray` else."""
        return [self[k] for k in self._names]

    def items(self) -> list[tuple[str, NetCDFBase | LabeledArray]]:  # type: ignore[override]
        """`(name, variable)` for every variable, loading each; values as for `values`."""
        return [(k, self[k]) for k in self._names]

    def add(self, *args: Any, **kwargs: Any) -> Any:
        """Add a new variable to the container. See :meth:`pyramids.netcdf.engines.variables._Variables.add_variable`.

        The read-through mapping is a snapshot; after a mutation, re-read ``nc.variables``
        to see the change (item assignment ``variables[name] = ...`` is refused by design).
        """
        return self._nc._varops.add_variable(*args, **kwargs)

    def set(self, *args: Any, **kwargs: Any) -> Any:
        """Create or overwrite a variable. See :meth:`pyramids.netcdf.engines.variables._Variables.set_variable`."""
        return self._nc._varops.set_variable(*args, **kwargs)

    def remove(self, *args: Any, **kwargs: Any) -> Any:
        """Remove a variable by name. See :meth:`pyramids.netcdf.engines.variables._Variables.remove_variable`."""
        return self._nc._varops.remove_variable(*args, **kwargs)

    def rename(self, *args: Any, **kwargs: Any) -> Any:
        """Rename a variable. See :meth:`pyramids.netcdf.engines.variables._Variables.rename_variable`."""
        return self._nc._varops.rename_variable(*args, **kwargs)


def _reconstruct_netcdf(
    path: str,
    access: str,
    is_md_array: bool,
    is_subset: bool,
    source_var_name: str | None,
    group_path: str | None = None,
    open_options: tuple[str, ...] | None = None,
) -> NetCDFBase:
    """Re-open a :class:`NetCDFBase` from its pickle recipe tuple.

    Called by :meth:`NetCDFBase.__reduce__` on unpickle. Carries extra
    state beyond the base :class:`RasterBase` recipe so the
    reconstructed instance retains identity:

    * `is_md_array` — was the file opened via
      :data:`gdal.OF_MULTIDIM_RASTER` (MDIM mode) or classic mode?
    * `is_subset` — is this instance a container or a single variable?
    * `source_var_name` — when `is_subset` is True, the variable
      path to re-traverse via :meth:`NetCDFBase.get_variable`.
    * `group_path` — when set, the `/`-joined sub-group path to
      re-traverse via :meth:`NetCDFBase.get_group` so a group view (ARC-12)
      round-trips back to the same sub-group.

    Args:
        path: On-disk path or VSI URL to re-open.
        access: `"read_only"` opens read-only; any other value opens
            for update.
        is_md_array: Whether to pass `open_as_multi_dimensional=True`
            to :meth:`NetCDFBase.read_file`.
        is_subset: If True and `source_var_name` is not None, the
            rebuilt container is then drilled into via
            :meth:`NetCDFBase.get_variable` before return.
        source_var_name: Variable path for the subset drill-down.
        group_path: Sub-group path for a group view; when set, the
            rebuilt container is drilled into via
            :meth:`NetCDFBase.get_group`. Defaults to None.
        open_options: GDAL open options captured on the originating container,
            forwarded to :meth:`NetCDFBase.read_file` so the worker reopens with the
            same driver behaviour. Defaults to None so a six-element recipe from
            an older pickle (with no options) still loads (#1025).

    Returns:
        NetCDFBase: NetCDF, group view, or variable-subset instance.
    """
    # Always reopen read-only, regardless of the pickled access mode (ARC-5):
    # distributed consumers read the reconstructed handle, and N update-mode
    # handles on one file across workers risk lock contention / a corrupt write.
    container = NetCDFBase.read_file(
        path,
        read_only=True,
        open_as_multi_dimensional=is_md_array,
        open_options=list(open_options) if open_options else None,
    )
    if group_path:
        result = container.get_group(group_path)
    elif is_subset and source_var_name is not None:
        result = container._require_raster_variable(source_var_name)
    else:
        result = container
    return result


# GDAL's WKT ``PROJECTION`` node value for the CF geostationary projection
# (set by ``osr.SpatialReference.SetGEOS`` / reconstructed from a
# ``grid_mapping_name="geostationary"`` grid-mapping).

# Well-known dimension names for the spatial axes, used by
# ``NetCDFBase._detect_spatial_axes`` as a fallback when the coordinate variables
# carry no CF axis / standard_name / units attributes (e.g. NWM names them
# plainly ``x`` / ``y``). Compared case-insensitively.
# Listed in *preference* order — most common and most specific first. The order matters for the
# blind tail of `_coordinate_candidates` (a store whose names could not be enumerated): a set has
# none, and sorting alphabetically is an accident that puts `grid_latitude`, a rotated-pole axis,
# ahead of plain `latitude`. The order is this reader's own, geographic names first, so the names
# it does not rank follow from `pyramids.base._axes`: a spelling added there is known here (#2029).
_Y_NAME_PREFERENCE = tuple(
    dict.fromkeys(
        (
            "latitude",
            "lat",
            "y",
            "northing",
            "rlat",
            "grid_latitude",
            "south_north",
            *Y_AXIS_NAMES_ORDERED,
        )
    )
)
_X_NAME_PREFERENCE = tuple(
    dict.fromkeys(
        (
            "longitude",
            "lon",
            "x",
            "easting",
            "rlon",
            "grid_longitude",
            "west_east",
            *X_AXIS_NAMES_ORDERED,
        )
    )
)
# Membership views of the same names for the case-insensitive "is this well known" test. Derived,
# not written out a second time: two hand-kept copies of one list drift, and the drift is silent —
# a name added to only one of them is either never matched or never tried.
_Y_DIM_NAMES = frozenset(_Y_NAME_PREFERENCE)
_X_DIM_NAMES = frozenset(_X_NAME_PREFERENCE)
# Everything `_coordinate_candidates` needs for one axis, keyed by it: the two legacy names tried
# first (kept for backward compatibility, so a file that already resolved keeps resolving to the
# same coordinate), the membership set, and the blind-tail preference order.
_AXIS_NAME_SOURCES = {
    "X": (("lon", "x"), _X_DIM_NAMES, _X_NAME_PREFERENCE),
    "Y": (("lat", "y"), _Y_DIM_NAMES, _Y_NAME_PREFERENCE),
}
# Dimension names that clearly denote a non-spatial axis. Used to suppress the
# "demoted grid" warning for legitimately non-spatial N-D aux variables
# (e.g. a (time, level) table, time-bounds (time, nv)) — only a variable with
# >= 2 *unrecognised* axes is a likely unrecognised grid.
_NONSPATIAL_AXIS_NAMES = frozenset(
    {
        "time",
        "valid_time",
        "t",
        "step",
        "forecast_period",
        "lead_time",
        "level",
        "lev",
        "plev",
        "pressure",
        "depth",
        "height",
        "z",
        "altitude",
        "member",
        "number",
        "ensemble",
        "realization",
        "bnds",
        "bounds",
        "nv",
        "nbnds",
        "nvertices",
        "vertices",
        "string_length",
        "nchar",
        "nstrings",
    }
)


def _contiguous_range(
    coords: np.ndarray,
    low: float,
    high: float,
    axis_name: str,
    bbox: Any,
) -> tuple[int, int]:
    """Half-open index range of the cells whose coordinate is in ``[low, high]``.

    Works for an ascending or descending coordinate axis (the NWM ``y`` axis is
    stored ascending), returning a single contiguous slice that covers the
    in-range cells. Raises when the window selects nothing.

    Args:
        coords: 1-D coordinate values for the axis (any monotonic direction).
        low: Inclusive lower bound of the wanted coordinate window.
        high: Inclusive upper bound of the wanted coordinate window.
        axis_name: Axis label (``"x"`` / ``"y"``) used only in the error message.
        bbox: The originating bbox, echoed back in the error message.

    Returns:
        The ``(start, stop)`` half-open index range covering the in-range cells.

    Raises:
        ValueError: When no cell's coordinate falls in ``[low, high]``.

    Examples:
        - In-range cells on an ascending axis become a half-open slice:
            ```python
            >>> import numpy as np
            >>> _contiguous_range(np.array([0.0, 1.0, 2.0, 3.0]), 1.0, 2.0, "x", (1, 0, 2, 0))
            (1, 3)

            ```
        - A descending axis still yields one contiguous slice:
            ```python
            >>> import numpy as np
            >>> _contiguous_range(np.array([3.0, 2.0, 1.0, 0.0]), 1.0, 2.0, "y", (0, 1, 0, 2))
            (1, 3)

            ```
        - A window outside the axis raises:
            ```python
            >>> import numpy as np
            >>> _contiguous_range(np.array([0.0, 1.0, 2.0]), 9.0, 9.5, "x", (9, 9, 10, 10))
            Traceback (most recent call last):
                ...
            ValueError: bbox (9, 9, 10, 10) selects no cells on the x axis; the store spans [0.0, 2.0] there.

            ```
    """
    inside = np.flatnonzero((coords >= low) & (coords <= high))
    if inside.size == 0:
        raise ValueError(
            f"bbox {tuple(bbox)} selects no cells on the {axis_name} axis; the "
            f"store spans [{float(coords.min())}, {float(coords.max())}] there."
        )
    return int(inside.min()), int(inside.max()) + 1


def _clamp_bound(index: int, size: int) -> int:
    """Wrap a negative slice bound against ``size`` and clamp it into ``[0, size]``.

    Args:
        index: Raw slice bound (may be negative or out of range).
        size: Length of the dimension the bound indexes into.

    Returns:
        The normalised bound, in ``[0, size]``.

    Examples:
        - A negative bound counts from the end:
            ```python
            >>> _clamp_bound(-1, 5)
            4

            ```
        - An out-of-range bound clamps to the nearest edge:
            ```python
            >>> _clamp_bound(99, 5)
            5
            >>> _clamp_bound(-99, 5)
            0

            ```
    """
    if index < 0:
        index += size
    return max(0, min(index, size))


def _range_bounds(
    selector: slice | tuple | list, size: int, dim_name: str
) -> tuple[int, int]:
    """Half-open ``(start, stop)`` for a ``slice`` or 2-element ``(start, stop)``.

    Bounds are wrapped (negatives) and clamped into ``[0, size]`` via
    :func:`_clamp_bound`. Raises when a tuple/list is not length 2.
    """
    if isinstance(selector, slice):
        start = 0 if selector.start is None else _clamp_bound(int(selector.start), size)
        stop = size if selector.stop is None else _clamp_bound(int(selector.stop), size)
        return start, stop
    if len(selector) != 2:
        raise ValueError(
            f"range selector for {dim_name!r} must be (start, stop); got {selector!r}."
        )
    return _clamp_bound(int(selector[0]), size), _clamp_bound(int(selector[1]), size)


def _resolve_index_selector(selector: Any, size: int, dim_name: str) -> tuple[int, int]:
    """Resolve a non-spatial dimension selector to a half-open ``(start, stop)``.

    ``None`` is allowed only for a length-1 dimension; an ``int`` selects one
    index (negative counts from the end, and an out-of-range index is an error);
    a 2-tuple/list or ``slice`` selects a half-open index range whose bounds are
    wrapped (negatives) and clamped into ``[0, size]``.

    Args:
        selector: ``None``, an ``int``, a ``(start, stop)`` tuple/list, or a
            ``slice`` describing which index/indices of the dimension to keep.
        size: Length of the dimension being selected.
        dim_name: Dimension name, used in error messages.

    Returns:
        The resolved ``(start, stop)`` half-open index range.

    Raises:
        ValueError: When ``selector`` is ``None`` for a dimension longer than 1,
            when a tuple/list is not length 2, when an ``int`` index is out of
            range, or when a range resolves to an empty window (``stop <= start``).

    Examples:
        - An integer selects a single index as a half-open range:
            ```python
            >>> _resolve_index_selector(2, 10, "time")
            (2, 3)

            ```
        - A reversed range is rejected (empty window):
            ```python
            >>> _resolve_index_selector((3, 1), 10, "time")
            Traceback (most recent call last):
                ...
            ValueError: selector (3, 1) resolves to an empty index range (start=3, stop=1) for dimension 'time'.

            ```
        - A ``(start, stop)`` pair is wrapped and clamped into ``[0, size]``:
            ```python
            >>> _resolve_index_selector((-3, 999), 5, "time")
            (2, 5)

            ```
        - A length-1 dimension may be left unselected:
            ```python
            >>> _resolve_index_selector(None, 1, "vis_nir")
            (0, 1)

            ```
        - An out-of-range integer is rejected:
            ```python
            >>> _resolve_index_selector(99, 5, "time")
            Traceback (most recent call last):
                ...
            ValueError: index 99 is out of range for dimension 'time' of length 5.

            ```
    """
    if selector is None:
        if size == 1:
            return 0, 1
        raise ValueError(
            f"dimension {dim_name!r} has length {size} and must be selected "
            f"(e.g. {dim_name}=0)."
        )
    if isinstance(selector, (slice, tuple, list)):
        start, stop = _range_bounds(selector, size, dim_name)
        if stop <= start:
            raise ValueError(
                f"selector {selector!r} resolves to an empty index range "
                f"(start={start}, stop={stop}) for dimension {dim_name!r}."
            )
        return start, stop
    index = int(selector)
    if index < 0:
        index += size
    if not 0 <= index < size:
        raise ValueError(
            f"index {selector!r} is out of range for dimension {dim_name!r} "
            f"of length {size}."
        )
    return index, index + 1


def _collapse_uniform(values: Any) -> Any:
    """Collapse a per-band sequence to its single value when every band agrees.

    A 12-band variable reports `dtype` as `['float32'] * 12`, `band_units` as
    `[''] * 12` and `no_data_value` as a 12-tuple of `nan` -- true, but unreadable
    in a summary (#1090). One distinct value collapses to that value; a genuinely mixed
    sequence is left alone, because there the per-band detail is the information.

    Bands are compared through `_same_value` rather than `==`, so an all-`nan` no-data
    tuple collapses too: `nan != nan` would otherwise make it look mixed.

    Args:
        values: A per-band sequence, or any scalar (returned unchanged).

    Returns:
        Any: The single shared value when every band agrees, the per-band values as a
            list when they do not, `None` for an empty sequence, and the argument
            unchanged when it is neither a list nor a tuple.

    Examples:
        - A uniform sequence reports the one value it holds:
            ```python
            >>> _collapse_uniform(["float32", "float32", "float32"])
            'float32'

            ```
        - A sequence that genuinely varies keeps its per-band detail:
            ```python
            >>> _collapse_uniform(["float32", "int16"])
            ['float32', 'int16']

            ```
        - An empty sequence has nothing to report, and a scalar is already collapsed:
            ```python
            >>> _collapse_uniform([]) is None
            True
            >>> _collapse_uniform("float32")
            'float32'

            ```
    """
    if not isinstance(values, (list, tuple)):
        return values
    if not values:
        return None
    first = values[0]
    uniform = all(_same_value(v, first) for v in values)
    return first if uniform else list(values)


def _store_label(nc: NetCDFBase) -> tuple[str, bool]:
    """A short name for the store behind `nc`, for a summary header.

    `file_name` is not always a path. An in-memory result built by an operation such as
    `to_crs` carries the driver name (`"netcdf"`), which would read as a filename in the
    header. The reliable signal is the driver, not the path -- `abstract_dataset.py` states
    the same rule for `_require_writable`: in-memory means the `memory` driver, a `/vsimem/`
    path, or no path at all. Testing the path for a suffix instead would call a real
    extensionless file -- `mkstemp` output, an OPeNDAP endpoint, a content-typed download --
    `in-memory`, which is a false claim about where the data came from.

    A `get_group()` view shares its root's path, so the group path is appended to keep the
    two distinguishable. The in-memory verdict is returned alongside the label rather than
    recovered by comparing it to `"in-memory"`, because that suffix defeats the comparison.

    The base name goes through `redact_credentials` first. `file_name` is the dataset's GDAL
    description, so a remote open keeps its query string, and the base name of
    `/vsis3/bucket/cube.nc?X-Amz-Signature=...` still carries the signature. `str()` reaches
    every log handler and pytest's assertion output, which is why `Dataset.__repr__` redacts
    too.

    Args:
        nc: The container or variable to label.

    Returns:
        tuple[str, bool]: The label -- a file name, optionally with a group path, or
            `"in-memory"` -- and whether the store is in memory.

    Examples:
        - A plain filename is reduced to its base name:
            ```python
            >>> class _Store:
            ...     file_name = "/data/archive/cube.nc"
            ...     driver_type = "netcdf"
            >>> _store_label(_Store())
            ('cube.nc', False)

            ```
        - An extensionless path is still a real file:
            ```python
            >>> class _NoSuffix:
            ...     file_name = "/tmp/tmpab12cd/cube"
            ...     driver_type = "netcdf"
            >>> _store_label(_NoSuffix())
            ('cube', False)

            ```
        - The `memory` driver is what makes a store in-memory, whatever its `file_name` says:
            ```python
            >>> class _InMemory:
            ...     file_name = "netcdf"
            ...     driver_type = "memory"
            >>> _store_label(_InMemory())
            ('in-memory', True)

            ```
        - A signed remote path keeps its name and loses its credentials:
            ```python
            >>> class _Signed:
            ...     file_name = "/vsis3/bucket/cube.nc?X-Amz-Signature=deadbeef"
            ...     driver_type = "netcdf"
            >>> _store_label(_Signed())
            ('cube.nc?X-Amz-Signature=<redacted>', False)

            ```
    """
    source = getattr(nc, "file_name", "") or ""
    in_memory = (
        not source
        or source.startswith("/vsimem/")
        or getattr(nc, "driver_type", None) == "memory"
    )
    label = "in-memory" if in_memory else redact_credentials(Path(source).name)
    group = getattr(nc, "_group_path", None)
    if group:
        label = f"{label}:/{group}"
    return label, in_memory


def _same_value(left: Any, right: Any) -> bool:
    """Whether two per-band entries are the same value, for any type a band can carry.

    `==` alone is not enough twice over: it is False for two `nan`s, and for a numpy array
    it returns an elementwise array that `all()` cannot take a truth value from. Identity is
    tried first as a cheap short-circuit -- it settles the values a band shares by object,
    such as `None` for an unset no-data or the interned empty unit string -- then a guarded
    equality, then the `nan` special case. Values rebuilt per band (a dtype name, a `nan`
    read back from GDAL) are distinct objects, so they fall through to those two.

    Args:
        left: One band's value.
        right: The value being compared against.

    Returns:
        bool: `True` when the two should be treated as one value.

    Examples:
        - Equal scalars match, and two `nan`s do too:
            ```python
            >>> _same_value("float32", "float32")
            True
            >>> _same_value(float("nan"), float("nan"))
            True

            ```
        - A value whose `==` is not a plain bool does not raise:
            ```python
            >>> import numpy as np
            >>> _same_value(np.array([1, 2]), np.array([1, 2]))
            False

            ```
    """
    if left is right:
        return True
    try:
        return bool(left == right) or _both_nan(left, right)
    except (TypeError, ValueError):
        return _both_nan(left, right)


def _same_coordinates(left: Any, right: Any) -> bool:
    """Whether two band dimensions' coordinate values are the same, position by position.

    Compared with `_same_value`, so two `nan` stamps at the same position agree — a
    variable with a missing stamp must still line up with itself — and text stamps compare
    by value. `np.array_equal` gets the first wrong without `equal_nan=True` and raises on
    text with it.

    Args:
        left: One operand's coordinate values.
        right: The other operand's.

    Returns:
        bool: `True` when both have the same length and every position holds the same value.

    Examples:
        - A `nan` stamp matches itself, and a different stamp does not:
            ```python
            >>> _same_coordinates([0.0, float("nan"), 12.0], [0.0, float("nan"), 12.0])
            True
            >>> _same_coordinates([0.0, 6.0], [0.0, 12.0])
            False

            ```
        - Text stamps and mixed integer/float stamps compare by value:
            ```python
            >>> _same_coordinates(["00:00", "06:00"], ["00:00", "06:00"])
            True
            >>> _same_coordinates([0, 6], [0.0, 6.0])
            True

            ```
    """
    return len(left) == len(right) and all(map(_same_value, left, right))


def _both_nan(left: Any, right: Any) -> bool:
    """Whether both values are float `nan` -- the one case `==` gets wrong.

    Args:
        left: First value; any type, including a non-numeric one.
        right: Second value.

    Returns:
        bool: `True` only when both are `nan`.

    Examples:
        - Two `nan`s count as equal, which `==` alone would deny:
            ```python
            >>> _both_nan(float("nan"), float("nan"))
            True
            >>> float("nan") == float("nan")
            False

            ```
        - Anything else is False, including a value `np.isnan` cannot take:
            ```python
            >>> _both_nan(float("nan"), 1.0)
            False
            >>> _both_nan("K", "K")
            False

            ```
    """
    try:
        return bool(np.isnan(left) and np.isnan(right))
    except (TypeError, ValueError):
        return False


# How much of a one-line list a summary will print before it truncates. The point of the
# summary is a line a debugger, a log handler or a notebook can show at a glance; a store with
# 22 dimensions or seven flight-path group names blows well past that, so the list is cut by
# width as well as by count -- ten names are still 316 characters when the names are long.
_MAX_LIST_WIDTH = 96


def _capped_join(items: list[str]) -> str:
    """Join `items` with `", "`, truncating by both count and width.

    Args:
        items: The already-formatted entries to list.

    Returns:
        str: The joined text, with a `, ... N more` tail when anything was cut. Always shows
            at least one entry, even one longer than the budget, so the line is never a bare
            count.

    Examples:
        - A short list is joined whole:
            ```python
            >>> _capped_join(["time=12", "y=5", "x=5"])
            'time=12, y=5, x=5'

            ```
        - A long one is cut, and says how much it cut:
            ```python
            >>> _capped_join([f"group_name_{n}" for n in range(9)])
            'group_name_0, group_name_1, group_name_2, group_name_3, group_name_4, group_name_5, ... 3 more'

            ```
    """
    shown: list[str] = []
    used = 0
    for item in items[:MAX_DISPLAY_VARIABLES]:
        if shown and used + len(item) + 2 > _MAX_LIST_WIDTH:
            break
        used += len(item) + 2
        shown.append(item)
    listed = ", ".join(shown)
    hidden = len(items) - len(shown)
    if hidden > 0:
        listed += f", ... {hidden} more"
    return listed


def _has_georeference(nc: NetCDFBase) -> bool:
    """Whether the store carries a real affine mapping, so a cell size means something.

    A curvilinear or unstructured store has none. `GetGeoTransform()` still answers for those --
    with the identity `(0, 1, 0, 0, 0, 1)` -- so `cell_size` reads 1.0 by construction rather
    than by measurement, the same class of placeholder as the 512 x 512 this summary exists to
    stop printing. `can_return_null=True` is the signal that separates the two; comparing
    against the identity tuple instead would also silence a genuine 1-unit grid at the origin.

    Args:
        nc: The container to test.

    Returns:
        bool: `True` when GDAL reports an affine transform for this store.
    """
    raster = getattr(nc, "_raster", None)
    georeferenced = False
    if raster is not None:
        georeferenced = raster.GetGeoTransform(can_return_null=True) is not None
    return georeferenced


def _variable_table_lines(variables: dict[str, VariableInfo]) -> list[str]:
    """Tabulate the store's arrays, one row each, capped at `MAX_DISPLAY_VARIABLES`.

    Rows are labelled by the map's **key**, not by `info.name`. The map spans sub-groups and is
    keyed by the full store path (`group/name`), while `info.name` is only the leaf: a grouped
    store carries the same leaf in every group, so labelling by name printed `CO` and `air_press`
    twice each and `UTC_time` three times, with nothing to tell the rows apart. The key spells a
    name the way `variable_names` spells its own, so the two read alike -- though this map is the
    wider one, covering the coordinates and bounds that the data-variable list leaves out.

    The labels are padded to a common width so the shapes line up in a terminal. Only the
    displayed labels take part in that width, so one very long path hidden behind the cap
    cannot stretch the whole table.

    Args:
        variables: The store's arrays, keyed by full path -- `metadata.variables`, which
            includes coordinates and bounds, not just the data variables. Must not be empty.

    Returns:
        list[str]: The `variables  :` header followed by one indented row per array, and a
            `... N more` line when the cap hid some.

    Raises:
        ValueError: `variables` is empty, so there is no label to size the column from.
            The caller tests that first -- an empty map is the classic-mode case, which
            falls back to `_variable_name_lines`.
    """
    lines = ["  variables  :"]
    shown = list(variables.items())[:MAX_DISPLAY_VARIABLES]
    width = max(len(path) for path, _ in shown)
    for path, info in shown:
        extent = ", ".join(str(n) for n in info.shape)
        row = f"    {path:<{width}}  ({extent})  {info.dtype}"
        if info.unit:
            row += f"  {info.unit}"
        lines.append(row)
    hidden = len(variables) - len(shown)
    if hidden > 0:
        lines.append(f"    ... {hidden} more")
    return lines


def _variable_name_lines(names: list[str], published: bool) -> list[str]:
    """Name the variables on one line, for a store that publishes no per-array metadata.

    This is the classic-mode fallback: `metadata.variables` is empty there, but
    `variable_names` still answers, so the names are worth printing even without shapes
    or dtypes.

    Args:
        names: The variable names to list.
        published: Whether the store publishes its structure. Only then does an empty
            list mean `none` rather than "not knowable", so only then is the line printed
            at all -- see `_container_summary`.

    Returns:
        list[str]: A single `variables  :` line, or nothing when there is neither a name
            to show nor the standing to call the store empty.
    """
    listed = _capped_join(list(names))
    lines: list[str] = []
    if listed or published:
        lines.append(f"  variables  : {listed or 'none'}")
    return lines


def _global_attribute_count(nc: NetCDFBase, published: bool) -> int:
    """How many global attributes the store carries.

    In multidimensional mode `metadata` is the source, and the summary is already paying for
    it to list the variables. In classic mode it is the wrong source: the classic metadata
    top-up leaves `global_attributes` empty on more than half the corpus -- reporting no
    attributes for a store that has eighteen -- and disagrees with the multidimensional count
    on the rest. The already-open handle's `NC_GLOBAL#`-prefixed keys match the
    multidimensional count on 21 of the 22 classic-openable fixtures, so the handle answers.

    This is an accuracy fix, not a speed one: in classic mode `metadata` is cheap and this
    function opens no file, reading `GetMetadata()` off the already-open handle. Whatever
    opens a classic `print(nc)` does make come from the CRS lookup -- across the 22
    classic-openable fixtures that is anywhere from 0 to 240 of them, and in every one of the
    22 the count matches `_crs_label()` called alone -- and they pay for a line the summary
    actually prints.

    Args:
        nc: The container to count for.
        published: Whether the store publishes multidimensional metadata.

    Returns:
        int: The number of global attributes.
    """
    if published:
        count = len(nc.metadata.global_attributes or {})
    else:
        raster = getattr(nc, "_raster", None)
        metadata = (raster.GetMetadata() if raster is not None else None) or {}
        count = sum(1 for key in metadata if key.startswith("NC_GLOBAL#"))
    return count


def _summary_line(label: str, value: str) -> str:
    """One `  label      : value` line, with the label padded to the shared column.

    Args:
        label: The field name, unpadded.
        value: The rendered value.

    Returns:
        str: The formatted line.

    Examples:
        - Every label lands the colons in the same column:
            ```python
            >>> _summary_line("CRS", "EPSG:4326")
            '  CRS        : EPSG:4326'
            >>> _summary_line("dimensions", "time=12")
            '  dimensions : time=12'

            ```
    """
    return f"  {label:<11}: {value}"


def _optional_line(label: str, value: str, published: bool) -> list[str]:
    """One summary line, or nothing when the store cannot answer the question.

    `none` is a positive claim, so it is printed only where it is a fact. A multidimensional
    store publishes its structure, so an empty value there genuinely means none; a classic
    store publishes nothing, so the line is omitted rather than asserting an absence.

    Args:
        label: The field name.
        value: The rendered value, empty when there is nothing to show.
        published: Whether the store publishes its structure.

    Returns:
        list[str]: One line, or an empty list.
    """
    lines: list[str] = []
    if value or published:
        lines.append(_summary_line(label, value or "none"))
    return lines


def _grid_lines(nc: NetCDFBase) -> list[str]:
    """The raster block, for a container that carries bands.

    An MDIM container has none -- that is the #1090 defect, where `rows` / `columns` /
    `cell_size` returned GDAL's in-memory placeholder -- but a classic-mode container exposes
    the store's bands directly, and there those numbers are the real grid.

    The cell size is dropped when GDAL reports no geotransform: a curvilinear or unstructured
    store has no affine mapping, so `cell_size` there is 1.0 by construction rather than by
    measurement. The shape and band count are still real, so only the `@ ...` term goes.

    Args:
        nc: The container to describe.

    Returns:
        list[str]: The `grid` line, or an empty list when there are no bands.
    """
    lines: list[str] = []
    if nc.band_count:
        grid = f"{nc.rows} x {nc.columns}"
        if _has_georeference(nc):
            # `cell_size` is always a float, and `:g` trims the trailing zeros that make a
            # summary unreadable -- at the cost of rounding to 6 significant digits, so read
            # the value from `cell_size` rather than from this line when it matters.
            grid += f" @ {nc.cell_size:g}"
        lines.append(_summary_line("grid", f"{grid}, {nc.band_count} band(s)"))
    return lines


def _open_classic_variable(
    prefix: str, path: str | Path, name: str
) -> gdal.Dataset | None:
    """Open one variable through GDAL's classic driver, with the longitudes the file stores.

    Left to its default the netCDF driver moves longitudes it judges to be past the antimeridian
    by -360 degrees, both the values of a longitude variable and the origin of a grid on a 1-D
    longitude axis. The multidimensional reader moves neither, so the two open modes put one cell
    in two places (#1891). The driver decides while it opens the file, so the option need not
    outlive the call, and the caller's own setting is put back.

    Args:
        prefix: The subdataset prefix, `"NETCDF"` for a netCDF file.
        path: The file, or the `/vsimem/` path behind an in-memory one.
        name: The variable.

    Returns:
        gdal.Dataset | None: The open variable, or `None` when GDAL reports failure that way.
    """
    with gdal.config_option("GDAL_NETCDF_CENTERLONG_180", "NO"):
        return gdal.Open(f'{prefix}:"{path}":{name}')


def _has_raster_plane(md_arr: gdal.MDArray) -> bool:
    """Whether GDAL can expose `md_arr` as a raster plane, decided without reading it.

    The two conditions `_read_md_array` hands the raw array back on: fewer than
    two dimensions, or a dtype class other than numeric (`AsClassicDataset`
    accepts numeric arrays only). In practice the first means one dimension, since
    the variable enumeration leaves 0-D arrays out. Both come off the array's
    declaration, so this costs nothing however large the array is -- the point,
    since the alternative is materialising the whole array only to learn it is
    not a raster.

    Args:
        md_arr: The array to classify.

    Returns:
        bool: `True` when the array has at least two dimensions and a numeric
        type, so `get_variable` will return a raster-backed `NetCDFBase` for it.
    """
    return bool(
        len(md_arr.GetDimensions()) >= 2
        and md_arr.GetDataType().GetClass() == gdal.GEDTC_NUMERIC
    )


def _labeled_array_from_md_array(md_arr: gdal.MDArray, name: str) -> LabeledArray:
    """Materialise an MDArray GDAL cannot expose as a raster into a `LabeledArray`.

    Two shapes reach here, and neither is a raster plane: a 1-D array (a profile
    axis, a bounds array, a hybrid-sigma coefficient), and a string or compound
    array of any rank. What disqualifies the second is the dtype class, not the
    rank: a character column arrives 2-D `(records, strlen)` from a source that
    models the string length as a dimension, and 1-D from GDAL's netCDF driver,
    which folds that axis into the string type -- non-numeric either way.

    Both used to be handed back as the raw `gdal.MDArray`. That object carries
    none of pyramids' API -- no `values`, no `stats`, no `read_array` -- and its
    `Read()` returns an undecoded byte buffer for a numeric array, so the only
    way out was `ReadAsArray()`: a caller who did not know better was walked
    straight into using `osgeo` directly, which is what depending on pyramids is
    meant to avoid (#1126).

    Args:
        md_arr: The array GDAL could not expose as a classic dataset.
        name: The variable's name. It becomes the wrapper's `name`, and the
            errors below identify the variable by it.

    Returns:
        LabeledArray: `values` with the `dims` and `shape` GDAL declares, plus
        the `name`, `unit`, `no_data_value`, `attributes`, `scale` and `offset`
        the array carries. The values are as **stored**: no CF time decoding and
        no `scale_factor` / `add_offset` applied -- `scale` and `offset` hold
        what unpacking needs -- matching `read_array`'s own `unpack=False`
        default.

        `LabeledDataset["var"]` returns the same class, so the two agree on
        type, but not on much else. It decodes a CF time axis to datetimes
        where this hands back the stored numbers; it applies the store's
        current `select` / `select_time` / `select_bbox` and squeezes the
        scalar-selected dimensions out, where this always reads the whole
        array; and it leaves `name`, `unit`, `no_data_value`, `attributes`,
        `scale` and `offset` at their defaults, where this fills them in. Both
        read a string array as `object`.

    Raises:
        ValueError: The values read back with a shape other than the one the
            dimensions declare; a compound array's read fails -- a compound with
            a string field, which neither `ReadAsArray` nor `Read` supports
            through GDAL's Python bindings, is the usual cause; or the array is
            empty and carries a compound type with a component that is itself a
            compound or a string, which has no numeric type to describe.
        RuntimeError: GDAL fails to read a numeric or string array (an I/O or
            decompression error), propagated with GDAL's own message.
    """
    dimensions = md_arr.GetDimensions()
    dims = tuple(dim.GetName() for dim in dimensions)
    shape = tuple(dim.GetSize() for dim in dimensions)
    data_type = md_arr.GetDataType()
    values = _read_md_array_values(md_arr, data_type, shape, name)
    if values.shape != shape:
        # The two shapes come from different places -- `shape` from the
        # dimensions GDAL declares, `values.shape` from what the read returned --
        # and only the string path reshapes, so a short or mis-shaped numeric
        # read would otherwise reach the caller as a `LabeledArray` whose
        # `shape` and `values.shape` quietly disagree.
        raise ValueError(
            f"{name} declares dimensions {dims} of shape {shape}, but its "
            f"values read back with shape {values.shape}"
        )
    attributes = _read_md_array_attributes(md_arr)
    return LabeledArray(
        values,
        dims,
        shape,
        name=name,
        unit=md_arr.GetUnit() or "",
        no_data_value=no_data_value_of(md_arr),
        attributes=attributes,
        # Carried because GDAL removes `scale_factor` / `add_offset` from the
        # attribute list: without them a packed variable arrived as `[10, 15]`
        # labelled `m`, with nothing on the object to say the true values were
        # 105 m and 110 m. `values` stays packed, matching `read_array`'s
        # `unpack=False` default; these are what unpacking needs.
        scale=md_arr.GetScale(),
        offset=md_arr.GetOffset(),
    )


def _read_md_array_values(
    md_arr: gdal.MDArray,
    data_type: gdal.ExtendedDataType,
    shape: tuple[int, ...],
    name: str,
) -> np.ndarray:
    """Read an array's values with the reader its dtype class needs.

    Split out of `_labeled_array_from_md_array`, which it serves: choosing the
    reader is one decision with three answers, and keeping it here leaves that
    function to assemble the result.

    Args:
        md_arr: The array to read.
        data_type: Its declared type.
        shape: The shape its dimensions declare.
        name: The variable's name, for the refusals.

    Returns:
        np.ndarray: The values, not yet checked against `shape`.

    Raises:
        ValueError: The extent is empty and the type is a compound this reader
            cannot describe, or the array is a compound GDAL's Python bindings
            cannot read.
        RuntimeError: A read failure unrelated to the type -- an I/O or
            decompression error on an ordinary array -- passed through unchanged.
    """
    type_class = data_type.GetClass()
    if 0 in shape:
        # An unlimited netCDF dimension with no records written is the ordinary
        # source of this, and such a variable is still advertised by
        # `variable_names`. GDAL refuses to read it -- `count[0] = 0 is invalid`
        # -- rather than handing back nothing, so the empty array is built from
        # the declared type instead of asking GDAL for zero elements.
        try:
            raw = np.empty(shape, dtype=_numpy_dtype_of(data_type))
        except ValueError as error:
            raise ValueError(
                f"{name} has an empty extent and a compound type this reader "
                f"cannot describe: {error}"
            ) from error
    elif type_class == gdal.GEDTC_STRING:
        # The one class `ReadAsArray` cannot serve: with GDAL's exceptions on,
        # which importing pyramids turns on, it raises "String buffer data type
        # not supported in SWIG bindings". `Read` returns the decoded strings.
        # `object`, not `<U`: a NULL entry comes back as `None`, which a `<U`
        # array cannot hold, so letting NumPy choose made the dtype depend on
        # whether every entry happened to be written.
        raw = np.asarray(md_arr.Read(), dtype=object).reshape(shape)
    else:
        # Numeric and compound alike: GDAL builds the structured dtype for a
        # compound record itself, with the declared offsets and record size.
        try:
            raw = md_arr.ReadAsArray()
        except RuntimeError as error:
            if type_class != gdal.GEDTC_COMPOUND:
                # An I/O or decompression failure on an ordinary array: not a
                # type problem, so GDAL's own message is the accurate one.
                raise
            # A compound record with a string field is unreadable through the
            # SWIG bindings by *either* reader. There is nothing to materialise,
            # so this refuses, but in terms of the variable rather than with
            # GDAL's bare message.
            raise ValueError(
                f"{name} cannot be read: GDAL's Python bindings do not support "
                f"its compound type ({error}). A compound with a string field "
                "is the usual cause."
            ) from error
    return np.asarray(raw)


def _read_md_array_attributes(md_arr: gdal.MDArray) -> dict[str, Any]:
    """The array's attributes as a plain dict, skipping any that will not read.

    The labels the raw `MDArray` used to expose through its attribute API.
    Carrying them is part of what makes the wrapper a better answer than the
    handle it replaced rather than merely a safer one.

    Args:
        md_arr: The array whose attributes to read.

    Returns:
        dict[str, Any]: Each readable attribute by name. `scale_factor` and
        `add_offset` are absent: GDAL lifts them out of the attribute list, and
        they are carried as `scale` / `offset` instead.
    """
    attributes: dict[str, Any] = {}
    for attribute in md_arr.GetAttributes() or []:
        try:
            attributes[attribute.GetName()] = attribute.Read()
        except RuntimeError:
            # One unreadable attribute must not cost the caller the values.
            continue
    return attributes


def _numpy_dtype_of(data_type: gdal.ExtendedDataType) -> np.dtype:
    """The NumPy dtype matching a GDAL extended type, whatever its class.

    Used to give a zero-length variable an array of the right type without
    reading it, since GDAL declines a read of no elements.

    Args:
        data_type: The array's declared type.

    Returns:
        np.dtype: The numeric dtype, the compound record dtype, or `object` for a
        string array -- the dtype a non-empty read of each produces.

    Raises:
        ValueError: The type is a compound whose own components are not all
            numeric; see `_compound_dtype`.

    Examples:
        - A numeric type maps straight onto its NumPy counterpart:
            ```python
            >>> from osgeo import gdal
            >>> _numpy_dtype_of(gdal.ExtendedDataType.Create(gdal.GDT_Int16))
            dtype('int16')

            ```
        - A string type maps onto `object`, which can hold a missing entry:
            ```python
            >>> from osgeo import gdal
            >>> _numpy_dtype_of(gdal.ExtendedDataType.CreateString())
            dtype('O')

            ```
    """
    type_class = data_type.GetClass()
    if type_class == gdal.GEDTC_NUMERIC:
        dtype = np.dtype(gdal_to_numpy_dtype(data_type.GetNumericDataType()))
    elif type_class == gdal.GEDTC_COMPOUND:
        dtype = _compound_dtype(data_type)
    else:
        # `object`, the dtype the non-empty string read produces, so an empty
        # variable and a populated one agree.
        dtype = np.dtype(object)
    return dtype


def _compound_dtype(data_type: gdal.ExtendedDataType) -> np.dtype:
    """The NumPy structured dtype matching a GDAL compound type.

    Reached only through `_numpy_dtype_of`, which is itself called only from the
    zero-length branch of `_labeled_array_from_md_array`. So this runs for a
    compound variable with a zero-length dimension and nothing else: everywhere
    else there is something to read, and `ReadAsArray` builds this same dtype
    itself -- with the same offsets and record size -- for every non-empty
    compound, nested ones included.

    Built from the components GDAL declares -- name, byte offset and numeric
    type -- with the record size as the itemsize, so the field padding of the
    original struct is preserved rather than assumed away. A `(Byte, Int32)`
    record is the short illustration: GDAL declares it 8 bytes wide with the
    second field at offset 4, while a dtype built from the formats alone packs
    it into 5 and misreads every record after the first.

    Args:
        data_type: A compound `ExtendedDataType`.

    Returns:
        np.dtype: A structured dtype of the same memory layout.

    Raises:
        ValueError: A component is not itself numeric -- a nested compound or a
            string field -- so `GetNumericDataType()` reports `GDT_Unknown`,
            which has no NumPy counterpart.

    Examples:
        - The declared record size is honoured, so the padding survives:
            ```python
            >>> import numpy as np
            >>> from osgeo import gdal
            >>> record = gdal.ExtendedDataType.CreateCompound(
            ...     "rec",
            ...     8,
            ...     [
            ...         gdal.EDTComponent.Create(
            ...             "flag", 0, gdal.ExtendedDataType.Create(gdal.GDT_Byte)
            ...         ),
            ...         gdal.EDTComponent.Create(
            ...             "count", 4, gdal.ExtendedDataType.Create(gdal.GDT_Int32)
            ...         ),
            ...     ],
            ... )
            >>> dtype = _compound_dtype(record)
            >>> dtype.names
            ('flag', 'count')
            >>> dtype.itemsize
            8

            ```
        - A dtype built from the formats alone packs the same record into five
          bytes, which is the misreading this avoids:
            ```python
            >>> import numpy as np
            >>> np.dtype([("flag", "u1"), ("count", "i4")]).itemsize
            5

            ```
    """
    components = data_type.GetComponents()
    return np.dtype(
        {
            "names": [component.GetName() for component in components],
            "formats": [
                gdal_to_numpy_dtype(component.GetType().GetNumericDataType())
                for component in components
            ],
            "offsets": [component.GetOffset() for component in components],
            "itemsize": data_type.GetSize(),
        }
    )


def _container_summary(nc: NetCDFBase) -> str:
    """Describe the store, reporting only what this container can actually know.

    Sourced from `metadata.variables` -- a `dict[str, VariableInfo]` carrying
    name / shape / dtype / unit for every array including the coordinates. Looping
    `get_variable()` instead would raise on every non-raster variable and produce a wall of
    text (#1090).

    This is the summary that costs something. In multidimensional mode the first call builds
    :attr:`metadata`, which walks every array in the store: ~44 ms and one file open locally,
    cached from then on, so a second `print(nc)` is ~0.5 ms. That is the same cost the
    previous summary paid -- it interpolated `metadata` too. The variable summary pays none
    of it.

    That list is deliberately **not** :attr:`variable_names`: it enumerates every array, so it
    includes the coordinates and bounds that the data-variable list leaves out, and it is keyed
    in metadata order rather than the store's declared one. A structural summary wants the whole
    picture; a caller asking "what can I extract" wants :attr:`variable_names`.

    `none` is printed only where it is a fact. In multidimensional mode the store
    publishes its dimensions, variables and groups, so an empty one genuinely means there
    are none. Classic (non-MDIM) mode publishes no such metadata at all, so the same word
    there would be a positive false claim about a store that does have dimensions -- those
    lines are omitted instead, and the variable list falls back to `variable_names`.

    That fallback is thin: `variable_names` in classic mode parses subdataset metadata, and a
    store whose bands GDAL exposes directly has no subdatasets, so it answers `[]` for nine
    of the eleven banded classic fixtures in the corpus and the line is omitted for them. It
    still earns its place for the subdataset-style stores, where it is the only variable
    listing available.

    The raster block appears only when the container carries bands. An MDIM container has
    none -- that is the #1090 defect, where `rows` / `columns` / `cell_size` returned
    GDAL's in-memory placeholder -- but a classic-mode container exposes the store's bands
    directly, and there those numbers are the real grid.

    The cell size within that block is dropped when GDAL reports no geotransform for the store.
    A curvilinear or unstructured store has no affine mapping, so `cell_size` there is 1.0 by
    construction rather than by measurement; the shape and band count are still real, so the
    line stays and only the `@ ...` term goes.

    Args:
        nc: The container to describe.

    Returns:
        str: A short multi-line summary.
    """
    label, _ = _store_label(nc)
    lines = [f"<NetCDF {label}>"]
    published = nc._is_md_array

    sizes = nc.dimension_sizes or {}
    dims = _capped_join([f"{name}={size}" for name, size in sizes.items()])
    lines.extend(_optional_line("dimensions", dims, published))

    # Classic mode never populates `metadata.variables` -- true for all 22 classic-openable
    # corpus fixtures -- so the table branch is unreachable there and the fallback is the
    # only listing; skipping the lookup keeps that explicit rather than incidental.
    variables = (nc.metadata.variables or {}) if published else {}
    if variables:
        lines.extend(_variable_table_lines(variables))
    else:
        lines.extend(_variable_name_lines(nc.variable_names or [], published))

    lines.extend(_grid_lines(nc))
    groups = _capped_join(list(nc.group_names or []))
    lines.extend(_optional_line("groups", groups, published))
    lines.append(_summary_line("CRS", nc._crs_label()))
    attributes = _global_attribute_count(nc, published)
    if attributes or published:
        # Not `_optional_line`: an MDIM store with no global attributes reports
        # "0 global", which is a fact, where that helper would render "none".
        lines.append(_summary_line("attributes", f"{attributes} global"))
    return "\n".join(lines)


def _variable_summary(nc: NetCDFBase) -> str:
    """Describe the raster this variable genuinely is.

    Per-band sequences are collapsed when uniform: a 12-band variable reports
    `float32` rather than `['float32'] * 12`. The band axis is named by its
    dimension (`12 along time`) rather than `Band_1 ... Band_12`, because the
    raster vocabulary for a time axis is a standing source of confusion (#1090).

    Reads no pixels, computes no statistics, and never builds :attr:`metadata`: it reads
    band-level properties off the open handle, so it opens no file. What it does cost is a
    few milliseconds of per-band property reads -- most of it :attr:`dtype`, which resolves
    each band through the dtype catalog -- not a walk of the store. That walk was paid by
    :meth:`get_variable` before the caller could hold a variable at all (~36 ms locally,
    one file open).

    Note that `repr()` is a different contract and is unchanged -- it is still
    `gdal.Info`, so the surfaces that auto-display an object (a notebook cell, a debugger's
    variable pane, pytest's assertion output) still show GDAL's `Size is 512, 512`
    placeholder for a container. Only `str()` / `print()` route here.

    Args:
        nc: The variable to describe.

    Returns:
        str: A short multi-line summary.
    """
    # `copy()` and some in-memory results carry no source name; "unnamed" says so rather than
    # printing a bare "?" where a name belongs.
    name = nc._source_var_name or "unnamed"
    # A variable subset's raster is an in-memory MDArray view, so it has no path of its own;
    # the container it came from does.
    parent = getattr(nc, "_parent_nc", None)
    label, in_memory = _store_label(nc)
    if in_memory and parent is not None:
        label, in_memory = _store_label(parent)
    header = f"<Variable {name}" + ("" if in_memory else f" - {label}")
    lines = [header + ">"]

    # `cell_size` is always a float, and `:g` trims the trailing zeros that make a summary
    # unreadable -- at the cost of rounding to 6 significant digits, so read the value from
    # `cell_size` rather than from this line when it matters.
    cell_text = f"{nc.cell_size:g}"
    lines.append(
        f"  grid    : {nc.rows} x {nc.columns} @ {cell_text}, {nc._crs_label()}"
    )

    band_axis = nc._band_dim_name
    bands = f"  bands   : {nc.band_count}"
    if band_axis:
        bands += f" along {band_axis}"
    lines.append(bands)

    units = _collapse_uniform(nc.bands.band_units)
    if units:
        lines.append(f"  units   : {units}")
    dtype = _collapse_uniform(nc.dtype)
    if dtype:
        lines.append(f"  dtype   : {dtype}")
    nodata = _collapse_uniform(nc.no_data_value)
    if nodata is not None:
        lines.append(f"  no-data : {nodata}")
    return "\n".join(lines)


class _HasDtype(Protocol):
    """The one member `_variable_dtype` reads from a raster variable.

    Structural rather than `NetCDFBase` so the annotation states the *whole* dependency: this
    helper reads a band-type list and nothing else, and a reader should not have to open
    the body to learn that a 200-member class is not required.

    It buys nothing for the tests, which is what an earlier version of this docstring
    claimed — `[tool.mypy] exclude` skips `tests/`, so a stub satisfies a nominal
    annotation there just as happily. `_open_variable` is annotated nominally and is
    stubbed by its tests in exactly the same way.
    """

    @property
    def dtype(self) -> list[str]:
        """One entry per band."""


class _HasRasterShape(_HasDtype, Protocol):
    """What `_variable_nbytes` needs on top of the dtype: a cell count.

    `band_count` is every non-spatial dimension flattened together, so this product is the
    whole cube rather than one plane.
    """

    @property
    def rows(self) -> int:
        """Raster height."""

    @property
    def columns(self) -> int:
        """Raster width."""

    @property
    def band_count(self) -> int:
        """Every non-spatial dimension, flattened."""


def _summarised(value: Any, limit: int = 120) -> str:
    """One attribute value, flattened to a single printable line.

    An `info()` summary imitates `ncdump -h`, whose shape is one attribute per line. A
    netCDF attribute is arbitrary text and need not cooperate: a ROMS store carries a
    `CPP_options` value over a thousand characters, and an `NLM_LBC` containing raw
    newlines that split one attribute across dozens of lines.

    Args:
        value: The attribute value, of any type.
        limit: Longest rendering to keep before truncating. Defaults to 120.

    Returns:
        str: The `repr`, with any real control characters collapsed to spaces, truncated
        with an ellipsis when it exceeds `limit`. Escape sequences `repr` itself produced
        are left as they are. A truncation that cut a quoted `repr` gets its closing quote
        back, so the `:key = <value> ;` line `info` prints still parses — which makes a
        truncated result `limit + 4` characters for a quoted value and `limit + 3` for one
        that does not end in a quote, such as a list's.

    Examples:
        - A short value is its ordinary `repr`:

          ```python
          >>> from pyramids.netcdf.netcdf import _summarised
          >>> _summarised("CF-1.6")
          "'CF-1.6'"
          >>> _summarised(6371229.0)
          '6371229.0'

          ```
        - A string's newline is already escaped by `repr`, so it arrives as one line
          and is kept exactly as written:

          ```python
          >>> from pyramids.netcdf.netcdf import _summarised
          >>> print(_summarised("first" + chr(10) + "second"))
          'first\\nsecond'

          ```
        - A backslash survives. Stripping the escape sequence instead, which this used
          to do, ate part of any Windows path it was given:

          ```python
          >>> from pyramids.netcdf.netcdf import _summarised
          >>> print(_summarised("C:" + chr(92) + "new" + chr(92) + "data"))
          'C:\\\\new\\\\data'

          ```
        - A value whose *repr* really does span lines is collapsed, since that is the
          one that breaks the summary's shape:

          ```python
          >>> import numpy as np
          >>> from pyramids.netcdf.netcdf import _summarised
          >>> chr(10) in _summarised(np.arange(40).reshape(8, 5))
          False

          ```
        - An over-long value is cut, and says so:

          ```python
          >>> from pyramids.netcdf.netcdf import _summarised
          >>> rendered = _summarised("x" * 500, limit=20)
          >>> rendered[-4:]
          "...'"
          >>> len(rendered)
          24

          ```

    See Also:
        NetCDFBase.info: The only caller, which renders one attribute per line with this.
    """
    # Only *real* control characters are collapsed. Replacing the two-character
    # backslash-n escape instead -- which this did -- corrupts any value holding a
    # backslash: a Windows path came back with part of a directory name eaten. It was
    # never needed either, because `repr` already escapes a string's newlines, so a
    # string attribute is one line before it arrives. What can still span lines is a
    # non-string repr, such as an array's.
    rendered = repr(value)
    for control in ("\n", "\r", "\t"):
        rendered = rendered.replace(control, " ")
    if len(rendered) > limit:
        # `repr` opens and closes with the same character, and `info` prints these inside a
        # `:key = <value> ;` line that imitates `ncdump -h`. Truncating bare left an opening
        # quote with nothing to match it, so the line no longer parsed as a quoted value.
        # Tested on the *last* character, not the first: `repr(b"...")` opens with `b'`, so
        # a leading-character test misses it and leaves the quote unmatched.
        closing = rendered[-1] if rendered[-1:] in {"'", '"'} else ""
        rendered = rendered[:limit] + "..." + closing
    return rendered


def _open_variable(nc: NetCDFBase, name: str) -> NetCDFBase | LabeledArray | None:
    """One variable, or `None` when the store will not hand it over.

    Introspection has to describe what it can rather than stop at the first name that
    refuses. A **classic** container enumerates its variables from the subdataset list,
    which can name an array GDAL then declines to open — `cf__12v__1d4-2d5-3d2-4d1__y-asc.nc`
    reports `precipitation_flux` and raises `RuntimeError: ... does not exist in the file
    system` on the way in. That is a defect in the classic enumeration, not in the caller,
    and it must not take `info()` down with it.

    Args:
        nc: The container to read from.
        name: A name `variable_names` reported.

    Returns:
        NetCDFBase | LabeledArray | None: The variable, or `None` when it cannot be opened.

    Warns:
        UserWarning: Once per name that will not open, carrying the name, the exception type
            and its message. The refusal is never silent: the three exceptions caught here
            have sources beyond the classic-enumeration wart — a `/vsicurl/` store raises
            `RuntimeError` on a transient network failure, and `get_variable` raises
            `ValueError` for more reasons than a bad name — so silence would make a remote
            read that half-failed indistinguishable from a store with a known-bad name list,
            both surfacing only as a quietly smaller `nbytes`.

    Examples:
        - The refusal this exists for, and a name from the same store that does open:

          ```python
          >>> from pyramids.netcdf import NetCDFBase
          >>> from pyramids.netcdf.netcdf import _open_variable
          >>> nc = NetCDFBase.read_file(
          ...     "tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc",
          ...     open_as_multi_dimensional=False,
          ... )
          >>> _open_variable(nc, "precipitation_flux") is None
          True
          >>> _open_variable(nc, "area").rows
          128

          ```
        - A name the store never had is the same `None`, not a `KeyError`:

          ```python
          >>> from pyramids.netcdf import NetCDFBase
          >>> from pyramids.netcdf.netcdf import _open_variable
          >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
          >>> _open_variable(nc, "nope") is None
          True

          ```

    See Also:
        NetCDFBase.dtypes: Types the names this returns, and reports `"unknown"` for a `None`.
        NetCDFBase.nbytes: Sizes them, and counts a `None` as `0`.
    """
    try:
        variable = nc[name]
    except (RuntimeError, KeyError, ValueError) as refusal:
        # Narrow *and* loud. The classic-enumeration wart below is the case this exists
        # for, but these three exceptions have other sources — a `/vsicurl/` store raises
        # `RuntimeError` on a transient network failure, and `get_variable` raises
        # `ValueError` for more reasons than a bad name. Silence would render a remote
        # read that half-failed indistinguishable from a store with a known-bad name list,
        # and both would come back as a quietly smaller `nbytes`.
        warnings.warn(
            f"{name!r} could not be opened, so it is reported as an unknown type and "
            f"sized as 0 bytes: "
            f"{type(refusal).__name__}: {refusal}. On a classic container this is usually "
            f"the subdataset list naming a variable by its standard_name — reopen with "
            f"open_as_multi_dimensional=True. Otherwise the read itself failed.",
            UserWarning,
            stacklevel=3,
        )
        variable = None
    return variable


def _variable_dtype(variable: _HasDtype | LabeledArray) -> str:
    """The dtype of one variable, whichever kind :meth:`NetCDFBase.get_variable` returned.

    A raster subset reports `dtype` as one entry **per band**, all the same because a band is
    a slice of one array; the first is taken. A `LabeledArray` has no `dtype` of its own and
    is read from the array it holds.

    Args:
        variable: A raster subset or a `LabeledArray`.

    Returns:
        str: The numpy dtype name, `"unknown"` for a subset reporting no bands.

    Examples:
        - A raster variable reports one name, not the per-band list it carries:

          ```python
          >>> from pyramids.netcdf import NetCDFBase
          >>> from pyramids.netcdf.netcdf import _variable_dtype
          >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
          >>> len(nc["temperature"].dtype)
          12
          >>> _variable_dtype(nc["temperature"])
          'float64'

          ```
        - A `LabeledArray` is read from the array it holds:

          ```python
          >>> from pyramids.netcdf import NetCDFBase
          >>> from pyramids.netcdf.netcdf import _variable_dtype
          >>> nc = NetCDFBase.read_file("tests/data/netcdf/ugrid__6v__1d5-2d1.nc")
          >>> _variable_dtype(nc["n_nodes_per_face"])
          'int64'

          ```

    See Also:
        _variable_nbytes: Sizes a variable using this.
    """
    if isinstance(variable, LabeledArray):
        name = str(np.asarray(variable.values).dtype)
    else:
        per_band = variable.dtype
        name = str(per_band[0]) if per_band else "unknown"
    return name


def _variable_nbytes(variable: _HasRasterShape | LabeledArray) -> int:
    """One variable's size in bytes, from its shape and dtype rather than its data.

    `rows * columns * band_count` is the whole cell count, not a plane's: GDAL flattens every
    non-spatial dimension into the bands axis, so a `(time, level, lat, lon)` cube reports
    `band_count` as `time * level`. Nothing is read — a `LabeledArray` is the one case whose
    array is already in memory, and there `nbytes` is simply its own.

    Args:
        variable: A raster subset or a `LabeledArray`.

    Returns:
        int: The byte count, `0` for a variable whose dtype cannot be named.

    Examples:
        - A 12-band 5x6 float64 cube is 2880 bytes, and nothing is read to say so:

          ```python
          >>> from pyramids.netcdf import NetCDFBase
          >>> from pyramids.netcdf.netcdf import _variable_nbytes
          >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
          >>> variable = nc["temperature"]
          >>> variable.band_count, variable.rows, variable.columns
          (12, 5, 6)
          >>> _variable_nbytes(variable)
          2880

          ```
        - A `LabeledArray` is sized from the array it already holds:

          ```python
          >>> from pyramids.netcdf import NetCDFBase
          >>> from pyramids.netcdf.netcdf import _variable_nbytes
          >>> nc = NetCDFBase.read_file("tests/data/netcdf/ugrid__6v__1d5-2d1.nc")
          >>> nc["node_lon"].values.shape
          (16,)
          >>> _variable_nbytes(nc["node_lon"])
          64

          ```

    See Also:
        _variable_dtype: Where the item size comes from.
    """
    if isinstance(variable, LabeledArray):
        size = int(np.asarray(variable.values).nbytes)
    else:
        cells = int(variable.rows) * int(variable.columns) * int(variable.band_count)
        kind = _variable_dtype(variable)
        # `np.dtype("unknown")` is a TypeError, and `_variable_dtype` documents `"unknown"`
        # as its answer for a subset reporting no bands — so the size of a variable whose
        # type cannot be named has to be 0 here, not an exception out of `nc.nbytes`.
        size = 0 if kind == "unknown" else cells * int(np.dtype(kind).itemsize)
    return size


def _with_receiver(receiver: NetCDFBase | None, objs: Any) -> list:
    """The cubes a join should read: `objs`, after the receiver when there is one.

    Args:
        receiver: The cube the join was reached through, or `None` for a class call.
        objs: The cubes the caller passed.

    Returns:
        list: The cubes to join, in order.
    """
    cubes = list(objs)
    return cubes if receiver is None else [receiver, *cubes]


class _joins_cubes:  # noqa: N801
    """Descriptor for the two joins: callable on the class, and on a cube.

    `NetCDFBase.concat([a, b], "time")` is the canonical spelling, but
    `first.concat([second], "time")` is a natural reading of "join this cube with that
    one" — and as a plain `classmethod` it silently returned only `second`, because a
    classmethod cannot see the instance it was reached through. Here it can: an instance
    call puts the receiver at the front of the list, so both spellings answer the same
    cube.

    The wrapped function takes the receiver as its first parameter — the cube it was
    reached through, or `None` for a class call — and `_with_receiver` turns that into
    the list to join.
    """

    def __init__(self, function: Callable) -> None:
        """Wrap the join.

        Args:
            function: The join, taking `(objs, ...)`.
        """
        self._function = function
        self.__doc__ = function.__doc__

    def __get__(self, instance: Any, owner: type | None = None) -> Callable:
        """Bind the join to the class or to a cube.

        Args:
            instance: The cube it was reached through, or `None` for a class call.
            owner: The class.

        Returns:
            Callable: The join, with the receiver prepended on an instance call.
        """

        def call(*args: Any, **kwargs: Any) -> NetCDFBase:
            """Join, with the receiver threaded in as the wrapped function's first argument.

            Args:
                *args: Passed through.
                **kwargs: Passed through.

            Returns:
                NetCDFBase: The joined cube.
            """
            return cast("NetCDFBase", self._function(instance, *args, **kwargs))

        call.__doc__ = self._function.__doc__
        call.__name__ = self._function.__name__
        return call


class _DimensionRemap:
    """The destination groups and dimensions a container rebuild binds its arrays to.

    Owns the clump a store rebuild would otherwise thread through every call — the destination
    store, the `{old: new}` renames, the dropped names, the source groups paired with their
    destination twins and the dimensions resolved so far — and the behaviour over it: binding a
    group, resolving an array's axes, and carrying each dimension's coordinate array across.

    A dimension is keyed by its **full store path**, not its bare name, because a netCDF-4 store
    may declare same-named dimensions of different lengths in different groups (the suite's
    grouped fixture does: a 74-long `/recNum` at the root and a 76-long `air_press` inside one
    flight group). Each one is created in the destination twin of the group that declares it, so
    a sub-group array spanning a dimension declared in an ancestor keeps referencing it there.

    Used by :meth:`NetCDFBase._rebuilt_container`.
    """

    def __init__(
        self,
        dst_group: gdal.Group,
        rename: dict[str, str],
        drop: set[str],
        recreate: Callable[..., gdal.MDArray],
    ) -> None:
        """Bind the remap to one destination store.

        Args:
            dst_group: The fresh root group of the destination store. A dimension whose
                declaring group is not bound falls back to it.
            rename: `{old: new}` dimension renames; a name not listed is carried unchanged.
            drop: Dimension names that must not be created.
            recreate: The packing-preserving array copy, called as
                `recreate(dst_group, name, src_array, dst_dims, dim_rename)`. Injected rather
                than imported so this value object does not depend on the class it serves
                (:meth:`NetCDFBase._recreate_md_array` is what the rebuild passes).
        """
        self._dst_root = dst_group
        self._rename = rename
        self._drop = drop
        self._recreate = recreate
        self._dims: dict[str, gdal.Dimension] = {}
        self._src_groups: dict[str, gdal.Group] = {}
        self._dst_groups: dict[str, gdal.Group] = {}

    @staticmethod
    def _declaring_path(full_name: str) -> str:
        """The `/`-rooted path of the group a full store path sits in.

        Args:
            full_name: A full store path, as `GetFullName()` reports it (`/time`, `/g/recNum`).

        Returns:
            str: The declaring group's path (`/` for a root-level name).
        """
        head = full_name.rsplit("/", 1)[0]
        return head or "/"

    def bind(self, src_group: gdal.Group, dst_group: gdal.Group) -> None:
        """Pair a source group with the destination group standing in for it.

        Every group the rebuild touches — the working group, each of its sub-groups, and each
        ancestor above a `get_group` view — is bound, so a dimension and its coordinate array
        are recreated in the same place they were declared.

        Args:
            src_group: The source `gdal.Group`.
            dst_group: Its freshly created destination twin.
        """
        self._src_groups[src_group.GetFullName()] = src_group
        self._dst_groups[src_group.GetFullName()] = dst_group

    def source_coordinate(self, dim: gdal.Dimension) -> gdal.MDArray | None:
        """The source array that stamps `dim`, or `None` when it has none.

        GDAL's own answer (`GetIndexingVariable`) comes first: it is the only one that finds a
        coordinate array named differently from its dimension (the grouped fixture indexes
        `/recNum` by `/UTC_time`). A store that declares no indexing variable falls back to the
        CF convention of a 1-D array named after the dimension, in the dimension's own group.

        Args:
            dim: The source dimension to find the coordinate array of.

        Returns:
            gdal.MDArray | None: The coordinate array, or `None`.
        """
        coord = dim.GetIndexingVariable()
        if coord is None:
            src_group = self._src_groups.get(self._declaring_path(dim.GetFullName()))
            name = dim.GetName()
            if src_group is not None and name in (src_group.GetMDArrayNames() or []):
                candidate = src_group.OpenMDArray(name)
                axes = [axis.GetFullName() for axis in candidate.GetDimensions()]
                if axes == [dim.GetFullName()]:
                    coord = candidate
        return coord

    def coordinate_paths(self, src_groups: Iterable[gdal.Group]) -> set[str]:
        """The full store paths of every coordinate array the given groups' arrays reach.

        The rebuild creates a coordinate array only through :meth:`_created`, on demand, so the
        array walk has to know which names *not* to copy as data. Dimensions are collected both
        from each group's own list and from its arrays' axes, so an ancestor group's axis — which
        the working group does not declare — is covered too.

        Args:
            src_groups: The source groups whose arrays the rebuild will walk.

        Returns:
            set[str]: Full store paths of the coordinate arrays.
        """
        paths = set()
        for src_group in src_groups:
            dims = list(src_group.GetDimensions() or [])
            for array_name in src_group.GetMDArrayNames() or []:
                dims.extend(src_group.OpenMDArray(array_name).GetDimensions())
            for dim in dims:
                coord = self.source_coordinate(dim)
                if coord is not None:
                    paths.add(coord.GetFullName())
        return paths

    def _created(self, dim: gdal.Dimension) -> gdal.Dimension:
        """The destination twin of `dim`, created under its new name on first sight.

        Creation is on demand — only a dimension some surviving array actually spans is ever
        born, which is what keeps a `drop` from leaving an axis nothing references declared in
        the result (M1) — and it is the one place a dimension's coordinate array is carried
        across, so a coordinate follows its dimension or neither appears.

        Args:
            dim: A source dimension, taken from an array's axes.

        Returns:
            gdal.Dimension: The destination dimension bound to the (possibly renamed) name.

        Raises:
            ValueError: `dim` is being dropped. A dimension is born here and nowhere else, so
                the guard belongs here: without it an array reaching `axes` while spanning a
                dropped axis would resurrect that axis in the destination.
        """
        name = dim.GetName()
        if name in self._drop:
            raise ValueError(
                f"_DimensionRemap: {name!r} is being dropped, so it has no destination "
                "dimension; the rebuild must skip every array that spans it."
            )
        key = dim.GetFullName()
        if key not in self._dims:
            host = self._dst_groups.get(self._declaring_path(key), self._dst_root)
            self._dims[key] = host.CreateDimension(
                self._rename.get(name, name),
                dim.GetType(),
                dim.GetDirection(),
                dim.GetSize(),
            )
            self._carry_coordinate(dim, host)
        return self._dims[key]

    def _carry_coordinate(self, dim: gdal.Dimension, host: gdal.Group) -> None:
        """Recreate `dim`'s coordinate array in `host` and attach it to the new dimension.

        This is what keeps a renamed axis carrying its *own* stamps and `units`, rather than
        inheriting whatever the recycled name was associated with in the store (M3), and what
        keeps a `get_group` view's inherited spatial axes — and so its geotransform — when the
        coordinate arrays live in an ancestor group (H1). The array is renamed only when it is
        named after its dimension; a differently named one keeps its own name.

        Args:
            dim: The source dimension whose destination twin has just been created.
            host: The destination group the twin was created in.
        """
        src_coord = self.source_coordinate(dim)
        if src_coord is not None and not (
            {axis.GetName() for axis in src_coord.GetDimensions()} & self._drop
        ):
            name = dim.GetName()
            target = (
                self._rename.get(name, name)
                if src_coord.GetName() == name
                else src_coord.GetName()
            )
            self._dims[dim.GetFullName()].SetIndexingVariable(
                self.recreate(host, target, src_coord)
            )

    def axes(self, src_array: gdal.MDArray) -> list:
        """The destination dimensions for every axis of `src_array`.

        An array need not span a dimension its own group declares: in a `get_group` view, and in
        a netCDF-4 store that shares its axes from the root, the arrays reference dimensions
        declared in an ancestor group, which `GetDimensions()` does not list. Those are resolved
        from the array's own axis, which carries path/name/type/direction/size — without it the
        rebuild died with a bare `KeyError` on the axis name.

        Args:
            src_array: The source array being recreated.

        Returns:
            list: Its axes, as destination dimensions, in order.
        """
        return [self._created(axis) for axis in src_array.GetDimensions()]

    def recreate(
        self, dst_group: gdal.Group, var_name: str, src_array: gdal.MDArray
    ) -> gdal.MDArray:
        """Copy `src_array` into `dst_group`, re-bound onto its destination axes.

        The renames go with it, so a CF attribute naming a renamed dimension is rewritten in
        the copy instead of being left pointing at an axis the result no longer declares.

        Args:
            dst_group: The destination group to create the copy in.
            var_name: The name to create it under.
            src_array: The source array to copy.

        Returns:
            gdal.MDArray: The freshly written copy.
        """
        return self._recreate(
            dst_group, var_name, src_array, self.axes(src_array), self._rename
        )


def _summary_physical(var: Any) -> np.ndarray | None:
    """A variable's physical, no-data-masked float64 values for `summary`, or `None` if non-numeric.

    The two variable shapes a container holds are read the way each stores its values: a spatial
    variable is a `NetCDFBase` subset, read through `read_array(masked=True)` so the result is already
    in physical units (CF `scale`/`offset` applied) with its no-data cells masked; a `LabeledArray`
    keeps its values packed, so the stored no-data is blanked to NaN first and the CF unpacking
    (`packed * scale + offset`) is applied here to match. A non-numeric variable returns `None`, for
    the caller to skip or reject.

    Args:
        var: A container variable — a `NetCDFBase` subset (has `read_array`) or a `LabeledArray`.

    Returns:
        numpy.ndarray | None: The float64, NaN-masked physical values, or `None` when non-numeric.
    """
    if hasattr(var, "read_array"):
        raw = np.ma.asarray(var.read_array(masked=True))
        physical = (
            np.asarray(np.ma.filled(raw.astype("float64"), np.nan))
            if np.issubdtype(raw.dtype, np.number)
            else None
        )
    else:
        vals = np.asarray(var.values)
        if np.issubdtype(vals.dtype, np.number):
            masked = gaps_as_nan(vals, getattr(var, "no_data_value", None))
            scale = getattr(var, "scale", None)
            offset = getattr(var, "offset", None)
            if scale is not None:
                masked = masked * scale
            if offset is not None:
                masked = masked + offset
            physical = np.asarray(masked)
        else:
            physical = None
    return physical


def _is_netcdf_write(path: str | Path, driver: str | None) -> bool:
    """Whether a `to_file` call goes to the netCDF writer.

    Args:
        path: The destination; `.nc` and `.nc4` name netCDF.
        driver: The caller's explicit driver, which beats the extension.

    Returns:
        bool: `True` for a netCDF extension with no driver, or with netCDF named.
    """
    extension = Path(str(path)).suffix[1:].lower()
    return extension in ("nc", "nc4") and (driver is None or driver.lower() == "netcdf")


def _check_netcdf_write_options(options: dict[str, Any]) -> None:
    """Refuse the `to_file` options the netCDF writer cannot honour.

    `band`, `driver`, `lock` and `reopen` pass: none of them changes what a netCDF
    write produces, and `DatasetCollection.to_file` sends `band` and `reopen` whatever
    the format.

    Args:
        options: The keyword options given to `to_file`.

    Raises:
        TypeError: An option `to_file` does not have.
        ValueError: `compute=False` or `creation_options`, which this writer would
            otherwise drop without a word.
    """
    known = {
        "band",
        "tile_length",
        "creation_options",
        "driver",
        "compute",
        "lock",
        "reopen",
    }
    unknown = sorted(set(options) - known)
    if unknown:
        raise TypeError(f"to_file() got an unexpected keyword argument {unknown[0]!r}")
    if not options.get("compute", True):
        raise ValueError(
            "to_file(compute=False) is not supported for a netCDF file, which is "
            "written immediately. Wrap the call in `dask.delayed` to defer it."
        )
    if options.get("creation_options"):
        raise ValueError(
            "to_file(creation_options=...) is not supported for a netCDF file: the "
            "multidimensional writer does not apply them."
        )
    if options.get("tile_length") is not None:
        # The logger and wording the classic writer uses for every non-GeoTIFF driver.
        logging.getLogger("pyramids.dataset").warning(
            "tile_length is a GeoTIFF-only option and is ignored for the netCDF driver."
        )


class _NetCDFIO(_IO):
    """The :class:`~pyramids.dataset.engines.io._IO` engine of a NetCDF, `nc.io`.

    Two things differ from a raster:

    * **A lazy read of a variable.** A NetCDF variable (:class:`Variable`) is an MDArray-derived
      view with no file on disk: its backing raster's `GetDescription()`, and so
      `_ds._file_name`, is empty. The base lazy arm reopens the file by that name for each
      chunk, which is `gdal.Open('')` and fails at `.compute()` (#1697). Such a read goes
      through the MDArray reader. Every other `nc.io.read_array` is the base one.
    * **Writing netCDF.** The base writer would name the bands `Band1..BandN` (#1860).

    `NetCDFBase.read_array` and `NetCDFBase.to_file` are facades over `_read_variable` and
    `_save`.
    """

    _ds: NetCDFBase

    @renamed_arguments("0.100.0", threadsafe="thread_safe")
    def read_array(self, *args, **kwargs):
        """Read cells, with a lazy read of a path-less variable sent to the MDArray reader.

        That is a chunked (`chunks=`) read whose owner has no file path, i.e. a
        :class:`Variable` (#1697). It takes the arguments of `_IO.read_array`, and the defaults
        of `NetCDFBase.read_array`, so the two spellings agree. Every other read is the base
        `_IO` one, unchanged.
        """
        if kwargs.get("chunks") is not None and not self._ds._file_name:
            result = self._read_variable(None, *args, **kwargs)
        else:
            result = super().read_array(*args, **kwargs)
        return result

    def _read_variable(
        self,
        variable: str | None = None,
        band: int | None = None,
        window: list[int] | None = None,
        unpack: bool = True,
        *,
        bbox: Bbox | list[float] | None = None,
        epsg: Any = None,
        chunks: Any = None,
        lock: Any = None,
        masked: bool = False,
        bbox_rounding: str = "cover",
        squeeze: bool = False,
    ) -> ArrayLike:
        """Read a variable of a container, or the one this object holds.

        :meth:`NetCDFBase.read_array` is the public form and documents the arguments.
        """
        read_window = self._ds._resolve_bbox_to_window(window, bbox, epsg, chunks)
        is_container = self._ds._is_root_container
        if is_container:
            if variable is None:
                self._ds._check_not_container("read_array")
            subset = self._ds.get_variable(cast("str", variable))
            if not isinstance(subset, NetCDFBase):
                # `get_variable` hands back a `LabeledArray` for anything
                # GDAL cannot expose as a raster -- a 1-D array (`time_bounds`,
                # `band_id`, a grouped store's `flight_03/CO`) or a non-numeric
                # one. `variable_names` enumerates several such arrays on the
                # GOES fixture, so this is a name the container advertises;
                # delegating blindly answered it with
                # `AttributeError: 'MDArray' object has no attribute
                # 'read_array'`, which reads as a pyramids bug rather than a
                # shape mismatch.
                return self._ds._read_non_raster_variable(
                    cast("str", variable),
                    band,
                    read_window,
                    chunks,
                    masked,
                    unpack,
                    subset,
                )
            return subset.read_array(
                band=band,
                window=read_window,
                unpack=unpack,
                chunks=chunks,
                lock=lock,
                masked=masked,
                bbox_rounding=bbox_rounding,
                squeeze=squeeze,
            )
        if variable is not None and variable != self._ds._source_var_name:
            raise ValueError(
                f"This NetCDFBase instance is already pinned to variable "
                f"{self._ds._source_var_name!r}; cannot re-read as "
                f"{variable!r}. Call read_array on the parent container "
                "instead."
            )
        if chunks is None:
            result = self._read_eager(band, read_window, masked, bbox_rounding, unpack)
            # squeeze=False (the default, #1241) converges the eager shape on the lazy one: undo
            # GDAL's row-major band flatten and the singleton squeeze so a full read returns the
            # dimension-preserving (*band_sizes, rows, cols) (#1226). Only for a full read; a
            # band= read already selects a single plane.
            if not squeeze and band is None:
                result = self._ds._preserve_band_dims(result)
        else:
            result = self._ds._read_array_lazy_processed(
                chunks, lock, unpack, masked, squeeze, read_window
            )
        return cast(ArrayLike, result)

    def _read_eager(
        self,
        band: int | None,
        window: Any,
        masked: bool,
        bbox_rounding: str = "cover",
        unpack: bool = True,
    ) -> ArrayLike:
        """Eager (numpy) read through the base raster reader.

        Unpacking happens exactly once, and from the same pair the lazy path uses. A
        variable's MEM raster usually carries the CF packing on its band (`GetScale` /
        `GetOffset` answer the `scale_factor` / `add_offset` the MDArray declares), so
        forwarding `unpack` *and* applying it here multiplied the packing in twice --
        `100 -> 2.5 -> 1.525`, plausible and wrong.

        Which pair to apply is `_effective_packing`'s decision, shared with the lazy
        arm so the two cannot answer in different units. Falling through with
        `unpack` untouched keeps the per-band case working for a
        variable that declares nothing of its own, since a raster may hold a
        different factor per band while an MDArray has just the one.
        """
        scale, offset = self._ds._effective_packing()
        if unpack and not _is_identity_packing(scale, offset):
            raw = self.read_array(
                band=band,
                window=window,
                masked=masked,
                bbox_rounding=bbox_rounding,
                unpack=False,
            )
            return cast(ArrayLike, apply_unpack(raw, scale, offset))
        return cast(
            ArrayLike,
            self.read_array(
                band=band,
                window=window,
                masked=masked,
                bbox_rounding=bbox_rounding,
                unpack=unpack,
            ),
        )

    def to_file(
        self,
        path: str | Path,
        band: int = 0,
        tile_length: int | None = None,
        creation_options: dict[str, Any] | list[str] | None = None,
        driver: str | None = None,
        *,
        compute: bool = True,
        lock: Any = None,
        reopen: bool = True,
    ) -> Any:
        """Write the dataset to a file, as netCDF when the path or the driver says so.

        A `.nc` or `.nc4` file keeps the variable's name and its band dimensions, where the
        base writer would name the bands `Band1..BandN` (#1860). Every other extension
        (e.g. `.tif`), and an explicit `driver` naming another format, is the base raster
        write, unchanged.

        The parameters are those of `_IO.to_file`. `NetCDFBase.to_file` says which of
        them a `.nc` write refuses.
        """
        options: dict[str, Any] = {
            "band": band,
            "tile_length": tile_length,
            "creation_options": creation_options,
            "driver": driver,
            "compute": compute,
            "lock": lock,
            "reopen": reopen,
        }
        result: Any = None
        if _is_netcdf_write(path, driver):
            self._save(path, **options)
        else:
            result = super().to_file(path, **options)
        return result

    def _save(self, path: str | Path, **options: Any) -> None:
        """Write a container or a variable, refusing what the format cannot hold.

        :meth:`NetCDFBase.to_file` is the public form and documents the arguments.
        """
        path = Path(path)
        extension = path.suffix[1:].lower()
        if _is_netcdf_write(path, options.get("driver")):
            _check_netcdf_write_options(options)
            # A single-variable subset's `_copy_source` is a classic N-band raster, which the
            # netCDF driver writes as `Band1..BandN`, losing the variable's name and band
            # dimensions (#1860). Wrap it in a one-variable multidim container first, whose
            # `_copy_source` is the named multidim root.
            source = self._ds
            if source._is_subset:
                source = source._single_variable_container()
            source._write_netcdf(path)
        elif self._ds._is_md_array and not self._ds._is_subset:
            raise ValueError(
                "Cannot save a multidimensional NetCDFBase container as "
                f"'{extension}'. Use .nc extension or extract a "
                "variable first with .get_variable()."
            )
        else:
            self.to_file(path, **options)


class _NetCDFAnalysis(_Analysis):
    """The :class:`~pyramids.dataset.engines.analysis._Analysis` engine of a NetCDF variable.

    It is the one of a raster. A whole store has `_StoreAnalysis`, which runs its methods on every
    variable.
    """

    _ds: NetCDFBase


class _NetCDFGlyph(_Glyph):
    """The :class:`~pyramids.dataset.engines.glyph._Glyph` engine of a NetCDF, `nc.glyph`.

    A cube is plotted by variable and dimension, not by band, so `plot` and `animate` take
    other arguments than on a raster. `histogram` and `vector_field` are the raster ones.
    """

    _ds: NetCDFBase

    def animate(  # type: ignore[override]
        self,
        variable: str | None = None,
        dim: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Animate a variable along one of its non-spatial dimensions.

        :meth:`NetCDFBase.animate` documents the arguments.
        """
        return self.plot(
            variable=variable, animate=dim if dim is not None else True, **kwargs
        )

    def plot(  # type: ignore[override]
        self,
        variable: str | None = None,
        *,
        backend: str = "matplotlib",
        selectors: Selectors | None = None,
        facet: FacetSpec | None = None,
        axes: CoordinateSpec | None = None,
        kind: str = "auto",
        animate: bool | str | None = None,
        chunks: Any | None = None,
        basemap: bool | str | dict[str, Any] | Basemap | None = None,
        exclude_value: Any | None = None,
        title: str | None = None,
        colorbar: bool | ColorBar | None = None,
        points: np.ndarray | PointOverlay | None = None,
        color: ColorScaling | None = None,
        contour: Contour | None = None,
        cells: CellValues | None = None,
        data_style: DataStyle | None = None,
        fig: Figure | None = None,
        ax: Axes | None = None,
        **kwargs: Unpack[PlotKwargs],
    ) -> ArrayGlyph:
        """Plot a 2-D slice of a variable, a grid of slices, or an animation.

        :meth:`NetCDFBase.plot` documents the arguments.
        """
        if animate:
            # `PlotKwargs` lists the options of a still plot, so `interval` is not in it.
            require_frame_interval(cast("float | None", kwargs.get("interval")))
        if backend != "matplotlib":
            reject_mpl_only_params(
                backend,
                color=color,
                contour=contour,
                cells=cells,
                data_style=data_style,
                points=points,
                facet=facet,
                chunks=chunks,
                colorbar=colorbar if is_colorbar_spec(colorbar) else None,
            )
            forwarded = forward_kwargs(
                variable=variable,
                selectors=selectors,
                axes=axes,
                exclude_value=exclude_value,
                basemap=basemap,
                colorbar=None if is_colorbar_spec(colorbar) else colorbar,
                title=title,
                kind=None if kind == "auto" else kind,
                animate=animate,
            )
            return cast(
                "ArrayGlyph",
                render_via_backend(self._ds, backend, **forwarded, **kwargs),
            )
        # `colorbar`/`points` and the typed render groups (`color` / `contour` /
        # `cells` / `data_style`) are hoisted to explicit params for parity with
        # `Dataset.plot`. Spread the explicitly-set ones as their own `**` — kept in a
        # separate dict, not merged into the typed `**kwargs` (whose `PlotKwargs`
        # TypedDict has no group keys) — so the multi-mode render path consumes them.
        # Only inject when set: the facet path rejects `points` outright, so a default
        # `None` must not reach it, and an unset group must not override cleopatra's
        # backend default for that group.
        group_kwargs = nonnull_group_kwargs(
            color=color, contour=contour, cells=cells, data_style=data_style
        )
        if colorbar is not None:
            group_kwargs["colorbar"] = colorbar
        if points is not None:
            group_kwargs["points"] = points
        result: ArrayGlyph = NetCDFPlot(self._ds).run(
            variable,
            selectors=selectors,
            facet=facet,
            axes=axes,
            kind=kind,
            animate=animate,
            chunks=chunks,
            basemap=basemap,
            exclude_value=exclude_value,
            title=title,
            fig=fig,
            ax=ax,
            **group_kwargs,
            **kwargs,
        )
        return result


#: An engine, for the method that builds one.
_E = TypeVar("_E")


class NetCDFBase(CFHistoryMixin, Dataset):
    """NetCDFBase.

    NetCDFBase class is a recursive data structure or self-referential object.
    The NetCDFBase class contains methods to deal with NetCDF files.

    NetCDFBase Creation guidelines:
        https://acdguide.github.io/Governance/create/create-basics.html
    """

    # NetCDFBase-only instance attributes assigned outside ``__init__``: the
    # temp-file path tracked for an interop round-trip (set by the interop
    # engine), the 2-D curvilinear coordinate windows carried on a
    # cropped subset (set by the selection engine, read defensively via
    # ``getattr`` in the plot engine), and the weak set of lazy-read file
    # managers created on first use by ``_register_lazy_manager``. The
    # latter is a declaration only — no class-level value — so a fresh
    # instance still reports "nothing tracked yet" through the
    # ``getattr(owner, "_lazy_managers", ...)`` lookups that read it.
    _interop_temp_path: str
    _curvilinear_coords: tuple[Any, Any] | None
    _lazy_managers: weakref.WeakSet[Any]

    def __reduce__(self):  # type: ignore[override]
        """Emit the extended recipe tuple carrying NetCDFBase mode flags.

        Overrides :meth:`RasterBase.__reduce__` to include
        `_is_md_array`, `_is_subset`, `_source_var_name`, `_group_path`,
        and `_open_options` (the seven-element recipe), which are
        required to reconstruct a container, group view, or
        variable-subset with matching identity and driver options.

        For variable-subset instances the `_file_name` attribute
        reflects the subset's GDAL description, which is typically
        empty or driver-specific. We therefore fall back to the
        parent container's `_file_name` when reconstructing a
        subset.

        Security:
            The recipe carries `_open_options` verbatim, so any secret a
            driver accepts as an open option is serialised into the pickle
            (spilled to disk / quoted in dask error reports). Treat such a
            pickle as a secret.

        Raises:
            TypeError: The NetCDFBase is in-memory, not on-disk — an empty
                `_file_name`, a `/vsimem/` path, or a `_vsimem_path`
                backing store shadowed by a cosmetic `name=` (checked on
                `self` or, for a subset, the parent). Pickling an
                in-memory NetCDFBase is not supported.
        """
        path = self._file_name
        parent = getattr(self, "_parent_nc", None)
        if (not path) and (self._is_subset or self._group_path) and parent is not None:
            path = parent._file_name
        # A cosmetic `from_bytes(name=...)` shadows `_file_name`; the real backing store is recorded
        # in `_vsimem_path` (on self, or the parent container for a subset). Consult it so a *named*
        # in-memory NetCDFBase raises the same immediate TypeError as an unnamed one, instead of pickling
        # into a recipe that only fails on unpickle (#1059; shadow family #1050/#1053/#1057/#1058).
        vsimem = getattr(self, "_vsimem_path", None) or (
            getattr(parent, "_vsimem_path", None) if parent is not None else None
        )
        if not path or path.startswith("/vsimem/") or vsimem:
            raise TypeError(
                f"NetCDFBase has no on-disk path (file_name={self._file_name!r}); "
                "pickling an in-memory NetCDFBase is not supported. Call "
                ".to_file(path) first to anchor it to disk."
            )
        return (
            _reconstruct_netcdf,
            (
                path,
                self._access,
                bool(self._is_md_array),
                bool(self._is_subset),
                self._source_var_name,
                self._group_path,
                tuple(self._open_options),
            ),
        )

    def __init__(
        self,
        src: gdal.Dataset,
        access: str = "read_only",
        open_as_multi_dimensional: bool = True,
        *,
        open_options: tuple[str, ...] | list[str] | None = None,
    ):
        """Initialize a NetCDF dataset wrapper.

        Args:
            src: A GDAL dataset handle (either classic or multidimensional).
            access: Access mode, either `"read_only"` or `"write"`.
                Defaults to `"read_only"`.
            open_as_multi_dimensional: If True the dataset was opened with
                `gdal.OF_MULTIDIM_RASTER` and supports groups, MDArrays,
                and dimensions. If False it was opened in classic raster
                mode (subdatasets, bands). Defaults to True.
            open_options: GDAL open options this store was opened with,
                captured so the base reopen paths (per-thread handles,
                lazy `chunks=` reads) reapply them. `None` (default)
                captures nothing (#1025).
        """
        if type(self) is NetCDFBase:
            # API-1 (#614): NetCDFBase is now the base of NetCDF / Variable.
            # Direct construction is deprecated; the typed entry points return the right
            # concrete class. Subclass construction (type(self) is a subclass) is silent.
            warnings.warn(
                "Directly constructing NetCDFBase is deprecated and will stop returning a "
                "usable instance in a future major release. Open a store with "
                "NetCDF.read_file(...) / NetCDF.from_array(...) (returns a "
                "NetCDF) and extract variables with container.get_variable(...) "
                "(returns a Variable). NetCDFBase remains an isinstance-compatible base "
                "for one major version.",
                DeprecationWarning,
                stacklevel=2,
            )
        super().__init__(src, access=access, open_options=open_options)
        # set the is_subset to false before retrieving the variables
        if open_as_multi_dimensional:
            self._is_md_array = True
            self._is_subset = False
        else:
            self._is_md_array = False
            self._is_subset = False
        # Caches (invalidated by _replace_raster, add_variable, remove_variable)
        self._cached_variables: _LazyVariableDict | None = None
        self._cached_meta_data: NetCDFMetadata | None = None
        # Memoised `geotransform`; see that property. Cleared wherever
        # `_geotransform` is reassigned, so the two cannot disagree.
        self._derived_geotransform: tuple | None = None
        # The grid a rebuild was told to produce, when its coordinates cannot describe it — a
        # spatial axis one cell long carries no spacing to derive one from. `get_variable` hands
        # it to the variables it builds, which have no coordinate arrays of their own, the
        # `geotransform` property answers it ahead of deriving one, and `_restore_stamped_grid`
        # replays it over whatever `_update_inplace` or `_replace_raster` re-derived.
        self._stamped_geotransform: tuple | None = None
        # Origin-tracking attributes set by get_variable (RT-4)
        self._parent_nc: NetCDFBase | None = None
        self._source_var_name: str | None = None
        # True on a raster rebuilt cell by cell in memory (`where`, `fillna`, the null
        # flags): it keeps `_source_var_name` so it is still called what it is called,
        # but its values are its own and no longer live at `file::source_var_name`. A
        # lazy read, which reopens that path, has to refuse it rather than reach for a
        # store that does not hold these cells.
        self._rebuilt_in_memory: bool = False
        # ARC-12: a group view shares the parent container's open dataset and
        # records the "/"-joined path to its working sub-group here. None (the
        # default) means this container is rooted at the dataset's root group;
        # `_working_group()` resolves the active group from this field so a
        # `get_group()` view reads variables/dims/attrs without copying data.
        self._group_path: str | None = None
        self._gdal_md_arr_ref: Any = None
        self._gdal_rg_ref: Any = None
        # Whether get_variable reversed a south-to-north Y axis for this cube (None until a variable
        # subset is read). The eager materialize path replays it on the fast classic driver; declared
        # here so it is a class invariant snapshotted alongside the _gdal_* refs in _update_inplace.
        self._md_y_flipped: bool | None = None
        # Whether get_variable reversed an east-to-west X axis for this cube. Legal CF, written by
        # nobody in practice, but a raster mirrored west-east is silently wrong if it slips through.
        self._md_x_flipped: bool | None = None
        # (x_index, y_index) of the raster plane within the MDArray's dimensions, resolved by
        # _read_md_array. The eager materialize path needs them to rebuild the unreversed view.
        self._md_spatial_dims: tuple[int, int] | None = None
        # The name two of the stored array's dimensions share, while `_raster` is a view of that
        # array. GDAL cannot read a part of such a view (see _copy_whole_bands).
        self._md_repeated_dim: str | None = None
        # True once the AsClassicDataset view has been replaced by a window-readable MEM raster
        # (see _materialize_md_view). Tracks the raster, so _update_inplace carries it over.
        self._md_view_materialized: bool = False
        # The array in the file, as stored, once `_read_whole_band` has needed it.
        self._stored_array: gdal.MDArray | None = None
        # The raster `get_variable` built from the store, while this variable still holds it (see
        # `_reads_as_its_store`). Dropped by `close()` and by a swap to another raster through
        # `_update_inplace` or `_replace_raster`, so it neither keeps the source file open nor keeps
        # a replaced copy of the values alive; `_materialize_md_view` moves it to its MEM copy.
        self._store_raster: gdal.Dataset | None = None
        # The view that `_raster` reads through when it is a VRT over one.
        self._view_source: gdal.Dataset | None = None
        # True once a CRS was written on this variable, an empty one included. What its file says
        # of the CRS no longer counts then.
        self._crs_was_set: bool = False
        # True once a geostationary scan-angle geotransform has been rescaled to
        # metres on this cube; tells the `geotransform` property to trust the
        # stored geotransform instead of re-deriving radian spacing from x/y.
        self._geostationary_scaled: bool = False
        # Per-variable cache of the classic-driver geostationary geotransform, populated
        # on the parent container so each variable's metre geotransform is resolved with
        # at most one `NETCDF:<file>:<var>` open instead of re-opening on every access.
        self._geostationary_gt_cache: dict[str, tuple[float, ...] | None] = {}
        # Memoised container CRS borrowed from the first georeferenced variable
        # (see `_container_crs`); None until resolved, "" when no variable has one.
        self._container_crs_cache: str | None = None
        # Memoised fully-resolved CRS (container borrow + CF inference +
        # recorded globals). Same lifetime as the cache above.
        self._crs_cache: str | None = None
        # Whether `epsg` has run its lazy resolution; distinguishes a resolved
        # `None` (no CRS) from "not looked yet" (see the `epsg` property).
        self._epsg_resolved: bool = False
        self._md_array_dims: list[str] = []
        # What the store calls the rows and the columns, and `_variable_attrs` with it. Not
        # `_md_array_dims`: GDAL renames an axis that it reverses.
        self._axis_names: tuple[str, str] | None = None
        # The dimensions the bands run over. `_band_dim_names`, `_band_dim_sizes`,
        # `_band_dim_values_map`, `_band_dim_name` and `_band_dim_values` are read from it.
        self._band_axes = BandAxes()
        # `(units, calendar)` of the band dimensions whose units are CF time units (not a level's
        # `millibar`), carried by a result computed in memory, and by a variable `get_variable`
        # built, so their stamps still decode without a store to read them from (see
        # `_time_attr_candidates`).
        self._band_dim_time_attrs: dict[str, tuple[str, str]] = {}
        self._variable_attrs: dict[str, Any] = {}
        self._scale: float | None = None
        self._offset: float | None = None
        # CF `history` provenance chain (#1706). Seeded lazily from this store's own
        # root `history` on first use (see `_ensure_cf_history_seeded`), appended by
        # mutating ops, and stamped onto the written file by `_stream_root_attrs` and
        # the cube writer. Start empty + unseeded; a result an op builds is seeded from
        # its parent instead (see `CFHistoryMixin._inherit_cf_history`).
        self._init_cf_history()
        self._cf_history_seeded = False
        # NetCDFBase-specific engine accessors (interop / selection / the internal _varops)
        # are properties below, like the inherited Dataset engines: fresh per access with
        # a strong back-reference for the call, no stored cycle. `_varops` is internal and
        # named so (not `variables`) because `variables` is the read-side property.

    def _ensure_cf_history_seeded(self) -> None:
        """Seed the CF `history` chain from this store's own root attribute, once (#1706).

        Lazy rather than eager so a plain read costs no extra GDAL metadata call: the
        chain is read the first time it is stamped, written, or inspected. A result an
        op builds is marked seeded by `_inherit_cf_history`, so it never re-reads its
        own (copied) `history` and doubles the parent's lines.
        """
        if getattr(self, "_cf_history_seeded", False):
            return
        self._cf_history_seeded = True
        if getattr(self, "_cf_history_seed", None) is None:
            try:
                existing = self.global_attributes.get("history")
            except (RuntimeError, AttributeError, ValueError):
                existing = None
            self._cf_history_seed = history_as_text(existing)

    @classmethod
    def _concrete_cls(cls) -> type[NetCDFBase]:
        """Wrap a newly built store as a `NetCDF` only when called on the base `NetCDFBase`.

        The inherited creation entry points (`create`, `empty_like`, `dataset_like`,
        `from_features`, `from_points`) build a GDAL handle in the shared
        `Dataset` machinery and wrap it with this hook. On the base `NetCDFBase` that must be a
        `NetCDF` — the concrete type the API-1 split (#614) promises, matching `read_file`
        / `from_array`, and the one that keeps `NetCDFBase.__init__`'s `type(self) is NetCDFBase`
        deprecation from firing on a path the caller used correctly (#1754).

        A concrete subclass is returned unchanged, so a `Variable` operation that builds its
        result through `_build_dataset` (the scalar operators, `resample`) keeps yielding a
        `Variable`, not a `NetCDF` (#614 return-type contract).
        """
        return NetCDF if cls is NetCDFBase else cls

    @property
    def interop(self) -> _Interop:
        """Interoperability engine: to/from xarray, dask, kerchunk, dict (``nc.interop``)."""
        return _Interop(self)

    @property
    def selection(self) -> _Selection:
        """Selection engine: label/index selection and the xarray-style along-dim ops."""
        return _Selection(self)

    @property
    def _varops(self) -> _Variables:
        """Internal variable-mutation engine (surfaced via ``nc.variables.add/remove/...``)."""
        return _Variables(self)

    def close(self) -> None:
        """Release every GDAL handle this container holds, then close the base.

        A NetCDFBase container keeps more open GDAL references than the single
        `self._raster` that :meth:`Dataset.close` drops:

        * cached per-variable child objects (:attr:`_cached_variables`), each
          with its own `_raster` and SWIG MDArray / root-group references;
        * the `_gdal_md_arr_ref` / `_gdal_rg_ref` views that keep an
          extracted variable's C++ backing alive;
        * the `_parent_nc` back-reference forming a refcount cycle with the
          parent's variable cache;
        * a variable's `_store_raster`, the record of the raster `get_variable` built, which
          (unless copied into memory) reads the store and so holds a file-backed store's file
          open.

        This override closes the cached children and drops every extra reference
        before deferring to :meth:`Dataset.close`. It then runs a single
        :func:`gc.collect`: a spatial op (`crop` / `to_crs` / `reduce`)
        extracts variables whose `AsClassicDataset` view, MDArray and root
        group form a **reference cycle among the GDAL SWIG wrappers** that plain
        refcounting cannot reclaim. Without the collect those wrappers keep the
        source file open, so on Windows a later `os.replace` / `os.remove`
        fails with `PermissionError` until the caller forces a GC themselves
        (#564). Doing it here makes `close()` honour its contract — the file is
        unlocked immediately. Safe to call more than once.
        """
        # Release handles parked by this container's lazy reads (#727): a lazy dask array can be held
        # alive across close() (the finalizer only fires on drop), so close() explicitly evicts them
        # here so a subsequent reopen of the same file does not leave two live handles. The lazy array
        # stays usable -- its CachingFileManager re-opens on the next chunk read.
        self._release_lazy_managers()
        cached = self._cached_variables
        if cached is not None:
            # Only the materialised children (bypass the lazy dict's loading
            # ``values()`` so closing does not force every variable open).
            for child in dict.values(cached):
                if isinstance(child, Dataset):
                    child.close()
            self._cached_variables = None
        self._gdal_md_arr_ref = None
        self._gdal_rg_ref = None
        self._stored_array = None
        # The ad-hoc view/warp keep-alive pins are set only on some code paths (a
        # GetView Y-flip or a to_crs warp), so they are not initialised in __init__;
        # clear them here too — otherwise they hold their backing GDAL handle past
        # close(), defeating the handle-release contract the gc.collect() below enforces.
        self._view_source = None
        self._warp_source = None
        self._parent_nc = None
        # Unless copied into memory, the raster `get_variable` recorded reads the store (the
        # `AsClassicDataset` view of a multidimensional open, or the file itself opened classic), so
        # keeping it would keep a file-backed store's file open.
        self._store_raster = None
        self._cached_meta_data = None
        # Drop and close the reopened geolocation-source handle (a base Dataset over
        # NETCDF:"<file>":<var>, memoised by `_geolocation_source`). Left open it keeps the source
        # file open past close(), defeating the handle-release contract the gc.collect() below
        # enforces (#564); `_update_inplace` already pops it. Only a genuine reopen is cached
        # (never `self`), so closing it is safe.
        geoloc_memo = self.__dict__.pop("_geolocation_source_memo", None)
        if isinstance(geoloc_memo, Dataset):
            geoloc_memo.close()
        super().close()
        # Break the GDAL SWIG view/MDArray/root-group cycle left by variable
        # extraction so the source file is released now, not on the next GC.
        gc.collect()

    def _update_inplace(  # type: ignore[override]
        self, src: gdal.Dataset, access: str | None = None
    ) -> None:
        """Swap internal state, preserving NetCDFBase-specific attributes.

        The base `Dataset._update_inplace` rebuilds via
        `type(self)(src, access)` and overwrites `self.__dict__`.
        For a NetCDFBase that runs `NetCDFBase.__init__` with a default
        `open_as_multi_dimensional=True`, which would reset
        `_is_md_array` to True and clear every variable-subset
        attribute. This override snapshots the subset state, runs the
        base swap with the current MDIM mode, then restores the
        snapshot — so a variable subset stays a subset across
        `set_crs`, `apply(inplace=True)`, `change_no_data_value`,
        and the `epsg` setter.

        The snapshot includes the variable's own `_scale` / `_offset`, which is
        right for a swap that leaves the values alone. An in-place compute
        (`apply` / `fill_domain` with `inplace=True`) writes physical values, so it
        calls `_spend_packing` after this swap to drop them, and the unit with them.

        The record of the raster `get_variable` built (`_store_raster`) is kept only when `src`
        is that raster, as the `epsg` setter passes it. Any other `src` drops it, so the variable
        stops streaming a reduction from its store and the replaced raster is not kept alive.

        A variable whose raster is replaced also stops being a view of its file: it counts as
        copied (`_md_view_materialized`), so a later window read keeps the values of `src`. If `src`
        has another number of bands, as after `apply(band=0, inplace=True)`, the labels of the old
        bands are dropped, unless they still name its first bands (`_labels_fit`).

        The rebuild measures its geotransform and cell size from `src`, which is not the grid a
        collapsed spatial axis was stamped with, so `_restore_stamped_grid` runs once the
        snapshot is back: the stamp itself is in `preserved`, but the cell size derived from it
        is not.
        """
        preserved = {
            "_is_md_array": self._is_md_array,
            "_is_subset": self._is_subset,
            "_parent_nc": self._parent_nc,
            "_source_var_name": self._source_var_name,
            "_group_path": self._group_path,
            "_gdal_md_arr_ref": self._gdal_md_arr_ref,
            "_gdal_rg_ref": self._gdal_rg_ref,
            "_md_y_flipped": self._md_y_flipped,
            "_md_x_flipped": self._md_x_flipped,
            "_md_spatial_dims": self._md_spatial_dims,
            # Says something about the raster, so it goes with a raster that is replaced.
            "_md_repeated_dim": (
                self._md_repeated_dim if src is self._raster else None
            ),
            # Another raster holds its own values. Without this the next window read would replace it
            # with the file's, undoing a change made in place.
            "_md_view_materialized": self._md_view_materialized
            or src is not self._raster,
            "_geostationary_scaled": self._geostationary_scaled,
            "_md_array_dims": self._md_array_dims,
            "_band_axes": self._band_axes,
            "_band_dim_time_attrs": self._band_dim_time_attrs,
            "_stamped_geotransform": self._stamped_geotransform,
            "_crs_was_set": self._crs_was_set,
            # A VRT over a view reads through it.
            "_view_source": self._view_source if src is self._raster else None,
            "_variable_attrs": self._variable_attrs,
            "_axis_names": self._axis_names,
            "_scale": self._scale,
            "_offset": self._offset,
            # The record survives only a swap to the raster it names (the `epsg` setter's); any other
            # raster is not the one `get_variable` built, and the replaced one must not be kept alive.
            "_store_raster": self._store_raster if src is self._store_raster else None,
        }
        labels_fit = src.RasterCount == self._band_count or self._labels_fit(
            src.RasterCount
        )
        # Rebuild via the concrete subclass (NetCDF / Variable) so an
        # in-place update never downgrades the instance's type back to the base NetCDFBase.
        new = type(self)(
            src,
            access=access or self._access,
            open_as_multi_dimensional=self._is_md_array,
        )
        # Flush the handle about to be dropped by the swap below, same as the base
        # method -- this override does not chain `super()`, so the call is repeated
        # here. Best-effort; skipped when `src` is that same handle (the `epsg`
        # setter path, which hands the current raster back as `src`). See
        # `pyramids.dataset.dataset._flush_prior_handle` (#815).
        _flush_prior_handle(self._raster, src)
        self.__dict__.update(new.__dict__)
        self.__dict__.update(preserved)
        if not labels_fit:
            self._drop_band_dimensions(self)
            # What is listed here names the axes of the source, band axes included.
            self._md_array_dims = []
        self._restore_stamped_grid()
        # An engine stored on the instance would point at the discarded `new`. The accessors
        # store none; see `Dataset._update_inplace`.
        self_proxy = weakref.proxy(self)
        # Reuse the canonical Dataset collaborator list (single source of truth in dataset.py) so a
        # new engine — e.g. `georef` — is rebound here too instead of silently keeping a dead
        # back-ref, then rebind the NetCDFBase-specific engines (`interop`, …) the same way.
        for attr in (*_COLLABORATOR_ATTRS, *_NETCDF_COLLABORATOR_ATTRS):
            collab = self.__dict__.get(attr)
            if collab is not None:
                collab._ds = self_proxy
        # Drop cached registered accessors so they rebuild against the new raster
        # (this override does not chain `super()`, so the call is repeated here).
        _invalidate_cached_accessors(self)
        # Drop the memoised classic geolocation handle so it is re-resolved.
        self.__dict__.pop("_geolocation_source_memo", None)
        # ... and the resolved axis-coordinate names, which are read off the store's layout.
        self.__dict__.pop("_coordinate_candidate_cache", None)
        # An in-place swap installs a raster holding *different* values — the whole point of
        # `apply(inplace=True)`, `fill_domain` and `add_band`. The multidim references above are
        # preserved deliberately (this is still that variable of that file), but they no longer describe what
        # `self._raster` holds, so a read that goes back to the MDArray returns the pre-mutation
        # data. Nothing else can notice: the swap keeps the grid size, so a shape check sees
        # nothing. Record the divergence so `_window_via_mdarray` stops serving windows from the
        # source, and the crop falls back to reading the raster it was actually given.
        self._raster_diverged_from_source = True

    def __str__(self) -> str:
        """Return a human-readable summary, or a `<Dataset: closed>` sentinel when closed.

        The summary is chosen by **type**, through :meth:`_summary_text`, which
        :class:`NetCDF` and :class:`Variable` override. Defining one summary here and
        letting both inherit it made the container describe raster fields it does not have:
        `rows` / `columns` / `cell_size` fell through to GDAL's in-memory placeholder,
        so a 12x5x5 cube at 0.25 degrees reported itself as 512 x 512 at cell size 1.0
        (#1090).

        Type rather than `band_count`: a container opened in classic mode carries the
        store's bands directly, so `band_count >= 1` there and a band-count test would
        label it a variable. The classes already encode the distinction `read_file` and
        `get_variable` established, so they are the discriminator.

        Mirrors `Dataset.__str__`: a closed handle returns the sentinel rather than
        raising, so the repr/str stays total for debuggers and logging (`__repr__`
        already inherits this via `super()`).

        This changes `str()` / `print()` only. `__repr__` is a separate contract --
        `gdal.Info` on the underlying raster -- and is deliberately unchanged, so the
        surfaces that auto-display an object still report the placeholder: a bare `nc` in a
        notebook cell, a debugger's variable pane and pytest's assertion output all call
        `repr`, and a container still shows `Size is 512, 512` there. Reworking that is a
        separate question about `Dataset.__repr__` and its `gdal.Info` contract.

        Returns:
            str: The type-specific summary; `<Dataset: closed>` when the handle is closed,
                or `<NetCDF: summary unavailable>` / `<Variable: summary unavailable>`
                when building the summary raised.
        """
        message = "<Dataset: closed>"
        if self._raster is not None:
            try:
                message = self._summary_text()
            except Exception as error:
                # Total by contract, not just for a closed handle. `str()` runs in debuggers,
                # logging and pytest introspection, where a raising summary masks the error the
                # caller was actually looking at. The summary walks a dozen properties, any of
                # which can fail on a half-built or exotic store, so degrade to a sentinel that
                # still says what this is -- and log what went wrong, so the failure is
                # diagnosable rather than merely survivable.
                logger.debug(
                    "%s summary failed: %r", type(self).__name__, error, exc_info=True
                )
                message = f"<{type(self).__name__}: summary unavailable>"
        return message

    def _summary_text(self) -> str:
        """The summary body for a bare `NetCDFBase`, which neither factory produces.

        :class:`NetCDF` and :class:`Variable` override this; the base only has to cope
        with an instance of the deprecated alias itself. It defers to
        :attr:`_is_root_container` -- the predicate the package already owns for this
        question -- rather than spelling the conjunction out again.

        Returns:
            str: A container or variable summary.
        """
        if self._is_root_container:
            return _container_summary(self)
        return _variable_summary(self)

    def _crs_label(self) -> str:
        """The CRS as a short label -- `EPSG:4326`, a CRS name, or `unknown`.

        Never the raw WKT: it is thousands of characters on one line and drowns every
        other line of the summary (#1090).

        Returns:
            str: A one-line CRS label.
        """
        label = "unknown"
        try:
            epsg = self.epsg
            if epsg:
                label = f"EPSG:{epsg}"
            else:
                wkt = self.crs
                if wkt:
                    name = osr.SpatialReference(wkt=wkt).GetName()
                    label = name or "unknown"
        except Exception as error:
            # `unknown` is also what a store with no CRS reports, so a genuine `epsg` / `crs`
            # bug would be indistinguishable from an honest absence without this line.
            logger.debug("CRS label failed: %r", error, exc_info=True)
            label = "unknown"
        return label

    def __repr__(self):
        """__repr__."""
        return super().__repr__()

    @property
    def top_left_corner(self):
        """Top left corner coordinates."""
        xmin, _, _, ymax, _, _ = self._geotransform
        return xmin, ymax

    @property
    def lon(self) -> np.typing.NDArray:
        """Longitude / x-coordinate values as a 1D array.

        Looks for a variable named `"lon"`, then `"longitude"`, then `"x"` — the three
        spellings `cf.build_coordinate_attrs` already treats as the same axis. Knowing
        only `lon` and `x` meant a store that spells it `longitude` — which every CF file
        this package reads may — found nothing here, and `_compute_geotransform` fell back
        to GDAL's index-space placeholder, so the file reported pixel indices as world
        coordinates. An axis comes first. A variable without a dimension, the position of a
        station, is given only where none of the names leads to an axis.

        Returns:
            np.ndarray: The stored coordinates, flattened. When the store spells the axis
            none of those three ways it is not an error and not `None`: the axis derived
            from the geotransform is returned instead, exactly as
            :attr:`pyramids.dataset.Dataset.lon` builds it.

        Examples:
            - A store that names its column axis `longitude` reports its own coordinates,
              which is what `spatial_names` puts there:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import GeoReference, NetCDFBase
                >>> named = NetCDFBase.from_array(
                ...     np.zeros((2, 2)),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
                ...     variable_name="t",
                ...     spatial_names=("latitude", "longitude"),
                ... )
                >>> sorted(named.dimension_names)
                ['latitude', 'longitude']
                >>> named.lon.tolist()
                [0.5, 1.5]

                ```
            - The default `y` / `x` naming reaches the same values through the third
              spelling, so both stores answer alike:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import GeoReference, NetCDFBase
                >>> plain = NetCDFBase.from_array(
                ...     np.zeros((2, 2)),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
                ...     variable_name="t",
                ... )
                >>> sorted(plain.dimension_names)
                ['x', 'y']
                >>> plain.lon.tolist()
                [0.5, 1.5]

                ```

        See Also:
            - :attr:`lat`: The same three spellings on the row axis.
            - :meth:`curvilinear_coords`: The 2-D arrays, when each cell has its own longitude.
        """
        axis, position = self._axis_and_position(self._raster_axis_names("X"))
        stored = position if axis is None else axis
        return super().lon if stored is None else stored

    @property
    def lat(self) -> np.typing.NDArray:
        """Latitude / y-coordinate values as a 1D array.

        Looks for a variable named `"lat"`, then `"latitude"`, then `"y"` — the spellings
        :attr:`lon` accepts, on the other axis. A variable without a dimension comes last,
        as it does there.

        Returns:
            np.ndarray: The stored coordinates, flattened. When the store spells the axis
            none of those three ways the geotransform-derived axis is returned instead,
            never `None` — see :attr:`lon`.

        Examples:
            - A store that names its row axis `latitude` reports its own coordinates, and
              a north-up grid's rows descend from north to south:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import GeoReference, NetCDFBase
                >>> named = NetCDFBase.from_array(
                ...     np.zeros((2, 2)),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
                ...     variable_name="t",
                ...     spatial_names=("latitude", "longitude"),
                ... )
                >>> named.lat.tolist()
                [1.5, 0.5]

                ```
            - The default `y` / `x` naming answers with the same values:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import GeoReference, NetCDFBase
                >>> plain = NetCDFBase.from_array(
                ...     np.zeros((2, 2)),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
                ...     variable_name="t",
                ... )
                >>> plain.lat.tolist()
                [1.5, 0.5]

                ```

        See Also:
            - :attr:`lon`: The same three spellings on the column axis.
            - :meth:`curvilinear_coords`: The 2-D arrays, when each cell has its own latitude.
        """
        axis, position = self._axis_and_position(self._raster_axis_names("Y"))
        stored = position if axis is None else axis
        return super().lat if stored is None else stored

    def _raster_axis_names(self, axis: str) -> list[str]:
        """The names to look for the coordinate of a map axis under, most specific first.

        A band dimension may have one of them, such as `lat` beside rows `y`. It is left out, and
        the store is then asked for every name that its rows and columns could have.

        Args:
            axis: `"X"` or `"Y"`.

        Returns:
            list[str]: The names.
        """
        names: tuple[str, ...] = (
            _X_AXIS_VARIABLE_NAMES if axis == "X" else _Y_AXIS_VARIABLE_NAMES
        )
        group = self._working_group()
        bands: set[str] = set()
        if group is not None:
            bands = band_axes_named_like_the_map(group)
            # `from_array` calls the rows `yc` beside a band dimension `y`, and an operation may
            # have removed that one since.
            spare = "xc" if axis == "X" else "yc"
            if spare in {one.GetName() for one in group.GetDimensions() or []}:
                names = (*names, spare)
        if bands and group is not None:
            names = self._coordinate_candidates(axis)
            # Nor does an axis place the store that only a table lies on, such as `lat_bnds`.
            on_a_grid = NetCDFBase._dimensions_of_grids(group)
            every = {one.GetName() for one in group.GetDimensions() or []}
            bands |= every - on_a_grid if on_a_grid else set()
        return [name for name in names if name not in bands]

    @property
    def x(self) -> np.typing.NDArray:
        """x-coordinate/longitude."""
        # Returns the stored x/lon coordinate variable (see `lon`); only when the file
        # has no such coordinate does it fall back to the geotransform-derived axis.
        return self.lon

    @property
    def y(self) -> np.typing.NDArray:
        """y-coordinate/latitude."""
        # Returns the stored y/lat coordinate variable (see `lat`); only when the file
        # has no such coordinate does it fall back to the geotransform-derived axis.
        return self.lat

    @property
    def geotransform(self) -> tuple[float, float, float, float, float, float]:
        """Geotransform, derived from the coordinate arrays and then cached.

        Deriving it reads the `lon` / `lat` MDArrays, which costs about 13 ms
        on a modest container. `RasterBase.transform` reads this property on
        every access, and `xy` / `_get_indices` read `transform` per call, so
        an uncached derivation made a loop of point lookups re-read the
        coordinate arrays once per point. The value is memoised and cleared
        wherever `_geotransform` itself is reassigned.

        Returns:
            tuple[float, float, float, float, float, float]: The GDAL
                geotransform.
        """
        if self._derived_geotransform is None:
            self._derived_geotransform = self._compute_geotransform()
        return self._derived_geotransform

    def _compute_geotransform(self):
        """Derive the geotransform from the coordinate arrays.

        Computes from lon/lat coordinate arrays if available.
        Falls back to the parent GDAL GetGeoTransform() otherwise. The position of a
        station, which `lon` and `lat` give for a store without an axis, is no grid and is
        not used.

        A stamped grid is the other exception, and takes precedence over every case below: an
        operation that rebuilt this raster was told what grid it produced
        (`_stamped_geotransform`), because a spatial axis left one cell long carries no spacing
        for the coordinates to describe. This is what keeps the grid right after a swap cleared
        the memoised value; the matching `cell_size`, which no property re-derives, is put back
        by `_restore_stamped_grid`.

        Geostationary scan-angle datasets are the exception: once their
        `x` / `y` radians have been rescaled to metres on read (see
        :meth:`_normalize_geostationary_geotransform`), re-deriving the
        geotransform from the raw radian coordinates would be wrong, so the
        stored metre geotransform is authoritative. The check is a cheap
        boolean flag, not an SRS parse, so it adds no cost to ordinary reads.

        Returns:
            tuple[float, float, float, float, float, float]: The GDAL
            geotransform `(x_min, pixel_width, row_rotation, y_max,
            column_rotation, pixel_height)`. `pixel_height` is negative for
            a north-up raster. Units follow the dataset CRS (degrees for
            geographic, metres for projected, including rescaled geostationary).
        """
        if self._stamped_geotransform is not None:
            return self._stamped_geotransform
        if self._geostationary_scaled:
            return self._geotransform
        lon, _ = self._axis_and_position(self._raster_axis_names("X"))
        lat, _ = self._axis_and_position(self._raster_axis_names("Y"))
        lon = super().lon if lon is None else lon
        lat = super().lat if lat is None else lat
        if lon is not None and lat is not None:
            # Derive the X and Y pixel sizes independently from the lon/lat coordinate spacing —
            # they differ on non-square grids (e.g. 2° lon, 1° lat), so a single `cell_size` for
            # both axes would stretch the latitude axis. Y is reported north-up: the top edge is the
            # northernmost latitude plus half a cell, and pixel height is negative.
            if len(lat) >= 2:
                y_cell = abs(cell_step(lat))
                y_top = max(float(lat[0]), float(lat[-1])) + y_cell / 2
            else:
                y_cell = self.cell_size
                y_top = float(lat[0]) + y_cell / 2
            # West edge = min(lon) - half a cell, mirroring the north-up lat branch above. Taking
            # `lon[0]` unguarded put the origin at the EAST edge for a descending-longitude container,
            # mirroring the X origin (ARC-32). The X pixel size comes from the real lon spacing too:
            # `self.cell_size` tracks GDAL's index-space geotransform (pixel width 1.0) for a
            # multidim-opened container, which silently mis-georeferenced the X axis (#1014).
            if len(lon) >= 2:
                x_cell = abs(cell_step(lon))
                x_west = min(float(lon[0]), float(lon[-1])) - x_cell / 2
            else:
                # A single longitude gives no spacing to measure, so fall back to
                # `self.cell_size`. On a multidim-opened container that is the
                # index-space 1.0 — a projected one-column grid cannot recover its
                # real cell size from a lone coordinate (same limit as the y branch).
                x_cell = self.cell_size
                x_west = float(lon[0]) - x_cell / 2
            return (
                x_west,
                x_cell,
                0,
                y_top,
                0,
                -y_cell,
            )
        return self._geotransform

    def _restore_stamped_grid(self) -> None:
        """Put a stamped grid back after the raster it describes was rebuilt.

        An operation that collapses a spatial axis knows the grid it produced and records it in
        `_stamped_geotransform`, because the rebuilt store cannot describe it: one coordinate
        value carries no spacing. The two places that re-derive the raster's state from the
        raster they were handed call this right after doing so: `_update_inplace` (the `epsg`
        setter, an in-place `apply`) and `_replace_raster` (a copying `add_variable`). Both
        compute the geotransform and the cell size from that raster, which is the source's grid
        and not the stamped one.

        `_cell_size` is what this alone puts back — leave it out and a weighted result reports
        the replacement raster's width, `1.0` where the stamp says `1.25`, while its variables
        still say `1.25`. `geotransform` recovers without help, since `_compute_geotransform`
        answers the stamp before deriving anything.

        Carrying an auxiliary variable onto a result does **not** arrive here:
        `_carry_aux_variables` uses `add_variable(copy=False)`, which mutates the raster in
        place. That still drops the memoised `_derived_geotransform`, but `_geotransform` and
        `_cell_size` survive it and the derivation that follows answers the stamp, so the grid
        needs no restoring on that path.

        A no-op on any raster that was never stamped, which is every raster read from a file.
        """
        if self._stamped_geotransform is not None:
            self._geotransform = self._stamped_geotransform
            self._derived_geotransform = self._stamped_geotransform
            self._cell_size = GeoTransform(*self._stamped_geotransform).cell_size

    def _is_geostationary(self) -> bool:
        """True when the dataset CRS is the CF geostationary projection.

        Parses the SRS, so it is called sparingly (during read normalization,
        not from the hot `geotransform` property — that uses the
        `_geostationary_scaled` flag instead).
        """
        return self._dataset_is_geostationary(self._raster)

    @staticmethod
    def _dataset_is_geostationary(dataset) -> bool:
        """True when ``dataset``'s CRS is the CF geostationary projection.

        Takes the raster rather than ``self`` so the orientation predicates can ask it of the
        ``AsClassicDataset`` view before any cube exists. See `_mdim.dataset_is_geostationary`.
        """
        return dataset_is_geostationary(dataset)

    def _crs_from_global_attrs(self) -> str:
        """CRS from the ``crs_wkt`` / ``epsg`` global attributes, or ``""``.

        :meth:`pyramids.dataset.DatasetCollection.to_netcdf` writes the grid's
        CRS as NetCDFBase global attributes (it goes through the GDAL multidim writer,
        which has no place to hang a spatial reference), so reading one of our own
        files back has to look there. GDAL surfaces them as ``NC_GLOBAL#crs_wkt``
        and ``NC_GLOBAL#epsg``.

        Two rules keep a foreign file's attributes from defining a CRS the file
        never claimed:

        * **Root only.** Attributes are read from the *root* group, matching the
          ``NC_GLOBAL#`` filter on the classic path. A sub-group's own attributes
          are not globals, so ``container.get_group("g1")`` no longer resolves a
          CRS from an attribute that applies to ``g1`` alone.
        * **Written as a pair.** The same writer always emits ``GeoTransform``
          beside ``crs_wkt`` / ``epsg``, so the CRS attribute is adopted only when
          that companion is present. A stray root attribute named ``epsg`` on a
          third-party store -- a processing-level tag, a source-data note -- no
          longer becomes the dataset's CRS.

        Returns:
            str: WKT built from those attributes, or ``""`` when they are absent,
            unusable, or carry no ``GeoTransform`` companion.
        """
        result = ""
        try:
            metadata = self._raster.GetMetadata() or {}
            # Only NC_GLOBAL attributes count. Stripping the prefix off every key
            # would let an `epsg` attribute on any *variable* in a foreign file
            # define the whole dataset's CRS.
            attrs = {
                key.split("#", 1)[1].lower(): value
                for key, value in metadata.items()
                if key.upper().startswith("NC_GLOBAL#")
            }
            # A multidim open exposes globals as root-group attributes rather
            # than through GetMetadata(), so consult the group too. Prefer the
            # real root: `_gdal_rg_ref` is the *sub-group* for a `get_group()`
            # view, and a sub-group's attributes are not globals.
            group = self._root_group_ref()
            if group is not None:
                for attribute in group.GetAttributes():
                    attrs.setdefault(
                        attribute.GetName().lower(), attribute.ReadAsString()
                    )
            wkt = attrs.get("crs_wkt")
            code = attrs.get("epsg")
            if not attrs.get("geotransform"):
                # No companion GeoTransform: these attributes were not written by
                # the geobox writer, so they are not a provenance-backed CRS
                # declaration (ARC-26).
                wkt = code = None
            if wkt:
                # Validate before adopting: this attribute is file-controlled, and
                # a junk string would otherwise surface from `.crs` and blow up
                # inside GDAL on the next `.epsg` read.
                candidate = sr_from_wkt(str(wkt))
                # `Validate()` is stricter than the WKT we ourselves emit, so
                # test usability instead: a junk string parses to an SRS that is
                # neither geographic, projected, local nor geocentric.
                # IsLocal() is deliberately absent: a LOCAL_CS is an
                # engineering frame with no earth reference, so accepting one
                # would let a placeholder attribute stand in for a real CRS --
                # the same fabrication this change removes.
                usable = (
                    candidate.IsGeographic()
                    or candidate.IsProjected()
                    or candidate.IsGeocentric()
                )
                if usable:
                    result = candidate.ExportToWkt()
            elif code:
                result = sr_from_epsg(int(code)).ExportToWkt()
        except (RuntimeError, AttributeError, ValueError, TypeError):
            # See `_container_crs`: narrow so a real fault still surfaces.
            result = ""
        return result

    def _multidim_group(self):
        """The multidim root group backing this cube, or ``None``.

        A variable subset holds no group of its own, so fall back to the parent
        container's.

        Returns:
            The GDAL root group, or ``None`` when neither carries one.
        """
        group = getattr(self, "_gdal_rg_ref", None)
        if group is None:
            parent = getattr(self, "_parent_nc", None)
            if parent is not None:
                group = getattr(parent, "_gdal_rg_ref", None)
        if group is None and getattr(self, "_is_md_array", False):
            # A container keeps no `_gdal_rg_ref` of its own -- without this the
            # CF inference was a no-op on every container, masked only by the
            # variable-borrow that usually answers first.
            try:
                group = self._raster.GetRootGroup()
            except (RuntimeError, AttributeError):
                group = None
        return group

    def _root_group_ref(self):
        """The *root* group of the backing NetCDFBase, or ``None``.

        Distinct from :meth:`_multidim_group`, which answers "the group holding
        this cube's arrays" and is deliberately the sub-group for a
        :meth:`get_group` view. Global attributes are a property of the file, so
        they must come from the root — reading them off a sub-group made
        ``container.get_group("g1").epsg`` resolve from an attribute that applies
        to ``g1`` alone, and made the classic and multidim branches disagree
        about what "global" means for the same file.

        Returns:
            The GDAL root group -- this cube's own when it has one, else the
            container it was carved from, since a materialised view's `_raster`
            is an in-memory dataset with no root group of its own. ``None`` when
            neither exposes one (a classic open).
        """
        result = None
        # A materialised view's own `_raster` is a MEM dataset with no root
        # group, so fall back to the container it was carved from.
        for candidate in (self, getattr(self, "_parent_nc", None)):
            # `is not None`, not truthiness: this asks whether a candidate
            # exists, and `Dataset.__bool__` refuses to answer a yes/no about a
            # raster at all.
            raster = (
                getattr(candidate, "_raster", None) if candidate is not None else None
            )
            if raster is None:
                continue
            try:
                result = raster.GetRootGroup()
            except (RuntimeError, AttributeError):
                result = None
            if result is not None:
                break
        return result

    @staticmethod
    def _collect_axis_units(group) -> tuple[set[str], set[str]]:
        """Units on every coordinate array, and separately on the horizontal axes.

        Only a *coordinate* array is evidence for a geographic reading: a
        dimension's indexing variable, or an array named in a ``coordinates``
        attribute (how CF identifies a curvilinear grid's 2-D lat/lon, which
        index no dimension). A data variable in ``degrees_east`` -- a wind
        direction, a solar angle -- says nothing about the grid. Only the
        *horizontal* axes may veto it, since a depth in metres says nothing about
        the horizontal frame either.

        Args:
            group: A GDAL multidim root group.

        Returns:
            tuple[set[str], set[str]]: `(coordinate units, horizontal axis
            units)`, lower-cased.
        """
        arrays = {
            name.rsplit("/", 1)[-1].lower(): array
            for name in group.GetMDArrayNames()
            if not _is_scalar(array := group.OpenMDArray(name))
        }
        coordinate_names = NetCDFBase._coordinate_names(arrays.values())
        axis_units: set[str] = set()
        for array in arrays.values():
            # Only a data array defines the grid. A 1-D coordinate array's own
            # dimension must not be classified on its own: `deptht(deptht)` has
            # no horizontal pair to compare against, so it would fall through to
            # the fallback and veto as if it were a horizontal axis.
            if len(array.GetDimensions()) >= 2:
                axis_units.update(NetCDFBase._horizontal_axis_units(array))
        units = {
            array.GetUnit().strip().lower()
            for name, array in arrays.items()
            if array.GetUnit() and name in coordinate_names
        }
        return units, axis_units

    @staticmethod
    def _coordinate_names(arrays) -> set[str]:
        """Names of every array that acts as a coordinate.

        Two ways an array qualifies: it indexes a dimension, or a data variable
        names it in a ``coordinates`` attribute -- which is how CF identifies a
        curvilinear grid's 2-D lat/lon, since those index nothing.

        Args:
            arrays: The group's MDArrays.

        Returns:
            set[str]: Lower-cased coordinate names.
        """
        names: set[str] = set()
        for array in arrays:
            referenced = NetCDFBase._array_attributes(array).get("coordinates", "")
            names.update(name.lower() for name in referenced.split())
            for dimension in array.GetDimensions():
                if dimension.GetIndexingVariable() is not None:
                    names.add(dimension.GetName().rsplit("/", 1)[-1].lower())
        return names

    @staticmethod
    def _array_attributes(node) -> dict[str, str]:
        """Attributes of an MDArray as a lower-cased name -> string mapping.

        ``GetAttribute(name)`` *raises* when the attribute is absent under
        ``gdal.UseExceptions()`` (which pyramids installs at import), so
        enumerate instead of asking.

        Args:
            node: A GDAL MDArray (or anything exposing ``GetAttributes``).

        Returns:
            dict[str, str]: The attributes, or ``{}`` when there are none.
        """
        collected: dict[str, str] = {}
        try:
            for attribute in node.GetAttributes():
                collected[attribute.GetName().strip().lower()] = (
                    attribute.ReadAsString()
                )
        except (RuntimeError, AttributeError):
            collected = {}
        return collected

    @staticmethod
    def _declares_vertical(indexing) -> bool:
        """Whether an indexing variable itself declares that it is a vertical axis.

        Args:
            indexing: The dimension's indexing variable, or ``None``.

        Returns:
            bool: True when it carries ``axis = "Z"``, a ``positive`` attribute,
            or a vertical ``standard_name``.
        """
        result = False
        if indexing is not None:
            attributes = NetCDFBase._array_attributes(indexing)
            standard_name = attributes.get("standard_name", "").strip().lower()
            result = (
                attributes.get("axis", "").strip().upper() == "Z"
                or "positive" in attributes
                or standard_name in VERTICAL_STANDARD_NAMES
            )
        return result

    @staticmethod
    def _horizontal_axis_units(array) -> set[str]:
        """Units of an array's *horizontal* dimension axes.

        GDAL's dimension type is only trustworthy in one direction. It reports
        ``HORIZONTAL_X`` / ``HORIZONTAL_Y`` on real evidence -- a declared
        ``axis`` / ``standard_name``, or degrees units -- but it *guesses*
        ``VERTICAL`` from metre units alone, so a projected x/y axis carrying
        only ``units = "m"`` comes back typed VERTICAL. Skipping on that type
        therefore discards precisely the metre veto this exists to apply.

        So: when GDAL has typed both horizontal axes, take exactly those and
        ignore every other dimension -- which excludes depth, time and model
        levels structurally, whatever they are named, including the
        ``(time, lat, lev, lon)`` layouts where the vertical axis sits between
        the horizontal ones. Otherwise GDAL could not tell, and a dimension
        counts as horizontal unless it is temporal, *declares* itself vertical,
        or is a guessed-vertical carrying a conventional vertical name.

        Args:
            array: A GDAL multidim MDArray.

        Returns:
            set[str]: Lower-cased units of the horizontal axes.
        """
        dimensions = array.GetDimensions()
        types = [(dimension.GetType() or "").upper() for dimension in dimensions]
        if "HORIZONTAL_X" in types and "HORIZONTAL_Y" in types:
            horizontal = [
                dimension
                for dimension, dim_type in zip(dimensions, types)
                if dim_type in ("HORIZONTAL_X", "HORIZONTAL_Y")
            ]
        else:
            horizontal = [
                dimension
                for dimension, dim_type in zip(dimensions, types)
                if not NetCDFBase._is_non_horizontal(dimension, dim_type)
            ]
        return {
            unit.strip().lower()
            for unit in (NetCDFBase._dimension_unit(d) for d in horizontal)
            if unit
        }

    @staticmethod
    def _is_non_horizontal(dimension, dim_type: str) -> bool:
        """Whether a dimension is temporal or vertical when GDAL could not tell.

        Args:
            dimension: A GDAL multidim dimension.
            dim_type: Its upper-cased GDAL type.

        Returns:
            bool: True for a temporal axis, one that declares itself vertical, or
            a guessed-vertical carrying a conventional vertical name.
        """
        named_vertical = (
            dim_type == "VERTICAL"
            and dimension.GetName().rsplit("/", 1)[-1].lower() in VERTICAL_AXIS_NAMES
        )
        return (
            dim_type == "TEMPORAL"
            or named_vertical
            or NetCDFBase._declares_vertical(dimension.GetIndexingVariable())
        )

    @staticmethod
    def _dimension_unit(dimension) -> str:
        """Unit of a dimension's indexing variable, or `""`.

        A store that is made in memory has it as an attribute, and one that is read from a file in
        the slot that GDAL has for it.

        Args:
            dimension: A GDAL multidim dimension.

        Returns:
            str: The unit, or `""` when the dimension indexes nothing.
        """
        indexing = dimension.GetIndexingVariable()
        said = {} if indexing is None else read_cf_attributes(indexing)
        return str(said.get("units") or "")

    def _cf_geographic_crs(self) -> str:
        """WGS 84 WKT when CF metadata says this is a lat/lon grid, else ``""``.

        CF-1.x allows a data variable to carry no ``grid_mapping`` at all. When
        its coordinate axes are ``degrees_east`` / ``degrees_north`` the file
        *is* geographic — CF simply leaves the datum implicit — and GDAL's
        netCDF driver reports an empty projection for it. Reading such a grid as
        WGS 84 is a convention-backed interpretation of the metadata, not the
        blanket "assume WGS 84 for anything unprojected" default that ARC-26
        removed: a raster with no CRS *and no such evidence* still reports
        ``None``.

        Returns:
            str: WGS 84 WKT when the axis units say geographic, otherwise ``""``.
        """
        result = ""
        try:
            group = self._multidim_group()
            if group is not None and not self._is_geostationary():
                units, axis_units = self._collect_axis_units(group)
                result = cf_geographic_wkt(units, axis_units)
                # The same geometric backstop the classic path applies, so a
                # NetCDFBase and the byte-equivalent GeoTIFF cannot disagree and the
                # migration/concepts docs are true of both readers.
                if result and not within_lonlat_range(self._own_extent()):
                    result = ""
        except (RuntimeError, AttributeError, ValueError, TypeError):
            # See `_container_crs`: narrow so a real fault still surfaces.
            result = ""
        return result

    def _container_crs(self) -> str:
        """CRS of a multi-variable container, borrowed from its first gridded variable.

        The root GDAL dataset of a NetCDFBase carries no projection of its own — the
        georeference lives on each variable — so ``GetProjection()`` returns
        ``""`` for a container even when every variable is properly
        georeferenced. Historically that empty string was silently rewritten to
        WGS84 by the base ``epsg_from_wkt`` fallback, which happened to be right
        for CF geographic grids and wrong for everything else (ARC-26).

        Resolve it honestly instead: a container's variables share one grid, so
        the first variable that reports a CRS defines the container's CRS. Those that lie on both
        axes of the map are asked first: a table along the latitude of a source, such as
        `lat_bnds`, is in degrees also where an operation has put the grid in metres.
        Variables with no raster plane are stepped over rather than consulted --
        a :class:`~pyramids.netcdf.LabeledArray` has no ``crs`` to borrow -- and
        they are recognised from their declaration (`_declares_raster_plane`), so
        none of them is read to find that out. The result is memoised because
        every spatial operation on the container asks for it.

        Returns:
            str: The first raster variable's CRS WKT, or ``""`` when this
            container has no variable that reports one.
        """
        cached = getattr(self, "_container_crs_cache", None)
        if cached is None:
            crs = ""
            try:
                group, names = self._working_group(), self.variable_names
                gridded = (
                    name
                    for name in names
                    if group is not None and self._variable_is_spatial(group, name)
                )
                for name in itertools.chain(gridded, names):
                    if not self._declares_raster_plane(name):
                        # A non-raster variable has no CRS to borrow. Skipped on
                        # its declaration, not by reading it: `get_variable`
                        # materialises, so asking it would read the whole array
                        # -- 40 MB for a 5M-element series -- to learn nothing.
                        # And skipped rather than allowed to raise, because the
                        # `except` below wraps the whole loop, so one such
                        # variable early in the list would suppress the CRS of
                        # every raster variable after it.
                        continue
                    variable = self.get_variable(name)
                    if isinstance(variable, LabeledArray):
                        continue
                    variable_crs = variable.crs
                    if variable_crs:
                        crs = str(variable_crs)
                        break
            except (RuntimeError, AttributeError, ValueError, TypeError):
                # GDAL surfaces a bad/absent group as RuntimeError; the rest guard a
                # half-built object during __init__. Deliberately NOT bare Exception:
                # that hid the initialisation-order bug this comment used to excuse.
                crs = ""
            cached = crs
            self._container_crs_cache = cached
        return cached

    def _get_crs(self) -> str:
        """Projection WKT, falling back to the variables' CRS for a container.

        ``_is_subset`` defaults to ``True`` here because ``super().__init__()``
        resolves the EPSG *before* that flag is assigned; skipping the fallback
        during construction keeps this off the half-built object, and the
        property below re-resolves it once the container is usable.

        Returns:
            str: This dataset's CRS WKT; its first variable's when this is a
            container whose root carries no projection; or WGS 84 when CF
            metadata identifies a lat/lon grid that declares no ``grid_mapping``.
        """
        cached: str | None = getattr(self, "_crs_cache", None)
        if cached is not None:
            return cached
        crs = super()._get_crs()
        if not crs and getattr(self, "_crs_was_set", False):
            # It was taken away, so what the file says of it no longer counts.
            return ""
        if not crs and not getattr(self, "_is_subset", True):
            crs = self._container_crs()
        if not crs:
            # The file's own axes come first: CF degrees axes with no
            # grid_mapping mean a geographic grid (see `_cf_geographic_crs`).
            crs = self._cf_geographic_crs()
        if not crs:
            # Then honour the CRS pyramids itself writes. `to_netcdf` records it
            # as NC_GLOBAL `crs_wkt` / `epsg` rather than a grid_mapping, so a
            # round-trip would otherwise come back ungeoreferenced. Ranked below
            # the axis evidence so a recorded attribute cannot override what the
            # file's own coordinates say.
            crs = self._crs_from_global_attrs()
        # Memoise: resolution walks the container's variables and every MDArray's
        # units, and `crs_spec(epsg, crs)` evaluates BOTH arguments (unlike the
        # `epsg or crs` idiom it replaced, which short-circuited), so `.crs` is
        # now read on every spatial call. Cleared wherever `_container_crs_cache`
        # is, since it derives from the same evidence.
        self._crs_cache = crs
        return crs

    @property
    def epsg(self) -> int | None:
        """EPSG code, resolving a container's code from its variables.

        The base class caches ``_epsg`` during construction, but both of this
        class's CRS fallbacks resolve *lazily* — a container borrows its CRS
        from a variable, and a CF lat/lon grid infers WGS 84 from its axis units
        — and neither is available on the half-built object. So a cached
        ``None`` is not authoritative; re-derive it from :attr:`crs`, which runs
        those fallbacks, and only then report an absent CRS.

        Returns:
            int | None: The EPSG code, or ``None`` when there is no CRS at all
            (or the CRS carries no EPSG authority, e.g. geostationary).
        """
        code = super().epsg
        if code is None and not getattr(self, "_epsg_resolved", False):
            # `None` is a legitimate answer *and* the unresolved state, so a bare
            # write-back never sticks: a CRS-less container re-ran the full scan
            # on every read. Track resolution with its own flag.
            #
            # Re-derive through `_get_epsg`, not `epsg_of_crs(self._get_crs())`:
            # the geostationary guard lives there, and going straight to the CRS
            # would relabel a scan-angle grid as WGS 84 (#706).
            code = self._get_epsg()
            self._epsg_resolved = True
            # Write the answer back. Resolution walks every MDArray (one
            # `OpenMDArray` per variable) and is on the hot path for spatial ops,
            # so leaving `_epsg` unset made each `.epsg` read repeat the whole
            # scan. `_update_inplace` clears the cache, so a raster swap
            # re-resolves.
            self._epsg = code
        return code

    @epsg.setter
    def epsg(self, value: int | str | None) -> None:
        """Set the EPSG code.

        Re-declared because overriding the getter would otherwise drop the
        inherited setter and make :attr:`epsg` read-only on ``NetCDFBase``.

        Args:
            value: EPSG code (or any spec `sr_from_epsg` accepts) to stamp on
                the dataset.
        """
        # The base `epsg` is a property object, so its setter must be invoked
        # explicitly rather than through `super()`. Resolve it off the MRO
        # rather than naming `Dataset`, so an intermediate class that overrides
        # the setter is not skipped.
        super(NetCDFBase, type(self)).epsg.fset(self, value)  # type: ignore[attr-defined]
        self._spread_crs()
        # Both derived caches are now stale: the borrowed container CRS, and the
        # memoised resolution flag that would otherwise pin the old answer.
        self._container_crs_cache = None
        self._crs_cache = None
        self.__dict__.pop("_cf_crs_cache", None)
        self._epsg_resolved = False

    def _spread_no_data_value(self, value: Any) -> None:
        """Declare a no-data value that was set on this container on each gridded variable.

        Only the label changes, as on a raster (#2160).

        Args:
            value: The value, or `None` for none.
        """
        if self._is_root_container:
            _variables._write_no_data_of_variables(self, value)

    def _write_projection(self, wkt: str) -> None:
        """Write a CRS on the raster, and put a VRT over a view first.

        GDAL shows the array of a variable as a raster, and ignores a CRS that is written on that
        view (#2176). A VRT over it takes one, and reads no cell.

        Args:
            wkt: The CRS as WKT, or an empty text to take it away.
        """
        if self._is_subset:
            self._crs_was_set = True
            if self._raster.GetDriver() is None:
                if self._md_repeated_dim is not None or not self._put_in_vrt():
                    self._materialize_md_view()
        self._raster.SetProjection(wkt)

    def _put_in_vrt(self) -> bool:
        """Put a VRT over the view behind this variable.

        Returns:
            bool: `False` when GDAL could not build it, and the view is left in place.
        """
        # Building the VRT issues a partial-window read of the AsClassicDataset MDArray view, which
        # GDAL >= 3.13 rejects with a spurious `arrayStartIdx[...] >= <dim>` CE_Failure (the same
        # view limitation `_materialize_md_view` works around). The VRT is still produced and
        # right, so silence that one known-harmless error rather than forcing an eager full read
        # here; a genuine failure still yields `vrt is None`. See issue #628.
        view = self._raster
        with gdal.quiet_errors():
            vrt = gdal.Translate("", view, format="VRT")
        if vrt is not None:
            vrt.SetGeoTransform(list(self._geotransform))
            # The VRT reads through the MDArray view, so keep that view alive.
            self._view_source = view
            # It shows the same cells, so a variable that read as its store still does.
            if self._store_raster is view:
                self._store_raster = vrt
            self._raster = vrt
        return vrt is not None

    def _spread_crs(self) -> None:
        """Write the CRS that was just set on this container on each of its gridded variables.

        They have a CRS of their own, and all that is made from the container goes by theirs
        (#2155). Without a CRS on the container they lose theirs as well.
        """
        if self._is_root_container:
            _variables._write_crs_of_variables(self, self._raster.GetProjection())
            self._invalidate_caches()
            # The grid is the one from before.
            self._restore_stamped_grid()

    def _get_epsg(self) -> int | None:
        """EPSG code, or ``None`` for a geostationary CRS.

        A geostationary (GOES / Himawari / MTG) fixed-grid projection is a
        custom CRS with **no EPSG authority code**, so resolving one would
        mislabel the non-geographic scan-angle grid as WGS84 (issue #706).
        Report ``None`` instead so callers read :attr:`crs` (the geostationary
        WKT); reprojection is unaffected because :meth:`to_crs` warps from the
        WKT, not the EPSG code.

        Scope: geostationary detection lives on ``NetCDFBase`` (where these grids are
        read from), so a geostationary raster opened as a plain ``Dataset`` (e.g.
        translated to GeoTIFF) still reports the base ``4326`` — out of scope here.

        Returns:
            int | None: The EPSG code, or ``None`` when the CRS is the CF
            geostationary projection.
        """
        if self._is_geostationary():
            return None
        return super()._get_epsg()

    def _classic_geotransform(self) -> tuple[float, ...] | None:
        """Metre geotransform from GDAL's classic netCDF driver for this var.

        The classic ``NETCDF:<file>:<var>`` driver georeferences CF
        geostationary files correctly — it applies the ``x`` / ``y``
        ``scale_factor`` / ``add_offset`` (real GOES stores them as packed
        ``int16`` scan angles) and scales the radians to projected metres by
        ``perspective_point_height``. The multidimensional ``AsClassicDataset``
        path this cube comes from does neither, so it yields a raw pixel or
        radian geotransform.

        Returns:
            tuple | None: The classic-driver geotransform, or ``None`` when
            there is no classic-openable source (a path-less in-memory ``MEM``
            dataset with no ``_vsimem_path`` and an empty ``file_name`` — a
            ``/vsimem`` source, including a ``from_bytes`` read given a cosmetic
            ``name`` that shadows ``file_name``, is openable and is rescaled,
            #1050) or the classic open does not produce a metre-scale
            geostationary geotransform.
        """
        parent = self._parent_nc
        var = self._source_var_name
        if parent is None or var is None:
            return None
        # Resolve once per variable and memoise on the parent: every spatial variable
        # would otherwise re-open `NETCDF:<file>:<var>` to recompute the same metre
        # geotransform. The cached value (a geotransform tuple or ``None``) is reused on
        # subsequent accesses of the same variable.
        cache = parent._geostationary_gt_cache
        if var in cache:
            return cache[var]

        result: tuple[float, ...] | None = None
        # The classic netCDF driver reopens NETCDF:"<path>":<var> to rescale the scan-angle
        # coordinates to projected metres; it needs a path GDAL can open. `from_bytes` records the
        # real backing `/vsimem/...` path in `_vsimem_path`, while `file_name` may instead hold a
        # caller-supplied cosmetic `name=` label — so prefer `_vsimem_path` to rescale a *named*
        # in-memory read too (an on-disk read has no `_vsimem_path` and uses `file_name`, the real
        # path). A `/vsimem/` path *is* openable (the driver reads the in-memory file directly —
        # confirmed cross-platform); only a truly path-less MEM dataset (empty `file_name`, no
        # `_vsimem_path`) is skipped. Excluding `/vsimem` here silently dropped the metre
        # geotransform for every `from_bytes()` geostationary read — the only in-memory NetCDFBase
        # reader on Windows/macOS — leaving a raw scan-angle geotransform under the metre CRS
        # (#1050). A remote/archive path the netCDF driver cannot open raises below and falls back
        # to `None`.
        path = getattr(parent, "_vsimem_path", None) or parent.file_name
        if path:
            try:
                src = gdal.Open(f'NETCDF:"{path}":{var}')
            except RuntimeError:
                src = None
            if src is not None:
                gt = src.GetGeoTransform()
                srs = src.GetSpatialRef()
                if (
                    srs is not None
                    and srs.GetAttrValue("PROJECTION") == GEOSTATIONARY_PROJECTION
                    and abs(gt[1]) > 1.0
                ):
                    result = gt

        cache[var] = result
        return result

    def _geolocation_source(self) -> Dataset:
        """Reopen the classic ``NETCDF`` handle, which carries the ``GEOLOCATION`` domain.

        Geolocation arrays are exposed by GDAL's classic ``NETCDF:<file>:<var>``
        driver, but the multidimensional ``AsClassicDataset`` view a NetCDF variable
        comes from drops that domain. Reopen the classic handle as a **base**
        :class:`~pyramids.dataset.Dataset` (so no multidimensional re-parse happens)
        when there is a real on-disk / VSI source and a variable name; otherwise fall
        back to ``self`` — which then yields the generic "no geolocation arrays"
        error (correct for a container: extract a variable first).

        Returns:
            Dataset: a base ``Dataset`` over the classic handle, or ``self``.
        """
        # Memoise the reopened handle (the classic source is a stable file property)
        # so a common `if var.has_geolocation: var.geolocate(...)` flow does not
        # reopen `NETCDF:<file>:<var>` two or three times, mirroring the memoisation
        # of the sibling `_classic_geotransform`. `_update_inplace` clears it.
        source = self.__dict__.get("_geolocation_source_memo")
        if source is None:
            var = self._source_var_name
            parent = self._parent_nc
            source_obj = parent if parent is not None else self
            # Prefer `_vsimem_path` (the real backing `/vsimem/...` path that a cosmetic `from_bytes`
            # `name=` shadows in `file_name`) and admit `/vsimem` — the classic driver opens it
            # directly (confirmed cross-platform by #1050) — so an in-memory (`from_bytes`) swath
            # exposes its GEOLOCATION domain exactly like an on-disk read (#1053), mirroring the
            # sibling `_classic_geotransform`. Only a truly path-less MEM source (no `_vsimem_path`,
            # empty `file_name`) or a container with no variable falls through to `self`.
            path = getattr(source_obj, "_vsimem_path", None) or source_obj.file_name
            handle = None
            if var is not None and path:
                try:
                    handle = gdal.Open(f'NETCDF:"{path}":{var}')
                except RuntimeError:
                    handle = None
            source = self if handle is None else Dataset(handle, access="read_only")
            # Only cache a genuinely reopened handle; caching the `self` fallback
            # would create a pointless self-reference and re-resolving it is cheap.
            if source is not self:
                self.__dict__["_geolocation_source_memo"] = source
        return source

    def _normalize_geostationary_geotransform(self) -> None:
        """Georeference a geostationary variable read via the MDIM path.

        Real GOES (and other CF geostationary) files store ``x`` / ``y`` as
        scan angles that the classic netCDF driver scales to projected metres by
        ``perspective_point_height`` (after applying their ``scale_factor`` /
        ``add_offset``). The multidimensional ``AsClassicDataset`` path used by
        :meth:`get_variable` does neither — ``GDALMDArray::GuessGeoTransform``
        reads the *raw* coordinate values — so the cube comes back with a raw
        pixel/radian geotransform under a metre-based geostationary CRS and
        ``to_crs`` collapses. Adopt the classic driver's metre geotransform so
        the cube is correctly georeferenced; a no-op for every other CRS.

        An ``AsClassicDataset`` view has no driver and silently ignores
        ``SetGeoTransform``, so the corrected geotransform is stamped onto a
        materialized ``MEM`` raster (see :meth:`_materialize_md_view`), which
        every downstream ``Warp`` / ``CreateCopy`` then sees.

        Side effects for a rescaled geostationary cube:

        * ``self.raster`` becomes a MEM raster with no MDIM root group, so
          coordinate accessors (`lon` / `lat` / `x` / `y`) report the projected
          **metre** coordinates derived from the geotransform, not the raw
          ``x`` / ``y``.
        * ``crop(bbox=...)`` against the cube's own geostationary CRS can fail
          inside PROJ (off-disc cutline). Reproject with ``to_crs(4326)`` and
          crop the result.
        """
        if not self._is_geostationary():
            return
        correct = self._classic_geotransform()
        if correct is None:
            return
        if self._geotransform == correct:
            # Already georeferenced (e.g. opened via the classic read path).
            self._geostationary_scaled = True
            return
        # Adopt the classic driver's metre geotransform and stamp it onto a materialized MEM raster.
        # The previous approach wrapped the view in a VRT purely because an AsClassicDataset view
        # ignores SetGeoTransform -- but every read and warp then went through that VRT, which was
        # ~20x slower than reading the view directly and, over a Y-reversed view, raised
        # "arrayStartIdx[...] >= <dim>" on each windowed block.
        # `_classic_geotransform` returns GDAL's 6-element affine as an unsized `tuple[float, ...]`.
        self._derived_geotransform = None
        self._geotransform = cast(
            "tuple[float, float, float, float, float, float]", correct
        )
        # The classic driver describes the grid as *it* stores it: it flips a bottom-up Y but never
        # reverses X, emitting a negative gt[1] instead. Re-anchor the adopted affine for whichever
        # axes _read_md_array actually reversed, or the metre grid would describe the pre-flip array
        # and mirror it. A no-op for every real granule, whose scaled X ascends and scaled Y descends.
        self._correct_flipped_geotransform(self)
        self._cell_size = GeoTransform(*self._geotransform).cell_size
        with warnings.catch_warnings():
            # _materialize_md_view warns generically on failure. Here the consequence is specific
            # and worse -- the wrapper claims metres over a raw scan-angle grid -- so own the
            # message rather than emitting two overlapping warnings for one failure.
            warnings.filterwarnings(
                "ignore", message="could not materialize the multidim view"
            )
            self._materialize_md_view()
        if not self._md_view_materialized:
            warnings.warn(
                "could not materialize the geostationary view; the wrapper "
                "geotransform reports metres but the underlying dataset keeps "
                "its raw scan-angle grid, so to_crs/crop may be wrong.",
                stacklevel=3,
            )
        self._geostationary_scaled = True

    @property
    def variable_names(self) -> list[str]:
        """Names of data variables (excluding dimension coordinate arrays).

        **Order is the store's, not alphabetical.** This previously reported
        the CF classification's own list, which is sorted, so every
        multi-variable container came back alphabetically whatever order the
        file declared -- a store declaring `z` then `q` reported
        `["q", "z"]`. It now filters the declared list, so the answer is
        `["z", "q"]`. The *set* of names is unchanged; only the order is, and
        nothing warns.

        It is worth knowing about because the order is load-bearing:
        `_fan_out_eager` templates a container-wide result from the **first**
        spatial variable, taking its geotransform, CRS, no-data and extra
        dimensions, so a container-wide `to_crs` / `resample` now templates
        from a possibly different variable -- and the order propagates into
        `to_netcdf` and `to_xarray`. Call `sorted(nc.variable_names)` where the
        old order matters. See `docs/migration.md`, netcdf / unreleased.

        Returns:
            list[str]: Variable names, in the order the store declares them.
            For MDIM mode these come from `GetMDArrayNames()` minus dimension
            names; for classic mode from `GetSubDatasets()`.
        """
        return self._get_variable_names()

    @property
    def coords(self) -> dict[str, np.typing.NDArray]:
        """Every dimension's stored coordinate, as `{name: ndarray}`.

        Built from :meth:`get_dimension_values`, so the storage-order contract lives in one
        place: a **spatial** axis comes back as the file stores it, which for a
        south-to-north file is the reverse of the raster's north-up rows. A dimension with
        no indexing variable is omitted rather than mapped to `None`.

        The keys come from :attr:`dimension_names`, **not** from :attr:`dimension_sizes` — on a
        variable subset `dimension_sizes` is `{}` while the names survive, so reading it here
        would drop the axes a subset can still report. `set(nc.coords) <= set(nc.dimension_names)`
        is therefore the invariant, and it is the one to rely on. The subset inclusion is strict
        in practice, and by more than one axis: a subset tracks only its **band** dimensions,
        so *every* spatial axis answers `None` from :meth:`get_dimension_values` and drops out
        — the x axis as much as the y, and whether or not either was renamed. A subset of a
        `(time, level, lat, lon)` cube therefore reports `time` and `level` only. The renaming
        of the y axis to the window it was cut with (`subset_lat_4_-1_5`) is real but
        incidental; a store whose subset keeps both axis names loses both coordinates just the
        same. A spatial axis's cell centres come from the geotransform instead, via
        :meth:`~pyramids.dataset.transform.GeoTransform.x_axis` /
        :meth:`~pyramids.dataset.transform.GeoTransform.y_axis`.

        A **classic** container (`open_as_multi_dimensional=False`) has no dimension names at
        all — :attr:`dimension_names` is `None` there, not a list, so the invariant above has
        nothing to hold over and this answers `{}` however many variables the store enumerates.

        Values are read when this is called, one array per dimension; the arrays are small
        (one per axis, not per cell) but this is not free.

        **Differs from xarray**, whose `coords[name]` is a `DataArray` carrying its own
        `dims` and `attrs`. These are bare arrays: `nc.coords["lat"].values` is an
        `AttributeError`, because the array *is* the values. They are also **undecoded**: a
        CF time axis stays the raw offsets its `units` count, not `datetime64`.

        Returns:
            dict[str, numpy.ndarray]: Dimension name to its stored coordinate. `{}` on a
            classic container.

        Examples:
            - Read the axes the store actually indexes:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> sorted(nc.coords)
              ['lat', 'lon', 'pressure_level', 'time']
              >>> nc.coords["lat"].tolist()
              [40.0, 41.0, 42.0, 43.0, 44.0]
              >>> nc.coords["time"].tolist()
              [0.0, 6.0, 12.0, 18.0]

              ```
            - Find which index a label sits at, which is what the mapping is for:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> nc.coords["pressure_level"].tolist().index(850.0)
              1

              ```
            - A dimension with no indexing variable is absent, not `None`:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> "bnds" in nc.dimension_sizes, "bnds" in nc.coords
              (True, False)

              ```
            - A subset keeps only its band axes. Here neither spatial axis was renamed, and
              both drop out all the same:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__20v__1d3-3d17__y-desc.nc")
              >>> subset = nc["tcw"]
              >>> subset.dimension_names
              ['time', 'latitude', 'longitude']
              >>> sorted(subset.coords)
              ['time']
              >>> subset.get_dimension_values("longitude") is None
              True

              ```

        See Also:
            NetCDFBase.get_dimension_values: The per-name accessor this reads.
            NetCDFBase.curvilinear_coords: A curvilinear variable's 2-D coordinates, which
                index no dimension and so are not listed here.
            NetCDFBase.to_xarray: Which *decodes* a CF time axis, where this does not.
        """
        values = {}
        for name in self.dimension_names or []:
            stored = self.get_dimension_values(name)
            if stored is not None:
                values[name] = stored
        return values

    def curvilinear_coords(
        self,
    ) -> tuple[np.typing.NDArray, np.typing.NDArray] | None:
        """The 2-D `(lon, lat)` coordinate arrays of a curvilinear variable.

        :attr:`lon` and :attr:`lat` are 1-D axes on every grid, which cannot describe a
        rotated-pole, ROMS, NEMO or satellite-swath grid: there each cell has its own
        longitude and latitude. This returns those two arrays, cell for cell with
        :meth:`read_array` — in the same north-up row order, whatever order the file
        stores.

        The pair is the one :meth:`crop` masks on and :meth:`plot` draws with. It comes
        from the variable's CF `coordinates` attribute, or from the window a curvilinear
        :meth:`crop` kept. A store that omits the attribute can be told which arrays they
        are with :meth:`set_coords`. A few model-specific names (WRF `XLONG` / `XLAT`, for
        one) are still recognised without it, with a `DeprecationWarning`.

        Open the store the default way. With `open_as_multi_dimensional=False` pyramids sees
        neither the `coordinates` attribute nor the packing of the arrays, so a curvilinear
        variable can answer `None` there, and packed coordinates come back as counts.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray] | None: The x (longitude) and y (latitude)
            arrays, each shaped `(rows, columns)` and holding cell centres. They are copies.
            Packed coordinates are unpacked, with `NaN` where the store has a fill value; in
            an unpacked store a fill value is returned as it is. `None` when the variable
            has no 2-D coordinates — a regular grid, or a result such as `analysis.clip`
            returns, which is rebuilt without them; read them from the source variable.

        Raises:
            ValueError: The receiver is a container. Each of its variables has its own
                grid, so ask one of them.

        Examples:
            - One longitude and one latitude per cell, where `lon` has one per column:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file(
              ...     "tests/data/netcdf/cf__8v__1d3-2d3-3d1-4d1__curv-stag.nc"
              ... )
              >>> salt = nc.get_variable("salt")
              >>> lon, lat = salt.curvilinear_coords()
              >>> lon.shape, lat.shape
              ((191, 371), (191, 371))
              >>> salt.lon.shape
              (371,)

              ```
            - A regular grid has none, so the result says which kind of grid this is:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> nc.get_variable("temperature").curvilinear_coords() is None
              True

              ```

        See Also:
            NetCDFBase.lon: The 1-D axis, for a regular grid.
            NetCDFBase.set_coords: Declare which variables are the coordinates.
        """
        _refuse_a_container(self, "curvilinear_coords")
        pair = _curvilinear_coords_2d(self)
        return None if pair is None else (np.array(pair[0]), np.array(pair[1]))

    @property
    def dtypes(self) -> dict[str, str]:
        """Each data variable's dtype, as `{name: dtype}`.

        One entry per **distinct** name in :attr:`variable_names` — a list that a classic
        container can repeat, as the "Differs from xarray" note below spells out — so a
        variable subset, which enumerates none, reports `{}`.

        **No data variable's array is read.** For a raster variable the type comes from the
        band description. Opening one does read its *coordinate* axes — one small array per
        dimension, never one per cell — which is what "reads no pixels" means here.

        A variable with **no raster plane** is the exception: it comes back as a
        `LabeledArray`, and building one materialises the variable's own array. So on a
        store of 1-D or non-numeric variables this reads each of them, and the arrays stay
        in the :attr:`variables` cache afterwards. The type reported is then the
        materialised array's, which for a string variable is `'object'` rather than any
        type the store uses.

        A name the store enumerates but will not open reports `"unknown"` rather than
        raising. That happens on a **classic** container, whose subdataset enumeration can
        report an array GDAL then declines to open; introspection describes what it can
        instead of stopping at the first such name.

        **Differs from xarray** in two ways: the values are `str`, not `numpy.dtype`
        objects, so `nc.dtypes["t2m"] == np.float64` is `False` where xarray's is `True` —
        compare `np.dtype(nc.dtypes["t2m"])` instead. And being a mapping it is keyed by
        **unique** name, while :attr:`variable_names` is a list that a classic container
        can repeat: on `cf__40v__1d28-2d9-3d3__nc4.nc` opened classically that list has 12
        entries and 9 distinct names, so `len(nc.dtypes)` is 9 while `len(nc)` is 12.

        Returns:
            dict[str, str]: Variable name to the dtype of its first band, or to the
                `LabeledArray`'s own dtype for a variable with no raster plane.

        Warns:
            UserWarning: Once per name reported `"unknown"`, naming it and the refusal
                behind it. Once per *distinct* name, not once per occurrence — the walk is
                over `dict.fromkeys(variable_names)`, so a classic container that enumerates
                the same name twice still warns about it once.

        Examples:
            - One entry per data variable:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> nc.dtypes["ua"], nc.dtypes["msk_rgn"]
              ('float32', 'int32')

              ```
            - Pick out the variables that are not floating point:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> [name for name, kind in nc.dtypes.items() if "int" in kind]
              ['msk_rgn']

              ```
            - Read classically, the same store types the names GDAL will not open `unknown`
              and carries on with the rest:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file(
              ...     "tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc",
              ...     open_as_multi_dimensional=False,
              ... )
              >>> nc.dtypes["precipitation_flux"], nc.dtypes["area"]
              ('unknown', 'float32')

              ```

        See Also:
            NetCDFBase.nbytes: Sized from these dtypes and the dimension lengths.
            NetCDFBase.variable_names: The names these are keyed by.
        """
        # A plain loop over distinct names, not a comprehension over the raw list. The list
        # can repeat a name on a classic container, which made this re-open — and re-warn
        # about — the same unopenable variable once per occurrence; and the generator frame
        # a comprehension adds pushed `_open_variable`'s warning off the caller's line and
        # onto this file's.
        types: dict[str, str] = {}
        for name in dict.fromkeys(self.variable_names):
            variable = _open_variable(self, name)
            types[name] = "unknown" if variable is None else _variable_dtype(variable)
        return types

    @property
    def nbytes(self) -> int:
        """The size of every data variable in bytes, computed rather than read.

        From each variable's shape and dtype. **Data variables only** — xarray's `nbytes`
        counts its coordinates too, so the two differ by the size of the coordinate arrays.

        Three things to know before trusting the number:

        - A **raster** variable is sized without reading a single cell, which is the point:
          a cube far larger than memory can still be sized. Its coordinate axes are read —
          one small array per dimension — because opening a variable resolves them.
        - A variable with **no raster plane** is a `LabeledArray`, and building one
          materialises its array — so those are read, not computed. A string variable is
          then counted as 8 bytes per Python object pointer, which bears no relation to
          the characters stored.
        - A **packed** variable is sized by its *stored* band type, not by what
          :meth:`read_array` returns. Reading an `int16` store that unpacks to `float64`
          costs four times this figure, not one.

        See :attr:`dtypes` for the same caveats on the types.

        It sizes what :attr:`variable_names` enumerates, which on a **variable subset** is
        nothing: `nc["t2m"].nbytes` is `0`, not that variable's own size. Size a single
        variable from its shape and :attr:`dtype` instead.

        Sized over **distinct** names, so this and :attr:`dtypes` agree on what "the data
        variables" are: a classic container's enumeration can report the same name twice,
        and summing the list would count that variable twice.

        A name the store enumerates but will not open — see :attr:`dtypes` — contributes
        `0` and a `UserWarning` naming it. The shortfall can be large rather than marginal:
        a **classic** container's subdataset list can name a variable by its `standard_name`
        (`precipitation_flux` for `pr`), which GDAL then declines to open, so the three
        largest cubes of `cf__12v__1d4-2d5-3d2-4d1__y-asc.nc` contribute nothing and the
        total is 9.7% of the real size. Open the store multidimensionally to size it.

        Returns:
            int: The total, `0` for a container with no data variables.

        Examples:
            - A 12-band 5x6 float64 cube is 2880 bytes:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> nc.nbytes
              2880

              ```
            - Decide whether a store is worth reading, without reading it:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> round(nc.nbytes / 1024**2, 2)
              2.62

              ```

        See Also:
            NetCDFBase.dtypes: The types this sizes from.
            NetCDFBase.dimension_sizes: The lengths it sizes over.
        """
        total = 0
        unsized = []
        # `dict.fromkeys` rather than the list: a classic container's enumeration can
        # report a name twice, and `dtypes` is keyed uniquely. Summing the list would size
        # the repeat twice and make the two members disagree about what "the data
        # variables" are. Order is preserved, which `set` would not do.
        for name in dict.fromkeys(self.variable_names):
            variable = _open_variable(self, name)
            if variable is None:
                unsized.append(name)
            else:
                total += _variable_nbytes(variable)
        if unsized:
            # Silence here would be the worst of the three options. The shortfall is not
            # marginal: on `cf__12v__1d4-2d5-3d2-4d1__y-asc.nc` opened classically the
            # enumeration names the three real cubes by `standard_name`
            # (`precipitation_flux` for `pr`), none of which GDAL will open, so the total
            # comes to 9.7% of the true figure while looking like an ordinary answer.
            warnings.warn(
                f"nbytes excludes {len(unsized)} variable(s) the store enumerates but "
                f"will not open, so the total is lower than the real size: "
                f"{sorted(unsized)}. This happens on a classic container, whose "
                f"subdataset list can name an array by its standard_name; open the store "
                f"with open_as_multi_dimensional=True to size it properly.",
                UserWarning,
                stacklevel=2,
            )
        return total

    def info(self, buf: TextIO | None = None) -> None:
        """Print a summary of the container: dimensions, variables and attributes.

        Calls :attr:`dtypes`, so it inherits that member's caveat: a variable with no
        raster plane is materialised to report its type.

        On a **grouped** store the `dimensions:` section lists only the root group's, which
        is what :attr:`dimension_sizes` reports, while the variable lines reference each
        group's own axis of the same name — `none__35v__1d35__groups-nc4.nc` declares one
        `recNum` and then names `recNum` on 29 variables whose lengths differ. Faithful to
        the members it prints, but not something `ncdump -h` would emit.

        A **classic** container (`open_as_multi_dimensional=False`) has no multidim group
        behind it, and three parts of the report thin out as a result:

        - Every variable is printed with an **empty axis list**, because the per-variable
          dimension names are read from that group.
        - The `dimensions:` section is **empty** — :attr:`dimension_sizes` is enumerated from
          the same group — so `variables:` follows it immediately, however many variables the
          store holds.
        - A name the classic subdataset list reports but GDAL declines to open is typed
          `unknown`, from :attr:`dtypes`, rather than taking the whole summary down.

        The attribute block grows rather than thins: :attr:`global_attributes` falls back to GDAL's
        `GetMetadata()` there, so a global attribute is spelled `:NC_GLOBAL#Conventions = …`
        and every variable's own attributes (`:temperature#units = …`) and GDAL's synthetic
        `NETCDF_DIM_*` entries are listed alongside them.

        Args:
            buf: An open text stream to write to. Defaults to `sys.stdout`, matching
                xarray's `info`.

        Warns:
            UserWarning: Once per name typed `unknown`, raised through :attr:`dtypes`. A
                summary that reports three `unknown` lines has warned three times, so a
                caller filtering warnings rather than reading the report still learns the
                store's enumeration is unreliable.

        Examples:
            - The whole summary of a small store. The real output indents with tabs, as
              `ncdump -h` does; they are expanded here so the example reads:

              ```python
              >>> import io
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> report = io.StringIO()
              >>> nc.info(report)
              >>> print(report.getvalue().expandtabs(4), end="")
              pyramids.NetCDFBase {
              dimensions:
                  time = 4 ;
                  pressure_level = 3 ;
                  lat = 5 ;
                  lon = 6 ;
              variables:
                  float64 temperature(time, pressure_level, lat, lon) ;
              <BLANKLINE>
              // global attributes:
                  :Conventions = 'CF-1.6' ;
              }

              ```
            - Capture it instead of printing, to search or log it:

              ```python
              >>> import io
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> report = io.StringIO()
              >>> nc.info(report)
              >>> [line.strip() for line in report.getvalue().splitlines() if "ua(" in line]
              ['float32 ua(time, plev, lat, lon) ;']

              ```
            - The same store read classically: no dimension lines, and no axes on a variable:

              ```python
              >>> import io
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file(
              ...     "tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc",
              ...     open_as_multi_dimensional=False,
              ... )
              >>> report = io.StringIO()
              >>> nc.info(report)
              >>> lines = report.getvalue().splitlines()
              >>> [line.expandtabs(4) for line in lines[:4]]
              ['pyramids.NetCDFBase {', 'dimensions:', 'variables:', '    float32 area() ;']
              >>> [line.strip() for line in lines if "precipitation_flux" in line]
              ['unknown precipitation_flux() ;']

              ```

        See Also:
            NetCDFBase.dtypes: The per-variable types this prints.
            NetCDFBase.dimension_sizes: The dimension lengths it prints.
        """
        stream = sys.stdout if buf is None else buf
        # `None` on a classic container, which has no multidim group to read axes from;
        # `_variable_dim_names` would reach `None.OpenMDArray` and raise `AttributeError`.
        rg = self._working_group()
        types = self.dtypes
        # The names come from `types`, which `dtypes` has just built from its own walk.
        # Reading `variable_names` again would re-query `GetMDArrayNames()` and re-run CF
        # classification — the expensive half of the summary on a large store — and any
        # disagreement between the two walks would surface as a bare `KeyError` from the
        # `types[name]` below, out of a read-only method. `dtypes` is already keyed by
        # distinct name, so this is distinct too.
        names = list(types)
        lines = ["pyramids.NetCDFBase {", "dimensions:"]
        lines += [f"\t{name} = {size} ;" for name, size in self.dimension_sizes.items()]
        lines.append("variables:")
        for name in names:
            # The variable's own axes, read from the store rather than from the subset
            # `get_variable` hands back: a subset renames its y dimension to the window it was
            # cut with (`subset_lat_4_-1_5`), which is not a name this file has.
            axes = "" if rg is None else ", ".join(self._variable_dim_names(rg, name))
            lines.append(f"\t{types[name]} {name}({axes}) ;")
        lines.append("")
        lines.append("// global attributes:")
        # An attribute value is arbitrary text: a ROMS store carries a `CPP_options` over
        # 1,000 characters and an `NLM_LBC` full of newlines, either of which destroys the
        # `ncdump -h` shape this is imitating. Collapsed to one line and truncated.
        lines += [
            f"\t:{key} = {_summarised(value)} ;"
            for key, value in self.global_attributes.items()
        ]
        lines.append("}")
        print("\n".join(lines), file=stream)

    def get(self, name: str, default: Any = None) -> Any:
        """The variable called `name`, or `default` when the container has no such variable.

        Args:
            name: A data-variable name.
            default: What to return when `name` is absent. Defaults to `None`.

        Returns:
            NetCDFBase | LabeledArray | Any: The variable — a `NetCDFBase` subset or a
            `LabeledArray` — or `default` when there is no such name. Annotated `Any`
            because `default` is unconstrained; a checker cannot narrow it further.

        Raises:
            RuntimeError: `name` **is** one of the data variables but GDAL refuses to open
                it. Only a **classic** container reaches this — its subdataset enumeration
                can report an array that will not open — and `default` does not cover it, so
                a name being present is not on its own a guarantee of a value. :attr:`dtypes`
                and :attr:`nbytes` do swallow the refusal; this does not.

        Examples:
            - A miss returns the default rather than raising:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> nc.get("nope", "absent")
              'absent'

              ```
            - A hit returns the variable, so it can be used straight away:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> nc.get("temperature").band_count
              12

              ```
            - With no default, a miss is `None` — enough to branch on:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> nc.get("nope") is None
              True

              ```

        See Also:
            NetCDFBase.__getitem__: The same lookup, raising `KeyError` on a miss.
        """
        return self.variables.get(name, default)

    def __getitem__(self, name: str) -> NetCDFBase | LabeledArray:
        """The variable called `name` — `nc["t2m"]`, the first thing an xarray user tries.

        Delegates to :attr:`variables`, so it is the same lazy, cached object
        :meth:`get_variable` returns and the refusal message is the one that mapping
        already gives.

        Args:
            name: A data-variable name, as :attr:`variable_names` lists it.

        Returns:
            NetCDFBase | LabeledArray: A `NetCDFBase` subset for a raster variable, a
            `LabeledArray` for one with no raster plane.

        Raises:
            KeyError: `name` is not a data variable. `get_variable` raises `ValueError` for
                the same miss; the mapping protocol has to raise `KeyError` for `in`, `get`
                and `dict(nc)` to behave, so the two spellings differ deliberately here.
            RuntimeError: `name` is enumerated but GDAL refuses to open it. Reachable on a
                **classic** container, whose subdataset list can report an array that is not
                there. :attr:`dtypes` and :attr:`nbytes` swallow that refusal so introspection
                survives it; indexing lets it through.

        Examples:
            - Reach a variable by name:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> nc["temperature"].band_count
              12

              ```
            - A name the store does not hold at all is a bare `KeyError`:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> nc["nope"]
              Traceback (most recent call last):
                  ...
              KeyError: 'nope'

              ```
            - A name the store *does* hold, but not as a data variable, is told apart: the
              message names the accessor that will read it, and that accessor does:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> try:
              ...     nc["lat_bnds"]
              ... except KeyError as miss:
              ...     print(miss.args[0].split(";")[0])
              'lat_bnds' is not a data variable, so it is not a key of `variables`
              >>> nc.get_variable("lat_bnds").shape
              (1, 128, 2)

              ```

        Read-only: `nc["t2m"] = other` raises `TypeError`, because a store is written
        through named methods rather than by item assignment.

        See Also:
            NetCDFBase.get_variable: The same lookup, raising `ValueError` instead.
            NetCDFBase.variables: The mapping this reads.
            NetCDFBase.variables.add: Writes a new variable; `variables.set` replaces one and
                `variables.remove` drops one.
        """
        return self.variables[name]

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        """Refuse to become an array. Read one with :meth:`read_array` instead.

        :meth:`__iter__` and :meth:`__len__` make every `NetCDFBase` look like a sequence to
        NumPy, which would otherwise convert one by looping it. That answer is wrong in two
        different ways, and the second is dangerous:

        - a **container** yields its variable *names*, so `np.asarray(nc)` would build an
          array of strings — visibly not data;
        - a **variable** yields nothing at all, because a variable holds no data variables
          of its own. NumPy would see an empty sequence, and `np.mean(nc["ua"])` would
          answer `nan` for a cube of 557,056 real values rather than raise.

        The second is why this refuses rather than documents. `nan` is what a reader gets
        from averaging nothing, it looks like a legitimate result, and it can travel a long
        way before anyone questions it. Before the mapping protocol existed NumPy could not
        interpret a `NetCDFBase` at all and raised, which was the right answer; this restores it.

        The same judgement :meth:`Dataset.__bool__` already makes for `if nc:` — there is no
        honest single answer, so decline to invent one.

        `dtype=object` is the one request that is honoured: boxing a dataset in an object
        array reads nothing and invents nothing — the object is stored as itself — and it
        worked before the mapping protocol existed, so `np.array([nc], dtype=object)` still
        gives `(1,)` rather than starting to raise.

        Args:
            dtype: Requested dtype. `object` boxes the dataset; anything else is refused.
            copy: NumPy 2's copy-semantics flag. Accepted so the call signature matches;
                unused, since nothing is ever copied.

        Returns:
            numpy.ndarray: A 0-d object array holding this dataset, for `dtype=object`.

        Raises:
            TypeError: For any other dtype, including the default.

        Examples:
            - The refusal names the way to get the data:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> np.asarray(nc["temperature"])
              Traceback (most recent call last):
                  ...
              TypeError: a NetCDFBase cannot be converted to an array directly...

              ```
            - Reading the variable works, and is what the message points at:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> nc["temperature"].read_array().shape
              (4, 3, 5, 6)

              ```
            - Iterating and indexing are untouched — only the value coercion is refused:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> list(nc), len(nc)
              (['temperature'], 1)

              ```
            - Boxing in an object array still works, and holds the dataset itself:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> boxed = np.array([nc], dtype=object)
              >>> boxed.shape
              (1,)
              >>> boxed[0] is nc
              True

              ```

        See Also:
            NetCDFBase.read_array: Reads a variable's values as an array.
            NetCDFBase.coords: The coordinate axes, which are ordinary arrays.
            NetCDFBase.__iter__: What iterating a container yields, and why it is not data.
        """
        if dtype is not None and np.dtype(dtype) == object:
            # Boxing a dataset in an object array is not a coercion — nothing is read and
            # nothing is invented, the object is stored as itself. It worked before the
            # mapping protocol existed and there is no reason for this to take it away.
            box = np.empty((), dtype=object)
            box[()] = self
            return box
        raise TypeError(
            "a NetCDFBase cannot be converted to an array directly — a container holds many "
            "variables and a variable holds none of its own, so iterating either gives "
            "names or nothing rather than values. Read the data with "
            'nc["name"].read_array(), or take an axis from nc.coords["lat"].'
        )

    def __contains__(self, name: object) -> bool:
        """Whether `name` is one of this container's data variables.

        Args:
            name: The name to look for. A non-string is simply absent.

        Returns:
            bool: `True` when :attr:`variable_names` lists it.

        Examples:
            - Membership follows `variable_names`, not the store's whole array list — `lat`
              is a dimension coordinate, so it has values but is not a member, and those
              values come from :attr:`coords` rather than from an item lookup:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> "temperature" in nc, "lat" in nc, "nope" in nc
              (True, False, False)
              >>> nc.coords["lat"].tolist()
              [40.0, 41.0, 42.0, 43.0, 44.0]

              ```
            - Guard a lookup with it, which is what the protocol is for:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> [name for name in ("tas", "rsds", "pr") if name in nc]
              ['tas', 'pr']

              ```

        See Also:
            NetCDFBase.variable_names: What membership is decided against.
            NetCDFBase.coords: Where a dimension coordinate such as `lat` is read from —
                `get_variable` will **not** take it, and raises `ValueError` if asked.
            NetCDFBase.get_variable: Reads the *other* kind of non-member — a bounds or
                curvilinear-coordinate array such as `lat_bnds`, which the store declares
                and this enumeration still leaves out.
        """
        return name in self.variables

    def __iter__(self) -> Iterator[str]:
        """Iterate the **data-variable names**, in store order.

        Data variables only, matching :attr:`variables` and :attr:`variable_names` — a
        dimension coordinate such as `lat` is not yielded, so `list(nc)` and
        `nc.variable_names` agree. That choice is the one place this class could have
        collided with xarray twice over: `xarray.Dataset.__iter__` yields data variables
        too, but `xarray.Dataset.variables` includes coordinates while this class's does
        not. (Spelled out because `Dataset` is also the name of this class's own base,
        which has neither member.)

        **This made a container look like a sequence to everything that duck-types.**
        Before these dunders existed, a `NetCDFBase` had neither `__iter__` nor `__len__`, so
        NumPy treated it as an opaque object and `isinstance(nc, Iterable)` was `False`.
        Both changed:

        | expression | before | now |
        |---|---|---|
        | `isinstance(nc, Iterable / Sized / NetCDF)` | `False` | `True` |
        | `np.asarray(nc)` | a 0-d object box | raises — see :meth:`__array__` |
        | `np.asarray(nc["t2m"])` | raises | raises |

        Left alone, NumPy would have converted a container by looping it — yielding an array
        of the *names* — and a variable into an empty array, since a variable yields nothing.
        :meth:`__array__` refuses both. A container's coercion therefore changes from a
        useless value to an error, and a variable's stays an error, which is the one that
        mattered: `np.mean` over that empty array answered `nan`. `isinstance(nc, Mapping)`
        and `isinstance(nc, Sequence)` are both still `False`.

        The change that remains is the `isinstance` row, and it has one practical
        consequence: a helper that accepts "anything iterable" used to reject a container
        outright and now accepts it, receiving a list of name strings. Gate on
        `isinstance(x, NetCDFBase)` first where that matters.

        `bool(nc)` is unaffected — :meth:`Dataset.__bool__` still refuses to collapse a
        raster to one truth value, and wins over `__len__`; use `len(nc) == 0` to ask
        whether a container is empty.

        Yields:
            str: Each data-variable name.

        Examples:
            - Iterating yields the names, in store order:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> list(nc)
              ['area', 'msk_rgn', 'pr', 'tas', 'ua']

              ```
            - A dimension coordinate is not among them, which is the whole choice:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> list(nc)
              ['temperature']
              >>> sorted(nc.dimension_sizes)
              ['lat', 'lon', 'pressure_level', 'time']

              ```

        See Also:
            NetCDFBase.variable_names: The list this yields from.
            NetCDFBase.dimension_sizes: The dimensions, which iteration deliberately skips.
        """
        return iter(self.variables)

    def __len__(self) -> int:
        """How many data variables the container holds.

        `bool(nc)` does **not** follow from this: :meth:`Dataset.__bool__` takes precedence
        over `__len__` and raises, because a raster's truth value is ambiguous. Ask
        `len(nc) == 0` for "does this container hold any variables". See :meth:`__iter__`
        for the rest of what adding these dunders changed about protocol dispatch.

        Returns:
            int: `len(variable_names)`. Reads no data.

        Examples:
            - Count what the store offers:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> len(nc)
              5

              ```
            - A store with one variable counts one, though it declares four dimensions:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> len(nc), len(nc.dimension_sizes)
              (1, 4)

              ```

        See Also:
            NetCDFBase.variable_names: What is counted.
        """
        return len(self.variables)

    def keys(self) -> list[str]:
        """The data-variable names, in store order. Reads nothing.

        **Differs from xarray**, whose `keys()` is a live `KeysView` that tracks the
        dataset. This is a snapshot: a copy, taken when you call it, which is why it is safe
        to sort or reverse in place.

        Returns:
            list[str]: The same names as :attr:`variable_names`, as a fresh list.

        Examples:
            - A list, not a view, matching the mapping it delegates to:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> nc.keys()
              ['temperature']

              ```
            - A fresh copy each call, so reordering it in place disturbs nothing:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> names = nc.keys()
              >>> names.reverse()
              >>> names
              ['ua', 'tas', 'pr', 'msk_rgn', 'area']
              >>> list(nc)
              ['area', 'msk_rgn', 'pr', 'tas', 'ua']

              ```

        See Also:
            NetCDFBase.variable_names: The canonical list.
            NetCDFBase.items: The same names, paired with their variables.
        """
        return self.variables.keys()

    def values(self) -> list[NetCDFBase | LabeledArray]:
        """Every variable, loading each one.

        Loading is eager and all-or-nothing: the list is built by indexing every name, so
        one variable that will not open takes the whole call down. Iterate
        :attr:`variable_names` and index yourself when you need to survive that.

        Returns:
            list[NetCDFBase | LabeledArray]: A `NetCDFBase` per raster variable, a `LabeledArray`
            for the rest, in store order.

        Raises:
            RuntimeError: GDAL refuses one of the enumerated variables. Reachable on a
                **classic** container, whose subdataset list can name an array that will not
                open — see :meth:`__getitem__`, which raises it one variable at a time.

        Examples:
            - Each entry is the variable itself, so its properties are to hand:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> [variable.band_count for variable in nc.values()]
              [1, 1, 1, 1, 17]

              ```
            - Reduce over them, which is what having the objects is for:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> max(variable.rows for variable in nc.values())
              5

              ```

        See Also:
            NetCDFBase.items: The same variables, paired with their names.
            NetCDFBase.keys: The names alone, which reads nothing.
        """
        return self.variables.values()

    def items(self) -> list[tuple[str, NetCDFBase | LabeledArray]]:
        """`(name, variable)` for every variable, loading each.

        Eager in the same all-or-nothing way :meth:`values` is: every name is indexed before
        any pair is returned.

        Returns:
            list[tuple[str, NetCDFBase | LabeledArray]]: Pairs in store order.

        Raises:
            RuntimeError: GDAL refuses one of the enumerated variables — the `values`
                failure mode, since this loads the same objects.

        Examples:
            - Unpackable in a loop, as a mapping's items are:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> [(name, variable.band_count) for name, variable in nc.items()]
              [('area', 1), ('msk_rgn', 1), ('pr', 1), ('tas', 1), ('ua', 17)]

              ```
            - Filter on a property of the variable rather than on its name:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> [name for name, variable in nc.items() if variable.band_count > 1]
              ['ua']

              ```

        See Also:
            NetCDFBase.keys: The names alone, which reads nothing.
            NetCDFBase.values: The variables alone.
        """
        return self.variables.items()

    @property
    def variables(self) -> _LazyVariableDict:
        """All data variables as a lazy dict of `{name: subset}`.

        Variables are loaded on first access per key, not all at once.
        Cached after loading; invalidated by `variables.add` /
        `variables.remove` / `variables.set`.

        Each entry is whatever `get_variable` returns for that name: a `NetCDFBase`
        subset for a raster variable, a `LabeledArray` for one with no raster
        plane -- a 1-D array, or a non-numeric one of any rank. A store that
        holds both kinds yields both from one mapping, so check what you have
        before reaching for a raster method.

        Returns:
            _LazyVariableDict: Mapping from variable name to its subset. The concrete type
            is internal and not exported — treat it as a read-through
            `Mapping[str, NetCDFBase | LabeledArray]` whose `keys`, `values` and `items` return
            lists rather than views, and which refuses writes.

        Examples:
            - A store with a grid and a profile axis yields one of each kind:
                ```python
                >>> import numpy as np
                >>> from osgeo import gdal
                >>> from pyramids.netcdf import NetCDF
                >>> store = gdal.GetDriverByName("MEM").CreateMultiDimensional("demo")
                >>> group = store.GetRootGroup()
                >>> lat = group.CreateDimension("lat", None, None, 2)
                >>> lon = group.CreateDimension("lon", None, None, 3)
                >>> ilev = group.CreateDimension("ilev", None, None, 4)
                >>> grid = group.CreateMDArray(
                ...     "t2m", [lat, lon], gdal.ExtendedDataType.Create(gdal.GDT_Float32)
                ... )
                >>> grid.Write(np.arange(6, dtype="float32").reshape(2, 3))
                0
                >>> profile = group.CreateMDArray(
                ...     "hyai", [ilev], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
                ... )
                >>> profile.Write(np.array([0.0, 0.25, 0.5, 1.0]))
                0
                >>> variables = NetCDF(store).variables
                >>> sorted(variables.keys())
                ['hyai', 't2m']
                >>> variables["t2m"].shape
                (1, 2, 3)
                >>> variables["hyai"].values.tolist()
                [0.0, 0.25, 0.5, 1.0]

                ```

        See Also:
            `get_variable`: the accessor behind each entry, and the full account
                of when a name answers with a `LabeledArray`.
        """
        if self._cached_variables is None:
            self._cached_variables = _LazyVariableDict(self)
        return self._cached_variables

    @property
    def file_name(self) -> str:
        """File path, with the `NETCDF:"path":var` prefix stripped if present.

        Returns:
            str: Clean file path without the NETCDF prefix.
        """
        if self._file_name.startswith("NETCDF"):
            name = self._file_name.split(":")[1][1:-1]
        else:
            name = self._file_name
        return name

    @property
    def time_stamp(self) -> list[str] | None:
        """Time coordinate values parsed from the CF-compliant `time` variable.

        Returns:
            list[str] | None: Formatted time strings, or None if no time
                dimension with a `units` attribute is found.
        """
        return self.get_time_variable()

    @property
    def _is_root_container(self) -> bool:
        """True for a whole multidimensional store, false for a variable of one.

        Three conditions that only mean something together: opened through the
        multidimensional API, not narrowed to a variable, and carrying no bands
        of its own. Six places asked it and each wrote the conjunction out, so
        "what counts as a container" was defined six times -- and the operations
        that refuse a container, the ones that fan out over it, and the one that
        reads from it all had to be kept in step by hand.

        Returns:
            bool: True when this object is the store rather than a variable in
                it.
        """
        return self._is_md_array and not self._is_subset and self.band_count == 0

    def _check_not_container(self, operation: str):
        """Raise ValueError if this is a root MDIM container (not a variable subset)."""
        if self._is_root_container:
            raise ValueError(
                f"Spatial operations are not supported on the NetCDFBase container. "
                f"Use nc.get_variable('var_name').{operation}(...) instead."
            )

    # ARC-35 interim guard: a `band_count == 0` container inherits the full single-raster facade
    # from `Dataset`, where each of these runs on a `(0, rows, cols)` store and produces an opaque
    # GDAL error or silently wrong output. Route the raster-only surface through
    # `_check_not_container` so a container fails with the "use get_variable(...)" message instead;
    # a `Variable` subset (band_count > 0) passes the guard and delegates unchanged. The structural
    # fix (make `NetCDF` *compose* a spatial-template `Dataset`) is a larger follow-up.
    def stats(self, *args, **kwargs):  # type: ignore[override]
        """NetCDF-guarded facade for `Dataset.analysis.stats`."""
        self._check_not_container("stats")
        return self.analysis.stats(*args, **kwargs)

    def summary(
        self,
        variables: Sequence[str] | None = None,
        *,
        metrics: Sequence[str] = DEFAULT_METRICS,
        skipna: bool = True,
        ddof: int = 0,
    ) -> pd.DataFrame:
        """A per-variable summary table over the whole cube.

        Where `stats` reports one row per band of a single variable, `summary` reports one row
        per *variable*, each reduced over **all** of its values — every band / time step and every
        cell. It therefore works on a container, which `stats` refuses. Values are read in physical
        units (CF `scale_factor` / `add_offset` applied) with no-data left out, exactly as
        `read_array` returns them.

        Built on the shared :func:`pyramids.base._summary.variable_summary`, so this answers in the
        identical shape to :meth:`pyramids.netcdf.ugrid.MeshDataset.summary`.

        Args:
            variables: Which variables to summarise, in output-row order. `None` (the default)
                takes every variable in :attr:`variables`. An unknown name raises `KeyError`.
            metrics: Which statistics to report, in column order. Defaults to
                `("count", "min", "max", "mean", "std")`; `median` / `var` / `sum` / `prod` are
                available too.
            skipna: Leave no-data out of the statistics (the default) or let it propagate.
            ddof: Delta degrees of freedom for `std` / `var`. Defaults to 0.

        Returns:
            pandas.DataFrame: One row per variable (index name `"variable"`), one column per metric.
            `count` is `int64`; the rest are `float64`. A variable with no valid cell yields NaN
            statistics and a `count` of 0.

        Raises:
            KeyError: A requested variable is not in :attr:`variables`.
            TypeError: A requested variable is non-numeric.
            ValueError: An unknown metric.

        Examples:
            - Summarise every variable of a multi-variable file:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
              >>> df = nc.summary()
              >>> list(df.index)
              ['area', 'msk_rgn', 'pr', 'tas', 'ua']
              >>> list(df.columns)
              ['count', 'min', 'max', 'mean', 'std']

              ```
        """
        mapping = self.variables
        names = list(mapping) if variables is None else list(variables)
        arrays: dict[str, np.ndarray] = {}
        for name in names:
            if name not in mapping:
                raise KeyError(name)
            physical = _summary_physical(mapping[name])
            if physical is None:
                if variables is None:
                    warnings.warn(
                        f"skipping non-numeric variable {name!r} in summary",
                        stacklevel=2,
                    )
                    continue
                raise TypeError(f"variable {name!r} is non-numeric; cannot summarise")
            arrays[name] = physical
        return variable_summary(arrays, metrics=metrics, skipna=skipna, ddof=ddof)

    def slope(self, *args, **kwargs):  # type: ignore[override]
        """NetCDF-guarded facade for `Dataset.terrain.slope`."""
        self._check_not_container("slope")
        return self.terrain.slope(*args, **kwargs)

    def hillshade(self, *args, **kwargs):  # type: ignore[override]
        """NetCDF-guarded facade for `Dataset.terrain.hillshade`."""
        self._check_not_container("hillshade")
        return self.terrain.hillshade(*args, **kwargs)

    def write_array(self, *args, **kwargs):  # type: ignore[override]
        """NetCDF-guarded facade for `Dataset.io.write_array`."""
        self._check_not_container("write_array")
        return self.io.write_array(*args, **kwargs)

    def to_cog(self, *args, **kwargs):  # type: ignore[override]
        """NetCDF-guarded facade for `Dataset.cog.to_cog`."""
        self._check_not_container("to_cog")
        return self.cog.to_cog(*args, **kwargs)

    def to_geodataframe(self, *args, **kwargs):  # type: ignore[override]
        """NetCDF-guarded facade for `Dataset.vector.to_geodataframe`."""
        self._check_not_container("to_geodataframe")
        return self.vector.to_geodataframe(*args, **kwargs)

    def zonal_stats(self, *args, **kwargs):  # type: ignore[override]
        """NetCDF-guarded facade for `Dataset.analysis.zonal_stats`."""
        self._check_not_container("zonal_stats")
        return self.analysis.zonal_stats(*args, **kwargs)

    def sample(self, *args, **kwargs):  # type: ignore[override]
        """NetCDF-guarded facade for `Dataset.analysis.sample`."""
        self._check_not_container("sample")
        return self.analysis.sample(*args, **kwargs)

    def extract_series(self, *args, **kwargs):
        """NetCDF-guarded facade for `Analysis.extract_series`."""
        self._check_not_container("extract_series")
        return self.analysis.extract_series(*args, **kwargs)

    def to_xyz(self, *args, **kwargs):  # type: ignore[override]
        """NetCDF-guarded facade for `Dataset.io.to_xyz`."""
        self._check_not_container("to_xyz")
        return self.io.to_xyz(*args, **kwargs)

    def _read_array(self, *args, **kwargs):
        """Non-deprecated internal read — routes to NetCDFBase's variable/dimension/lazy override."""
        return self.read_array(*args, **kwargs)

    def _band_scale(self) -> list[float]:
        """Non-deprecated internal band-scale read — NetCDFBase's CF-packing getter."""
        return self.scale

    def _band_offset(self) -> list[float]:
        """Non-deprecated internal band-offset read — NetCDFBase's CF-packing getter."""
        return self.offset

    def _crop(self, *args, **kwargs):
        """Non-deprecated internal crop — routes to NetCDFBase's multidim/curvilinear override."""
        return self.crop(*args, **kwargs)

    def _crop_for_rows(self, mask, touch):
        """Internal crop of a variable for a table, as on `Dataset`."""
        return self.selection._crop_one(mask, all_touched=touch, for_rows=True)

    def _to_crs(self, *args, **kwargs):
        """Non-deprecated internal reproject — routes to NetCDFBase's multidim override."""
        return self.to_crs(*args, **kwargs)

    def _zonal_stats(self, *args, **kwargs):
        """Non-deprecated internal zonal stats — routes to NetCDFBase's container-guarded override."""
        return self.zonal_stats(*args, **kwargs)

    # NetCDFBase intentionally exposes a richer, variable/selector-oriented plot
    # signature than the band-oriented Dataset/RasterBase one; the override
    # is deliberate and not Liskov-substitutable.
    def animate(  # type: ignore[override]
        self,
        variable: str | None = None,
        dim: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Animate a variable along one of its non-spatial dimensions (issue #1380).

        The cube could already animate, but only through `plot(animate=...)`, where the
        capability is easy to miss. This is the same path under the name the other classes use
        (:meth:`Dataset.animate`, :meth:`pyramids.netcdf.ugrid.engines.glyph._MeshGlyph.animate`,
        :meth:`DatasetCollection.animate`), so one name finds it everywhere.

        The signature deliberately replaces the inherited raster one: a cube's frames come
        from one of its own dimensions, not from band indices, which is why :meth:`plot`
        overrides in the same way.

        Args:
            variable: Variable to animate. `None` (default) takes the only one.
            dim: Band dimension to animate along. `None` (default) takes the variable's
                primary band dimension.
            **kwargs: Everything :meth:`plot` accepts on its animate path — `selectors`,
                `colorbar`, `color`, `points`, `basemap`, `interval`, …

        Returns:
            cleopatra.glyphs.gridded.array_glyph.ArrayGlyph: The glyph, whose `anim`
            attribute is the :class:`matplotlib.animation.FuncAnimation` — save with
            `glyph.anim.save("out.gif")`. Note this differs from
            :meth:`pyramids.netcdf.ugrid.engines.glyph._MeshGlyph.animate`, which returns the
            `FuncAnimation` itself: the two cleopatra glyph families return different objects and
            pyramids passes each through rather than wrapping one to look like the other. **Keep a
            reference to it** — matplotlib warns and stops an animation held only as a temporary.

        Raises:
            ValueError: No variable was given on a container, `variable` is not one of
                its variables, or `interval` is less than 1.
            KeyError: `dim` is not a band dimension of that variable.

        Note:
            The animate path is :meth:`plot`'s, so anything else that method rejects is
            rejected here the same way and with the same message.

        See Also:
            plot: One frame, or the same animation via `animate=`.
            MeshDataset.glyph.animate: The unstructured counterpart.
        """
        return self.glyph.animate(
            variable=variable,
            dim=dim,
            **kwargs,
        )

    def plot(  # type: ignore[override]
        self,
        variable: str | None = None,
        *,
        backend: str = "matplotlib",
        selectors: Selectors | None = None,
        facet: FacetSpec | None = None,
        axes: CoordinateSpec | None = None,
        kind: str = "auto",
        animate: bool | str | None = None,
        chunks: Any | None = None,
        basemap: bool | str | dict[str, Any] | Basemap | None = None,
        exclude_value: Any | None = None,
        title: str | None = None,
        colorbar: bool | ColorBar | None = None,
        points: np.ndarray | PointOverlay | None = None,
        color: ColorScaling | None = None,
        contour: Contour | None = None,
        cells: CellValues | None = None,
        data_style: DataStyle | None = None,
        fig: Figure | None = None,
        ax: Axes | None = None,
        **kwargs: Unpack[PlotKwargs],
    ) -> ArrayGlyph:
        """Plot a 2-D slice of a NetCDF variable using the plot vocabulary.

        The public surface is shaped around **variables** and **dimensions** — `band`
        is not a NetCDFBase concept and has been removed from the signature. Variable
        selection is by name; the slice to render is pinned via a :class:`Selectors`
        option bag (`time` / `level` / `member` / `sel` / `isel` / `method`); multi-panel
        layout is described by a :class:`FacetSpec` bag (`col` / `row` / `col_wrap`);
        and the spatial-axis interpretation by a :class:`CoordinateSpec` bag (`coords` /
        `x_dim` / `y_dim`). Each is a frozen dataclass — construct it inline at the call
        site. Colour and the render options mirror :meth:`Dataset.plot`: pass `cmap` /
        `vmin` / `vmax` / `robust` / `extend` as loose keywords and the grouped
        `color` / `colorbar` / `contour` / `cells` / `data_style` bags (all
        cleopatra's), so no NetCDFBase-specific colour bag is needed. `colorbar=False` drops
        the colour bar.

        On a **root MDIM container** the `variable=` argument is required:

        ```python
        from pyramids.netcdf import NetCDFBase, Selectors
        nc.plot(variable="t2m", selectors=Selectors(time="2024-01-15"))
        ```

        On a **variable subset** (the result of :meth:`get_variable`) `variable=`
        may be omitted or must equal the pinned variable name; otherwise the call
        is rejected, mirroring the :meth:`read_array` contract.

        Args:
            variable (str, optional):
                Name of the variable to plot. Required on the root MDIM container;
                must be `None` or equal to the pinned variable name on a subset.
                Defaults to None.
            backend (str, optional):
                Renderer backend. `"matplotlib"` (default) draws through cleopatra. Any
                other name (e.g. `"interactive"` / `"3d"` / `"web"`) is routed to a
                registered `pyramids.plot_backends` plugin — in practice `digitalearth` —
                and returns that backend's own object. The params that only apply to the
                matplotlib read/render path (`facet`, `chunks` and the `color` /
                `contour` / `cells` / `data_style` / `points` / `ColorBar` render
                groups) then raise a :class:`ValueError` if set, and `fig` / `ax` do not
                apply. `variable` / `selectors` / `axes` / `exclude_value` and the
                other data-selection arguments are forwarded. Requires the backend's package.
            selectors (Selectors, optional):
                Dim-selector bag. See :class:`Selectors` for the field list. A
                missing bag is treated as :class:`Selectors`\\ () (all fields
                `None`). Defaults to None.
            facet (FacetSpec, optional):
                Faceting bag. See :class:`FacetSpec` for the field list. A missing
                bag (or one where both `col` and `row` are `None`) routes
                the call to the single-panel static-plot path. Defaults to None.
            axes (CoordinateSpec, optional):
                Spatial-axis interpretation bag (:class:`CoordinateSpec`): an explicit
                curvilinear `(x, y)` coord pair (`coords=`), or the `x_dim` / `y_dim`
                dimension names when they cannot be auto-resolved. `coords` accepts a
                length-2 sequence of variable-name strings (looked up on the parent
                container) or of numpy arrays (1-D matching the data x/y axis, or 2-D
                matching `(rows, cols)`); when omitted, curvilinear coords are auto-detected
                from the CF `coordinates` attribute, then the well-known conventions (WRF
                `XLAT`/`XLONG`, ROMS `lat_rho`/`lon_rho`, NEMO `nav_lat`/`nav_lon`),
                else the renderer falls back to `extent=self.total_bounds` (imshow). `x_dim` /
                `y_dim` set the lon/lat dimensions for variables whose axes aren't trailing
                and carry no CF metadata (e.g. CAM `T(time, lat, lev, lon)`). Defaults to
                None.
            kind (str, optional):
                Render kind forwarded to cleopatra's `ArrayGlyph.plot`.
                One of `"auto"`, `"imshow"`, `"pcolormesh"`,
                `"contour"`, `"contourf"`. `"auto"` routes to
                `pcolormesh` when curvilinear `coords` are present,
                else `imshow`. Defaults to `"auto"`.
            animate (bool or str, optional):
                When set, render the variable as an animation across a
                band dim instead of a single 2-D slice. `True` animates
                along the variable's primary band dim (typically
                `time`) — only valid when exactly one band dim remains
                after the selectors collapse the others. A string names
                the dim to animate along. `None` (default) returns a
                static plot. Mutually exclusive with faceting and with
                any selector that pins the animated dim. Defaults to
                None. On this animate path a
                `frame_label=pyramids.plot.FrameLabel(...)` (cleopatra
                >= 0.28) kwarg styles the per-frame caption — colour,
                size and placement — and is forwarded to cleopatra's
                animate call.
            chunks (Any, optional):
                Chunking spec forwarded to :meth:`read_array` for the
                static-plot path. `None` (default) preserves the eager
                read. Any of `int` / `tuple` / `dict` / `"auto"`
                switches to the dask-backed lazy read and only the
                rendered slice is materialised. A `dict` is keyed by
                integer axis index, or by the case-insensitive aliases
                `rows` / `cols` / `columns` / `bands` — never by
                dimension name, so `{0: 1}` rather than
                `{"time": 1}`; an unusable key raises
                `ValueError` here — see :meth:`read_array` for the
                accepted vocabulary. Has no effect on the `animate=`
                path, where it is discarded before the renderer sees
                it, so neither a valid nor an invalid spec has any
                effect there and neither one raises. Defaults to None.
            basemap (bool, str, or Basemap, optional):
                Reference layer, dispatched by type. `True` or a named basemap
                tile provider overlays a pyramids web-tile basemap; a
                `pyramids.plot.Basemap` draws a relief/features
                layer instead (not supported on the faceted path). Defaults to None.
            exclude_value (Any, optional):
                Pixel value to mask out before plotting. Defaults to None.
            title (str, optional):
                Plot title. Defaults to None.
            colorbar (bool or ColorBar, optional):
                Colour-bar spec. A `pyramids.plot.ColorBar(label=…, …)`
                draws a configured bar; `False` hides it and
                `None` uses cleopatra's default. Only forwarded when set. Default
                is `None`.
            points (np.ndarray or PointOverlay, optional):
                Point overlay for the static / animate paths. A 3-column array
                `(value, row, col)` draws unstyled points; pass a
                `pyramids.plot.PointOverlay(...)` to style them. Only forwarded
                when set — the multi-panel `facet` path has no `points`
                parameter and raises if one is supplied. Default is `None`.
            color (ColorScaling, optional):
                Colour-scale spec `pyramids.plot.ColorScaling` (linear / power / sym-log /
                boundary / midpoint norm), e.g. `ColorScaling.power(gamma=0.7)`. Default
                `None`.
            contour (Contour, optional):
                Contour-line spec `pyramids.plot.Contour(levels=…, labels=…, label_kw=…)`.
                Default `None`.
            cells (CellValues, optional):
                Per-cell value annotation `pyramids.plot.CellValues(show=…, size=…,
                background_threshold=…)`. Default `None`.
            data_style (DataStyle, optional):
                Data-style / relief spec `pyramids.plot.DataStyle(style=…, hillshade=…)`.
                Default `None`.
            fig (matplotlib.figure.Figure, optional):
                Draw into this figure instead of creating one. Pass it alongside `ax`;
                supplying `fig` on its own currently raises inside cleopatra
                (serapeum-org/cleopatra#326). Default is `None`.
            ax (matplotlib.axes.Axes, optional):
                Draw into these axes instead of creating them, so several variables can
                share one figure — e.g. a `plt.subplots` grid — while each panel keeps
                its georeferenced extent. An axes already carries its figure, so `ax` on
                its own is sufficient. Default is `None`.
            **kwargs (Unpack[PlotKwargs]):
                cleopatra's typed plot keywords, forwarded verbatim to
                cleopatra through `nc.glyph` — the
                xarray-aligned colour options (`cmap` / `vmin` / `vmax` / `robust` /
                `extend`), appearance (`ax` / `figsize`), and colorbar options. This
                mirrors :meth:`Dataset.plot`'s `**kwargs`.

        Returns:
            ArrayGlyph: A cleopatra `ArrayGlyph` wrapping the rendered figure. Use the glyph's
                matplotlib handles (`glyph.ax` / `glyph.fig` / `glyph.im`) to decorate the
                plot further. In particular, to overlay a **coastline** (or borders / land / ocean /
                rivers / lakes) on top of the data, call cleopatra's reference helper on the axes —
                passing the CRS the data was plotted in (its own CRS — no reprojection needed) so the
                layer lines up::

                    from cleopatra.basemap.reference import add_features
                    var = nc.get_variable("t2m")
                    glyph = var.plot()
                    add_features(glyph.ax, "coastline", crs=var.epsg, zorder=5)

                `add_features` fetches Natural Earth data (cached under `~/.cleopatra`), so it
                needs the `[viz]` extra and network access on first use. A relief backdrop is
                available the same way via :func:`cleopatra.basemap.reference.add_relief`.

        Raises:
            TypeError: If any of the Sentinel-only kwargs (`rgb`,
                `surface_reflectance`, `cutoff`, `percentile`,
                `overview`, `overview_index`) is passed. Each
                rejection message names the aligned replacement.
            ValueError: If called on a root MDIM container without
                `variable=`, if `variable=` is passed on a subset and
                does not match the pinned variable name, if the resolved
                selectors do not pin to a single 2-D slice, if
                `axes.coords` is malformed, or if the `interval` of an
                animation is less than 1.

        Examples:
            - Plot the first time step of a variable on a container. Tagged
              `+SKIP` because rendering requires the optional `[viz]`
              extra (cleopatra + matplotlib):

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import NetCDFBase, Selectors, GeoReference
              >>> arr = np.random.rand(4, 8, 8).astype(np.float32)
              >>> nc = NetCDFBase.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.1, epsg=4326),
              ...     variable_name="t2m",
              ... )
              >>> cleo = nc.plot(  # doctest: +SKIP
              ...     variable="t2m", selectors=Selectors(isel={"time": 0}),
              ... )

              ```

            - Pick a time slice by label — the `Selectors.time` alias
              is equivalent to `Selectors(sel={"time": value})`:

              ```python
              >>> cleo = nc.plot(  # doctest: +SKIP
              ...     variable="t2m", selectors=Selectors(time=2),
              ... )

              ```

            - Pin both time and level on a 4-D `(time, pressure_level,
              lat, lon)` variable. The selectors collapse both band
              dims to a single 2-D slice — equivalent to
              `var.sel(time=12).sel(pressure_level=500)`:

              ```python
              >>> cleo = nc.plot(  # doctest: +SKIP
              ...     variable="temperature",
              ...     selectors=Selectors(time=12, level=500),
              ... )

              ```

            - Use an explicit `sel` dict instead of the convenience
              aliases — keys must match the variable's band-dim names:

              ```python
              >>> cleo = nc.plot(  # doctest: +SKIP
              ...     variable="t2m", selectors=Selectors(sel={"time": 2}),
              ... )

              ```

            - Use an `isel` dict to address slices positionally. Each
              integer is mapped to the corresponding coord value via
              `_band_dim_values_map`:

              ```python
              >>> cleo = nc.plot(  # doctest: +SKIP
              ...     variable="t2m", selectors=Selectors(isel={"time": 0}),
              ... )

              ```

            - All six Sentinel-only kwargs are rejected with a hint at
              the aligned replacement. These doctests run because
              the gate fires before any cleopatra import:

              ```python
              >>> nc.plot(variable="t2m", rgb=[0, 1, 2])  # doctest: +IGNORE_EXCEPTION_DETAIL
              Traceback (most recent call last):
                  ...
              TypeError: ...rgb=...

              ```

              ```python
              >>> nc.plot(variable="t2m", surface_reflectance=10000)  # doctest: +IGNORE_EXCEPTION_DETAIL
              Traceback (most recent call last):
                  ...
              TypeError: ...surface_reflectance...

              ```

              ```python
              >>> nc.plot(variable="t2m", cutoff=[0.1, 0.9])  # doctest: +IGNORE_EXCEPTION_DETAIL
              Traceback (most recent call last):
                  ...
              TypeError: ...cutoff...

              ```

              ```python
              >>> nc.plot(variable="t2m", percentile=2)  # doctest: +IGNORE_EXCEPTION_DETAIL
              Traceback (most recent call last):
                  ...
              TypeError: ...robust=True...

              ```

              ```python
              >>> nc.plot(variable="t2m", overview=2)  # doctest: +IGNORE_EXCEPTION_DETAIL
              Traceback (most recent call last):
                  ...
              TypeError: ...overview=...

              ```

              ```python
              >>> nc.plot(variable="t2m", overview_index=2)  # doctest: +IGNORE_EXCEPTION_DETAIL
              Traceback (most recent call last):
                  ...
              TypeError: ...overview_index=...

              ```

            - The legacy `band=` kwarg still works as an escape hatch
              but emits a :class:`DeprecationWarning`. Prefer
              `Selectors(time=...)` for new code:

              ```python
              >>> import warnings
              >>> with warnings.catch_warnings(record=True) as caught:  # doctest: +SKIP
              ...     warnings.simplefilter("always")
              ...     cleo = nc.plot(variable="t2m", band=2)
              >>> caught[0].category.__name__  # doctest: +SKIP
              'DeprecationWarning'

              ```

            - Render a WRF-style curvilinear NetCDFBase on its real lat/lon
              grid. With 2-D `XLAT` / `XLONG` coord variables on the
              container, pyramids auto-detects them and routes the
              renderer to `pcolormesh`:

              ```python
              >>> cleo = nc.plot(variable="CANWAT", kind="pcolormesh")  # doctest: +SKIP

              ```

            - Pass an explicit curvilinear coord pair by variable name —
              useful when the variable has no CF `coordinates`
              attribute and the convention does not match
              WRF / ROMS / NEMO:

              ```python
              >>> from pyramids.netcdf import CoordinateSpec
              >>> cleo = nc.plot(  # doctest: +SKIP
              ...     variable="CANWAT",
              ...     axes=CoordinateSpec(coords=("XLONG", "XLAT")),
              ... )

              ```

            - Pick a non-default render kind. `"contourf"` produces
              filled contours from the same data; `"auto"` (the
              default) picks `pcolormesh` when curvilinear coords are
              present, else falls back to `imshow`. Discrete contour
              levels live on a :class:`~cleopatra.styling.params.Contour` bag:

              ```python
              >>> from cleopatra.styling.params import Contour
              >>> cleo = nc.plot(  # doctest: +SKIP
              ...     variable="t2m",
              ...     kind="contourf",
              ...     contour=Contour(levels=10),
              ... )

              ```

            - Render with explicit 2-D coord arrays via
              `axes=CoordinateSpec(coords=(x, y))`. The arrays bypass the CF /
              convention auto-detection step and route the renderer to
              `pcolormesh`:

              ```python
              >>> import numpy as np
              >>> x2d, y2d = np.meshgrid(
              ...     np.linspace(0, 10, 4), np.linspace(0, 10, 4),
              ... )
              >>> arr = np.random.rand(3, 4, 4).astype(np.float32)
              >>> nc_curv = NetCDFBase.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
              ...     variable_name="t2m",
              ... )
              >>> from pyramids.netcdf import CoordinateSpec
              >>> cleo = nc_curv.plot(  # doctest: +SKIP
              ...     variable="t2m", axes=CoordinateSpec(coords=(x2d, y2d)),
              ... )

              ```

            - Robust (percentile-based) colour limits — clip to the 2nd / 98th
              percentile of the rendered slice. Colour controls are loose
              keywords, mirroring :meth:`Dataset.plot`:

              ```python
              >>> cleo = nc.plot(  # doctest: +SKIP
              ...     variable="t2m",
              ...     cmap="viridis",
              ...     robust=True,
              ... )

              ```

            - Disable the colorbar with `colorbar=False` (cleopatra renders
              no bar), mirroring :meth:`Dataset.plot`:

              ```python
              >>> cleo = nc.plot(  # doctest: +SKIP
              ...     variable="t2m", colorbar=False,
              ... )

              ```

            - Facet over the time dim. :class:`FacetSpec` lists the
              column dim (and optionally a row dim and a wrap value).
              The return type becomes
              :class:`cleopatra.glyphs.gridded.array_glyph.FacetGrid`:

              ```python
              >>> from pyramids.netcdf import FacetSpec
              >>> grid = nc.plot(  # doctest: +SKIP
              ...     variable="t2m", facet=FacetSpec(col="time"),
              ... )

              ```

            - Facet a 4-D variable across both axes with `col` and
              `row`. `col_wrap` is ignored when `row` is given:

              ```python
              >>> grid = nc.plot(  # doctest: +SKIP
              ...     variable="temperature",
              ...     facet=FacetSpec(col="time", row="pressure_level"),
              ... )

              ```

            - Wrap a single-axis facet into a grid via `col_wrap`.
              `N=4` panels with `col_wrap=3` wrap to a `2x3`
              layout with one hidden slot:

              ```python
              >>> grid = nc.plot(  # doctest: +SKIP
              ...     variable="t2m", facet=FacetSpec(col="time", col_wrap=3),
              ... )

              ```

            - Faceting on a dim that is also pinned by a selector
              raises :class:`ValueError` before any I/O:

              ```python
              >>> nc.plot(  # doctest: +IGNORE_EXCEPTION_DETAIL
              ...     variable="t2m",
              ...     selectors=Selectors(time=0),
              ...     facet=FacetSpec(col="time"),
              ... )
              Traceback (most recent call last):
                  ...
              ValueError: Cannot facet on 'time'...

              ```

            - Animate along the primary band dim with `animate=True`.
              The facade resolves the single free band dim (`time`
              here) and streams frames lazily via a per-frame
              `data_getter` so the animation never builds a 3-D stack:

              ```python
              >>> cleo = nc.plot(variable="t2m", animate=True)  # doctest: +SKIP

              ```

            - Name the animation dim explicitly. The string must match
              one of the variable's band-dim names. `animate="time"`
              is equivalent to `animate=True` when `time` is the
              only free band dim; the explicit form is required on
              variables with more than one free band dim:

              ```python
              >>> cleo = nc.plot(variable="t2m", animate="time")  # doctest: +SKIP

              ```

            - An unknown `animate=` dim name is rejected before any
              I/O. The error message lists the available band dims so
              typos are easy to spot:

              ```python
              >>> nc.plot(variable="t2m", animate="bogus")  # doctest: +IGNORE_EXCEPTION_DETAIL
              Traceback (most recent call last):
                  ...
              KeyError: "`animate='bogus'` is not a band dim..."

              ```

            - Pinning a dim and then asking to animate over it
              raises :class:`ValueError`:

              ```python
              >>> nc.plot(  # doctest: +IGNORE_EXCEPTION_DETAIL
              ...     variable="t2m",
              ...     selectors=Selectors(time=0),
              ...     animate="time",
              ... )
              Traceback (most recent call last):
                  ...
              ValueError: Cannot animate on 'time'...

              ```

            - Switch the static-plot path to a lazy dask read with
              `chunks=`. Only the rendered slice is materialised —
              useful when the variable is very large and a full eager
              read would waste memory:

              ```python
              >>> cleo = nc.plot(  # doctest: +SKIP
              ...     variable="t2m", chunks={"rows": 5, "cols": 5},
              ... )

              ```
        """
        return self.glyph.plot(
            variable=variable,
            backend=backend,
            selectors=selectors,
            facet=facet,
            axes=axes,
            kind=kind,
            animate=animate,
            chunks=chunks,
            basemap=basemap,
            exclude_value=exclude_value,
            title=title,
            colorbar=colorbar,
            points=points,
            color=color,
            contour=contour,
            cells=cells,
            data_style=data_style,
            fig=fig,
            ax=ax,
            **kwargs,
        )

    def _engine(self, engine: Callable[[Any], _E]) -> _E:
        """The engine behind an accessor, which is another one for a whole store.

        A store has no cells of its own, so its engines work on every variable or say that they
        need one (:mod:`~pyramids.netcdf.engines._on_a_store`). A variable has the ones given.

        Args:
            engine: The class of the engine of a variable.

        Returns:
            An engine on this store or variable.
        """
        if self.band_count == 0:
            # A cycle: `netcdf.engines._on_a_store` extends the engines of `netcdf.netcdf`.
            from pyramids.netcdf.engines._on_a_store import engine_of_a_store

            engine = engine_of_a_store(engine)
        return engine(self)

    @property
    def io(self) -> _NetCDFIO:
        """I/O engine (`nc.io`): the reads and writes a NetCDF needs — see :class:`_NetCDFIO`.

        A lazy (`chunks=`) read of a variable, which has no file of its own to reopen for each
        chunk, goes through the MDArray reader (#1697), and a `.nc` write keeps the variable's
        name and dimensions (#1860). Everything else is the inherited `_IO` behaviour.
        """
        return self._engine(_NetCDFIO)

    @property
    def glyph(self) -> _NetCDFGlyph:
        """Plotting engine (`nc.glyph`), by variable and dimension — see :class:`_NetCDFGlyph`."""
        return self._engine(_NetCDFGlyph)

    @property
    def analysis(self) -> _NetCDFAnalysis:
        """Analysis engine (`nc.analysis`) — see :class:`_NetCDFAnalysis`."""
        return self._engine(_NetCDFAnalysis)

    # NetCDFBase adds a leading `variable` selector (and unpack/bbox/masked
    # options) on top of the RasterBase read_array contract; the wider
    # signature is deliberate and not Liskov-substitutable.
    def read_array(  # type: ignore[override]
        self,
        variable: str | None = None,
        band: int | None = None,
        window: list[int] | None = None,
        unpack: bool = True,
        *,
        bbox: Bbox | list[float] | None = None,
        epsg: Any = None,
        chunks: Any = None,
        lock: Any = None,
        masked: bool = False,
        bbox_rounding: str = "cover",
        squeeze: bool = False,
    ) -> ArrayLike:
        """Read array from the dataset (eager by default, lazy with `chunks`).

        A CF-packed variable (`scale_factor` / `add_offset`) is read in physical units
        unless `unpack=False` asks for the stored counts. Its no-data / `_FillValue`
        sentinel stays a **stored** value, so either compare it against an `unpack=False`
        read or let `masked=True` build the mask.

        Equivalent accessor: for a **lazy** read (`chunks=`) of a variable, this is
        identical to `nc.io.read_array(chunks=...)`. The `nc.io` engine (:class:`_NetCDFIO`)
        owns the read, and both spellings reach the same MDArray reader (#1697). An **eager**
        `nc.io.read_array()` is the raster read underneath: the same data, with the bands of a
        variable in one flat axis.

        Args:
            variable: When this instance is a root MDIM container,
                the variable name to read. When the instance is
                already a variable subset (`nc.get_variable("x")`)
                this argument must be `None` — the variable is
                already pinned.
            band: Band index to read, or None for all bands. Only
                honored on the eager path (`chunks=None`).
            window: Spatial window to read. Only honored on the
                eager path. Mutually exclusive with `bbox`.
            unpack: Apply the variable's CF packing,
                `real = raw * scale + offset`, from its `scale_factor`
                and/or `add_offset`. **Defaults to True** (#1124); pass
                `False` for the stored counts. The pair is the one
                `_effective_packing` resolves: the variable's own
                `scale_factor` / `add_offset` when it declares them, else
                the classic band's (a container opened with
                `open_as_multi_dimensional=False`). The eager and lazy
                paths apply the same pair exactly once, and a packed
                result is `float64`. A variable that declares neither is
                returned unchanged, same dtype.
                Applied lazily via :mod:`dask.array` arithmetic when
                `chunks` is given — the compute graph stays lazy
                until the caller materializes it.
            bbox (keyword-only): `(west, south, east, north)` quadruple
                in the CRS named by `epsg`. Internally wrapped in a
                one-row :class:`pyramids.feature.FeatureCollection` via
                :meth:`pyramids.feature.FeatureCollection.from_bbox`
                and routed through the same window path. Honored on
                the **eager path only** — same constraint as `window`.
                Mutually exclusive with `window`; combining with
                `chunks` raises :class:`ValueError` (mirroring
                :class:`pyramids.dataset.engines.IO.read_array`'s
                `chunks=` + `window=` rule).
            epsg (keyword-only): CRS for `bbox` — anything geopandas
                accepts for `crs=` (EPSG int, `"EPSG:4326"`, WKT,
                :class:`pyproj.CRS`). Defaults to the dataset's own
                CRS, so a bbox in the dataset's native CRS needs no
                extra argument.
            chunks: Chunking spec for a lazy return. `None` (the
                default) returns an eager :class:`numpy.ndarray` and
                preserves the legacy behavior. Any of `int`,
                `tuple`, `dict`, or the string `"auto"` switches
                to a :class:`dask.array.Array` backed by MDArray
                chunk reads. Defaults chunked at the variable's
                native `GetBlockSize` (see
                :attr:`pyramids.netcdf.models.VariableInfo.block_size`);
                a conservative `(1,..., rows, cols)` fallback is
                used when the driver doesn't advertise one. A
                `dict`'s keys are the installed backend's to define:
                `pyramids-lazy` keys them by **integer axis index**
                in storage order, or by the case-insensitive aliases
                `rows` (axis `ndim - 2`), `cols` / `columns` (axis
                `ndim - 1`) and `bands` (the leading non-spatial
                axis, when there is exactly one) — so `{0: 24}`, not
                `{"time": 24}`, which raises :class:`ValueError`. An
                index outside `0 … ndim - 1` is rejected, negative
                ones included, and `bands` raises on a 2-D variable
                or on one with several non-spatial axes. One unusable
                key rejects the whole dict rather than just the entry
                it appears in, so `{"rows": 5, "time": 1}` raises
                instead of chunking the rows. An axis the dict omits
                keeps its default size, and a value of `None` or `-1`
                means the full axis.

                Keys resolve against the variable's **stored** rank,
                which is not always the rank
                :attr:`pyramids.netcdf.models.VariableInfo.shape`
                displays: a 2-D stored variable may report
                `(1, rows, cols)`. For such a variable `{2: 1}`
                raises `axis 2 out of range for ndim=2` and
                `{"bands": 1}` raises "not meaningful for a 2-D
                array", both against a three-entry shape — and
                `{0: 1}` silently chunks **rows**, not the leading
                axis the shape shows. Count axes on an eager
                `read_array().ndim`, not on `shape`.

                :meth:`chunk`'s own report is
                **not** round-trippable into this argument: it is
                keyed by dimension name
                (`{"time": …, "plev": …, "lat": …, "lon": …}` for a
                CF cube), and feeding it back raises on the first
                name that is not one of the four aliases — translate
                the names to axis indices first.
            lock: Lock passed to the underlying
                :class:`pyramids.base._file_manager.CachingFileManager`.
                `None` → :func:`pyramids.base._locks.default_lock`
                (a :class:`SerializableLock`, or a
                `dask.distributed.Lock` when a client is active).
                `False` → :class:`pyramids.base._locks.DummyLock`.
                Only meaningful when `chunks` is not `None`.
            masked: When `True`, return a :class:`numpy.ma.MaskedArray`
                with the variable's no-data / fill cells masked. On the
                eager path the mask is built from the raw stored values
                before any `unpack` scaling; on the lazy path (`chunks=`)
                the same cells are masked after unpack, against the
                physical sentinel. The lazy result (a lazy `dask` masked
                array until computed) carries the **identical mask** and the
                **identical unmasked physical values** as the eager read, and
                `filled(...)` agrees cell for cell. Only the raw data stored
                *under* a masked cell may differ between the two — the eager
                path keeps the stored sentinel there, the lazy path the
                unpacked one — which is immaterial to a masked array (every
                reduction, comparison and `filled()` ignores masked
                positions). Default is `False`.
            bbox_rounding (keyword-only): How a `bbox` (or geometry
                `window`) is snapped to whole pixels — `"cover"`
                (default; floor/ceil so every overlapping pixel is kept)
                or `"nearest"` (round each edge to the closest pixel
                boundary, the tightest window). Forwarded verbatim to
                `Dataset.io.read_array`; ignored on the lazy path and for
                pixel windows. Any other value raises `ValueError`.
            squeeze (keyword-only): How the non-spatial (band) dimensions
                shape the result, making the eager and lazy paths
                interchangeable (#1226, #1241). `False` (default) returns
                the **dimension-preserving** `(*band_sizes, rows, cols)` on
                **both** paths (the faithful, xarray-like layout) — a size-1
                band axis is kept, not squeezed. `True` returns the classic
                raster `(bands, rows, cols)` flatten (every band dimension
                collapsed into one row-major axis, a singleton squeezed to
                2-D) on **both** paths. Either way the eager and lazy reads
                return the identical shape. The default flipped to
                dimension-preserving in #1241 (previously the eager path
                flattened + squeezed); pass `squeeze=True` for the legacy
                classic-raster layout. On a `band=` read (a single plane)
                it has no effect.

        Returns:
            np.ndarray or dask.array.Array: The array data, eager
            (numpy) by default or lazy (dask) when `chunks` is
            supplied, in physical `float64` units when `unpack=True`
            and the variable is packed. The lazy array computes
            chunk-by-chunk through
            `md_arr.ReadAsArray(array_start_idx=starts, count=counts)`.

        Raises:
            ValueError: If called on a root MDIM container without a
                `variable` argument, when a subset is called with a
                conflicting `variable` name, when both `window` and
                `bbox` are supplied, or when both `chunks` and
                `bbox` are supplied (the lazy path doesn't yet
                honour bbox windowing — matching
                :class:`pyramids.dataset.engines.IO.read_array`'s
                `chunks=` + `window=` rule), or when a `chunks`
                dict carries an unusable key — an unknown name, a
                `bool` (rejected outright, since `True` would
                otherwise resolve as axis 1 through `int`
                subclassing), an axis index outside
                `0 … ndim - 1`, `bands` on a variable without
                exactly one non-spatial axis, or `rows` / `cols` on
                a variable below 2-D.
            TypeError: If `chunks` is not `None`, an `int`, a
                `tuple`, a `list`, a `dict` or `"auto"` — a `float`,
                for instance. A `list` is accepted and resolved
                positionally, exactly like a `tuple`.
            ImportError: If `chunks` is given but `dask` is not
                installed. Install the `pyramids-lazy` backend.

        Note:
            Two limitations are specific to the lazy (`chunks`) path:

            * **Open-handle lifetime.** A lazy read parks a live GDAL handle in the process-global
              `pyramids.base._file_manager.FILE_CACHE` (via `CachingFileManager`) so later chunk reads
              can reuse it. It is released two ways (#727): when the lazy read's result — **and every
              array derived from it** (`unpack=True`, an `open_mfdataset` stack, a `plot(chunks=)`, a
              slice or dask-arithmetic result) — is dropped or garbage-collected (a `weakref.finalize`
              on the manager, kept alive by the chunk readers in the dask graph, evicts and closes it);
              **and** when this `NetCDFBase`'s `close()` is called, which evicts the handles its lazy reads
              parked even while a lazy array from it is still alive. It is also released under LRU
              pressure or at interpreter exit. A lazy array stays usable after `close()` — its manager
              re-opens the handle on the next chunk read.

              Opening the **same file again in the same process while a handle is still parked** would
              leave two live GDAL handles to one NetCDFBase, which can crash GDAL on Windows. `read_file`
              now guards against this (#1224): it releases any parked handle for the path before
              reopening and warns, and a lazy array still referencing the file re-opens transparently
              on its next chunk read. To avoid the warning (and re-parking a second handle during
              continued concurrent use), **drop the lazy array(s)** or **`close()` the `NetCDFBase`**
              before reopening.
            * **Axis plane and shape.** The lazy path resolves the raster plane the same way the
              eager path does — explicit `x_dim` / `y_dim` (carried on the `get_variable` subset) or
              CF detection, falling back to the trailing two dimensions — and moves it to the
              trailing two axes, north-up / west-first, so a lazy read is oriented on the *same*
              plane as the eager read (#728). It reads the **entire source variable** in storage
              order and does **not** apply a prior `sel` / `crop` / `window` carried on the subset
              (those materialize the eager raster only): slice the returned dask array yourself, or
              read a selected / cropped subset eagerly. For a subset with no active selection the
              eager and lazy reads return the identical dimension-preserving shape by default
              (`squeeze=False`, #1241): both keep one leading axis per non-spatial dimension in
              storage order. Pass `squeeze=True` for the classic flattened `(bands, rows, cols)`
              layout (a singleton squeezed to 2-D) on both paths. Chunking is computed in *storage* order
              (before the plane is moved to the trailing axes), so for a non-trailing plane the
              default `chunks="auto"` may split the resolved plane finely and the named `chunks=`
              aliases (`rows` / `cols`) map to storage axes, not the resolved plane — pass explicit
              integer `chunks=` per axis for optimal chunking on such a variable.

        Examples:
            - Eager bbox read on a root container — the container
              auto-routes to the named variable. The noah fixture's
              geotransform is `cell_size=0.5°`, `origin=(0, 90)`,
              512×512 cells — so its coordinate range is
              `x ∈ [0, 256)` and `y ∈ (-166, 90]`. The bbox
              below sits well inside that range:
                ```python
                >>> from pyramids.netcdf import NetCDFBase
                >>> nc = NetCDFBase.read_file(
                ...     "tests/data/netcdf/cf__6v__1d2-2d4__geog__y-asc.nc"
                ... )
                >>> arr = nc.read_array(
                ...     variable="Band1",
                ...     bbox=(10.0, -50.0, 50.0, -20.0),
                ... )
                >>> arr.ndim in (2, 3)
                True

                ```
            - A packed variable reads in physical units by default. The
              fixture's `z` is stored in `[-100, 100]` with
              `scale_factor=0.01` and `add_offset=1.5`:
                ```python
                >>> from pyramids.netcdf import NetCDFBase
                >>> nc = NetCDFBase.read_file(
                ...     "tests/data/netcdf/coards__4v__1d2-2d2__scaleoffset__y-asc.nc",
                ...     open_as_multi_dimensional=True,
                ... )
                >>> z = nc.get_variable("z")
                >>> float(z.read_array(band=0, unpack=False).max())
                100.0
                >>> physical = z.read_array(band=0)
                >>> float(physical.max()), physical.dtype
                (2.5, dtype('float64'))
                >>> float(nc.read_array("z", band=0).min())
                0.5

                ```

        See Also:
            - :meth:`pyramids.dataset.engines.io._IO.read_array`: the same
              `bbox=` / `epsg=` surface for plain rasters.
            - :meth:`crop`: clip the whole dataset by bbox.
        """
        return self.io._read_variable(
            variable=variable,
            band=band,
            window=window,
            unpack=unpack,
            bbox=bbox,
            epsg=epsg,
            chunks=chunks,
            lock=lock,
            masked=masked,
            bbox_rounding=bbox_rounding,
            squeeze=squeeze,
        )

    def _read_array_lazy_processed(
        self,
        chunks: Any,
        lock: Any,
        unpack: bool,
        masked: bool,
        squeeze: bool,
        window: Any = None,
    ) -> Any:
        """The lazy dask read with unpack, masking and `squeeze` applied, in that order.

        Split out of :meth:`read_array` so its eager/lazy dispatch stays within the cognitive
        complexity budget. Mirrors the eager arm: the same `_effective_packing` pair, the same
        physical-sentinel mask, and the same classic-flatten `squeeze` convergence (#1226).

        Args:
            chunks: The dask chunk spec forwarded to :meth:`_read_array_lazy`.
            lock: The read lock forwarded to :meth:`_read_array_lazy`.
            unpack: Apply the variable's CF packing to the lazy array.
            masked: Mask the no-data cells after unpack, against the physical sentinel.
            squeeze: Flatten the separate band axes into one classic `(bands, rows, cols)` axis.

        Returns:
            Any: The lazy `dask` array (a masked dask array when `masked`), still uncomputed.
        """
        result = self._read_array_lazy(chunks, lock)
        if window is not None:
            # Slice the oriented `(*band_sizes, y, x)` array to the pixel window so a chunked read
            # materialises only the requested block, not the whole variable (#1225). The window is
            # x-first `[xoff, yoff, xsize, ysize]`; the trailing axes are (y, x), north-up like the
            # eager windowed read, so the slice lines up with `read_array(window=...)` eagerly.
            xoff, yoff, xsize, ysize = (int(v) for v in window)
            result = result[..., yoff : yoff + ysize, xoff : xoff + xsize]
        # The lazy path builds its array straight from the MDArray rather than
        # through the raster read, so it applies the packing itself -- from
        # `_effective_packing`, the same resolver the eager arm uses. Reading
        # only `_scale` / `_offset` here made the two answer in different units
        # on a classic-opened file, where the variable carries no packing of its
        # own but the driver's band does: eager 2.5, lazy 100.0.
        if unpack:
            result = apply_unpack(result, *self._effective_packing())
        # Mask after unpack, against the physical sentinel (`_read_no_data`), so the lazy
        # masked read marks exactly the eager fill cells (#1227): the mask and the unmasked
        # physical values match the eager read. Only the raw value left under a masked cell
        # differs (unpacked here vs the stored sentinel eager), which a masked array ignores.
        if masked:
            result = mask_no_data(result, _read_no_data(self))
        # squeeze=True converges the lazy shape on the eager one: flatten the separate band
        # axes into a single row-major band axis and squeeze a singleton to 2-D, matching the
        # classic-raster eager read (#1226).
        if squeeze:
            result = self._flatten_lazy_band_dims(result)
        return result

    def _preserve_band_dims(self, arr: Any) -> Any:
        """Reshape an eager full read to the dimension-preserving `(*band_sizes, rows, cols)`.

        Undoes GDAL's row-major band flatten and `read_array`'s singleton squeeze, using the
        variable's tracked `_band_dim_names` / `_band_dim_sizes` — the same reshape
        :meth:`_materialize_variable_array` relies on, so the eager `squeeze=False` read and the
        lazy read return one shape. A variable with no band dimensions is returned unchanged.
        """
        if self._band_dim_names:
            if getattr(arr, "ndim", 0) == 2:
                arr = np.expand_dims(arr, axis=0)
            arr = unflatten_band_axes(arr, self._band_dim_names, self._band_dim_sizes)
        return arr

    def _flatten_lazy_band_dims(self, arr: Any) -> Any:
        """Flatten a lazy `(*band_sizes, rows, cols)` read to the classic `(bands, rows, cols)`.

        The row-major reshape matches GDAL's classic-raster band flatten, and a single resulting
        band axis is squeezed to 2-D, so the lazy `squeeze=True` read matches the eager read's
        shape. Arrays already 2-D (no band axis) are returned unchanged.
        """
        if getattr(arr, "ndim", 0) > 2:
            rows, cols = arr.shape[-2], arr.shape[-1]
            arr = arr.reshape(-1, rows, cols)
            if arr.shape[0] == 1:
                arr = arr.reshape(rows, cols)
        return arr

    def _read_non_raster_variable(
        self,
        variable: str,
        band: int | None,
        window: Any,
        chunks: Any,
        masked: bool,
        unpack: bool,
        values: LabeledArray,
    ) -> ArrayLike:
        """Return the values of a variable that has no raster plane.

        A 1-D array (a coordinate axis, a data series, a bounds array) or a
        non-numeric one has no raster plane. Several such names are
        *enumerated* -- GOES ABI declares `time_bounds` / `x_image_bounds` /
        `y_image_bounds` as data variables and a grouped store enumerates
        `"flight_03/CO"` -- so they reach `read_array` through the ordinary
        container route and used to fail there with
        `AttributeError: 'MDArray' object has no attribute 'read_array'`.

        The values are taken from the `LabeledArray` the caller already resolved
        rather than read again. `get_variable` materialises now, so re-reading
        here would have made every container-route read of such a variable read
        the whole array twice.

        Args:
            variable: The array name, used in the refusals below and to reopen
                the MDArray when `unpack` is set.
            band: Rejected -- an array with no raster plane has no bands.
            window: Rejected -- there is no raster window to clip.
            chunks: Rejected -- the lazy path builds a raster plane.
            masked: Rejected -- masking is defined against a band's no-data.
            unpack: Applied from the array's own CF `scale_factor` /
                `add_offset`, since there is no band to carry them.
            values: The variable `read_array` already materialised; its
                `.values` are what this returns.

        Returns:
            np.ndarray: The array's values, in storage order -- the very array
            `values` holds when `unpack` is `False`, not a copy of it.

        Raises:
            ValueError: If any raster-only argument is supplied.
        """
        rejected = [
            name
            for name, value in (
                ("band", band),
                ("window/bbox", window),
                ("chunks", chunks),
                ("masked", masked or None),
            )
            if value is not None
        ]
        if rejected:
            raise ValueError(
                f"read_array({', '.join(rejected)}) is not supported for "
                f"{variable!r}: GDAL exposes it as a plain array, not a raster "
                "(it is 1-D or non-numeric), so there is no band, window or "
                "chunk plane to apply. Read it without those arguments."
            )
        result = values.values
        if unpack:
            md_arr = open_mdarray(self._working_group(), variable)
            result = apply_unpack(
                result,
                None if md_arr is None else md_arr.GetScale(),
                None if md_arr is None else md_arr.GetOffset(),
            )
        return cast(ArrayLike, result)

    def _resolve_bbox_to_window(
        self,
        window: Any,
        bbox: Bbox | list[float] | None,
        epsg: Any,
        chunks: Any,
    ) -> Any:
        """Fold a ``bbox`` into a one-row FeatureCollection window (else pass ``window`` through).

        Building the FeatureCollection once here — and returning ``window``
        unchanged when no ``bbox`` is given — keeps the bbox/window/chunks
        guards from re-firing on the recursive container->subset call or on
        ``super().read_array``. Mirrors NetCDFBase.crop's "build mask once at the
        top" pattern.
        """
        is_pixel_window = (
            isinstance(window, (list, tuple))
            and len(window) == 4
            and all(
                isinstance(v, (int, float, np.integer, np.floating)) for v in window
            )
        )
        if bbox is None:
            if window is not None and chunks is not None and not is_pixel_window:
                # A geometry / polygon window cannot be a simple dask slice, so the lazy path still
                # refuses it; a plain pixel window `[xoff, yoff, xsize, ysize]` is supported (#1225)
                # and slices the lazy array in `_read_array_lazy_processed`.
                raise ValueError(
                    "read_array(chunks=..., window=...) supports a pixel window "
                    "[xoff, yoff, xsize, ysize]; for a geometry window read lazily and slice the "
                    "resulting dask array instead."
                )
            return window
        # The bbox/window exclusivity check stays here, ahead of the chunks and
        # no-CRS guards, so an invalid combination raises the same "not both"
        # message it always has (the shared resolve_read_window would otherwise
        # only see it last). resolve_read_window's own exclusivity guard is then
        # dormant below (window is None past this point).
        if window is not None:
            raise ValueError("read_array accepts either `window` or `bbox`, not both")
        if chunks is not None:
            raise ValueError(
                "read_array(chunks=..., bbox=...) is not supported; "
                "read lazily and slice the resulting dask array instead."
            )
        # `.epsg` is None for a no-EPSG CRS (e.g. geostationary); fall back to the
        # WKT so a bbox in the grid's own CRS is still honoured (#706).
        crs = epsg if epsg is not None else crs_spec(self.epsg, self.crs)
        if not crs:
            raise ValueError(
                "read_array(bbox=…) requires an explicit `epsg=` when the "
                "NetCDFBase has no CRS at all — a bbox without a CRS is ambiguous"
            )
        # The bbox -> FeatureCollection build is shared with Dataset.io.read_array via
        # the injected, already-resolved CRS.
        return resolve_read_window(window, bbox, crs=crs)

    @property
    def scale(self) -> list[float]:
        """Per-band factor a read applies -- the variable's own `_scale` when it has one.

        `Dataset.bands.scale` reports each GDAL band's slot. A `NetCDFBase` variable can also carry
        its recipe in Python (`_scale` / `_offset`), which a read applies ahead of the
        band's, and `sel()` builds exactly that: a band declaring nothing with the recipe
        held only on the variable. Reporting the band there said `[1.0]` while every
        read was unpacked with 0.01, so this answers from `_effective_packing` -- the
        same resolver the reads use -- and the property and the values cannot disagree.

        Returns:
            list[float]: One factor per band; `1.0` where a band is not packed.

        Examples:
            - A selection holds its recipe only in Python, and still reports it:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import NetCDFBase, GeoReference
                >>> counts = np.arange(2 * 3 * 4, dtype="int16").reshape(2, 3, 4)
                >>> nc = NetCDFBase.from_array(
                ...     counts,
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 3.0), cell_size=1.0, epsg=4326),
                ...     variable_name="t",
                ... )
                >>> variable = nc.get_variable("t")
                >>> variable._scale, variable._offset = 0.01, 1.5
                >>> selected = variable.sel(**{variable._band_dim_name: variable._band_dim_values[1]})
                >>> selected.raster.GetRasterBand(1).GetScale() is None
                True
                >>> selected.scale, selected.offset
                ([0.01], [1.5])

                ```
        """
        return [
            1.0 if scale is None else float(scale)
            for scale, _ in (
                self._effective_packing(index) for index in range(self.band_count)
            )
        ]

    @scale.setter
    def scale(self, value: list[float]) -> None:
        """Write each band's factor, keeping the variable's own recipe in step with it.

        The variable's `_scale` / `_offset` take precedence over the band, so writing the
        band alone would leave the old factor applied and the assignment looking like it
        did nothing. When the variable carries its own pair, its factor is updated to the
        one just written; the pair is treated as a unit by `_effective_packing`, so
        clearing only this half would let the surviving `_offset` outrank the band and
        drop the new factor. An MDArray holds one recipe for the whole variable, so the
        first band's value is the one it takes.

        Raises:
            ReadOnlyError: The variable is a read-only on-disk file.
        """
        self.bands.scale = value
        if self._scale is not None or self._offset is not None:
            self._scale = float(value[0])

    @property
    def offset(self) -> list[float]:
        """Per-band offset a read applies -- the variable's own `_offset` when it has one.

        See :attr:`scale` for why this answers from `_effective_packing` rather than from
        the GDAL band's slot.

        Returns:
            list[float]: One offset per band; `0.0` where a band is not packed.
        """
        return [
            0.0 if offset is None else float(offset)
            for _, offset in (
                self._effective_packing(index) for index in range(self.band_count)
            )
        ]

    @offset.setter
    def offset(self, value: list[float]) -> None:
        """Write each band's offset, keeping the variable's own recipe in step with it.

        See the :attr:`scale` setter for why the variable's pair is updated rather than
        cleared.

        Raises:
            ReadOnlyError: The variable is a read-only on-disk file.
        """
        self.bands.offset = value
        if self._scale is not None or self._offset is not None:
            self._offset = float(value[0])

    def _spend_packing(self) -> None:
        """Drop the variable's own `_scale` / `_offset` and unit after an in-place compute.

        `_update_inplace` deliberately preserves them, which is right for `set_crs`,
        `change_no_data_value` and the `epsg` setter -- none of those touch the values.
        An in-place compute does: it writes physical values, and since
        `_effective_packing` prefers the variable's own pair, a pair left behind was
        applied to them a second time. `100 -> 2.5 -> 1.525`, the exact double
        application this module is otherwise careful to rule out.

        Called by `Analysis.apply` and `Analysis.fill_domain` right after their
        `_update_inplace`. The raster swapped in declares no packing on its band, so
        once the pair is gone `_effective_packing` falls back to that band and finds
        nothing to apply.

        The `units` go as well, for the values may be in another unit now, as after a
        conversion from K to degrees Celsius. A result that is not made in place has none
        either.
        """
        self._scale = None
        self._offset = None
        self._variable_attrs = {
            name: value
            for name, value in self._variable_attrs.items()
            if name != "units"
        }

    def _effective_packing(self, band: int = 0) -> tuple[Any, Any]:
        """The `(scale, offset)` a read of this variable must apply.

        There are two places the packing can live and they do not always agree, so
        every read path resolves it here rather than picking one. The variable's own
        `_scale` / `_offset` win: `_preserve_netcdf_metadata` copies them onto every
        result, and the rest of this module -- the fan-out carry, the stream specs --
        treats them as the truth. The classic band's `GetScale` / `GetOffset` are the
        fallback, taken whenever the variable's own pair is unset, the identity or
        unusable -- which is what a container opened with
        `open_as_multi_dimensional=False` has, since nothing copies the MDArray's
        attributes onto the variable there, and what an in-place compute leaves
        behind once `_spend_packing` has dropped the pair.

        Resolving it in one place is the point. While the eager arm consulted the
        band and the lazy arm consulted only `_scale`, the same classic-opened
        variable read `2.5` eagerly and `100.0` through `chunks=`.

        Args:
            band: Zero-based band index, used only for the fallback -- an MDArray
                declares one packing for the whole variable.

        Returns:
            tuple: `(scale, offset)`, either of which may be `None` for "unset".
        """
        scale = getattr(self, "_scale", None)
        offset = getattr(self, "_offset", None)
        if _is_identity_packing(scale, offset):
            scale, offset = super()._effective_packing(band)
        return scale, offset

    def _read_array_lazy(self, chunks: Any, lock: Any) -> ArrayLike:
        """The dask read, through `build_lazy_array`, once the request can be served.

        A lazy read reopens the variable from its store, so it needs a path and a name to
        reopen — and it needs the store to still hold the cells being asked for. A raster
        rebuilt in memory by `where`, `fillna`, `isnull` or `notnull` keeps the name it is
        called by, for labelling, but its values are its own; without the flag it carries
        that read reached for `file::name` and failed inside GDAL with a bare
        `No such file or directory`. Masking (`masked=True`) is applied by the caller
        (`read_array`) after unpack, via :func:`mask_no_data`.

        Args:
            chunks: The dask chunk specification.
            lock: The read lock handed to `build_lazy_array`.

        Returns:
            ArrayLike: The dask array.

        Raises:
            ValueError: There is no variable name to reopen — the receiver is a container
                rather than a variable — or the variable was rebuilt in memory, so the
                store no longer holds these cells. Read it eagerly instead.
        """
        # Dispatch to the lazy compute backend (pyramids-lazy); raises the branded
        # OptionalPackageDoesNotExist when no backend is installed.
        parent = self._parent_nc if self._parent_nc is not None else self
        # Prefer the real /vsimem backing path over a cosmetic from_bytes `name=` that shadows
        # _file_name, so a named in-memory lazy read reopens the true source (#1058; same family as
        # #1050/#1053/#1057).
        source = getattr(parent, "_vsimem_path", None) or parent._file_name
        path = strip_netcdf_subdataset_prefix(source)
        var_name = self._source_var_name
        if var_name is None:
            raise ValueError(
                "Lazy read requires a variable name; pass "
                "`variable=` on the container or call read_array "
                "on a subset from `get_variable()`."
            )
        if self._rebuilt_in_memory:
            raise ValueError(
                f"Lazy read reopens the variable from its store, and {var_name!r} was "
                f"rebuilt in memory — by a cell-wise member such as where() or clip(), by "
                f"a cut such as sel() or head(), or by a crop or reprojection — so the "
                f"store no longer holds these cells in this shape and order. Read it "
                f"eagerly with read_array()."
            )
        # Thread the eager-resolved raster plane (and its flips) into the lazy build so a variable
        # whose latitude/longitude is not the trailing pair -- selected via `x_dim`/`y_dim` or CF
        # detection -- is oriented on the SAME plane the eager `get_variable` read produces, instead
        # of silently normalizing the trailing two axes (#728). `_md_spatial_dims` is `None` only for
        # a 1-D coordinate read, where `build_lazy_array` keeps the trailing behaviour.
        spatial_dims = self._md_spatial_dims
        flips = None
        if spatial_dims is not None:
            flips = (bool(self._md_y_flipped), bool(self._md_x_flipped))
        return cast(
            ArrayLike,
            require_compute_backend().read_array_lazy(
                self,
                path=path,
                variable_name=var_name,
                chunks=chunks,
                lock=lock,
                manager_hook=self._register_lazy_manager,
                spatial_dims=spatial_dims,
                flips=flips,
                # Each chunk task re-opens the store, so a signed remote NetCDFBase
                # needs its credentials shipped with the graph.
                gdal_env=self._gdal_env or None,
            ),
        )

    def _register_lazy_manager(self, manager: Any) -> None:
        """Track (weakly) a lazy read's file manager so `close()` can release its handle (#727).

        Registered on both this object and its root container (`_parent_nc`), so closing either a
        `get_variable()` subset or the root releases the handle. A `weakref.WeakSet` is used
        deliberately: the manager's drop-time finalizer must still fire when the lazy array is dropped
        (so tracking must not keep the manager alive), and the set auto-prunes collected managers so a
        long-lived container in a read loop does not accumulate dead entries.
        """
        with _LAZY_MANAGERS_LOCK:
            for owner in (self, self._parent_nc):
                if owner is None:
                    continue
                managers = getattr(owner, "_lazy_managers", None)
                if managers is None:
                    managers = weakref.WeakSet()
                    owner._lazy_managers = managers
                managers.add(manager)

    def _release_lazy_managers(self) -> None:
        """Close every still-alive tracked lazy manager, releasing its parked handle.

        The set is not cleared: `manager.close()` is idempotent, and a still-alive manager stays
        tracked so a handle it re-parks (a `compute()` after `close()`) is released by a later
        `close()` too. Dead managers drop out of the `WeakSet` on their own.
        """
        with _LAZY_MANAGERS_LOCK:
            managers = list(getattr(self, "_lazy_managers", ()))
        for manager in managers:
            manager.close()

    def _persist_to(self, path: str | Path | None) -> NetCDFBase:
        """Write this result to `path` and hand back a file-backed reopen.

        The spatial operations that build an in-memory result honour a `path`
        argument the same way: write it out, drop the in-memory handle, and
        reopen the file. `path=None` returns `self` untouched.

        The write is wrapped so the handle is released even when it fails.
        Three of the call sites this replaces closed only on success, so a
        failed write -- a full disk, a locked file -- leaked the handle and, on
        Windows, left the target locked against the retry.

        The reopen goes through `type(self)` rather than a hard-coded `NetCDFBase`,
        which is what one of the call sites this replaced already did. That
        routes the lookup through the subclass, so an override of `read_file`
        is honoured -- but it does **not** mean a subclass gets an instance of
        itself back: `NetCDFBase.read_file` ends in `return NetCDF(...)` and
        ignores `cls`, so persisting a `Variable` yields a `NetCDF`, exactly
        as it did before. Do not read the `type(self)` here as a
        same-class guarantee.

        Args:
            path: Destination to persist to, or `None` to stay in memory.

        Returns:
            NetCDFBase: `self` when `path` is `None`, else a file-backed reopen --
                a `NetCDF`, whatever the receiver's class, per above.
        """
        if path is None:
            result: NetCDFBase = self
        else:
            try:
                self.to_file(str(path))
            finally:
                self.close()
            result = cast("NetCDFBase", type(self).read_file(str(path)))
        return result

    def _preserve_netcdf_metadata(self, result: Dataset) -> NetCDFBase:
        """Wrap a Dataset result as a NetCDFBase, preserving variable-subset metadata.

        Some operations on a variable subset build their result as a plain `Dataset` — a
        crop, the `sel` / `isel` cut — and this helper re-wraps it as a `Variable`. Others
        (`to_crs`, `resample`) already return this class, and that object is labelled in place
        and returned. Either way the variable-specific attributes are copied over so that
        methods like `sel()`, `read_array(unpack=True)`, and further spatial operations
        continue to work with consistent return types.

        The result shares the band layout (`_band_axes`), which cannot be changed. The band
        dimensions' units are resolved into `_band_dim_time_attrs`, so the result still decodes
        its time stamps.

        Args:
            result: The `Dataset` (or `NetCDFBase`) returned by a parent
                spatial operation.

        Returns:
            NetCDFBase: The same data wrapped as a `NetCDFBase` with all
                variable-subset metadata preserved.

        See Also:
            `sel`: produces results that flow through this helper to
                keep the multi-band-dim metadata consistent across
                spatial ops.
        """
        if isinstance(result, NetCDFBase):
            wrapped = result
        else:
            wrapped = Variable(
                result._raster,
                access=result._access,
                open_as_multi_dimensional=False,
            )
        wrapped._is_md_array = self._is_md_array
        wrapped._is_subset = self._is_subset
        wrapped._band_axes = self._band_axes
        wrapped._variable_attrs = self._variable_attrs
        wrapped._axis_names = self._axis_names
        wrapped._scale = self._scale
        wrapped._offset = self._offset
        wrapped._parent_nc = self._parent_nc
        wrapped._source_var_name = self._source_var_name
        wrapped._band_dim_time_attrs = self._resolved_band_dim_time_attrs()
        # A wrapped subset reopens the parent file on unpickle, so it must carry
        # the parent's captured GDAL open options too (#1025).
        wrapped._open_options = self._open_options
        wrapped._gdal_md_arr_ref = None
        wrapped._gdal_rg_ref = None
        # Everything routed here holds cells this process assembled — a `sel`/`isel` cut and
        # the Tier 2 band members through `_subset_along_dim`, `squeeze`/`expand_dims`
        # through `_relabelled`, a crop, a reprojection, a resample. None of them still read
        # as `parent_file::source_var_name`, which is all the lazy path knows how to reopen,
        # so `read_array(chunks=)` answered the whole, unselected store variable: a `tail`
        # of one step read back as four, and a `sortby` came back unsorted. The flag makes
        # that path refuse in words, exactly as it already does for `where()`/`fillna()`.
        wrapped._rebuilt_in_memory = True
        # A cut or a relabel records no step, but the steps before it still describe its cells.
        # `to_crs` and `resample` come here with theirs already recorded, below the earlier ones.
        if not wrapped._cf_history:
            wrapped._inherit_cf_history(self)
        return wrapped

    def crop(self, *args, **kwargs) -> NetCDFBase:
        """Facade — :meth:`Selection.crop <pyramids.netcdf.engines.selection.Selection.crop>`."""
        return self.selection.crop(*args, **kwargs)

    @staticmethod
    def _bbox_geotransform(lon: np.ndarray, lat: np.ndarray) -> tuple:
        """Approximate north-up affine geotransform spanning the 2-D coords' bounding box.

        A curvilinear grid has no true affine transform; this gives a cropped curvilinear result a
        sensible ``total_bounds`` (its lon/lat envelope). The authoritative per-cell mapping is the
        2-D ``_curvilinear_coords`` carried alongside. The 2-D coordinates are cell *centres*, so the
        cell size is the spacing between adjacent centres (``cols - 1`` gaps across ``cols`` centres),
        and the north-west origin sits half a cell beyond the outermost centre — so the envelope spans
        the full ``cols x rows`` cells, not just centre-to-centre. Pixel height is negative (north-up).

        Args:
            lon (np.ndarray): 2-D longitude array of the (windowed) grid; finite values define the
                west/east extent.
            lat (np.ndarray): 2-D latitude array of the same shape; finite values define the
                south/north extent. Its shape sets the row/column counts.

        Returns:
            tuple: A GDAL geotransform ``(x_origin, x_cell, 0.0, y_origin, 0.0, -y_cell)`` where the
                origin is the north-west envelope corner (half a cell outside the corner centre).

        Examples:
            - A 2x2 grid of centres at lon 10/20 and lat 30/40 has 10deg cells; the envelope origin
              sits half a cell (5deg) outside the corner centre:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import NetCDFBase
                >>> lon = np.array([[10.0, 20.0], [10.0, 20.0]])
                >>> lat = np.array([[40.0, 40.0], [30.0, 30.0]])
                >>> NetCDFBase._bbox_geotransform(lon, lat)
                (5.0, 10.0, 0.0, 45.0, 0.0, -10.0)

                ```
        """
        rows, cols = lat.shape
        lon_min, lon_max = float(np.nanmin(lon)), float(np.nanmax(lon))
        lat_min, lat_max = float(np.nanmin(lat)), float(np.nanmax(lat))
        # cell size = spacing between adjacent cell centres (cols-1 gaps); a single row/column has no
        # spacing to measure, so fall back to 0 (a degenerate 1-cell envelope, as before).
        x_cell = (lon_max - lon_min) / (cols - 1) if cols > 1 else 0.0
        y_cell = (lat_max - lat_min) / (rows - 1) if rows > 1 else 0.0
        return (lon_min - x_cell / 2, x_cell, 0.0, lat_max + y_cell / 2, 0.0, -y_cell)

    def _variable_is_spatial(self, rg: Any, var_name: str) -> bool:
        """True when ``var_name`` is a gridded variable (can be cropped / reprojected).

        A variable is spatial when it has a raster plane -- at least two
        dimensions and a numeric dtype (`_has_raster_plane`) -- and a recognised
        ``(y, x)`` pair among **its own** dimensions — detected via the CF-attribute
        / well-known-name machinery (:meth:`_cf_spatial_axes` /
        :meth:`_named_spatial_axes`), per variable, so a variable on a secondary
        grid is judged on its own axes rather than one container-wide pair. The
        check reads the MDArray's declaration -- dimensions and dtype -- directly,
        so an auxiliary variable is identified before any spatial op runs and
        without reading it. `get_variable` could not answer the question: it reads
        a non-raster variable in full, and it builds a raster from any 2-D numeric
        array, spatial axes or not.

        Args:
            rg: The root :class:`osgeo.gdal.Group` of the open store, used to
                open the named array and resolve its dimensions.
            var_name: Name of the variable to classify.

        Returns:
            bool: `True` when the variable is numeric with at least two
            dimensions and a recognised `(y, x)` pair among them; `False` for a
            1-D / scalar auxiliary variable, a 2-D variable with no spatial axes,
            a string or compound array whatever its axes, or a name that cannot
            be opened as an MDArray.

        Examples:
            - A gridded ``t2m(valid_time, lat, lon)`` variable is spatial, so
              ``crop`` / ``to_crs`` will operate on it (requires an open store):
                ```python
                >>> rg = nc._raster.GetRootGroup()  # doctest: +SKIP
                >>> nc._variable_is_spatial(rg, "t2m")  # doctest: +SKIP
                True

                ```
            - A 1-D ``number(valid_time)`` auxiliary variable is not spatial, so
              it is carried through unchanged instead:
                ```python
                >>> rg = nc._raster.GetRootGroup()  # doctest: +SKIP
                >>> nc._variable_is_spatial(rg, "number")  # doctest: +SKIP
                False

                ```
        """
        md = open_mdarray(rg, var_name)
        if md is None:
            return False
        var_dims = [d.GetName() for d in md.GetDimensions()]
        if not _has_raster_plane(md):
            # A string or compound array sitting on recognised (y, x) axes has
            # the dimensions of a grid but no raster plane: `get_variable` cannot
            # build one, so treating it as spatial handed it to the fan-out,
            # which then refused the *whole* container's crop / to_crs / reduce
            # over one auxiliary field. It goes to the in-memory arm's auxiliary
            # carry (`_carry_aux_variables`) instead, which copies it when it can
            # and otherwise drops it with a warning naming it: GDAL's Python
            # `Write` refuses a string array of rank >= 2, and
            # `numpy_to_gdal_dtype` has no GDAL type for a compound's structured
            # dtype, although GDAL itself writes a compound from Python fine.
            return False
        return (
            self._cf_spatial_axes(rg, var_dims) is not None
            or self._named_spatial_axes(var_dims) is not None
        )

    def _spatial_variable_names(self, rg: Any = None) -> list[str]:
        """Names of the container's gridded variables (have a recognised (y, x) pair).

        Used by every spatial fan-out (``crop`` / ``to_crs`` / ``resample`` /
        ``reduce``) so they act only on griddable variables; the remaining
        non-spatial auxiliary variables are carried through by
        :meth:`_carry_aux_variables`.

        Args:
            rg: An already-resolved root :class:`osgeo.gdal.Group`. When ``None``
                (the default) the root group is fetched from the wrapped dataset;
                callers that already hold it pass it in to avoid a redundant
                ``GetRootGroup()``.

        Returns:
            list[str]: Names of the gridded variables, in declaration order.
            Empty when the store has no root group (e.g. a closed or
            single-variable raster handle) or no variable carries a ``(y, x)``
            pair.

        Examples:
            - An ERA5-shaped container reports only its gridded variables,
              leaving the 1-D ``number`` auxiliary out (requires an open store):
                ```python
                >>> nc._spatial_variable_names()  # doctest: +SKIP
                ['t2m']

                ```
            - A single-variable view (no root group) yields an empty list:
                ```python
                >>> nc.get_variable("t2m")._spatial_variable_names()  # doctest: +SKIP
                []

                ```
        """
        if rg is None:
            rg = self._working_group()
        if rg is None:
            names: list[str] = []
        else:
            # Scanned over the *readable* names, not the enumeration. Whether an
            # array is gridded is a question about its axes, and CF ancillary
            # arrays -- GOES ABI's `DQF` quality flags, an uncertainty layer, a
            # `status_flag` -- sit on the same y/x grid as the data they qualify.
            # Filtering the narrow enumeration left them in neither list: not
            # transformed here, and -- under the dimension filter
            # `_carryable_aux_names` carried at the time, since removed -- not
            # carried either, so a container-wide `to_crs` or `crop` dropped
            # them from the output entirely, without a warning.
            names = [
                n
                for n in self._readable_variable_names(rg)
                if self._variable_is_spatial(rg, n)
            ]
        return names

    def _map_bounds(self) -> list[float] | None:
        """The box around every variable of the store that its coordinates place on the map.

        `total_bounds` cannot answer this for a store: a store has no raster of its own, and
        its `rows` and `columns` are a placeholder of 512 x 512 cells.

        The box of a variable that cannot be placed is in cell numbers, so it does not count.
        That is so in a WRF file, which has 2-D coordinates but no CRS. Nor does a wave
        spectrum count: its frequencies and directions are coordinates, but not places. So a
        variable whose axes are not recognised as a grid counts only when it has 2-D
        coordinates, as in a ROMS file.

        Returns:
            list[float] | None: `[minx, miny, maxx, maxy]`, in the units of the CRS. `None`
                when no variable with values is on the map.
        """
        gridded = self._spatial_variable_names()
        boxes = []
        for name in self._one_variable_of_each_grid(gridded):
            variable = self._require_raster_variable(name)
            if name in gridded:
                placed = _has_georeference(variable)
            else:
                placed = self._curvilinear_bbox_geotransform(variable) is not None
            if placed:
                boxes.append(variable.total_bounds)
        bounds: list[float] | None = None
        if boxes:
            edges = np.array(boxes)
            bounds = [
                *edges[:, :2].min(axis=0).tolist(),
                *edges[:, 2:].max(axis=0).tolist(),
            ]
        return bounds

    def _one_variable_of_each_grid(self, gridded: list[str]) -> list[str]:
        """The smallest data variable on each grid in the store, as opening a long one is slow.

        Variables are on the same grid when they share their dimensions, and their group and
        `coordinates` attribute, which lead to the 2-D coordinates of a curvilinear grid. Time,
        level and the like do not count for a gridded variable, as they do not place it. They
        do for the others, where the last two dimensions are taken for the map, whatever they
        are.

        A variable with a dimension of length 0 is left out. It has no cells, and GDAL does
        not return from `AsClassicDataset` for one.

        Args:
            gridded: The variables whose axes are recognised as a grid.

        Returns:
            list[str]: Their names. Those with axes that only may be a grid are among them.
        """
        group = self._working_group()
        grids: dict[tuple[str, ...], tuple[int, str]] = {}
        for name in self.variable_names:
            if name not in gridded and not self._looks_like_a_grid(group, name):
                continue
            array = open_mdarray(group, name)
            if array is not None and array.GetTotalElementsCount():
                # A list of names in some files, which cannot be part of a key.
                placed_by = str(_read_md_array_attributes(array).get("coordinates"))
                dims = (
                    dim.GetFullName()
                    for dim in array.GetDimensions()
                    if name not in gridded
                    or dim.GetName().lower() not in _NONSPATIAL_AXIS_NAMES
                )
                grid = (name.rpartition("/")[0], placed_by, *dims)
                this = (array.GetTotalElementsCount(), name)
                grids[grid] = min(grids.get(grid, this), this)
        return [name for _, name in grids.values()]

    def _variable_dim_names(self, rg: Any, var_name: str) -> list[str]:
        """Return a variable's dimension names, or ``[]`` if it can't be opened.

        Args:
            rg: The store's root :class:`osgeo.gdal.Group`.
            var_name: Name of the variable (MDArray) to inspect.

        Returns:
            list[str]: The variable's dimension names in storage order, or an
            empty list when the variable is missing or unreadable.
        """
        md = open_mdarray(rg, var_name)
        if md is None:
            return []
        return [d.GetName() for d in md.GetDimensions()]

    def _carryable_aux_names(self, rg: Any, spatial_vars: list[str]) -> list[str]:
        """Arrays an operation must carry through untouched.

        Everything readable that is not one of the `spatial_vars` being
        transformed. There is no second filter: every array the store can hand
        back is either rewritten by the operation or copied through it, and the
        two lists partition the readable set between them.

        The readable set is used rather than :attr:`variable_names` because the
        CF non-data arrays that property leaves out -- an ancillary `expver`, a
        scalar flag, a `lat_bnds` -- still have to survive a crop; dropping them
        would make the operation lossy.

        An earlier rule *did* filter further, excluding anything indexed by a
        dimension the operation reshapes. Its purpose was to stop a
        `lat_bnds(lat, nv)` being copied verbatim into a cropped result, where
        it still describes the **source's** latitude axis rather than the
        result's. Commit `0c6aa32b5` removed that filter deliberately, because
        it was over-broad: a WRF store's staggered `U` / `V` and a CAM store's
        `gw` share a reshaped dimension with the gridded variables and vanished
        from the output with no warning. The trade is made knowingly -- a stale
        bounds array is visible and correctable, a silently missing variable is
        neither -- and the result now also carries in the source coordinate
        axes those bounds are indexed by
        (:meth:`_carry_map_axes`, :meth:`_carry_aux_dimension_coordinates`), so
        a carried `lat_bnds` lands beside the latitudes it describes instead of
        on a bare dimension.
        Both halves of that trade are pinned by
        `tests/netcdf/structure/test_variable_names_invariance.py`.

        Args:
            rg: The store's root :class:`osgeo.gdal.Group`. The readable set is
                taken against this group rather than a freshly resolved one, so
                the split is decided against the same group the caller resolved
                `spatial_vars` against.
            spatial_vars: The gridded variables the operation transforms.

        Returns:
            list[str]: Names to copy through unchanged.
        """
        return [n for n in self._readable_variable_names(rg) if n not in spatial_vars]

    @staticmethod
    def _group_relative_name(rg: Any, md_arr: Any) -> str:
        """An array's name as ``rg`` resolves it, group-qualified where it has to be.

        ``MDArray.GetName()`` is the **leaf**, and every name that reaches
        :func:`~pyramids.netcdf._mdim.open_mdarray` is read relative to the
        group it is given. For an array in a sub-group the two differ, and the
        leaf then resolves at the root -- to a *different* array whenever one
        of that name exists there. That is what made a sub-group auxiliary's
        dimension coordinate come back carrying the root's values: a store with
        `n = [100, 200, 300]` at the root and `g/n = [1, 2, 3]` beside
        `g/aux(n)` copied the root's `n` in next to `g/aux`, so the carried
        array was labelled with another variable's axis. Where the root has no
        array of that name the coordinate resolved to nothing instead and was
        dropped without a word.

        The full name is relative to the *file* root, so it is trimmed back to
        ``rg`` -- a ``get_group(...)`` view resolves names inside the group it
        opened, not from the file root. An array outside ``rg``'s subtree
        (a dimension inherited from a parent group, seen from a group view)
        cannot be named relative to it at all; the leaf is returned, which is
        what this always answered and is the only name that has a chance.

        Args:
            rg: The group the returned name will be resolved against.
            md_arr: The :class:`osgeo.gdal.MDArray` to name.

        Returns:
            str: The array's name relative to ``rg``.
        """
        leaf = str(md_arr.GetName())
        full = str(md_arr.GetFullName() or leaf)
        prefix = str(rg.GetFullName() or "/").rstrip("/") + "/"
        return full[len(prefix) :] if full.startswith(prefix) else leaf

    def _aux_dimension_coordinate_names(
        self, rg: Any, aux_vars: list[str], taken: set[str]
    ) -> list[str]:
        """Coordinate arrays the carried auxiliaries are indexed by, and the result lacks.

        The name-resolution half of :meth:`_carry_aux_dimension_coordinates`,
        which documents why they have to be carried at all. A coordinate the
        result already holds is left alone: its `time` axis is the transformed
        one, not the source's.

        Names are resolved through :meth:`_group_relative_name`, so a
        sub-group's coordinate is named `g/n` rather than `n` -- the leaf
        resolves at the root, against a different array.

        Args:
            rg: The source store's root group, or ``None`` in classic mode.
            aux_vars: The auxiliary variables being carried through.
            taken: Array names the result already holds, which must not be
                shadowed -- the result's own `time` axis is the transformed
                one, not the source's.

        Returns:
            list[str]: Source coordinate-array names to carry in ahead of the
            auxiliaries, in first-seen order and each named once.
        """
        names: list[str] = []
        # The dimensions of the result, and with them their coordinates, are all
        # at its root, so `taken` and the first-seen check are both decided on
        # the leaf: two sub-groups' `n` axes cannot both land, and carrying the
        # second as `n-new` would name an axis nothing is indexed by.
        leaves: set[str] = set()
        for var_name in aux_vars:
            md_arr = open_mdarray(rg, var_name) if rg is not None else None
            for dim in md_arr.GetDimensions() if md_arr is not None else []:
                name = NetCDFBase._carryable_axis_name(rg, dim, aux_vars, taken, leaves)
                if name is not None:
                    names.append(name)
                    leaves.add(name.rsplit("/", 1)[-1])
        return names

    @staticmethod
    def _carryable_axis_name(
        rg: Any,
        dim: Any,
        aux_vars: list[str],
        taken: set[str],
        leaves: set[str],
    ) -> str | None:
        """The name of the axis `dim` is indexed by, when the result should carry it.

        Split out of the walk above, which was making this decision inline over
        a nested loop and reading as one function doing two jobs.

        Args:
            rg: The source's working group, which `name` is made relative to.
            dim: The dimension whose indexing variable is being considered.
            aux_vars: The auxiliaries being carried; their own names are not
                also carried as axes.
            taken: Names the result already holds.
            leaves: Leaf names already chosen on this walk.

        Returns:
            str | None: The group-relative name to carry, or `None` when the
                dimension has no indexing variable, the name is already
                accounted for, or it is a spatial axis.
        """
        indexing = dim.GetIndexingVariable()
        if indexing is None:
            return None
        name = NetCDFBase._group_relative_name(rg, indexing)
        leaf = name.rsplit("/", 1)[-1]
        if leaf in taken or leaf in leaves or name in aux_vars:
            return None
        # A spatial axis describes the *source* grid, and the result's grid is
        # not the source's after a reprojection, a resample or a crop. Copying
        # `lat`/`lon` across put the source's degrees into an EPSG:3857
        # container -- and `_compute_geotransform` prefers a lon/lat pair over
        # the stored transform, so the container then reported a geotransform
        # and a bbox in degrees while declaring metres. The result derives its
        # own spatial axes. The source's go in under another name, by `_carry_map_axes`.
        return None if leaf.lower() in AXIS_NAMES else name

    def _carry_aux_dimension_coordinates(
        self, result: NetCDFBase, aux_vars: list[str], operation: str
    ) -> None:
        """Copy in the coordinate arrays the carried auxiliaries are indexed by.

        A carried array brings its dimensions with it but not the coordinate
        variables describing them, so a `lat_bnds(lat, bnds)` landed in a result
        holding a bare `lat` dimension and no `lat` array. That is a loss on its
        own, and it also split the two arms of one call: the streaming writer
        *does* carry those coordinates (:meth:`_add_aux_var_spec`), so the CF
        `bounds` attribute survived a ``crop(path=...)`` and not a ``crop()``,
        and the same file then classified `lat_bnds` as a bounds array on one
        arm and as a data variable on the other -- leaving `variable_names`
        different between two spellings of one call (round-4 M4).

        Spatial axes are deliberately *not* carried here. A `lat`/`lon` pair
        describes the grid it was written for, and every operation that reaches
        here has changed that grid; carrying them under those names made a
        reprojected container report the source CRS's geotransform and bbox,
        because :meth:`_compute_geotransform` reads a lon/lat pair in preference
        to the stored transform. :meth:`_carry_map_axes` carries them under
        names that say nothing of the grid. The arms-agree test did not catch it
        because it compares `get_variable(...).geotransform`, not the
        container's.

        Args:
            result: The container the fan-out built, mutated in place.
            aux_vars: The auxiliary variables that were carried through.
            operation: Operation name, for the warning message.

        Returns:
            None: ``result`` gains one array per missing coordinate. Copy
            failures are reported the same way :meth:`_carry_aux_variables`
            reports its own.
        """
        result_rg = result._working_group()
        # A dimension that is there without a coordinate has none in the source either.
        taken = (
            {
                *(result_rg.GetMDArrayNames() or []),
                *(one.GetName() for one in result_rg.GetDimensions() or []),
            }
            if result_rg is not None
            else set()
        )
        names = self._aux_dimension_coordinate_names(
            self._working_group(), aux_vars, taken
        )
        if names:
            self._carry_aux_variables(result, names, operation)

    def _map_axes_of_auxiliaries(
        self, aux_vars: list[str], taken: Iterable[str]
    ) -> dict[str, tuple[gdal.Dimension, str]]:
        """The rows and columns of this store that auxiliaries lie on, and a free name for each.

        A result on another grid makes its own `y` and `x`. What lies along the latitude here, such
        as `lat_bnds`, still describes these rows, so it gets an axis of its own, `lat_128`, with
        these labels. Without them nothing says which way the rows run, and the table was read
        upside down when the file stores them from the north (#2170).

        Args:
            aux_vars: The auxiliary variables that are carried.
            taken: The names that the result has.

        Returns:
            dict[str, tuple[gdal.Dimension, str]]: By the full name of the axis here. An axis
            without labels is left out, for it has nothing to say.
        """
        group = self._working_group()
        names = dict.fromkeys(taken)
        found: dict[str, tuple[gdal.Dimension, str]] = {}
        arrays = [open_mdarray(group, name) for name in aux_vars]
        axes = [
            axis for one in arrays if one is not None for axis in one.GetDimensions()
        ]
        for axis in axes:
            name = axis.GetName()
            if (
                axis.GetFullName() not in found
                and name.lower() in AXIS_NAMES
                and NetCDFBase._has_labels(axis)
            ):
                free = NetCDFBase._unused_dimension_name(names, name, axis.GetSize())
                names[free] = None
                found[axis.GetFullName()] = (axis, free)
        return found

    def _carry_map_axes(
        self, result: NetCDFBase, aux_vars: list[str]
    ) -> dict[str, str]:
        """Copy the rows and columns that auxiliaries lie on into a result on another grid.

        Args:
            result: The store that an operation made, which is changed.
            aux_vars: The auxiliary variables that it will get.

        Returns:
            dict[str, str]: `{full name here: name in the result}`, as
            :meth:`_resolve_dst_dimensions` takes it.
        """
        group = cast(gdal.Group, result._working_group())
        taken = {one.GetName() for one in group.GetDimensions() or []}
        taken.update(group.GetMDArrayNames() or [])
        axes = self._map_axes_of_auxiliaries(aux_vars, taken)
        for axis, name in axes.values():
            NetCDFBase._copied_axis(group, axis, axis.GetIndexingVariable(), name)
        return {full: name for full, (_, name) in axes.items()}

    def _carry_aux_variables(
        self,
        result: NetCDFBase,
        aux_vars: list[str],
        operation: str,
        follow: Mapping[str, str] | None = None,
    ) -> None:
        """Copy non-spatial auxiliary variables into `result` unchanged.

        They can't be cropped/reprojected/reduced through the raster path but must
        survive the op, so each is copied verbatim (dims / values / attrs) via
        `variables.add`. Best-effort: a copy failure for one variable warns
        rather than failing the whole operation.

        The variables without a dimension come along too (:meth:`_carry_scalars`); no list of
        names holds them.

        The coordinate arrays those auxiliaries are indexed by are carried by
        :meth:`_carry_aux_dimension_coordinates`, which the fan-out calls right
        after this.

        Args:
            result: The container built from the spatial variables.
            aux_vars: Names of the non-spatial variables to carry through.
            operation: Operation name, for the warning message.
            follow: Where a dimension of this store went, `{full name here: name in the result}`,
                if it is not where the gridded variables have it.

        Returns:
            None: `result` is mutated in place — each carried variable is
            added to it. A copy failure for one variable emits a
            :class:`UserWarning` naming that variable and continues.

        Examples:
            - Carry an ERA5 cube's 1-D `number` auxiliary into a freshly
              cropped result so it survives the op (requires an open store):
                ```python
                >>> cropped = nc._apply_to_all_variables("crop", {"mask": mask})  # doctest: +SKIP
                >>> nc._carry_aux_variables(cropped, ["number"], "crop")  # doctest: +SKIP
                >>> sorted(cropped.variable_names)  # doctest: +SKIP
                ['number', 't2m']

                ```
        """
        dropped: list[tuple[str, Exception]] = []
        if aux_vars:
            follow = {**self._dimensions_followed(result), **(follow or {})}
        for var_name in aux_vars:
            try:
                # `result` is the private container the fan-out built; nothing else
                # references its raster yet, so carry each aux var in place (copy=False)
                # to avoid a full MEM copy per aux variable (#143).
                result._varops._copy_variables(
                    self, var_name, copy=False, follow=follow, keep_groups=True
                )
            except (RuntimeError, TypeError, ValueError) as exc:
                # `TypeError` too: a string array with a NULL entry reads back
                # with `None` in it, and writing that list raises "sequence must
                # contain strings". Uncaught, one such auxiliary failed the whole
                # container operation rather than being dropped with a warning
                # like every other variable that cannot be carried.
                dropped.append((var_name, exc))
        self._carry_scalars(self._working_group(), result._working_group())
        if dropped:
            # One aggregated warning naming every dropped variable, so a silent
            # data loss across crop/to_crs/resample/reduce is hard to miss in a
            # pipeline rather than scattered across per-variable warnings.
            names = ", ".join(repr(name) for name, _ in dropped)
            reasons = "; ".join(f"{name!r}: {exc}" for name, exc in dropped)
            warnings.warn(
                f"{operation}() could not carry {len(dropped)} non-spatial "
                f"variable(s) ({names}) into the result: {reasons}",
                stacklevel=3,
            )

    def _dimensions_followed(self, result: NetCDFBase) -> dict[str, str]:
        """Where each dimension of this container went in `result`, by the variables that use it.

        An operation may have relabelled an axis, so an auxiliary on it cannot be placed by its
        old dates. It goes where the gridded variables sharing its dimension went. A dimension no
        gridded variable uses is left out: nothing relabelled it (#2030).

        Args:
            result: The container built from this one's gridded variables.

        Returns:
            dict[str, str]: `{full name here: name in the result}`. The full name tells apart the
            `time` of two groups.
        """
        source_rg = self._working_group()
        # Built by the operation that is carrying the auxiliaries, so it always has a root group.
        result_rg = cast(gdal.Group, result._working_group())
        axes = {dimension.GetName() for dimension in result_rg.GetDimensions() or []}
        followed: dict[str, str] = {}
        # With those in the groups, whose dimensions are at the root as well.
        for name in result._readable_variable_names(result_rg):
            source = None if name in axes else open_mdarray(source_rg, name)
            rebuilt = open_mdarray(result_rg, name)
            if source is None or rebuilt is None:
                continue
            kept = [dimension.GetName() for dimension in rebuilt.GetDimensions()]
            names = [dimension.GetName() for dimension in source.GetDimensions()]
            for dimension in source.GetDimensions():
                target = NetCDFBase._name_after(dimension.GetName(), names, kept)
                if target is not None:
                    followed.setdefault(dimension.GetFullName(), target)
        return followed

    @staticmethod
    def _name_after(name: str, before: list[str], after: list[str]) -> str | None:
        """What a variable's dimension is called once an operation has rebuilt the variable.

        Args:
            name: The dimension's name in the source.
            before: The names of all the source variable's dimensions.
            after: The names of the rebuilt variable's.

        Returns:
            str | None: `name` itself when the rebuilt variable has it. Otherwise a suffixed form,
            `time_4` or `time_4_2` (`_unused_dimension_name`), that is not the name of another of
            the source's dimensions: a variable may span both `time_2` and `time`. `None` when the
            operation removed the dimension.
        """
        suffixed = re.compile(rf"{re.escape(name)}(_\d+){{1,2}}")
        renamed = (
            one for one in after if suffixed.fullmatch(one) and one not in before
        )
        return name if name in after else next(renamed, None)

    def _stream_apply_to_file(
        self, operation, op_kwargs, spatial_vars, aux_vars, path
    ) -> NetCDFBase | None:
        """Stream `operation` over every variable straight to a netCDF `path`, slab by slab.

        Applies the op to each spatial variable (a cheap VRT/warp -- no data read), builds the
        output file's dimensions / coordinates / variable specs from the shared transformed grid,
        then fills each variable one leading-dimension slab at a time via
        :func:`open_streaming_multidim_netcdf`, so the whole cube is never resident. Non-spatial
        auxiliary variables are carried through unchanged (written whole).

        Returns `None` -- signalling the caller to fall back to the eager build-then-write path --
        for shapes this single-leading-dimension slab writer cannot represent: a spatial variable
        with two or more band dimensions or one with the name of a map axis, a
        string/object-typed auxiliary variable, or a curvilinear (2-D) coordinate grid.

        Args:
            operation: The Dataset method to apply (e.g. `"crop"`).
            op_kwargs: Keyword arguments for that method.
            spatial_vars: Names of the variables carrying both spatial axes.
            aux_vars: Names of the non-spatial variables to carry through unchanged.
            path: Output `.nc` path.

        Returns:
            NetCDFBase | None: A file-backed container reading `path`, or `None` when the shape is
            not slab-streamable (the caller then falls back to the eager path).

        Raises:
            ValueError: A name in `spatial_vars` has no raster plane, refused by name through
                `_require_raster_variable`. `_variable_is_spatial` keeps such a name out of
                `spatial_vars`, so this is a guard rather than an expected outcome.
        """
        rg = self._working_group()
        # `get_variable` builds a fresh classic-raster wrapper (a new GDAL dataset) each call, so
        # resolve every spatial variable once and reuse it across the guard/spec/write passes below
        # instead of re-opening it up to four times (review R2-N1).
        # Through `_require_raster_variable`, like every other fan-out site: the
        # streaming path was the one that still called `get_variable` directly,
        # so a non-raster variable reaching it died on `_band_dim_names` rather
        # than refusing by name. `_variable_is_spatial` now keeps such a variable
        # out of `spatial_vars`; this makes the guarantee local instead of
        # depending on a classifier two calls away.
        spatial_var_objs = {
            name: self._require_raster_variable(name) for name in spatial_vars
        }
        if not self._stream_feasible(rg, spatial_var_objs, spatial_vars, aux_vars):
            return None

        results = {
            name: getattr(spatial_var_objs[name], operation)(**op_kwargs)
            for name in spatial_vars
        }
        template = results[spatial_vars[0]]
        y_coord = np.asarray(template.y)
        x_coord = np.asarray(template.x)
        if y_coord.ndim != 1 or x_coord.ndim != 1:
            return None  # curvilinear (2-D) coords aren't slab-streamable here
        y_coord, x_coord = spatial_var_objs[spatial_vars[0]]._labels_of_kept_cells(
            y_coord, x_coord
        )

        # Every variable is written against the template's shared y/x grid. A container whose
        # variables transform onto *different* grids (mixed native cell size / extent, or a
        # reprojection that yields per-variable shapes) isn't slab-streamable here — fall back to
        # the eager per-variable build rather than mis-writing a slab into a template-shaped array
        # (review L1).
        template_yx = (int(y_coord.shape[0]), int(x_coord.shape[0]))
        for name in spatial_vars:
            res_yx = (
                int(np.asarray(results[name].y).shape[0]),
                int(np.asarray(results[name].x).shape[0]),
            )
            if res_yx != template_yx:
                return None

        dims: dict[str, int] = {"y": int(y_coord.shape[0]), "x": int(x_coord.shape[0])}
        # The same CF attributes the eager arm stamps on its axes through
        # `_create_dimension`. Written as empty dicts, the streamed file's `x`
        # and `y` carried no `units`, `axis`, `standard_name` or `long_name` at
        # all, so `to_crs(4326)` and `to_crs(4326, path=...)` produced one file
        # whose longitudes said `degrees_east` and one that said nothing --
        # and a CF reader has no way to tell degrees from metres on the second.
        is_geographic = self._axes_are_geographic(template)
        coords: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
            "y": (y_coord, build_coordinate_attrs("y", is_geographic)),
            "x": (x_coord, build_coordinate_attrs("x", is_geographic)),
        }
        var_specs: dict[str, tuple[tuple[str, ...], Any, dict[str, Any]]] = {}
        for name in spatial_vars:
            self._add_spatial_var_spec(
                name, spatial_var_objs[name], results[name], rg, dims, coords, var_specs
            )
        aux_data: dict[str, np.ndarray] = {}
        own = self._map_axes_of_auxiliaries(aux_vars, {*dims, *spatial_vars, *aux_vars})
        for axis, name in own.values():
            labels = axis.GetIndexingVariable()
            dims[name] = axis.GetSize()
            coords[name] = (
                self._md_array_to_numpy(labels.GetUnscaled()),
                NetCDFBase._attrs_with_unit(labels),
            )
        names_of_own = {full: name for full, (_, name) in own.items()}
        for name in aux_vars:
            self._add_aux_var_spec(
                name, rg, dims, coords, var_specs, aux_data, aux_vars, names_of_own
            )

        root_attrs = self._stream_root_attrs(template)
        warn_of_unordered(
            [name for name, (labels, _) in coords.items() if not is_ordered(labels)]
        )

        with _interop.open_streaming_multidim_netcdf(
            str(path),
            dims,
            coords,
            var_specs,
            root_attrs,
            crs_wkt=root_attrs.get("crs_wkt"),
        ) as writer:
            for name in spatial_vars:
                self._write_stream_variable(
                    writer, name, spatial_var_objs[name], results[name]
                )
            for name in aux_vars:
                if name in aux_data:
                    writer.write_whole(name, aux_data[name])
        if _has_scalars(rg):
            written = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
            self._carry_scalars(rg, written.GetRootGroup())
            written = None

        return NetCDFBase.read_file(str(path))

    @staticmethod
    def _stream_feasible(rg, spatial_var_objs, spatial_vars, aux_vars) -> bool:
        """True when the single-leading-dimension slab writer can represent every variable's shape.

        Rejects a spatial variable with two or more band dimensions, or with one called `lat` or
        `y`, since the file's rows are on `y`. It rejects a string/object-typed auxiliary
        variable too: these are shapes the writer cannot handle, for which the caller falls back to the
        eager build. So does a band dimension two variables label differently (two groups, each
        with its own `time`): the streamed file has one dimension per name, and the second
        variable would be written on the first one's dates (#2030). An auxiliary on another
        dimension of the same name as one already used is sent there for the same reason.
        """
        auxiliaries = [
            # Through the resolver: an aux name from the readable enumeration may be
            # group-qualified, which `OpenMDArray` alone does not walk.
            array
            for array in (open_mdarray(rg, name) for name in aux_vars)
            if array is not None
        ]
        # Compound as well as string: the streamed write goes through `numpy_to_gdal_dtype`, which
        # has no mapping for a structured dtype, so a compound auxiliary failed `to_crs(path=...)`
        # with "numpy data type is not supported" while the in-memory arm dropped it with a
        # warning. Declining here sends it to that arm.
        unwritable = (gdal.GEDTC_STRING, gdal.GEDTC_COMPOUND)
        return (
            NetCDFBase._one_axis_per_name(
                [spatial_var_objs[one] for one in spatial_vars]
            )
            and not any(
                names_a_map_axis(dim)
                for one in spatial_vars
                for dim in spatial_var_objs[one]._band_dim_names
            )
            and NetCDFBase._auxiliaries_share_axes(
                [open_mdarray(rg, name) for name in spatial_vars], auxiliaries
            )
            and not any(
                array.GetDataType().GetClass() in unwritable for array in auxiliaries
            )
        )

    @staticmethod
    def _one_axis_per_name(variables: list[NetCDFBase]) -> bool:
        """Whether every variable has at most one band dimension, and equal names mean equal axes.

        Args:
            variables: The gridded variables to be written to one file.

        Returns:
            bool: `False` when one has several band dimensions, or two have a dimension of the
            same name with another length, other coordinates or other time units.
        """
        axes: dict[str, tuple] = {}
        agree = True
        for var in variables:
            units = var._resolved_band_dim_time_attrs()
            for dim, size in zip(var._band_dim_names, var._band_dim_sizes):
                axis = (size, var._band_dim_values_map.get(dim), units.get(dim))
                agree = agree and axes.setdefault(dim, axis) == axis
        return agree and all(len(var._band_dim_names) < 2 for var in variables)

    @staticmethod
    def _auxiliaries_share_axes(gridded: list[Any], auxiliaries: list[Any]) -> bool:
        """Whether each auxiliary's dimensions are the ones already used under those names.

        Args:
            gridded: The arrays of the gridded variables.
            auxiliaries: The arrays carried beside them.

        Returns:
            bool: `False` when an auxiliary has, say, a `time` of another group than the `time`
            of every array before it.
        """
        used: dict[str, set[str]] = {}
        for array in gridded:
            for dimension in array.GetDimensions():
                used.setdefault(dimension.GetName(), set()).add(dimension.GetFullName())
        return all(
            dimension.GetFullName()
            in used.setdefault(dimension.GetName(), {dimension.GetFullName()})
            for array in auxiliaries
            for dimension in array.GetDimensions()
        )

    @staticmethod
    def _warn_of_a_lost_mask(name: str, result: Dataset) -> None:
        """Say that a variable of a store cannot mark the cells an operation left empty.

        A band that uses every value of its type has those cells in a mask
        (`_Spatial._empty_cell_marks`), and a NetCDF variable has no place for one.

        Args:
            name: The variable.
            result: What the operation gave for it.

        Warns:
            UserWarning: `result` has a mask. Its cells without data hold `0` in the store.
        """
        if counted_cells(result.raster) is not None:
            warnings.warn(
                f"{name!r} uses every value of its type, so its cells without data hold 0 "
                "and nothing marks them: a NetCDF variable cannot keep a mask. Call the "
                f"operation on nc.get_variable({name!r}), which keeps it, or change the "
                "type first with nc.analysis.astype(...).",
                UserWarning,
                stacklevel=_caller_stacklevel(),
            )

    @staticmethod
    def _add_spatial_var_spec(name, var, res, rg, dims, coords, var_specs) -> None:
        """Add one spatial variable's band dimension / coordinate and its var-spec to the builders.

        `attrs` carries the source variable's own no-data sentinel (when it declared one), so a
        variable that actually has no-data keeps it per-variable; the template's no-data is
        additionally recorded as the global `nodata`. A variable whose source declares none gets
        the value that the operation declared for the cells it left empty, as in the eager arm.

        The packing is added back by hand. GDAL lifts `scale_factor` / `add_offset` out of the
        attribute dictionary into the MDArray's own scale and offset slots, so `_read_attributes`
        never returns them — and the slab written here is raw, because `_write_stream_variable`
        reads with `unpack=False` for exactly this reason. Without them the file declares no
        packing and every value reads back shifted by the packing factor. The eager fan-out
        carries the same two through `SetScale` / `SetOffset`;
        this arm writes CF attributes because that is what the netCDF writer takes, and GDAL lifts
        them again on the next read. The no-data sentinel is lifted the same way, which is why it
        is put back here too.

        **How far the two arms actually agree.** Measured over `to_crs(4326)` taken both ways on
        six fixtures: no-data, coordinate dtype, coordinate CF attributes, the carried auxiliary
        axes' units, packing and per-variable attributes all match, and both arms place the result
        on the same grid. Two differences remain, deliberately:

        * the first band dimension's coordinate array is written `Float64` by the eager arm and in
          the source's own integer dtype here — the values are identical, so nothing is lost;
        * the streamed file keeps an extra per-variable `nodata` attribute beside the real
          `_FillValue`, because that key is the writer's own round-trip channel (#1061) and is what
          makes it call `SetNoDataValueDouble` at all.

        `tests/netcdf/structure/test_fan_out_arms_agree.py` pins the agreements and records both
        remaining differences.
        """
        NetCDFBase._warn_of_a_lost_mask(name, res)
        # A spatial name comes from the readable enumeration, so it may be
        # group-qualified; the resolver walks the path, `OpenMDArray` does not.
        src_md = open_mdarray(rg, name)
        attrs = NetCDFBase._attrs_with_unit(src_md) if src_md is not None else {}
        attrs = NetCDFBase._attrs_on_axes(var, attrs, [*var._band_dim_names, "y", "x"])
        if getattr(var, "_scale", None) is not None:
            attrs["scale_factor"] = var._scale
        if getattr(var, "_offset", None) is not None:
            attrs["add_offset"] = var._offset
        # The no-data sentinel is lifted out of the attribute dictionary into
        # the MDArray's own slot, exactly like `scale_factor` / `add_offset`
        # above, so `_read_attributes` never returns it -- and the streamed file
        # then declared no fill at all for a variable whose source declares one
        # (20 of the 22 eager/stream divergences measured in review round 4:
        # every ERA5 variable, `tos`, `CMI`, `DQF`). The key is `nodata`, which
        # is what `open_streaming_multidim_netcdf` turns into a real
        # `SetNoDataValueDouble` before the first slab; a plain `_FillValue`
        # entry is written as an ordinary attribute and read back as 0.0, which
        # is worse than none.
        #
        # The value is read off the **source array's** slot, because the
        # source's own declaration is the thing being carried; `res` reports
        # the same value, derived through the warp.
        src_ndv = src_md.GetNoDataValue() if src_md is not None else None
        if src_ndv is None:
            # A source that declares none has the cells that the operation left
            # empty marked with a value that the data does not use, and `res`
            # declares it. The slabs hold that value, so the file has to say so,
            # as the eager arm does, or the cells read as measurements.
            src_ndv = NetCDFBase._storable_no_data(
                res.no_data_value, np.empty(0, res.numpy_dtype[0])
            )
        if src_ndv is not None and "nodata" not in attrs:
            attrs["nodata"] = src_ndv
        band_dims = var._band_dim_names
        if not band_dims:
            var_specs[name] = (("y", "x"), np.dtype(res.numpy_dtype[0]), attrs)
            return
        bd = band_dims[0]
        if bd not in dims:
            dims[bd] = int(var._band_dim_sizes[0])
            bd_values = var._band_dim_values_map.get(bd)
            bd_attrs = (NetCDFBase._source_dim_attrs(var, [bd]) or {}).get(bd, {})
            coords[bd] = (
                np.asarray(bd_values)
                if bd_values is not None
                else np.arange(int(var._band_dim_sizes[0])),
                # The eager arm stamps the same generic CF attributes on this
                # axis through `_create_dimension`; writing nothing here left
                # the two spellings of one call disagreeing about whether the
                # streamed file's `time` axis declares itself a time axis.
                {
                    **build_coordinate_attrs(bd, units=bd_attrs.get("units")),
                    **bd_attrs,
                },
            )
        var_specs[name] = ((bd, "y", "x"), np.dtype(res.numpy_dtype[0]), attrs)

    def _add_aux_var_spec(
        self, name, rg, dims, coords, var_specs, aux_data, aux_vars=(), own=None
    ) -> None:
        """Add one carried-through auxiliary variable's dims/coords/spec and cache its whole array.

        The dimension coordinates an auxiliary is indexed by are written
        alongside it -- under exactly the rule the eager arm applies in
        :meth:`_aux_dimension_coordinate_names`, so the two spellings of one
        call produce the same set of arrays. Three cases are skipped, and a
        netCDF dimension with no coordinate variable is what the skip leaves
        behind:

        * a **spatial** axis, which describes the grid the source had rather
          than the one being written. A streamed `to_crs(3857)` used to write
          the source's `lat`/`lon` beside the result's own `x`/`y`, and
          :meth:`_compute_geotransform` reads a lon/lat pair in preference to
          the stored transform, so reopening that file reported a geotransform
          and a bbox in degrees while the CRS said metres. Such an axis is in
          `own` instead, under another name, when it has labels.
        * a dimension with **no indexing variable**, which used to get
          ``np.arange(size)``. That invents an axis the source does not have
          and the eager arm does not write: a streamed `to_crs` of the CF
          bounds fixture gained a `bnds = [0, 1]` array, and of the GOES
          granule a `band`, `number_of_image_bounds` and
          `number_of_time_bounds`.
        * a dimension whose indexing variable is **itself one of the carried
          auxiliaries**. GDAL reports `time_bounds` as the indexing variable of
          `number_of_time_bounds`, so the file gained a second copy of that
          array under the dimension's name beside the real one.

        Args:
            name: The auxiliary variable to write, possibly group-qualified.
            rg: The source store's working group.
            dims: Dimension sizes being accumulated for the output file.
            coords: Coordinate arrays being accumulated, keyed by dimension.
            var_specs: Variable specifications being accumulated.
            aux_data: Whole arrays being cached for the write pass.
            aux_vars: Every auxiliary this fan-out is carrying, so an indexing
                variable that is one of them is not also written as a
                coordinate. Defaults to empty.
            own: What the rows and columns of the source are called in the file,
                by their full names. They are in `dims` and `coords` already.

        Returns:
            None: ``dims`` / ``coords`` / ``var_specs`` / ``aux_data`` are
            mutated in place.
        """
        # As in `_add_spatial_var_spec`: the name may be group-qualified.
        src_md = open_mdarray(rg, name)
        if src_md is None:
            return
        own = own or {}
        aux_dim_names = tuple(
            own.get(d.GetFullName(), d.GetName()) for d in src_md.GetDimensions() or []
        )
        for d, dn in zip(src_md.GetDimensions() or [], aux_dim_names):
            if dn not in dims:
                iv = d.GetIndexingVariable()
                dims[dn] = int(d.GetSize())
                if iv is not None and dn.rsplit("/", 1)[-1].lower() not in AXIS_NAMES:
                    iv_name = NetCDFBase._group_relative_name(rg, iv)
                    if iv_name not in aux_vars:
                        coords[dn] = (
                            self._md_array_to_numpy(iv),
                            NetCDFBase._attrs_with_unit(iv),
                        )
        arr = np.ascontiguousarray(self._md_array_to_numpy(src_md))
        var_specs[name] = (
            aux_dim_names,
            arr.dtype,
            NetCDFBase._attrs_with_unit(src_md),
        )
        aux_data[name] = arr

    @staticmethod
    def _attrs_with_unit(md_arr) -> dict[str, Any]:
        """An array's attributes, with the `units` GDAL lifted out put back.

        GDAL moves `units` out of the attribute dictionary into the MDArray's own
        unit slot -- the same lift that hides `scale_factor` / `add_offset` from
        :func:`~pyramids.netcdf.utils._read_attributes`. Whatever is rebuilt
        from its attributes has no unit without this: the data of a `crop`, a
        `to_crs` or a `resample` (#2144), and the `lat` / `lon` / `band_id` that
        a streamed file carries.

        Args:
            md_arr: The source :class:`osgeo.gdal.MDArray`.

        Returns:
            dict: The array's attributes plus `units`, when it declares one and
            the attributes do not already carry it.
        """
        attrs = _read_attributes(md_arr)
        unit = md_arr.GetUnit()
        if unit and "units" not in attrs:
            attrs["units"] = unit
        return attrs

    @staticmethod
    def _axes_are_geographic(template) -> bool | None:
        """Whether the streamed result's axes are degrees, metres, or unknown.

        Mirrors :func:`~pyramids.netcdf.engines.variables._resolve_write_crs`,
        which the eager arm reaches through ``from_array``: ``True`` for a
        geographic CRS, ``False`` for a projected one, and ``None`` when the
        result has no CRS at all -- the third state, where only the axis role is
        written, because claiming degrees or metres would assert a georeference
        the data does not have.

        Args:
            template: The transformed :class:`~pyramids.dataset.Dataset` the
                streamed file's grid is taken from.

        Returns:
            bool | None: The ``is_geographic`` value for
            :func:`~pyramids.netcdf.cf.build_coordinate_attrs`.
        """
        spec = crs_spec(template.epsg, template.crs)
        result: bool | None = None
        if spec:
            try:
                result = sr_from_user_input(spec).IsGeographic() == 1
            except (RuntimeError, TypeError, ValueError):
                result = None
        return result

    def _stream_root_attrs(self, template) -> dict[str, Any]:
        """Build the streamed file's root attributes (Conventions + CRS + GeoTransform + nodata)."""
        root_attrs: dict[str, Any] = dict(self.global_attributes)
        root_attrs.setdefault("Conventions", CF_CONVENTIONS_WRITTEN)
        # CF `history` provenance (#1706): `dict(self.global_attributes)` already carries
        # this store's source `history` verbatim, so only *replace* it when there is a
        # resolved chain to write — a hand-set override, or in-memory op lines. `None`
        # (no override, no stamped line) leaves the carried source value untouched, so
        # this seam never drops a file's existing `history` (#1706 H1). NOTE: this is the
        # streaming `to_crs(path=)` / `resample(path=)` seam, which writes *before* the
        # op's own line is stamped on the returned object, so the one-step write records
        # history up to — not including — the streaming op itself; the two-step form
        # (`res = nc.to_crs(epsg); res.to_file(path)`) captures that line.
        history = self._history_to_write()
        if history is not None:
            root_attrs["history"] = history
        if template.crs:
            root_attrs["crs_wkt"] = template.crs
        if template.epsg is not None:
            root_attrs["epsg"] = int(template.epsg)
        root_attrs["GeoTransform"] = " ".join(str(v) for v in template.geotransform)
        ndv = scalar_no_data(template.no_data_value)
        if ndv is not None:
            root_attrs["nodata"] = ndv
        return root_attrs

    @staticmethod
    def _write_stream_variable(writer, name, var, res) -> None:
        """Write one spatial variable: a band-dim variable slab-by-slab, a 2-D variable whole.

        Read with `unpack=False`. This copies a variable from one store to another, and
        `_stream_variable_specs` writes the source's `scale_factor` / `add_offset` onto the
        destination, so what belongs in the slab is the stored counts the recipe describes.
        Handing it the physical values instead would apply the packing a second time on the
        next read.
        """
        if var._band_dim_names:
            for i in range(int(var._band_dim_sizes[0])):
                plane = np.asarray(res.read_array(band=i, unpack=False))
                if plane.ndim == 3 and plane.shape[0] == 1:
                    plane = plane[0]
                writer.write_slab(name, i, plane)
            return
        plane = np.asarray(res.read_array(unpack=False))
        if plane.ndim == 3 and plane.shape[0] == 1:
            plane = plane[0]
        writer.write_whole(name, plane)

    def _apply_to_all_variables(
        self,
        operation,
        op_kwargs,
        path=None,
        *,
        warn_demoted=True,
    ):
        """Apply a spatial operation to every gridded variable in the container.

        Only variables carrying both spatial axes are cropped / reprojected.
        Non-spatial auxiliary variables (e.g. ERA5's `expver` / `number`,
        which have no `y` / `x` axes) can't go through the raster op, so they
        are **carried through unchanged** into the result rather than crashing the
        fan-out.

        Args:
            operation: What to call on each variable: a method of the variable (`"crop"`) or
                the dotted path to one on an engine (`"analysis.clip"`), as
                :func:`~pyramids.base._engine_path.resolve_operation` reads it.
            op_kwargs: Keyword arguments to pass to the operation.
            path: Write the result to this file instead of building it in memory.
            warn_demoted: Whether to warn about a variable that is carried through although it
                looks like a grid.

        Returns:
            NetCDFBase: New container with the operation applied to every gridded
            variable and the non-spatial auxiliary variables carried through.

        Raises:
            ValueError: If the container has no data variables, or none of them
                are spatial (have both `y` / `x` axes).
            AttributeError: `operation` leads nowhere. The message says which part is wrong.
        """
        names = self.variable_names
        if not names:
            raise ValueError(
                "Cannot apply operation to an empty container (no data variables)."
            )

        # Resolve the root group once and thread it through the spatial-variable scan
        # and the aux-variable dimension probe below, instead of re-resolving per call.
        rg = self._working_group()
        spatial_vars = self._spatial_variable_names(rg)
        aux_vars = self._carryable_aux_names(rg, spatial_vars)
        if not spatial_vars:
            # The readable superset, not `names`: that is the list
            # `_spatial_variable_names` scanned, and printing the narrower
            # enumeration told a user their `lat_rho` / `h` were never
            # considered when in fact both were tested and rejected. On the
            # suite's staggered ROMS fixture that is four of the six names.
            raise ValueError(
                f"{operation}() needs at least one spatial (y, x) variable; none of "
                f"{self._readable_variable_names(rg)} have both spatial axes."
            )

        self._warn_demoted_variables(rg, aux_vars, operation, warn_demoted)

        if path is not None:
            # The streaming slab writer carries the source's packing recipe too, so it is
            # only for an operation that keeps the values (crop / to_crs / resample).
            return self._to_file_via_stream_or_eager(
                operation, op_kwargs, spatial_vars, aux_vars, path
            )

        return self._fan_out_eager(
            spatial_vars,
            aux_vars,
            operation,
            op_kwargs,
        )

    @staticmethod
    def _storable_no_data(no_data_value: Any, array: Any) -> Any:
        """The sentinel to rebuild with, or `None` where the dtype cannot hold it.

        Args:
            no_data_value: The source's no-data -- a scalar or the per-band
                tuple GDAL reports.
            array: The array being rebuilt, for its dtype.

        Returns:
            Any: The scalar sentinel the rebuild should declare, or `None`
                when the source carries none that this dtype can hold.

        Note:
            `no_data_value` is a *tuple*, so an `isinstance(..., list)` test
            never fired and the full per-band tuple used to leak into
            `from_array` (ARC-29); `scalar_no_data` handles both spellings.

            A NaN sentinel cannot be stored in an integer band, and GDAL does
            not refuse it -- it writes 0, which is an ordinary value of every
            integer type. On the suite's `int16` COARDS fixture, whose file
            declares no no-data at all, a container-wide crop came back
            declaring 0 as its no-data while the same crop taken per variable
            did not, so masking the container's result blanked real cells.
            Carrying no sentinel is what the source says; fabricating one that
            collides with the data is the only outcome that is wrong.

        Examples:
            - A sentinel a float band can hold survives the rebuild:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf.netcdf import NetCDFBase
              >>> NetCDFBase._storable_no_data(-9999.0, np.zeros((2, 2), "float32"))
              -9999.0

              ```

            - The per-band tuple GDAL reports collapses to the one scalar a
              rebuilt variable can declare:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf.netcdf import NetCDFBase
              >>> NetCDFBase._storable_no_data((250.0, 250.0), np.zeros((2, 2, 2), "uint8"))
              250.0

              ```

            - A NaN an integer band cannot store is dropped, rather than
              written out as the 0 GDAL would put there instead:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf.netcdf import NetCDFBase
              >>> print(NetCDFBase._storable_no_data(float("nan"), np.zeros((2, 2), "int16")))
              None

              ```

            - The same NaN against a float band is a usable sentinel, so it
              stays:

              ```python
              >>> import math
              >>> import numpy as np
              >>> from pyramids.netcdf.netcdf import NetCDFBase
              >>> math.isnan(NetCDFBase._storable_no_data(float("nan"), np.zeros((2, 2))))
              True

              ```
        """
        scalar = scalar_no_data(no_data_value)
        if scalar is not None and np.issubdtype(np.asarray(array).dtype, np.integer):
            try:
                if np.isnan(float(scalar)):
                    scalar = None
            except (TypeError, ValueError):
                pass
        return scalar

    def _fan_out_eager(
        self,
        spatial_vars,
        aux_vars,
        operation,
        op_kwargs,
    ) -> NetCDFBase:
        """Build an in-memory container by applying ``operation`` to each spatial variable.

        Each variable is transformed, materialised, and dropped into a shared `NetCDFBase` container
        (the first variable creates it); non-spatial auxiliary variables are then carried through
        unchanged. This is the historical eager fan-out — the ``path=None`` default of
        :meth:`_apply_to_all_variables`.

        It is for an operation that moves the values and keeps them, such as crop, to_crs and
        resample. The stored counts are read, and the source's scale/offset is stamped onto the
        rebuild, so the packing recipe still describes it. One that changes the values would be
        scaled by the source factor (#1858). It goes through `_on_the_values`.
        """
        result = None
        labels: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for var_name in spatial_vars:
            var = self._require_raster_variable(var_name)
            var_result = resolve_operation(var, operation)(**op_kwargs)
            grid = GeoTransform(*var_result.geotransform)
            labels[var_name] = var._labels_of_kept_cells(
                grid.y_axis(var_result.rows), grid.x_axis(var_result.columns)
            )
            # to_crs returns a VRT — materialize before the source goes
            # out of scope. read_array also squeezes singleton-band 3-D
            # variables to 2-D, so re-expand when the variable carried a
            # band/time/level dim originally.
            #
            # `unpack=False` keeps the stored counts: `_carry_variable_attrs` re-stamps
            # the source scale/offset below, so the array written here has to be
            # the counts that recipe describes.
            # `squeeze=True` keeps the classic flattened `(bands, rows, cols)` this rebuild's
            # `unflatten_band_axes` expects, rather than the dimension-preserving default a
            # variable now returns (#1241); the compensation below then stays the inverse of
            # GDAL's flatten exactly as before.
            var_arr = var_result.read_array(unpack=False, squeeze=True)
            NetCDFBase._warn_of_a_lost_mask(var_name, var_result)
            if var_arr.ndim == 2 and var._band_dim_name is not None:
                var_arr = np.expand_dims(var_arr, axis=0)
            # Un-flatten the band axes back to one axis per band dimension — the
            # inverse of GDAL's classic-raster row-major flatten on read (the
            # cached `_band_dim_sizes` gives the storage order, last non-spatial
            # dim fastest). The container-building first-variable arm passes this
            # N-D array straight to `NetCDFBase.from_array`, which materialises
            # every band-dim from `extra_dims` (a 4-D array for two band dims is
            # written correctly there). The subsequent-variable arm re-flattens
            # to 3-D for the classic-raster `Dataset.from_array`, which reads at
            # most 3-D — passing it the N-D array is what raised
            # `ValueError: expected array of dim 2` before #1862.
            var_arr = unflatten_band_axes(
                var_arr, var._band_dim_names, var._band_dim_sizes
            )
            var_ndv_scalar = NetCDFBase._storable_no_data(
                var_result.no_data_value, var_arr
            )
            extra_dims = (
                [
                    (name, var._band_dim_values_map.get(name))
                    for name in var._band_dim_names
                ]
                if var._band_dim_names
                else None
            )

            if result is None:
                # First variable: build the container. `ExtraDimensions(dims=None)` falls back to
                # the default single "time" axis, so both the band-dim and no-band-dim cases share
                # this one call.
                # Deliberately not carrying the source's spatial names or its CF axis
                # attributes here: this arm reprojects, crops and resamples, so the
                # result's grid is not the source's. A carried `lat` / `lon` pair is read
                # by `_compute_geotransform` in preference to the stored transform, which
                # made a reprojected result report the source grid — and the streamed arm
                # cannot carry them at all, so the two arms agree by carrying neither
                # (tests/netcdf/structure/test_fan_out_arms_agree.py).
                # `NetCDFBase.from_array` builds a multidim store and
                # materialises every band-dim from `extra_dims` (one entry per
                # non-spatial axis), so the N-D `var_arr` and its `extra_dims` go
                # straight in — a variable with two or more band dims has its 4-D
                # array written correctly here. Only the classic-raster
                # `Dataset.from_array` in the subsequent-variable arm is limited
                # to 3-D, which is where the #1862 flatten lives.
                result = NetCDFBase.from_array(
                    var_arr,
                    geo_ref=GeoReference(
                        geo=var_result.geotransform,
                        epsg=crs_spec(var_result.epsg, var_result.crs),
                    ),
                    no_data_value=var_ndv_scalar,
                    variable_name=var_name,
                    # The time units go into the store with the labels, or every date is lost
                    # (#2030); a later variable's travel on `ds` below.
                    dims=ExtraDimensions(
                        dims=extra_dims,
                        attrs=NetCDFBase._source_dim_attrs(var, var._band_dim_names),
                    ),
                )
                # `from_array` takes only CF *global* attributes, so the source
                # variable's own attributes (`long_name`, `standard_name`, ...)
                # have to be written onto the new array directly. Without this a
                # container-wide crop/to_crs/resample silently returned variables
                # stripped of the descriptions the identical single-variable call
                # preserves. Written in place rather than re-stamped through
                # `set_variable`, which would write the array a second time and
                # drop the `grid_mapping` that `from_array` just added.
                NetCDFBase._carry_variable_attrs(result, var_name, var)
            else:
                # Subsequent variables: drop into the existing container through
                # the classic-raster `Dataset.from_array`, which reads at most a
                # 3-D `(bands, rows, cols)` array. A variable with two or more
                # band dims arrives here as the N-D array the first arm needs, so
                # re-flatten its band axes to the single bands axis `read_array`
                # would have produced — passing the 4-D array straight through is
                # what raised `ValueError: expected array of dim 2` (#1862).
                # `_copy_band_dim_metadata` + `variables.set` below then rebuild
                # the multi-axis store from `_band_dim_sizes`, the same idiom
                # `_stack_reduced_variable` uses.
                classic_arr = (
                    var_arr.reshape((-1, *var_arr.shape[-2:]))
                    if var_arr.ndim > 3
                    else var_arr
                )
                ds = Dataset.from_array(
                    classic_arr,
                    no_data_value=var_ndv_scalar,
                    geo_ref=GeoReference(
                        geo=var_result.geotransform,
                        epsg=crs_spec(var_result.epsg, var_result.crs),
                    ),
                )
                NetCDFBase._copy_band_dim_metadata(ds, var)
                # `result` is a private container built by this fan-out; nothing else
                # references its raster yet, so mutate it in place (copy=False) to avoid
                # an O(n^2) per-variable MEM copy on wide cubes (#143).
                result.variables.set(var_name, ds, copy=False)
                # After it, since the attributes name the dimensions that it has made. Not
                # before as well: GDAL ignores a second write to an attribute in memory.
                NetCDFBase._carry_variable_attrs(result, var_name, var)

        for var_name, (rows, columns) in labels.items():
            cast("NetCDFBase", result)._label_grid(var_name, rows, columns)
        self._carry_aux_variables(
            cast("NetCDFBase", result),
            aux_vars,
            operation,
            follow=self._carry_map_axes(cast("NetCDFBase", result), aux_vars),
        )
        self._carry_aux_dimension_coordinates(
            cast("NetCDFBase", result), aux_vars, operation
        )
        cast("NetCDFBase", result)._inherit_cf_history(self)
        return cast("NetCDFBase", result)

    @staticmethod
    def _carry_variable_attrs(
        container: NetCDFBase, var_name: str, source: Any
    ) -> None:
        """Copy a source variable's own CF attributes and packing onto a rebuild.

        The rebuild routes go through `from_array`, which accepts CF *global*
        attributes only, so per-variable attributes such as `long_name` and
        `standard_name` are otherwise lost. Writing them onto the created
        MDArray is the same channel `set_variable` uses, without the second
        array write that re-stamping would cost.

        The packing -- `scale_factor` / `add_offset` -- is carried the same
        way, through `SetScale` / `SetOffset` rather than as attributes. GDAL
        lifts those two out of the attribute dictionary into the MDArray's own
        scale and offset slots, so they are absent from `_variable_attrs` and
        the attribute write above cannot restore them. Losing them silently
        corrupted a container-wide operation on a packed variable by the
        packing factor: the fan-out writes the array `read_array()` returns,
        so the rebuilt variable held packed counts with nothing left to say
        they were packed. On the suite's own `scale_factor=0.01` fixture,
        `nc.crop(mask).get_variable("z").read_array()` came back a
        hundredfold off from `nc.get_variable("z").crop(mask)` -- the same
        request, spelled the other way round.

        Restoring the slots is safe only while the stored array stays raw,
        which is why both rebuild arms read with an explicit `unpack=False`
        rather than relying on the read default. Unpacking became the default
        in #1124, and a rebuild that wrote physical values under a restored
        recipe would scale them a second time.

        Args:
            container: The freshly built container holding `var_name`.
            var_name: Name of the variable to stamp.
            source: The variable the attributes and packing are copied from.
        """
        attrs = dict(getattr(source, "_variable_attrs", {}) or {})
        scale = getattr(source, "_scale", None)
        offset = getattr(source, "_offset", None)
        rg = (
            container._working_group()
            if attrs or scale is not None or offset is not None
            else None
        )
        md_arr = open_mdarray(rg, var_name) if rg is not None else None
        if md_arr is not None:
            if attrs:
                now = [one.GetName() for one in md_arr.GetDimensions()]
                attrs = NetCDFBase._attrs_on_axes(source, attrs, now)
                _apply_md_array_attrs(md_arr, attrs)
            # A driver that does not carry packing answers `RuntimeError`
            # rather than storing it. That is not a reason to fail the
            # operation -- the array itself is intact either way -- so the
            # loss is left to the same read path that would have found no
            # packing on the source.
            try:
                if scale is not None:
                    md_arr.SetScale(scale)
                if offset is not None:
                    md_arr.SetOffset(offset)
            except (RuntimeError, AttributeError):
                pass

    @staticmethod
    def _attrs_on_axes(
        source: Any, attrs: dict[str, Any], now: Sequence[str]
    ) -> dict[str, Any]:
        """A variable's attributes, naming its dimensions as they are called in a result.

        `crop`, `to_crs` and `resample` call the axes of the map `y` and `x`, and `coordinates`
        went on to name the `latitude` and `longitude` of the source, which the file does not have
        (#2138).

        Args:
            source: The variable that the attributes are from.
            attrs: Its attributes.
            now: The dimensions of the result: the band dimensions, the rows and the columns.

        Returns:
            dict[str, Any]: The attributes. Only the ones that name dimensions are changed.
        """
        axes = getattr(source, "_axis_names", None)
        renamed: dict[str, str] = {}
        if axes is not None:
            # From the layout, which a plain raster that stands in for a variable has too.
            bands = getattr(source, "_band_axes", BandAxes()).names
            before = [*bands, *axes] if len(bands) + 2 == len(now) else axes
            # One that the result still has is not renamed, only moved, as by `transpose`.
            renamed = {
                old: new
                for old, new in zip(before, now[-len(before) :])
                if old not in now
            }
        return {
            name: NetCDFBase._rewritten_attribute_value(name, value, renamed)
            for name, value in attrs.items()
        }

    @staticmethod
    def _declares_numeric(rg: Any, var_name: str) -> bool:
        """Whether `var_name` declares a numeric dtype, read off its declaration.

        Args:
            rg: The group to open the array from.
            var_name: The variable to check.

        Returns:
            bool: `True` for a numeric array, and for a name that cannot be
            opened, which is left to the caller's own handling.
        """
        md_arr = open_mdarray(rg, var_name)
        return md_arr is None or md_arr.GetDataType().GetClass() == gdal.GEDTC_NUMERIC

    def _looks_like_a_grid(self, rg: Any, name: str) -> bool:
        """Whether a variable is likely to lie on the map, though its axes are not recognised.

        Args:
            rg: The working group of the store.
            name: The variable.

        Returns:
            bool: `True` for numbers on two axes or more that are not known to be of another kind,
            as `U(Time, bottom_top, south_north, west_east_stag)` of a WRF file.
        """
        unknown = [
            one
            for one in self._variable_dim_names(rg, name)
            if one.lower() not in _NONSPATIAL_AXIS_NAMES
        ]
        return len(unknown) >= 2 and self._declares_numeric(rg, name)

    def _warn_demoted_variables(self, rg, aux_vars, operation, warn_demoted) -> None:
        """Warn about auxiliary variables carried through untransformed for lack of spatial axes.

        A variable with >= 2 *unrecognised* axes is likely a grid whose axes were not recognised (no
        CF axis attributes / no known x/y names). Axes that are clearly non-spatial (time / vertical
        / ensemble / bounds) don't count, so a legitimately non-spatial N-D aux variable (e.g.
        ``(time, level)``) does not trip the warning. Nor does a string or compound array: its axes
        may well be `y` / `x`, and telling the user to rename them would be wrong -- it is not a
        grid because of its dtype, not its axes. ``warn_demoted=False`` suppresses the message
        on the eager fallback recursion, which already warned on the outer call.
        """
        demoted = [n for n in aux_vars if self._looks_like_a_grid(rg, n)]
        if demoted and warn_demoted:
            warnings.warn(
                f"{operation}() is carrying {len(demoted)} multi-dimensional "
                f"variable(s) {demoted} through unchanged because their axes were "
                f"not recognised as spatial (no CF axis attributes or known x/y "
                f"names); they will NOT be cropped/reprojected. Add CF axis "
                f"metadata (standard_name / axis) or rename the axes to y/x.",
                stacklevel=4,
            )

    def _to_file_via_stream_or_eager(
        self, operation, op_kwargs, spatial_vars, aux_vars, path
    ) -> NetCDFBase:
        """Write the transformed container to ``path``, streaming when possible else eager.

        The streaming path (ARC-46/#976) writes the cube one leading-dimension slab at a time, so the
        whole result is never resident. A shape the slab writer cannot represent makes
        ``_stream_apply_to_file`` return None, and we fall back to the eager in-memory build followed
        by a plain file write (still correct, just not bounded-memory for that rare shape). The
        fallback recursion passes ``warn_demoted=False`` so the demoted-variable warning — already
        emitted by the caller — is not duplicated, while genuine transform warnings still surface.
        """
        streamed = self._stream_apply_to_file(
            operation, op_kwargs, spatial_vars, aux_vars, path
        )
        if streamed is not None:
            return streamed
        mem = self._apply_to_all_variables(operation, op_kwargs, warn_demoted=False)
        return cast("NetCDFBase", mem._persist_to(path))

    def reduce(
        self,
        dim: str,
        how: str = "mean",
        *,
        groupby: list | tuple | str | None = None,
        skipna: bool = True,
        q: float | None = None,
        min_count: int = 0,
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.reduce <pyramids.netcdf.engines.selection.Selection.reduce>`."""
        return self.selection.reduce(
            dim, how, groupby=groupby, skipna=skipna, q=q, min_count=min_count
        )

    def coarsen(
        self,
        dim: str,
        window: int,
        *,
        how: str = "mean",
        boundary: str = "exact",
        skipna: bool = True,
        q: float | None = None,
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.coarsen <pyramids.netcdf.engines.selection.Selection.coarsen>`."""
        return self.selection.coarsen(
            dim, window, how=how, boundary=boundary, skipna=skipna, q=q
        )

    def groupby_bins(
        self,
        dim: str,
        bins: int | Sequence[float],
        how: str = "mean",
        *,
        right: bool = True,
        include_lowest: bool = False,
        skipna: bool = True,
        q: float | None = None,
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.groupby_bins <pyramids.netcdf.engines.selection.Selection.groupby_bins>`."""
        return self.selection.groupby_bins(
            dim,
            bins,
            how,
            right=right,
            include_lowest=include_lowest,
            skipna=skipna,
            q=q,
        )

    def rolling(
        self,
        dim: str,
        window: int,
        *,
        how: str = "mean",
        center: bool = False,
        min_periods: int | None = None,
        q: float | None = None,
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.rolling <pyramids.netcdf.engines.selection.Selection.rolling>`."""
        return self.selection.rolling(
            dim, window, how=how, center=center, min_periods=min_periods, q=q
        )

    def diff(self, dim: str, n: int = 1, *, label: str = "upper") -> NetCDFBase:
        """Facade — :meth:`Selection.diff <pyramids.netcdf.engines.selection.Selection.diff>`."""
        return self.selection.diff(dim, n, label=label)

    def rank(self, dim: str, *, pct: bool = False) -> NetCDFBase:
        """Facade — :meth:`Selection.rank <pyramids.netcdf.engines.selection.Selection.rank>`."""
        return self.selection.rank(dim, pct=pct)

    def pad(
        self, *, mode: str = "constant", constant_values: Any = None, **pad_width: Any
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.pad <pyramids.netcdf.engines.selection.Selection.pad>`."""
        return self.selection.pad(
            mode=mode, constant_values=constant_values, **pad_width
        )

    def transpose(self, *dims: Any) -> NetCDFBase:
        """Facade — :meth:`Selection.transpose <pyramids.netcdf.engines.selection.Selection.transpose>`."""
        return self.selection.transpose(*dims)

    def interp(self, method: str = "linear", **coords: Any) -> NetCDFBase:
        """Facade — :meth:`Selection.interp <pyramids.netcdf.engines.selection.Selection.interp>`."""
        return self.selection.interp(method, **coords)

    def interp_like(self, other: NetCDFBase, method: str = "linear") -> NetCDFBase:
        """Facade — :meth:`Selection.interp_like <pyramids.netcdf.engines.selection.Selection.interp_like>`."""
        return self.selection.interp_like(other, method=method)

    def convert_calendar(
        self, calendar: str, *, dim: str = "time", align_on: str = "date"
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.convert_calendar
        <pyramids.netcdf.engines.selection.Selection.convert_calendar>`."""
        return self.selection.convert_calendar(calendar, dim=dim, align_on=align_on)

    def interp_calendar(self, target: NetCDFBase, *, dim: str = "time") -> NetCDFBase:
        """Facade — :meth:`Selection.interp_calendar
        <pyramids.netcdf.engines.selection.Selection.interp_calendar>`."""
        return self.selection.interp_calendar(target, dim=dim)

    def differentiate(self, dim: str) -> NetCDFBase:
        """Facade — :meth:`Selection.differentiate <pyramids.netcdf.engines.selection.Selection.differentiate>`."""
        return self.selection.differentiate(dim)

    def integrate(self, dim: str) -> NetCDFBase:
        """Facade — :meth:`Selection.integrate <pyramids.netcdf.engines.selection.Selection.integrate>`."""
        return self.selection.integrate(dim)

    def cumulative_integrate(self, dim: str) -> NetCDFBase:
        """Facade — :meth:`Selection.cumulative_integrate
        <pyramids.netcdf.engines.selection.Selection.cumulative_integrate>`."""
        return self.selection.cumulative_integrate(dim)

    def polyfit(self, dim: str, deg: int) -> NetCDFBase:
        """Facade — :meth:`Selection.polyfit <pyramids.netcdf.engines.selection.Selection.polyfit>`."""
        return self.selection.polyfit(dim, deg)

    def curvefit(
        self,
        dim: str,
        func: Callable[..., Any],
        p0: Sequence[float],
        *,
        bounds: tuple[Any, Any] | None = None,
        full: bool = False,
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.curvefit <pyramids.netcdf.engines.selection.Selection.curvefit>`."""
        return self.selection.curvefit(dim, func, p0, bounds=bounds, full=full)

    def mann_kendall(
        self, dim: str, *, alpha: float = DEFAULT_MANN_KENDALL_ALPHA
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.mann_kendall <pyramids.netcdf.engines.selection.Selection.mann_kendall>`."""
        return self.selection.mann_kendall(dim, alpha=alpha)

    def harmonic(
        self, dim: str, *, n_harmonics: int = 2, period: float = DEFAULT_HARMONIC_PERIOD
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.harmonic <pyramids.netcdf.engines.selection.Selection.harmonic>`."""
        return self.selection.harmonic(dim, n_harmonics=n_harmonics, period=period)

    def anomaly(
        self, dim: str, *, climatology: str = "month", z: bool = True
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.anomaly <pyramids.netcdf.engines.selection.Selection.anomaly>`."""
        return self.selection.anomaly(dim, climatology=climatology, z=z)

    def rolling_exp(self, dim: str, alpha: float, *, how: str = "mean") -> NetCDFBase:
        """Facade — :meth:`Selection.rolling_exp <pyramids.netcdf.engines.selection.Selection.rolling_exp>`."""
        return self.selection.rolling_exp(dim, alpha, how=how)

    def cumulative(self, dim: str) -> CumulativeAccessor:
        """Facade — :meth:`Selection.cumulative <pyramids.netcdf.engines.selection.Selection.cumulative>`."""
        return self.selection.cumulative(dim)

    def cumsum(self, dim: str, *, skipna: bool = True) -> NetCDFBase:
        """Facade — :meth:`Selection.cumsum <pyramids.netcdf.engines.selection.Selection.cumsum>`."""
        return self.selection.cumsum(dim, skipna=skipna)

    def cumprod(self, dim: str, *, skipna: bool = True) -> NetCDFBase:
        """Facade — :meth:`Selection.cumprod <pyramids.netcdf.engines.selection.Selection.cumprod>`."""
        return self.selection.cumprod(dim, skipna=skipna)

    def shift(
        self, dim: str, periods: int = 1, *, fill_value: Any = None
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.shift <pyramids.netcdf.engines.selection.Selection.shift>`."""
        return self.selection.shift(dim, periods, fill_value=fill_value)

    def ffill(self, dim: str, *, limit: int | None = None) -> NetCDFBase:
        """Facade — :meth:`Selection.ffill <pyramids.netcdf.engines.selection.Selection.ffill>`."""
        return self.selection.ffill(dim, limit=limit)

    def bfill(self, dim: str, *, limit: int | None = None) -> NetCDFBase:
        """Facade — :meth:`Selection.bfill <pyramids.netcdf.engines.selection.Selection.bfill>`."""
        return self.selection.bfill(dim, limit=limit)

    def dropna(
        self, dim: str, *, how: str = "any", thresh: int | None = None
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.dropna <pyramids.netcdf.engines.selection.Selection.dropna>`."""
        return self.selection.dropna(dim, how=how, thresh=thresh)

    def interpolate_na(
        self,
        dim: str,
        method: str = "linear",
        *,
        limit: int | None = None,
        use_coordinate: bool = True,
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.interpolate_na <pyramids.netcdf.engines.selection.Selection.interpolate_na>`."""
        return self.selection.interpolate_na(
            dim, method, limit=limit, use_coordinate=use_coordinate
        )

    def to_dataframe(  # type: ignore[override]
        self, *, variables: Any = None, dropna: bool = False
    ):
        """Facade — :meth:`Interop.to_dataframe <pyramids.netcdf.engines.interop.Interop.to_dataframe>`.

        A cube tabulates by variable/`dropna`, deliberately unlike the raster
        `Dataset.io.to_dataframe(*, bands=…)` it overrides — hence `type: ignore[override]`,
        matching `read_array` and the other intentionally-divergent NetCDFBase facades.
        """
        return self.interop.to_dataframe(variables=variables, dropna=dropna)

    def to_dict(self, *, data: bool = True) -> dict[str, Any]:
        """Facade — :func:`cube_to_dict <pyramids.netcdf.dict_io.cube_to_dict>`."""
        return _dict_io.cube_to_dict(self, data=data)

    @classmethod
    def from_dict(cls, payload: Any) -> NetCDF:
        """Facade — :func:`cube_from_dict <pyramids.netcdf.dict_io.cube_from_dict>`.

        A `classmethod` that does not use `cls`, exactly as :meth:`from_array`,
        :meth:`from_bytes` and :meth:`from_xarray` are: each always builds a `NetCDF`
        whatever subtype it is invoked on, and `from_array`'s docstring records that choice.
        """
        return _dict_io.cube_from_dict(payload)

    def to_dask_dataframe(
        self, *, variables: Any = None, dropna: bool = False, chunks: Any = "auto"
    ):
        """Facade — :meth:`Interop.to_dask_dataframe <pyramids.netcdf.engines.interop.Interop.to_dask_dataframe>`.

        The lazy sibling of :meth:`to_dataframe`: a tidy :class:`dask.dataframe.DataFrame`
        (dimension coordinates as columns beside the value columns) read lazily through
        :meth:`read_array`. `to_dask_dataframe(...).compute().set_index([*dims])` reproduces
        `to_dataframe()`.
        """
        return self.interop.to_dask_dataframe(
            variables=variables, dropna=dropna, chunks=chunks
        )

    def chunk(self, chunks: Any = "auto") -> LazyNetCDF:
        """Return a lazy, dask-backed view of this cube (issue #1229).

        Every gridded variable is read lazily through :meth:`read_array` with `chunks` and wrapped
        in a :class:`~pyramids.netcdf._lazy_cube.LazyNetCDF` — the raster-cube analogue of
        :class:`~pyramids.feature.LazyFeatureCollection`. The view exposes `chunks` / `chunksizes`,
        materialises back to this eager cube with `compute()` / `load()`, and manages the dask graph
        with `persist()` / `unify_chunks()`.

        Only a **file-backed** cube can be chunked — the lazy read reopens the store per block, so an
        in-memory or in-place-rebuilt cube (no on-disk path) is refused by :meth:`read_array` with a
        clear error.

        Args:
            chunks: Chunking spec forwarded to :meth:`read_array`; `"auto"` (default) targets dask's
                byte budget. Any form `read_array` accepts works, under `read_array`'s key rule: a
                `dict` is keyed by integer axis index or by the case-insensitive `rows` / `cols` /
                `columns` / `bands`, never by dimension name.

                The returned view's own `chunks` / `chunksizes` report is keyed by **dimension
                name**, so it is not round-trippable back into this argument —
                `nc.chunk(nc.chunk().chunks)` raises :class:`ValueError` on the first name that is
                not one of those four aliases. Translate the names to axis indices first.

        Returns:
            LazyNetCDF: A lazy view over this cube's gridded variables.

        Raises:
            OptionalPackageDoesNotExist: No lazy compute backend is installed; the dask-dataframe
                build dispatches to pyramids-lazy (`pip install pyramids-lazy`).
            ValueError: This cube has no on-disk store to read lazily, or `chunks` carries a key
                `read_array` cannot resolve — a dimension name included (see :meth:`read_array`).
        """
        # Dispatch to the lazy compute backend (pyramids-lazy), which does the per-variable lazy
        # read + builds the LazyNetCDF; raises the branded OptionalPackageDoesNotExist when absent.
        return require_compute_backend().build_lazy_cube(self, chunks)

    @_joins_cubes
    def concat(self, objs: Any, dim: str) -> NetCDFBase:
        """Join cubes end to end along one of their dimensions.

        Two halves of a time series becoming the whole. Every cube must be on the same
        grid, carry the same variables, and agree on every dimension but `dim`; the joined
        dimension's coordinates are laid end to end in the order the cubes were given.

        See :meth:`merge` for the other join — several variables on one grid, rather than
        one set of variables over a longer axis.

        Every cube's gaps stay gaps: the result declares the first cube's no-data value
        and the other cubes' gaps are rewritten to it. The one cell this cannot get right
        is a later cube holding the first cube's sentinel as a real measurement, which is
        then read as missing — change one of the sentinels before joining such cubes.

        The result keeps the CF history of the first cube; the steps of the others are not in it.

        Callable either way: `NetCDFBase.concat([first, second], dim)` joins the list, and
        `first.concat([second], dim)` joins the receiver ahead of it. The two answer the
        same cube.

        Args:
            objs: The cubes, containers or variables, in the order they are joined. On an
                instance call the receiver comes first, ahead of these.
            dim: The non-spatial dimension to join along.

        Returns:
            NetCDFBase: One container holding the joined cubes.

        Raises:
            ValueError: `objs` is empty, the cubes carry different variables, or a variable
                lacks `dim` or disagrees on another dimension.
            AlignmentError: The cubes are not on the same grid.

        Examples:
            - Two halves of a four-step cube, joined back into it:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326)
              >>> first = NetCDFBase.from_array(
              ...     np.array([1.0, 2.0]).reshape(2, 1, 1), geo_ref=geo_ref,
              ...     variable_name="t", dims=ExtraDimensions(name="time", values=[0.0, 6.0]),
              ... )
              >>> second = NetCDFBase.from_array(
              ...     np.array([3.0, 4.0]).reshape(2, 1, 1), geo_ref=geo_ref,
              ...     variable_name="t", dims=ExtraDimensions(name="time", values=[12.0, 18.0]),
              ... )
              >>> whole = NetCDFBase.concat([first, second], "time")
              >>> whole.get_variable("t").read_array().ravel().tolist()
              [1.0, 2.0, 3.0, 4.0]
              >>> whole.get_variable("t")._band_dim_values_map["time"]
              [0.0, 6.0, 12.0, 18.0]

              ```
            - The same join reached through the first cube, which goes at the front:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326)
              >>> first = NetCDFBase.from_array(
              ...     np.array([1.0, 2.0]).reshape(2, 1, 1), geo_ref=geo_ref,
              ...     variable_name="t", dims=ExtraDimensions(name="time", values=[0.0, 6.0]),
              ... )
              >>> second = NetCDFBase.from_array(
              ...     np.array([3.0, 4.0]).reshape(2, 1, 1), geo_ref=geo_ref,
              ...     variable_name="t", dims=ExtraDimensions(name="time", values=[12.0, 18.0]),
              ... )
              >>> first.concat([second], "time").get_variable("t").read_array().ravel().tolist()
              [1.0, 2.0, 3.0, 4.0]

              ```
        """
        return _concat(_with_receiver(self, objs), dim)

    @_joins_cubes
    def merge(self, objs: Any, *, compat: str = "no_conflicts") -> NetCDFBase:
        """Put the variables of several cubes side by side on the grid they share.

        **Not** `DatasetCollection.merge`, which means a *spatial mosaic written to a
        destination file* — several rasters covering neighbouring ground becoming one. This
        is the other operation: one grid, several variables. See :meth:`concat` for joining
        along a dimension instead.

        Callable either way: `NetCDFBase.merge([first, second])` merges the list, and
        `first.merge([second])` merges the receiver ahead of it.

        No dimension is joined here, so the copies of a variable have to agree about every
        one of them, coordinates included — two measurements a hundred hours apart are
        refused rather than fused into one step carrying the first's stamp. Use
        :meth:`concat` to put them end to end instead.

        The result keeps the CF history of the first cube; the steps of the others are not in it.

        Args:
            objs: The cubes, containers or variables, all on the same grid. On an
                instance call the receiver comes first, ahead of these.
            compat: What to do with a variable more than one cube carries.
                `"no_conflicts"` (default) is xarray's rule: the copies fill each other's
                gaps, and only a cell both of them hold a *different* value in is a
                conflict. A value borrowed into a band that cannot hold it widens that
                band rather than being truncated into it. `"override"` takes the first
                cube's copy as it stands, gaps and all, without reading any other.

        Returns:
            NetCDFBase: One container holding the union of the variables.

        Raises:
            ValueError: `objs` is empty, `compat` is unknown, two copies of a variable are
                stamped differently along a band dimension, or two cubes disagree about a
                cell they both judged.
            AlignmentError: The cubes are not on the same grid.

        Examples:
            - Two single-variable cubes becoming one container of both:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import GeoReference, NetCDFBase
              >>> geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326)
              >>> rain = NetCDFBase.from_array(
              ...     np.ones((1, 1)), geo_ref=geo_ref, variable_name="rain"
              ... )
              >>> temp = NetCDFBase.from_array(
              ...     np.zeros((1, 1)), geo_ref=geo_ref, variable_name="temp"
              ... )
              >>> sorted(NetCDFBase.merge([rain, temp]).variable_names)
              ['rain', 'temp']

              ```
            - The same merge reached through the first cube:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import GeoReference, NetCDFBase
              >>> geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326)
              >>> rain = NetCDFBase.from_array(
              ...     np.ones((1, 1)), geo_ref=geo_ref, variable_name="rain"
              ... )
              >>> temp = NetCDFBase.from_array(
              ...     np.zeros((1, 1)), geo_ref=geo_ref, variable_name="temp"
              ... )
              >>> sorted(rain.merge([temp]).variable_names)
              ['rain', 'temp']

              ```
        """
        return _merge(_with_receiver(self, objs), compat=compat)

    def weighted(
        self,
        weights: Any,
        dims: Any = None,
        *,
        how: str = "mean",
        skipna: bool = True,
        q: float | None = None,
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.weighted <pyramids.netcdf.engines.selection.Selection.weighted>`."""
        return self.selection.weighted(weights, dims, how=how, skipna=skipna, q=q)

    def argmin(self, dim: str, *, skipna: bool = True) -> NetCDFBase:
        """Facade — :meth:`Selection.argmin <pyramids.netcdf.engines.selection.Selection.argmin>`."""
        return self.selection.argmin(dim, skipna=skipna)

    def argmax(self, dim: str, *, skipna: bool = True) -> NetCDFBase:
        """Facade — :meth:`Selection.argmax <pyramids.netcdf.engines.selection.Selection.argmax>`."""
        return self.selection.argmax(dim, skipna=skipna)

    def idxmin(self, dim: str, *, skipna: bool = True) -> NetCDFBase:
        """Facade — :meth:`Selection.idxmin <pyramids.netcdf.engines.selection.Selection.idxmin>`."""
        return self.selection.idxmin(dim, skipna=skipna)

    def idxmax(self, dim: str, *, skipna: bool = True) -> NetCDFBase:
        """Facade — :meth:`Selection.idxmax <pyramids.netcdf.engines.selection.Selection.idxmax>`."""
        return self.selection.idxmax(dim, skipna=skipna)

    @staticmethod
    def _is_file_backed(var: NetCDFBase) -> bool:
        """True when the variable's data lives in a reopenable file, so a lazy chunk read is possible.

        An in-memory container (e.g. built by `from_array`) has no file for the lazy chunk
        graph to reopen; streaming it saves nothing and the reopen would fail.

        Args:
            var: The variable subset to probe.

        Returns:
            True when the source path exists on disk or is a remote (`/vsi*` / cloud) URL.
        """
        parent = var._parent_nc if var._parent_nc is not None else var
        # Prefer the real /vsimem backing path over a cosmetic from_bytes `name=` that shadows
        # _file_name, so a *named* in-memory read is recognised as reopenable (streamable) too,
        # matching the unnamed case and the lazy read fix (#1059; shadow family #1050/#1053/#1057/
        # #1058). A pure MEM container (from_array) has neither, so it stays not-file-backed.
        path = getattr(parent, "_vsimem_path", None) or parent._file_name
        if not path:
            return False
        path = strip_netcdf_subdataset_prefix(path)
        return os.path.isfile(path) or is_remote(path)

    @staticmethod
    def _materialize_variable_array(var: NetCDFBase, lazy: bool = False) -> Any:
        """Read a variable as `(*band_dim_sizes, rows, cols)` (or `(rows, cols)`).

        With `lazy=True`, dask (via `pyramids-lazy`) installed, and a file-backed variable that still
        reads as its store, returns a chunked `dask.array` in that same layout without ever holding
        the whole variable in RAM: every operation along a band dimension runs its numpy calls over
        the chunks rather than over one resident array (ARC-47). What that saves depends on the
        member. `reduce`, `coarsen`, the extremum locators and `weighted` collapse the dimension, so
        only the (small) result is ever held. `rolling`, `cumsum` and `shift` answer a result the
        size of the input, and `diff` one step shorter, so the chunks are still read a chunk at a
        time but the answer itself is as large as the variable. The chunked read already keeps each
        non-spatial dim as its own leading axis, so no reshape is needed. Otherwise it reads eagerly
        with `read_array(squeeze=False)`, which returns that same dimension-preserving layout
        (undoing GDAL's row-major band flatten and `read_array`'s singleton squeeze).

        Because the streamed reduce tree-reduces per chunk via dask while the eager path reduces in a
        single pass, a file-backed `mean`/`sum`/`std`/`var` can differ from the same in-memory reduce
        in the last ULPs (floating-point non-associativity) — equal to `np.allclose`, not bit-for-bit.

        Only a variable that still reads as its store is streamed (`_reads_as_its_store`): the
        chunked read rebuilds the store's variable from the parent file, so anything derived from it
        — a `sel` / `isel` cut, a crop, `to_crs`, `resample`, an operator result, an
        in-place `apply` / `fill_domain` / `change_no_data_value` — is read eagerly from its own
        raster instead.

        Args:
            var: The variable to read.
            lazy: Whether a streamed read may be returned.

        Returns:
            numpy.ndarray | dask.array.Array: The values, laid out `(*band_dim_sizes, rows, cols)`
            for a variable with band dimensions.
        """
        if (
            lazy
            and NetCDFBase._is_file_backed(var)
            and NetCDFBase._reads_as_its_store(var)
        ):
            # Only stream a genuinely file-backed variable: an in-memory container has no file for the
            # chunk graph to reopen and is already fully in RAM, so streaming saves nothing. Checking
            # file-backing up front (rather than a broad except) lets a real file-backed read error
            # propagate instead of silently degrading to a whole-cube eager read / OOM (review M1).
            try:
                return var.read_array(chunks="auto")
            except ImportError:
                pass  # dask (via the pyramids-lazy backend) not installed -> eager fallback
        arr = var.read_array(squeeze=False)
        return cast("np.typing.NDArray", arr)

    @staticmethod
    def _reads_as_its_store(var: NetCDFBase) -> bool:
        """Whether `var` still holds the raster `get_variable` built for it from its store.

        The chunked read that streams a reduction rebuilds a variable from its parent file and its
        name, so it describes `var` only while `var` is that store variable, unchanged.
        `get_variable` records the raster it built (`_store_raster`), and a variable streams only
        while it still holds that very object:

        - every derivation returns a new object with no record — a `sel` / `isel` cut, `to_crs`,
          `resample`, a crop, an operator result;
        - an in-place `apply`, `fill_domain` or `change_no_data_value` swaps a new raster in through
          `_update_inplace`, and `_replace_raster` swaps one in directly; both drop the record
          (it becomes `None`). The `epsg` setter hands `_update_inplace` the same raster, so the
          record is kept and still matches;
        - `close()` drops the record too;
        - `_materialize_md_view` does carry it, because it copies the view's values unchanged, so
          a variable whose view a `resample`, `to_crs` or crop copied as a side effect keeps
          streaming. A geostationary variable is copied by that method while `get_variable`
          builds it, and streams because `get_variable` records the raster after that copy.

        The GDAL driver alone cannot tell these apart: a warped variable is a `VRT` over the
        store and must not stream, while a materialized whole variable is `MEM` and may.

        Args:
            var: The variable about to be read.

        Returns:
            bool: `True` when `var`'s raster is the one `get_variable` recorded.
        """
        store_raster = getattr(var, "_store_raster", None)
        return store_raster is not None and var._raster is store_raster

    def _resolve_group_positions(
        self, dim: str, groupby: list | tuple | str | None
    ) -> list[np.typing.NDArray] | None:
        """Resolve `groupby` into ordered lists of source index positions.

        A frequency groups the steps of `dim` by calendar window, skipping empty windows, over the
        stamps `_group_stamps` decodes. They are decoded through `get_time_variable` when this
        object holds no coordinates of its own for `dim`, and through `_decode_time_labels` when
        it does, which finds the units its store declares or those a derived result carries. A
        container whose stored axis has no units of its own — one rebuilt by any operation along
        a band dimension, `reduce` and `coarsen` included — falls back to decoding its
        dimension's values with the units it carries. A sequence of labels groups equal labels,
        in first-appearance order.

        Args:
            dim: The band dimension being grouped.
            groupby: `None` to collapse `dim`, a pandas offset alias such as `"1D"`, or one label
                per step of `dim`.

        Returns:
            list[numpy.ndarray] | None: One ascending array of positions per group, or `None`
            when `groupby` is `None`.

        Raises:
            ValueError: `groupby` is a frequency and no time coordinate of `dim` decodes.

        Examples:
            - Labels group their steps in first-appearance order:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> var = NetCDFBase.from_array(
              ...     np.arange(4.0).reshape(4, 1, 1),
              ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
              ...     variable_name="t",
              ...     dims=ExtraDimensions(name="time", values=[0.0, 6.0, 24.0, 30.0]),
              ... ).get_variable("t")
              >>> [p.tolist() for p in var._resolve_group_positions("time", ["b", "a", "b", "a"])]
              [[0, 2], [1, 3]]

              ```
            - A frequency needs stamps with time units, which these raw hours lack:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> var = NetCDFBase.from_array(
              ...     np.arange(2.0).reshape(2, 1, 1),
              ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
              ...     variable_name="t",
              ...     dims=ExtraDimensions(name="time", values=[0.0, 6.0]),
              ... ).get_variable("t")
              >>> var._resolve_group_positions("time", "1D")
              Traceback (most recent call last):
                ...
              ValueError: Cannot group dimension 'time' by frequency '1D': no decodable time coordinate found.

              ```
        """
        positions: list[np.ndarray] | None = None
        if isinstance(groupby, str):
            times = self._group_stamps(dim)
            if times is None:
                raise ValueError(
                    f"Cannot group dimension {dim!r} by frequency {groupby!r}: "
                    f"no decodable time coordinate found."
                )
            index = pd.DatetimeIndex(pd.to_datetime(times))
            series = pd.Series(np.arange(len(index)), index=index)
            positions = [
                np.sort(members.to_numpy())
                for _, members in series.groupby(pd.Grouper(freq=groupby))
                if len(members) > 0
            ]
        elif groupby is not None:
            labels = list(groupby)
            order: list[Any] = []
            members: dict[Any, list[int]] = {}
            for i, label in enumerate(labels):
                if label not in members:
                    members[label] = []
                    order.append(label)
                members[label].append(i)
            positions = [np.array(members[label]) for label in order]
        return positions

    def _group_stamps(self, dim: str) -> list[str] | None:
        """The decoded stamps of `dim`, to the second, that a frequency groups by.

        Full-resolution timestamps: the default `"%Y-%m-%d"` truncates to whole days, which would
        collapse every sub-daily frequency (`"1H"`, `"3H"`, `"6H"`) into a single per-day bucket.

        - Coordinates of its own for `dim` (a variable keeps its own, possibly selected, raw
          stamps but not the root group's units) are decoded with the units its store declares,
          or that a derived result carries (`_time_attr_candidates`).
        - A container decodes its stored axis the same way: with the units its own metadata
          declares, or, for one rebuilt by an operation along a band dimension (`reduce`,
          `coarsen`, `rolling`, ...) that stores its axis without units, with the units it
          carries in `_band_dim_time_attrs`.
        - A variable without coordinates of its own falls back to `get_time_variable`, which
          reads its own metadata.

        Every branch but the last decodes leniently, so a stamp that does not convert (a NaN, an
        infinity) gives `None`, as it does for a variable, rather than raising out of the
        conversion.

        Args:
            dim: The band dimension.

        Returns:
            list[str] | None: One `"%Y-%m-%d %H:%M:%S"` stamp per step of `dim`, or `None` when
            no time coordinate of `dim` decodes.
        """
        instant = "%Y-%m-%d %H:%M:%S"
        own_values = self._band_dim_values_map.get(dim)
        if own_values is not None:
            times = self._decode_time_labels(
                dim, list(own_values), instant, strict=False
            )
        elif not self._band_dim_names:
            stored = self.get_dimension_values(dim)
            times = (
                None
                if stored is None
                else self._decode_time_labels(dim, list(stored), instant, strict=False)
            )
        else:
            times = self.get_time_variable(var_name=dim, time_format=instant)
        return times

    @staticmethod
    def _carried_axis_metadata(
        source: NetCDFBase | None,
    ) -> tuple[tuple[str, str] | None, dict[str, dict[str, str]] | None]:
        """What a rebuilt store should say about its axes, taken from the source.

        Two things a rebuild used to invent rather than carry:

        - the **spatial names**. `from_array` names its grid `y` / `x`, so a source on
          `latitude` / `longitude` came back renamed, in memory and on the written file
          (#1180). `interop._public_spatial_names` recovers the store's own names
          positionally, and falls back to `y` / `x` for a variable with no parent — so an
          in-memory build is unchanged.
        - the **CF time attributes**. The result carries `(units, calendar)` on the Python
          object, and the store it is written into never had them, so `to_file` had
          nothing to copy and the calendar died at the write (#1179).

        Args:
            source: The variable the result is derived from, or `None` when there is none.

        Returns:
            tuple: `(spatial_names, dim_attrs)`, either of which is `None` when the source
            says nothing about it.
        """
        names = None
        attrs = None
        if source is not None:
            try:
                names = _interop._public_spatial_names(source)
            except AttributeError:
                # The documented case: an object that never grew the `_md_array_dims` the
                # resolution reads. Nothing wider is caught, because a `TypeError` or an
                # `IndexError` from that code is a defect in it, and swallowing one here
                # would rename the axes back to `y` / `x` — the #1180 symptom — silently.
                names = None
            attrs = NetCDFBase._cf_axis_attributes(
                source._resolved_band_dim_time_attrs()
            )
        return names, attrs

    def _kept_time_attrs(self, kept: Iterable[str]) -> dict[str, tuple[str, str]]:
        """The time units a result of this variable carries: those of the dimensions it keeps.

        The one rule for whether a band dimension's `(units, calendar)` survive an operation.
        An operation that changes what the stamps mean declares its own pair over this.

        Args:
            kept: The band dimensions the result has, under this variable's names, less any it
                holds without coordinates.

        Returns:
            dict[str, tuple[str, str]]: `{dimension: (units, calendar)}`.
        """
        names = set(kept)
        return {
            name: pair
            for name, pair in self._resolved_band_dim_time_attrs().items()
            if name in names
        }

    @staticmethod
    def _source_dim_attrs(source: NetCDFBase, kept: Iterable[str]) -> dict | None:
        """:meth:`_kept_time_attrs` of `source`, as the attributes a store writes.

        Args:
            source: The variable a rebuild copies.
            kept: The band dimensions it keeps.

        Returns:
            dict | None: As :meth:`_cf_axis_attributes` returns.
        """
        return NetCDFBase._cf_axis_attributes(source._kept_time_attrs(kept))

    @staticmethod
    def _cf_axis_attributes(time_attrs: dict | None) -> dict | None:
        """The `(units, calendar)` pairs as the attributes `from_array` writes.

        Args:
            time_attrs: `(units, calendar)` per dimension, as
                `_resolved_band_dim_time_attrs` reports them. Either half may be
                empty, and a dimension declaring neither is left out.

        Returns:
            dict | None: `{dim: {"units": …, "calendar": …}}`, or `None` when no
            dimension declares anything — which is what `ExtraDimensions.attrs`
            takes to mean "write no CF attributes".
        """
        carried = {}
        for dim, (units, calendar) in (time_attrs or {}).items():
            written = {}
            if units:
                written["units"] = units
            if calendar:
                written["calendar"] = calendar
            if written:
                carried[dim] = written
        return carried or None

    def _stack_reduced_variable(
        self,
        result,
        var_name,
        arr,
        geo,
        epsg,
        ndv,
        band_names,
        values_map,
        source=None,
        time_attrs=None,
    ):
        """Add a reduced variable into the result container, building it lazily.

        Args:
            result: The container being built, or `None` for the first variable.
            var_name: The variable's name.
            arr: Its cells.
            geo: The geotransform.
            epsg: The CRS.
            ndv: The no-data value.
            band_names: The band dimension names.
            values_map: Their coordinate values.
            source: The variable this one is derived from, whose axis names and CF time
                attributes the rebuilt store should carry (#1179, #1180). `None` keeps the
                `y` / `x` naming and writes no CF attributes.
            time_attrs: The `(units, calendar)` per dimension to write, overriding the
                source's. `None` (default) writes the source's. `concat` and `merge` pass
                the consensus they computed across every part, which is empty for a
                dimension the parts disagree about — adopting one part's calendar for all
                of them is the misreading `_label_combined`'s policy and
                `test_disagreeing_units_are_dropped_rather_than_guessed` forbid.

        Returns:
            NetCDFBase: The container, built on the first call and added to afterwards.
        """
        extra = (
            [(name, values_map.get(name)) for name in band_names]
            if band_names
            else None
        )
        spatial_names, dim_attrs = NetCDFBase._carried_axis_metadata(source)
        # Names describe a grid, so they travel only while the grid is the source's. A
        # `weighted` collapses the spatial axes to one cell, and calling that single cell
        # `lat` leaves the store with two different lengths under one name — which is what
        # the rename to `y` / `x` was protecting against
        # (tests/netcdf/selection/test_weighted_edges.py).
        if spatial_names is not None and not NetCDFBase._same_grid(source, arr, geo):
            spatial_names = None
        # The raster axes need a name each that no band axis has. A variable that repeats a
        # dimension may not have two, and its raster axes are then `y` / `x`.
        if spatial_names is not None and len({*spatial_names, *band_names}) < 2 + len(
            set(band_names)
        ):
            spatial_names = None
        if time_attrs is not None:
            dim_attrs = NetCDFBase._cf_axis_attributes(time_attrs)
        if dim_attrs:
            # A `reduce` collapses the very dimension the source declared units for, so
            # what is carried is trimmed to the dimensions the result kept. `from_array`
            # refuses attributes addressed to an axis that is not there, which is a
            # caller's typo and not this.
            dim_attrs = {
                dim: written for dim, written in dim_attrs.items() if dim in band_names
            } or None
        if result is None:
            result = NetCDFBase.from_array(
                arr,
                geo_ref=GeoReference(geo=geo, epsg=epsg),
                no_data_value=ndv,
                variable_name=var_name,
                dims=ExtraDimensions(dims=extra, attrs=dim_attrs),
                spatial_names=spatial_names,
            )
            if spatial_names is not None and source._parent_nc is not None:
                kept = coordinate_attributes(
                    source._parent_nc._working_group(), spatial_names
                )
                add_coordinate_attributes(result._working_group(), kept)
                grid = GeoTransform(*geo)
                labels = source._labels_of_kept_cells(
                    grid.y_axis(source.rows), grid.x_axis(source.columns)
                )
                result._label_grid(var_name, *labels)
            # Here, where every rebuild along a dimension starts, so an operation that records
            # nothing keeps the steps before it. One that records takes them afresh.
            result._inherit_cf_history(self)
        else:
            # A Dataset stores at most one (flattened) band axis, so collapse the
            # trailing band dimensions to a single (prod(sizes), rows, cols) store.
            # _materialize_variable_array reshapes it back using _band_dim_sizes.
            flat = (
                arr.reshape(-1, arr.shape[-2], arr.shape[-1])
                if len(band_names) > 1
                else arr
            )
            ds = Dataset.from_array(
                flat,
                no_data_value=ndv,
                geo_ref=GeoReference(geo=geo, epsg=epsg),
            )
            ds._band_axes = BandAxes.of(
                band_names, arr.shape[: len(band_names)], values_map
            )
            # `result` is a private container this reduction builds up; nothing else
            # references its raster yet, so mutate in place (copy=False) to avoid an
            # O(n^2) per-variable MEM copy on wide cubes (#143). `dim_attrs` reaches the
            # band dimensions this variable owns and the first did not — a `merge` of a
            # time cube with a level cube creates `level` here, and without this its CF
            # units would live only in memory and die at `to_file` (#1179).
            result.variables.set(var_name, ds, copy=False, dim_attrs=dim_attrs)
        return result

    def _labels_of_kept_cells(
        self, rows: np.ndarray, columns: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The labels that the store of this variable has for the rows and columns of a result.

        Args:
            rows: The coordinates of the rows, as the geotransform of the result gives them.
            columns: Those of its columns.

        Returns:
            tuple[np.ndarray, np.ndarray]: Those of the rows and of the columns. An axis whose
            cells are not ones of this variable is as it was given.
        """
        names, _ = NetCDFBase._carried_axis_metadata(self)
        group = None if self._parent_nc is None else self._parent_nc._working_group()
        array = open_mdarray(group, self._source_var_name or "") if group else None
        if names is not None and array is not None:
            axes = {one.GetName(): one for one in array.GetDimensions()}
            rows, columns = (
                labels_of_kept_cells(axes[name], placed) if name in axes else placed
                for name, placed in zip(names, (rows, columns))
            )
        return rows, columns

    def _label_grid(self, name: str, rows: np.ndarray, columns: np.ndarray) -> None:
        """Write labels on the rows and the columns of a variable of this store in memory.

        An axis that neither its name nor its attributes make one of a map keeps its own. A second
        grid in the store has one, such as `y_128`. Nothing finds its labels to place the variable,
        and GDAL places it only when they are equally far apart.

        Args:
            name: The variable. Its last two dimensions are its rows and its columns.
            rows: The labels of the rows.
            columns: Those of the columns.
        """
        group = self._working_group()
        array = cast("gdal.MDArray", open_mdarray(group, name))
        for axis, labels in zip(array.GetDimensions()[-2:], (rows, columns)):
            named, written = axis.GetName(), axis.GetIndexingVariable()
            of_a_map = named.lower() in AXIS_NAMES or self._axis_role(group, named)
            if of_a_map and not np.array_equal(written.ReadAsArray(), labels):
                written.Write(labels)
        self._invalidate_caches()

    def _describe_variables(self, said: Mapping[str, tuple[Any, dict]]) -> None:
        """Write the attributes of the variables that an operation has made in this store.

        It comes last, when all that the store will hold is in it. `coordinates` may name a
        variable that was reduced away, and GDAL warns of each name that it does not find.

        Args:
            said: `{variable: (the variable it is made from, the attributes that still hold)}`.
        """
        group = cast(gdal.Group, self._working_group())
        for name, (source, attrs) in said.items():
            array = cast("gdal.MDArray", open_mdarray(group, name))
            now = [dimension.GetName() for dimension in array.GetDimensions()]
            attrs = NetCDFBase._attrs_on_axes(source, attrs, now)
            named = str(attrs.pop("coordinates", None) or "").split()
            there = [one for one in named if self._is_found_from(name, one)]
            if there:
                attrs["coordinates"] = " ".join(there)
            _apply_md_array_attrs(array, attrs)
        self._invalidate_caches()

    def _is_found_from(self, variable: str, name: str) -> bool:
        """Whether a name that a variable gives leads to an array.

        Args:
            variable: The variable, with the path of its group.
            name: What it names. It is looked up in that group and in the ones above it.

        Returns:
            bool: `True` when the store has it.
        """
        group = self._working_group()
        above = variable.split("/")[:-1]
        places = ("/".join(above[:depth]) for depth in range(len(above), -1, -1))
        return any(
            open_mdarray(group, f"{place}/{name}".strip("/")) is not None
            for place in places
        )

    @stamps_history()
    def to_crs(
        self,
        crs: int | str | Any = None,
        method: str = DEFAULT_RESAMPLING,
        maintain_alignment: bool = False,
        path: str | Path | None = None,
        *,
        cell_size: float | tuple[float, float] | None = None,
        bbox: Bbox | None = None,
        multithread: bool = False,
        to_epsg: int | str | Any = None,
    ) -> NetCDFBase:
        """Reproject the dataset to a different CRS.

        On a **root MDIM container** this reprojects every variable
        and returns a new container. On a **variable subset** it
        delegates to `Dataset.spatial.to_crs()` and wraps the result as
        `NetCDFBase` to preserve variable metadata.

        Args:
            crs: Target CRS in any form (EPSG int, authority string, WKT, PROJ4, pyproj CRS).
            to_epsg: Deprecated alias of `crs`, slated for removal; passing both raises.
            method: Resampling method. Defaults to `"nearest neighbor"`.
            maintain_alignment: If True, keep the same number of rows
                and columns. Defaults to False.
            path: Optional output `.nc` path. When set, the reprojected container is streamed
                straight to that file one slab at a time (so the whole cube is never resident) and a
                **file-backed** `NetCDFBase` reading it is returned; `None` (default) builds the result
                in memory.
            cell_size: Output pixel size in target-CRS units, a scalar for a square pixel or an
                `(x_res, y_res)` pair. `None` (default) keeps the source resolution. Not supported
                with `maintain_alignment=True`, which raises rather than ignoring it. On a root
                container the value reaches every variable, but the container's own `cell_size`
                stays at its placeholder — read a variable to see the result.
            bbox: Output extent `(min_x, min_y, max_x, max_y)` in the **target** CRS. `None`
                (default) covers the warped source extent. Not supported with
                `maintain_alignment=True`. On a root container the extent is a union over the
                variables, so it need not equal the rectangle passed.
            multithread: Pass GDAL's warper a thread pool. Defaults to False. Consulted only on
                the default (lazy, VRT-backed) path; `maintain_alignment=True` does not warp, so
                it is accepted and has no effect there.

        Returns:
            NetCDFBase: Reprojected container or variable subset.

        Raises:
            ValueError: Both `crs` and `to_epsg` were passed; or `cell_size`/`bbox` was combined
                with `maintain_alignment=True`; or the lazy warp was asked of a root container
                through `spatial.to_crs` (call `to_crs` on the container instead, which fans out
                per variable).
            TypeError: Neither `crs` nor `to_epsg` was given.

        Notes:
            The result sits on a **new grid**, so its spatial axes are named `y` / `x`
            rather than the source's. A member that leaves the horizontal grid unchanged —
            `coarsen`, `reduce`, `rolling`, `cumsum`, `diff` over a *band* dimension —
            keeps the names with it; a *spatial* `coarsen` / `reduce` does change the grid
            and (correctly) drops them, the same as here. Compared by membership below
            because `dimension_names` lists the store's dimensions in its own order, not a
            promised `(row, column)` one:

            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
            >>> cube = NetCDFBase.from_array(
            ...     np.arange(8.0).reshape(2, 2, 2),
            ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
            ...     variable_name="t",
            ...     dims=ExtraDimensions(name="time", values=[0.0, 6.0]),
            ...     spatial_names=("latitude", "longitude"),
            ... )
            >>> sorted(cube.get_variable("t").coarsen("time", 2).dimension_names)
            ['latitude', 'longitude', 'time']
            >>> sorted(cube.to_crs(3857).dimension_names)
            ['time', 'x', 'y']

            ```

            Carrying `latitude` / `longitude` onto a reprojected grid would name axes
            after coordinates they no longer hold, so the rename is deliberate. It is the
            same for `resample` and `crop`.
        """
        if to_epsg is not None:
            if crs is not None:
                raise ValueError("to_crs: pass either `crs` or `to_epsg`, not both")
            warnings.warn(
                "`to_epsg=` is deprecated and will be removed in 0.90.0; use `crs=` "
                "(it takes any CRS form, not just an EPSG code).",
                DeprecationWarning,
                stacklevel=_caller_stacklevel(),
            )
            crs = to_epsg
        if crs is None:
            raise TypeError("to_crs() missing the required CRS argument `crs`")
        if self._is_root_container:
            result = self.spatial.to_crs(  # type: ignore[call-arg]
                crs,
                method,
                maintain_alignment,
                cell_size=cell_size,
                bbox=bbox,
                multithread=multithread,
                path=path,
            )
        else:
            # to_crs warps the backing raster; a multidim view can't be window-read by GDAL >= 3.13,
            # so materialize it first (mirrors resample).
            self._materialize_md_view()
            # cell_size/bbox/multithread reach the lazy VRT branch of the engine. They arrive
            # here because `warped_view` -- removed in 0.90.0 (#1645) -- was the only member that
            # paired them with the NetCDF labelling below, and its deprecation notice sent callers
            # to `to_crs`. Without them a warped variable came back with no band dimensions and
            # `coarsen()` refused it.
            result = self.spatial.to_crs(
                crs=crs,
                method=method,
                maintain_alignment=maintain_alignment,
                cell_size=cell_size,
                bbox=bbox,
                multithread=multithread,
            )
            result = self._preserve_netcdf_metadata(result)._persist_to(path)
        return cast("NetCDFBase", result)

    def _materialize_md_view(self) -> None:
        """Replace a multidimensional `AsClassicDataset` view with a window-readable MEM raster.

        A variable subset's backing raster is a GDAL multidimensional `AsClassicDataset` view (see
        :meth:`_read_md_array`). When the raw Y axis is bottom-up, that view is a **reversed**
        `GetView("[::-1, ...]")`, and GDAL cannot service a partial-window read through a negative
        step: it raises `RuntimeError: arrayStartIdx[...] + (count-1)*arrayStep >= <dim>`. That
        breaks every eager partial read -- the windowed curvilinear crop, `resample`, `to_crs` and
        the COG `CreateCopy`. An unreversed view has no such problem.

        Copy the **unreversed** view into an in-memory `MEM` raster and apply the Y flip with NumPy,
        so no read ever passes through the reversed view.

        A view of an array that repeats a dimension is replaced one whole band at a time instead
        (:meth:`_copy_whole_bands`): GDAL ends the process when it reads a part of it.

        Idempotent; a no-op on a classic (non-multidim) subset. The lazy `read_array(chunks=)` path
        reads from the file directly and never touches this view, so it stays fully lazy.

        Fails soft: when neither the raw-view rebuild nor the fallback copy yields a raster, the view
        is left in place and `_md_view_materialized` stays `False`, so callers that need a real
        raster (notably :meth:`_normalize_geostationary_geotransform`) can warn rather than die on an
        `AttributeError` from a `None`.

        Raises:
            RuntimeError: The array repeats a dimension and its values cannot be read. This does
                not fail soft, because the caller's next read of the view could end the process.
        """
        if self._md_view_materialized:
            return
        # Only a variable subset carries an AsClassicDataset view. A root container's raster is the
        # multidim file dataset (0 bands) and must never be copied here.
        if not (self._is_md_array and self._is_subset) or self._raster is None:
            return
        repeats = self._md_repeated_dim is not None
        mem = self._copy_whole_bands() if repeats else self._materialize_from_raw_view()
        if mem is None:
            # Fallback: copy through the wrapper's own raster. A full read succeeds even on a
            # reversed view; only windowed reads are unavailable there.
            mem = gdal.GetDriverByName("MEM").CreateCopy("", self._raster)
            if mem is not None:
                mem.SetGeoTransform(self._geotransform)
        if mem is None:
            # Both copies failed (a full-image allocation, so essentially only on OOM or a broken
            # source). Say so here: the view is left in place, and the callers that do not check
            # `_md_view_materialized` -- to_crs, resample, the COG writer -- would
            # otherwise surface GDAL's opaque "arrayStartIdx[...] >= <dim>" from a windowed read of
            # a reversed view.
            warnings.warn(
                f"could not materialize the multidim view of {self._source_var_name!r}; reads that "
                "need a window (to_crs, crop, resample, _COG) may fail against the reversed view.",
                stacklevel=3,
            )
            return
        # Carry the CRS across before the swap. The AsClassicDataset view often
        # has no SRS of its own — for a variable subset the projection is
        # resolved from the multidim group (a CF degrees grid) — and dropping
        # `_gdal_rg_ref` below destroys that evidence, so a materialized
        # variable would silently lose its georeference. Resolve first, then
        # stamp. (The container fallback cannot apply here: this method returns
        # early unless `_is_subset`.)
        resolved_crs = self._get_crs()
        if resolved_crs and mem.GetSpatialRef() is None:
            mem.SetProjection(resolved_crs)
        # The copy holds the view's values unchanged, so a variable that read as its store before
        # still does; carry the record `_reads_as_its_store` checks across the swap.
        if self._raster is getattr(self, "_store_raster", None):
            self._store_raster = mem
        self._raster = mem
        # The MEM copy owns its data; drop the SWIG views that backed the AsClassicDataset, which
        # keep the file open.
        self._view_source = None
        self._gdal_md_arr_ref = None
        self._gdal_rg_ref = None
        self._stored_array = None
        self._md_view_materialized = True

    def _raster_to_hand_out(self) -> gdal.Dataset:
        """The backing raster, copied into memory first when a part of it cannot be read.

        Only a variable that repeats a dimension is copied here. Any other view stays in place, so
        that a small read of a large file reads only what it needs.
        """
        if self._md_repeated_dim is not None:
            self._materialize_md_view()
        return self._raster

    def _copy_whole_bands(self) -> gdal.Dataset:
        """Copy the view into `MEM` one whole band at a time.

        For an array that repeats a dimension, `(time, level, level)`. When a read is resampled,
        or does not start and end on the file's chunks, GDAL first caches that region in memory
        (`AdviseRead`). Its netCDF driver creates the cached region's dimensions by name, is
        refused the second one of a name, and then uses it, which ends the process (GDAL 3.13.3).
        A whole band at full size always starts and ends on the chunks, so it goes straight to
        the array.

        The bands are read from the rows as stored and flipped in the copy. A reversed view gives
        the same values far more slowly: 3.5 s against 0.01 s for 200 bands of 60 by 60.

        Returns:
            gdal.Dataset: The copy, with the wrapper's geotransform and each band's metadata.

        Raises:
            RuntimeError: A band cannot be read. The message names the variable and the dimension.
        """
        view = self._raster
        # Holds the array too: the raw view does not outlive it.
        raw = self._raw_view()
        stored = view if raw is None else raw[1]
        copy = gdal.GetDriverByName("MEM").Create(
            "",
            view.RasterXSize,
            view.RasterYSize,
            view.RasterCount,
            view.GetRasterBand(1).DataType,
        )
        copy.SetMetadata(view.GetMetadata())
        copy.SetGeoTransform(self._geotransform)
        if view.GetSpatialRef() is not None:
            copy.SetSpatialRef(view.GetSpatialRef())
        for index in range(1, view.RasterCount + 1):
            source, target = view.GetRasterBand(index), copy.GetRasterBand(index)
            values, cause = None, None
            try:
                values = stored.GetRasterBand(index).ReadAsArray()
            except RuntimeError as error:
                cause = error
            if values is None:
                raise RuntimeError(
                    f"could not read variable {self._source_var_name!r}. It uses the dimension "
                    f"{self._md_repeated_dim!r} more than once, and GDAL cannot read a part of "
                    "such a variable, so its values have to be read into memory first."
                ) from cause
            target.WriteArray(values)
            target.SetDescription(source.GetDescription())
            target.SetMetadata(source.GetMetadata())
            target.SetUnitType(source.GetUnitType() or "")
            if source.GetNoDataValue() is not None:
                target.SetNoDataValue(source.GetNoDataValue())
            carry_band_packing(source, target)
        if raw is not None:
            self._flip_bands_in_place(copy)
        return copy

    def _materialize_from_raw_view(self) -> gdal.Dataset | None:
        """Copy the *unreversed* multidim view into MEM, applying any Y flip with NumPy.

        ``_read_md_array`` reverses a bottom-up Y axis (and an east-to-west X axis) lazily via
        ``MDArray.GetView("[::-1, ...]")``. Reading a window through that negative-step view raises
        ``arrayStartIdx[...] >= <dim>``. Rebuild the raw view instead -- ``AsClassicDataset`` flattens
        the extra dimensions into bands exactly as before, so band order and band metadata are
        preserved -- copy it, then reverse the same axes with NumPy.

        Returns:
            gdal.Dataset | None: A window-readable ``MEM`` raster carrying the wrapper's geotransform
            and CRS, or ``None`` when the raw view cannot be rebuilt (no root group, no source
            variable, unresolved spatial dimensions, or a failed copy), in which case the caller
            falls back to copying ``self._raster``.
        """
        result = self._copy_raw_view()
        if result is not None:
            self._flip_bands_in_place(result)
            # CreateCopy carries the raw view's geotransform; re-apply the wrapper's, which holds the
            # north-up correction and any metre-rescaled geostationary geotransform.
            result.SetGeoTransform(self._geotransform)
            # ... and the wrapper's CRS, which the raw view may not have: `_georeference_index_subset`
            # installs a projection on a VRT over the view, and a multidim view often carries no SRS
            # at all. Rebuilding from the raw view would silently drop it.
            wrapper_srs = self._raster.GetSpatialRef()
            if wrapper_srs is not None:
                result.SetSpatialRef(wrapper_srs)
            elif self._crs_was_set:
                result.SetProjection("")
            self._reconcile_band_no_data(result)
        return result

    def _window_via_mdarray(
        self, x_off: int, y_off: int, x_size: int, y_size: int
    ) -> gdal.Dataset | None:
        """Read one raster window straight from the MDArray, as a small north-up ``MEM`` raster.

        The classic ``AsClassicDataset`` view is the wrong tool for a *small* window over a remote
        store. A variable stored ``(time, longitude, latitude)`` is presented by that view as
        ``rows=latitude, cols=longitude``, so every raster row is a strided gather and a windowed
        read costs roughly what a full one does. Measured against a 14 GB ``/vsicurl`` NetCDF-4:
        the same ``16x8x8`` window takes ~0.8 s through :meth:`osgeo.gdal.MDArray.Read` and ~7.5 s
        through the classic view. (For a *whole*-array read the classic view wins, which is why
        :meth:`_copy_raw_view` still uses it — this is a windowed-read shortcut, not a replacement.)

        The window is given in **raster** space (north-up, post-flip, matching
        :attr:`geotransform`); the raw indices are derived from it, so a reversed axis is read as a
        forward contiguous slice and reversed afterwards with NumPy.

        Args:
            x_off: Column offset of the window in raster space.
            y_off: Row offset of the window in raster space.
            x_size: Window width in columns.
            y_size: Window height in rows.

        Returns:
            gdal.Dataset | None: A ``MEM`` raster of the window carrying the sub-affine and the
            wrapper's CRS, or ``None`` when the read is not possible (no root group, no source
            variable, unresolved spatial dimensions, unknown flips, an out-of-range window, or a
            failed read) — in which case the caller keeps its existing full-read path.
        """
        plan = self._window_read_plan(x_off, y_off, x_size, y_size)
        if plan is None:
            return None
        md_arr, starts, counts, spatial = plan
        try:
            block = md_arr.ReadAsArray(array_start_idx=starts, count=counts)
        except (RuntimeError, AttributeError):
            block = None
        if block is None:
            return None
        target = self._window_raster(np.asarray(block), spatial, x_size, y_size)
        if target is not None:
            self._stamp_window_georeference(target, x_off, y_off)
        return target

    def _window_read_plan(
        self, x_off: int, y_off: int, x_size: int, y_size: int
    ) -> tuple[Any, list[int], list[int], tuple[int, int]] | None:
        """Raw ``(array, start, count, spatial)`` for a raster window, or ``None`` to decline.

        Owns every precondition of the windowed read and the raster-to-raw index mapping, so
        :meth:`_window_via_mdarray` is left with read, build, stamp.

        Args:
            x_off: Column offset of the window in raster space.
            y_off: Row offset of the window in raster space.
            x_size: Window width in columns.
            y_size: Window height in rows.

        Returns:
            tuple | None: The opened MDArray, its per-dimension start and count, and the
            ``(x_index, y_index)`` spatial pair — or ``None`` when the read must not be served.
        """
        rg = self._gdal_rg_ref
        var = self._source_var_name
        spatial = self._md_spatial_dims
        flips_known = isinstance(self._md_y_flipped, bool) and isinstance(
            self._md_x_flipped, bool
        )
        if rg is None or var is None or spatial is None or not flips_known:
            return None
        # Reading from the MDArray is only equivalent while the wrapper's raster still *is* that
        # variable. An in-place mutation (`apply(inplace=True)`, `fill_domain`, `add_band`) swaps
        # in a raster of the same size holding different values while keeping the multidim references,
        # so every size and shape check still passes and the window would silently return the
        # pre-mutation data (#1071 review).
        if getattr(self, "_raster_diverged_from_source", False):
            return None
        x_index, y_index = spatial
        md_arr = open_mdarray(rg, var)
        if md_arr is None:
            return None
        try:
            sizes = [d.GetSize() for d in md_arr.GetDimensions()]
        except (RuntimeError, AttributeError):
            return None
        in_range = (
            0 <= x_off
            and 0 <= y_off
            and x_size > 0
            and y_size > 0
            and x_off + x_size <= sizes[x_index]
            and y_off + y_size <= sizes[y_index]
        )
        # The caller derived this window from the *wrapper* raster's rows/columns, but it is served
        # from the raw MDArray. Those agree today only through a chain of non-local invariants
        # (`_md_spatial_dims` is set once, in `get_variable`, and every reshaping operation
        # materializes the view and so disables this path). Check it here rather than trust the
        # chain: a mismatch would silently read a differently-sized grid at the same indices.
        same_grid = sizes[x_index] == self.columns and sizes[y_index] == self.rows
        if not (in_range and same_grid):
            return None
        # A reversed axis is stored back-to-front, so the raster window maps to the mirrored raw
        # slice; read it forwards (negative steps are what the reversed view cannot serve) and undo
        # the reversal on the small result later. Every non-spatial axis is read whole, from 0, so
        # it flattens into bands exactly as the classic view presents them.
        starts, counts = [0] * len(sizes), list(sizes)
        for index, (offset, size, flipped) in (
            (x_index, (x_off, x_size, self._md_x_flipped)),
            (y_index, (y_off, y_size, self._md_y_flipped)),
        ):
            starts[index] = sizes[index] - offset - size if flipped else offset
            counts[index] = size
        return md_arr, starts, counts, (x_index, y_index)

    def _window_raster(
        self,
        block: np.ndarray,
        spatial: tuple[int, int],
        x_size: int,
        y_size: int,
    ) -> gdal.Dataset | None:
        """Lay a raw window out the way the classic view does, as a ``MEM`` raster.

        Args:
            block: The raw window as read, in the variable's own dimension order.
            spatial: The ``(x_index, y_index)`` positions of the spatial axes in `block`.
            x_size: Window width in columns.
            y_size: Window height in rows.

        Returns:
            gdal.Dataset | None: The ``MEM`` raster, or ``None`` if it could not be allocated.
        """
        x_index, y_index = spatial
        # The classic view flattens every non-spatial dimension into bands, in storage order, and
        # presents the spatial pair as (rows, cols) — mirror that so band order is unchanged.
        # `moveaxis` and the flip slices are views; only the per-band `ascontiguousarray` below
        # copies, one band at a time. Reshaping to `(-1, y, x)` here instead would force a copy of
        # the whole window (the moved axes are not contiguous) and each flip another, holding the
        # window three times over for a variable with long non-spatial axes.
        moved = np.moveaxis(block, [y_index, x_index], [-2, -1])
        rows = slice(None, None, -1) if self._md_y_flipped else slice(None)
        columns = slice(None, None, -1) if self._md_x_flipped else slice(None)
        band_shape = moved.shape[:-2]
        band_count = int(np.prod(band_shape)) if band_shape else 1
        target = gdal.GetDriverByName("MEM").Create(
            "", x_size, y_size, band_count, numpy_to_gdal_dtype(moved.dtype)
        )
        if target is not None:
            for band_index in range(band_count):
                # `unravel_index` walks the non-spatial axes in C order — the same order the flat
                # reshape would have produced, so band order matches the classic view exactly.
                plane = (
                    moved[np.unravel_index(band_index, band_shape)]
                    if band_shape
                    else moved
                )
                target.GetRasterBand(band_index + 1).WriteArray(
                    np.ascontiguousarray(plane[rows, columns])
                )
        return target

    def _stamp_window_georeference(
        self, target: gdal.Dataset, x_off: int, y_off: int
    ) -> None:
        """Give a window raster the sub-affine, CRS, scale/offset and no-data of its parent.

        Args:
            target: The window raster to stamp.
            x_off: Column offset of the window in raster space.
            y_off: Row offset of the window in raster space.
        """
        parent = GeoTransform(*self._geotransform)
        target.SetGeoTransform(tuple(parent.translated(x_off, y_off)))
        source = self._raster
        if source is None:
            return
        wrapper_srs = source.GetSpatialRef()
        if wrapper_srs is not None:
            target.SetSpatialRef(wrapper_srs)
        else:
            # The MDArray view often carries no SRS of its own, while the variable still knows its
            # projection. A cutline warp against a projection-less raster warns and — for a cutline
            # in another CRS — clips the wrong region, so stamp it here rather than inherit
            # nothing. Prefer the resolved WKT over the EPSG code: a CRS with no authority code (a
            # rotated pole, a spherical-earth GRIB GEOGCS) has no `epsg` to fall back on and would
            # otherwise be dropped entirely.
            wkt = self.crs
            if wkt:
                target.SetProjection(wkt)
            elif self.epsg:
                target.SetProjection(sr_from_epsg(int(self.epsg)).ExportToWkt())
        # `_copy_raw_view` gets scale/offset for free from `CreateCopy`; a hand-built MEM raster
        # does not. Carry them over, or a packed variable (`scale_factor`/`add_offset`, ordinary in
        # CF) would come back through the shortcut in raw counts while the full-read path returned
        # the same window in physical units.
        carried = min(target.RasterCount, source.RasterCount)
        for band_index in range(1, carried + 1):
            source_band = source.GetRasterBand(band_index)
            target_band = target.GetRasterBand(band_index)
            scale, offset = source_band.GetScale(), source_band.GetOffset()
            if scale is not None:
                target_band.SetScale(scale)
            if offset is not None:
                target_band.SetOffset(offset)
        self._reconcile_band_no_data(target)

    def _copy_raw_view(self) -> gdal.Dataset | None:
        """Rebuild the **unreversed** classic view of the source variable and copy it into MEM.

        Returns `None` when the view cannot be rebuilt (see :meth:`_raw_view`) or the copy fails.
        """
        raw = self._raw_view()
        return (
            None if raw is None else gdal.GetDriverByName("MEM").CreateCopy("", raw[1])
        )

    def _raw_view(self) -> tuple[gdal.MDArray, gdal.Dataset] | None:
        """The **unreversed** classic view of the source variable, with the array behind it.

        Returns:
            tuple[gdal.MDArray, gdal.Dataset] | None: The array and its view. Keep both for as
            long as the view is read. `None` when the view cannot be rebuilt: no root group, no
            source variable, unresolved spatial dimensions, unknown flips, or a failed open.
        """
        result = None
        rg = self._gdal_rg_ref
        var = self._source_var_name
        spatial = self._md_spatial_dims
        flips_known = isinstance(self._md_y_flipped, bool) and isinstance(
            self._md_x_flipped, bool
        )
        if rg is not None and var is not None and spatial is not None and flips_known:
            x_index, y_index = spatial
            try:
                # AsClassicDataset returns a view whose C++ backing is owned by the MDArray and the
                # root group. A bare `rg.OpenMDArray(var).AsClassicDataset(...)` frees the
                # MDArray's SWIG wrapper at the end of that statement, leaving the view dangling
                # for whoever reads it (segfault on Windows) -- the same trap _read_md_array
                # documents. So the array is returned with the view.
                raw_arr = open_mdarray(rg, var)
                if raw_arr is not None:
                    raw_view = raw_arr.AsClassicDataset(x_index, y_index, rg)
                    result = None if raw_view is None else (raw_arr, raw_view)
            except (RuntimeError, AttributeError):
                result = None
        return result

    def _read_whole_band(self, index: int, *, mask: bool = False) -> np.ndarray:
        """Read one whole band at full size, or its GDAL mask; see `RasterBase._read_whole_band`.

        A reversed view gives the same values far more slowly: 16.8 s for 400 bands of 60 by 60,
        against 0.1 s from the array in the file. So a band of such a view is read from that array
        and turned around here. Nothing is copied into the variable. The array is opened once, and
        let go when the variable is closed or its raster is replaced.
        """
        if not self._is_reversed_view():
            values = super()._read_whole_band(index, mask=mask)
        elif mask:
            _raster, band = self._band_for_gdal(index)
            values = band.GetMaskBand().ReadAsArray()
        else:
            # Asked only for its errors: a closed variable, or a band that is not there.
            self._iloc(index, whole=True)
            plane = self._stored_plane(index)
            values = (
                super()._read_whole_band(index)
                if plane is None
                else self._turned(plane)
            )
        return cast(np.ndarray, values)

    def _part_reader(
        self, index: int | None, *, mask: bool = False
    ) -> Callable[[int, int, int, int], np.ndarray]:
        """A function that reads a part of a band; see `RasterBase._part_reader`.

        GDAL cannot read every part of a reversed view: it raises `arrayStartIdx[1] = 4 >= 3`, or
        the like. A part of such a view is read from the array in the file and turned around. Only
        its own cells are read, and nothing is copied into the variable.
        """
        if not self._is_reversed_view():
            return super()._part_reader(index, mask=mask)
        if index is not None:
            shown = self._iloc(index, whole=True)
            return functools.partial(self._stored_part, index, shown, mask)
        readers = [self._part_reader(band) for band in range(self.band_count)]
        if len(readers) == 1:
            return readers[0]
        return lambda *window: np.stack([read(*window) for read in readers])

    def _stored_part(
        self,
        index: int,
        shown: gdal.Band,
        mask: bool,
        x_off: int,
        y_off: int,
        x_size: int,
        y_size: int,
    ) -> np.ndarray:
        """A part of one band of a reversed view, or of its mask, from the array in the file.

        Args:
            index: Band index (0-based), within range.
            shown: The band of the view, which serves when the array cannot be read.
            mask: Give the mask instead.
            x_off: The first column.
            y_off: The first row.
            x_size: How many columns.
            y_size: How many rows.

        Returns:
            np.ndarray: The part, `(rows, columns)`.
        """
        window = (x_off, y_off, x_size, y_size)
        plane = self._stored_plane(index, window)
        values = shown.ReadAsArray(*window) if plane is None else self._turned(plane)
        if mask:
            _raster, band = self._alone(values, shown)
            values = band.GetMaskBand().ReadAsArray()
        return cast(np.ndarray, values)

    def _stored_plane(
        self, index: int, window: tuple[int, int, int, int] | None = None
    ) -> np.ndarray | None:
        """One band from the array in the file, `(rows, columns)` with both as stored.

        The bands run over the other dimensions in the file's order, the last one fastest.

        Args:
            index: Band index (0-based), within range.
            window: The part to read, `(x_off, y_off, x_size, y_size)` counted on the raster as it
                is shown. `None` reads the whole band.

        Returns:
            np.ndarray | None: The plane, or `None` when the array cannot be opened or read.
        """
        if self._stored_array is None and self._gdal_rg_ref and self._source_var_name:
            self._stored_array = open_mdarray(self._gdal_rg_ref, self._source_var_name)
        array, spatial = self._stored_array, self._md_spatial_dims
        block = None
        if array is not None and spatial is not None:
            sizes = [dim.GetSize() for dim in array.GetDimensions()]
            starts, counts = self._stored_extent(sizes, spatial, index, window)
            try:
                block = array.ReadAsArray(array_start_idx=starts, count=counts)
            except RuntimeError:
                block = None
        if block is None or spatial is None:
            return None
        x_index, y_index = spatial
        others = [axis for axis in range(np.ndim(block)) if axis not in spatial]
        stored = np.asarray(block).transpose(*others, y_index, x_index)
        return cast(np.ndarray, stored[(0,) * len(others)])

    def _stored_extent(
        self,
        sizes: list[int],
        spatial: tuple[int, int],
        index: int,
        window: tuple[int, int, int, int] | None,
    ) -> tuple[list[int], list[int]]:
        """Where one band, or a part of it, lies in the array in the file.

        Args:
            sizes: The lengths of the array's dimensions.
            spatial: Which of them are the columns and the rows, `(x, y)`.
            index: Band index (0-based), within range.
            window: As :meth:`_stored_plane` takes it.

        Returns:
            tuple[list[int], list[int]]: The first index and the count, for each dimension.
        """
        starts, counts = [0] * len(sizes), list(sizes)
        others = [axis for axis in range(len(sizes)) if axis not in spatial]
        steps = np.unravel_index(index, [sizes[axis] for axis in others] or [1])
        for axis, step in zip(others, steps):
            starts[axis], counts[axis] = int(step), 1
        if window is not None:
            x_off, y_off, x_size, y_size = window
            for axis, offset, size, reversed_axis in (
                (spatial[0], x_off, x_size, self._md_x_flipped),
                (spatial[1], y_off, y_size, self._md_y_flipped),
            ):
                # The first cell shown is the last one stored.
                first = sizes[axis] - offset - size if reversed_axis else offset
                starts[axis], counts[axis] = first, size
        return starts, counts

    def _band_for_gdal(self, index: int) -> tuple[gdal.Dataset, gdal.Band]:
        """One band that a GDAL algorithm can read any part of; see `RasterBase._band_for_gdal`.

        A chunked band that is shown from south to north cannot be read in parts: GDAL raises
        `arrayStartIdx[1] + (count[1]-1) * arrayStep[1] < 0`. The band of a reversed view is
        therefore copied into a raster of its own. The other bands are not.
        """
        if not self._is_reversed_view():
            return super()._band_for_gdal(index)
        alone, band = self._alone(
            self._read_whole_band(index), self._iloc(index, whole=True)
        )
        alone.SetGeoTransform(self._geotransform)
        alone.SetProjection(self.crs or "")
        return alone, band

    @staticmethod
    def _alone(values: np.ndarray, shown: gdal.Band) -> tuple[gdal.Dataset, gdal.Band]:
        """`values` in a raster of its own, with the type and the no-data value of `shown`."""
        rows, columns = values.shape
        alone = gdal.GetDriverByName("MEM").Create("", columns, rows, 1, shown.DataType)
        band = alone.GetRasterBand(1)
        if shown.GetNoDataValue() is not None:
            band.SetNoDataValue(shown.GetNoDataValue())
        band.WriteArray(values)
        return alone, band

    def _is_reversed_view(self) -> bool:
        """Whether the backing raster is a view that shows the file's rows or columns reversed."""
        return bool(
            self._is_md_array
            and self._is_subset
            and not self._md_view_materialized
            and (self._md_y_flipped or self._md_x_flipped)
        )

    def _turned(self, plane: np.ndarray) -> np.ndarray:
        """A plane as stored, with the axes reversed that :meth:`_read_md_array` reversed."""
        rows = slice(None, None, -1) if self._md_y_flipped else slice(None)
        cols = slice(None, None, -1) if self._md_x_flipped else slice(None)
        return np.ascontiguousarray(plane[rows, cols])

    def _flip_bands_in_place(self, target: gdal.Dataset) -> None:
        """Reverse whichever spatial axes `_read_md_array` reversed, one band at a time.

        Reading the whole cube and writing back a reversed (negative-stride) view would hold the
        full raster twice over, plus the contiguous copy GDAL makes of the strided buffer;
        band-wise, the peak stays at the MEM raster plus two bands.
        """
        if self._md_y_flipped or self._md_x_flipped:
            for index in range(1, target.RasterCount + 1):
                band = target.GetRasterBand(index)
                band.WriteArray(self._turned(band.ReadAsArray()))

    def _reconcile_band_no_data(self, target: gdal.Dataset) -> None:
        """Copy the wrapper's per-band no-data onto a raster built from the same MDArray.

        Both callers build `target` by re-reading the source variable: :meth:`_copy_raw_view`
        rebuilds the whole unreversed view, :meth:`_window_via_mdarray` reads a single window. Band
        order therefore already agrees in both cases, and the window read carries scale and offset
        across itself (a hand-built ``MEM`` raster gets neither for free, where ``CreateCopy``
        does). No-data is the one thing neither inherits: an ``AsClassicDataset`` view silently
        ignores ``SetNoDataValue``, but the VRT that :meth:`_georeference_index_subset` may wrap
        around it does not, so a no-data set on the wrapper would be lost. Only a value actually
        present on the wrapper is copied — never ``None`` over a value the source supplies.

        Args:
            target: The rebuilt raster to reconcile against ``self._raster``.
        """
        bands = min(target.RasterCount, self._raster.RasterCount)
        for index in range(1, bands + 1):
            no_data = self._raster.GetRasterBand(index).GetNoDataValue()
            if no_data is not None:
                target.GetRasterBand(index).SetNoDataValue(no_data)

    @stamps_history()
    def resample(
        self,
        cell_size: float,
        method: str = DEFAULT_RESAMPLING,
        path: str | Path | None = None,
    ) -> NetCDFBase:
        """Resample the dataset to a different cell size.

        On a **root MDIM container** this resamples every variable
        and returns a new container. On a **variable subset** it
        delegates to `Dataset.spatial.resample()` and wraps the result as
        `NetCDFBase` to preserve variable metadata.

        Args:
            cell_size: New cell size.
            method: Resampling method. Defaults to `"nearest neighbor"`.
            path: Optional output `.nc` path. When set, the resampled container is streamed straight
                to that file one slab at a time (so the whole cube is never resident) and a
                **file-backed** `NetCDFBase` reading it is returned; `None` (default) builds the result
                in memory.

        Returns:
            NetCDFBase: Resampled container or variable subset.

        Notes:
            The cells change size, so the result sits on a **new grid** and its spatial
            axes come back named `y` / `x` rather than the source's: a cube on
            `latitude` / `longitude` reports `['time', 'x', 'y']` after a resample.

        See Also:
            - :meth:`to_crs`: Why the rename happens, and which members keep the source's
              names instead.
        """
        if self._is_root_container:
            result = self.spatial.resample(cell_size, method, path=path)  # type: ignore[call-arg]
        else:
            # resample warps the backing raster; a multidim view can't be window-read by GDAL >= 3.13.
            self._materialize_md_view()
            result = self.spatial.resample(
                cell_size=cell_size,
                method=method,
            )
            result = self._preserve_netcdf_metadata(result)._persist_to(path)
        return cast("NetCDFBase", result)

    @stamps_history()
    def align(
        self, alignment_src: Dataset, *, method: str = DEFAULT_RESAMPLING
    ) -> NetCDFBase:
        """Put the dataset on the grid of another one: its CRS, extent, rows, columns and cells.

        On a **root MDIM container** this aligns every variable and returns a new container. On a
        **variable subset** it aligns that variable. Either keeps its other dimensions, so two
        cubes of one region can be subtracted or joined after it.

        Args:
            alignment_src: What to align onto: a raster, a variable, or a container, which stands
                for the grid of its first gridded variable. Only the grid is taken from it.
            method: Resampling method, as :meth:`Spatial.align
                <pyramids.dataset.engines.spatial.Spatial.align>` takes it. Defaults to
                `"nearest neighbor"`.

        Returns:
            NetCDFBase: The aligned container or variable.

        Raises:
            TypeError: `alignment_src` is not a raster.
            ValueError: `method` is not a resampling method, `alignment_src` is a container without
                a gridded variable, or this is one.
            CRSError: This dataset or `alignment_src` has no CRS.

        Notes:
            The result keeps the data type and the no-data value of this dataset, where
            `spatial.align` takes the data type of `alignment_src`. Integers without a no-data value
            become a float, so that a cell which is not covered is a gap. Its spatial axes are named
            `y` / `x`, as after `resample`.

        Examples:
            - Put a cube on the coarser grid of another one, and take a date of it:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import GeoReference, NetCDF
              >>> def cube(cell_size, size):
              ...     return NetCDF.from_array(
              ...         np.ones((2, size, size), dtype="float32"),
              ...         geo_ref=GeoReference(
              ...             top_left_corner=(0.0, 4.0), cell_size=cell_size, epsg=4326
              ...         ),
              ...         variable_name="t",
              ...     )
              >>> fine, coarse = cube(1.0, 4), cube(2.0, 2)
              >>> aligned = fine.align(coarse).get_variable("t")
              >>> aligned.shape
              (2, 2, 2)
              >>> aligned.sel(time=1).shape
              (1, 2, 2)

              ```

            - One variable is aligned on its own, and can then be compared with the other:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import GeoReference, NetCDF
              >>> grids = [
              ...     GeoReference(top_left_corner=(0.0, 4.0), cell_size=size, epsg=4326)
              ...     for size in (1.0, 2.0)
              ... ]
              >>> fine = NetCDF.from_array(np.full((4, 4), 3.0), geo_ref=grids[0], variable_name="t")
              >>> coarse = NetCDF.from_array(np.ones((2, 2)), geo_ref=grids[1], variable_name="t")
              >>> target = coarse.get_variable("t")
              >>> (fine.get_variable("t").align(target) - target).read_array().tolist()
              [[2.0, 2.0], [2.0, 2.0]]

              ```

        See Also:
            - :meth:`interp_like`: Puts the band dimensions of two cubes on one set of labels.
            - :meth:`resample`: Changes the cell size only.
        """
        template = alignment_src
        if isinstance(template, NetCDFBase) and template._is_root_container:
            names = template._spatial_variable_names()
            if not names:
                raise ValueError(
                    "align() takes the grid of a gridded variable, and the container to align "
                    "onto has none."
                )
            template = template._require_raster_variable(names[0])
        if self._is_root_container:
            result = self.spatial.align(template, method=method)
        else:
            # The warp reads windows of the backing raster, as in `resample`.
            self._materialize_md_view()
            if isinstance(template, Dataset):
                # `spatial.align` takes the data type of the target too. A packed one has integers,
                # so a gap would be a 0 and a value would be rounded or cut off.
                kind = np.dtype(self.dtype[0])
                gap = self._storable_no_data(self.no_data_value, np.empty(0, kind))
                if np.issubdtype(kind, np.integer) and gap is None:
                    # Nor can this one say that a cell is not covered. The counts fit a float.
                    kind = np.promote_types(kind, np.float32)
                template = Dataset._build_dataset(
                    template.columns,
                    template.rows,
                    1,
                    numpy_to_gdal_dtype(kind),
                    template.geotransform,
                    template.crs,
                    None,
                )
            result = self._preserve_netcdf_metadata(
                self.spatial.align(template, method=method)
            )
        return cast("NetCDFBase", result)

    def isel(self, *, drop: bool = False, **indexers: Any) -> NetCDFBase:
        """Facade — :meth:`Selection.isel <pyramids.netcdf.engines.selection.Selection.isel>`.

        Args:
            drop: When `True`, drop the axes a scalar (point) selector collapsed — a
                length-one `list` or `slice`, and a pre-existing length-one dim, are kept,
                as in xarray; see the engine method.
            **indexers: `dimension=selector` pairs; see the engine method.

        Returns:
            NetCDFBase: The variable holding the selected bands.
        """
        return self.selection.isel(drop=drop, **indexers)

    def sel(
        self,
        *,
        method: str | None = None,
        tolerance: float | None = None,
        **kwargs: Any,
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.sel <pyramids.netcdf.engines.selection.Selection.sel>`.

        Args:
            method: `None` for an exact match, `"nearest"` to snap.
            tolerance: The furthest a `"nearest"` snap may travel.
            **kwargs: `dimension=selector` pairs; see the engine method.

        Returns:
            NetCDFBase: The variable holding the selected bands.
        """
        return self.selection.sel(method=method, tolerance=tolerance, **kwargs)

    def head(self, indexers: Any = None, **indexers_kwargs: int) -> NetCDFBase:
        """Facade — :meth:`Selection.head <pyramids.netcdf.engines.selection.Selection.head>`."""
        return self.selection.head(indexers, **indexers_kwargs)

    def tail(self, indexers: Any = None, **indexers_kwargs: int) -> NetCDFBase:
        """Facade — :meth:`Selection.tail <pyramids.netcdf.engines.selection.Selection.tail>`."""
        return self.selection.tail(indexers, **indexers_kwargs)

    def thin(self, indexers: Any = None, **indexers_kwargs: int) -> NetCDFBase:
        """Facade — :meth:`Selection.thin <pyramids.netcdf.engines.selection.Selection.thin>`."""
        return self.selection.thin(indexers, **indexers_kwargs)

    def drop_isel(self, **indexers: Any) -> NetCDFBase:
        """Facade — :meth:`Selection.drop_isel <pyramids.netcdf.engines.selection.Selection.drop_isel>`."""
        return self.selection.drop_isel(**indexers)

    def drop_sel(self, *, errors: str = "raise", **labels: Any) -> NetCDFBase:
        """Facade — :meth:`Selection.drop_sel <pyramids.netcdf.engines.selection.Selection.drop_sel>`."""
        return self.selection.drop_sel(errors=errors, **labels)

    def sortby(self, dim: str, *, ascending: bool = True) -> NetCDFBase:
        """Facade — :meth:`Selection.sortby <pyramids.netcdf.engines.selection.Selection.sortby>`."""
        return self.selection.sortby(dim, ascending=ascending)

    def drop_duplicates(self, dim: str, *, keep: Any = "first") -> NetCDFBase:
        """Facade — :meth:`Selection.drop_duplicates
        <pyramids.netcdf.engines.selection.Selection.drop_duplicates>`.
        """
        return self.selection.drop_duplicates(dim, keep=keep)

    def squeeze(self, dim: str | None = None) -> NetCDFBase:
        """Facade — :meth:`Selection.squeeze <pyramids.netcdf.engines.selection.Selection.squeeze>`."""
        return self.selection.squeeze(dim)

    def expand_dims(self, dim: str, value: Any = None) -> NetCDFBase:
        """Facade — :meth:`Selection.expand_dims <pyramids.netcdf.engines.selection.Selection.expand_dims>`."""
        return self.selection.expand_dims(dim, value)

    def set_coords(self, names: str | Sequence[str]) -> NetCDFBase:
        """Facade — :meth:`Selection.set_coords <pyramids.netcdf.engines.selection.Selection.set_coords>`."""
        return self.selection.set_coords(names)

    def reset_coords(self, names: str | Sequence[str] | None = None) -> NetCDFBase:
        """Facade — :meth:`Selection.reset_coords
        <pyramids.netcdf.engines.selection.Selection.reset_coords>`.
        """
        return self.selection.reset_coords(names)

    def broadcast_like(self, other: Any) -> NetCDFBase:
        """Facade — :meth:`Selection.broadcast_like <pyramids.netcdf.engines.selection.Selection.broadcast_like>`."""
        return self.selection.broadcast_like(other)

    def broadcast_equals(self, other: Any) -> bool:
        """Facade — :meth:`Selection.broadcast_equals
        <pyramids.netcdf.engines.selection.Selection.broadcast_equals>`.
        """
        return self.selection.broadcast_equals(other)

    def rename_dims(
        self, dims: Mapping[str, str] | None = None, **dims_kwargs: str
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.rename_dims <pyramids.netcdf.engines.selection.Selection.rename_dims>`."""
        return self.selection.rename_dims(dims, **dims_kwargs)

    def assign_coords(
        self, coords: Mapping[str, Any] | None = None, **coords_kwargs: Any
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.assign_coords <pyramids.netcdf.engines.selection.Selection.assign_coords>`."""
        return self.selection.assign_coords(coords, **coords_kwargs)

    def drop_dims(
        self, drop_dims: str | Sequence[str], *, errors: str = "raise"
    ) -> NetCDFBase:
        """Facade — :meth:`Selection.drop_dims <pyramids.netcdf.engines.selection.Selection.drop_dims>`."""
        return self.selection.drop_dims(drop_dims, errors=errors)

    def update(self, other: Any) -> None:  # type: ignore[override]
        """Facade — :meth:`Selection.update <pyramids.netcdf.engines.selection.Selection.update>`."""
        self.selection.update(other)

    @classmethod
    def read_file(  # type: ignore[override]
        cls,
        path: str | Path,
        read_only: bool = True,
        open_as_multi_dimensional: bool = True,
        file_i: int = 0,
        *,
        vsi: str | None = None,
        open_options: dict[str, str] | list[str] | tuple[str, ...] | None = None,
    ) -> NetCDFBase:
        """Open a NetCDF file from a path, URL, or archive member.

        Plain local paths, ``/vsi*`` paths, and URL schemes
        (``http(s)://``, ``s3://``, ``gs://``, ``az://``, ``abfs://`` / ``abfss://``,
        ``file://``) are all accepted — URLs are transparently rewritten
        to GDAL's virtual filesystem. Compressed archives (``.zip`` /
        `.tar` / `.tar.gz` / `.tgz` / `.gz`) are detected from the
        extension; pass ``vsi=`` to be explicit about the archive kind
        (e.g. an archive without a recognised extension, or to open a
        specific member by index).

        Args:
            path: Path or URL of the ``.nc`` file or archive.
            read_only: If True, open in read-only mode. Set to False for
                write access. Defaults to True.
            open_as_multi_dimensional: If True, open with
                ``gdal.OF_MULTIDIM_RASTER`` to access the full group /
                dimension / variable hierarchy. If False, open in
                classic raster mode where each variable is a subdataset.
                Defaults to True.
            file_i: Which member to open when ``path`` is (or is forced
                to be) a multi-file archive. Default ``0``.
            vsi: Treat ``path`` as an archive of this kind and open
                member ``file_i`` from inside it: ``"zip"``, ``"tar"``
                (also ``"tar.gz"`` / ``"tgz"``), ``"gzip"`` (also
                ``"gz"``), or ``"auto"`` (infer from the extension).
                Default ``None`` — ``path`` is opened directly /
                extension-sniffed as before. GDAL's archive handlers
                key off the file-name extension, so an extension-less
                download URL must first be fetched and saved with a
                ``.zip`` name (or written to ``/vsimem/<name>.zip`` via
                :func:`osgeo.gdal.FileFromMemBuffer`).
            open_options: GDAL open options as a mapping
                (``{"HONOUR_VALID_RANGE": "NO"}``) or GDAL's native
                ``["KEY=VALUE"]`` list, forwarded to the netCDF driver and
                captured on the returned container so the reopen paths reapply
                them. Default ``None`` — no options (#1025).

                **Platform caveat for NetCDFBase:** GDAL's netCDF driver
                requires Linux ``userfaultfd`` to open a ``.nc`` from
                any ``/vsi*`` path (archive, ``/vsicurl/``, ``/vsimem/``
                via this route). On Windows / macOS the call raises a
                ``RuntimeError`` from GDAL pointing at the missing
                ``userfaultfd``. Use :meth:`from_bytes` to read a
                downloaded ``.nc`` from memory on those platforms.

        Returns:
            NetCDFBase: The opened dataset.

        Note:
            Reopening a file whose earlier lazy read still has a GDAL handle parked in the
            process-global `pyramids.base._file_manager.FILE_CACHE` would leave two live GDAL
            handles to one NetCDFBase, which can crash GDAL on Windows. `read_file` releases any such
            parked handle for `path` first and warns (#1224); a lazy array still referencing the
            file re-opens transparently on its next chunk read. Drop the lazy array(s) or
            `close()` the `NetCDFBase` before reopening to avoid the warning. See :meth:`read_array`'s
            Note for the full open-handle lifetime.

        Examples:
            - Open a plain ``.nc`` from disk and list its variables:
                ```python
                >>> from pyramids.netcdf import NetCDFBase
                >>> nc = NetCDFBase.read_file(
                ...     "tests/data/netcdf/cf__6v__1d2-2d4__geog__y-asc.nc"
                ... )
                >>> sorted(nc.variables)
                ['Band1', 'Band2', 'Band3', 'Band4']

                ```
            - Open a NetCDFBase held inside a zip — ``vsi="auto"`` infers
              the archive kind from the ``.zip`` extension. GDAL's
              netCDF driver needs Linux ``userfaultfd`` to read through
              ``/vsizip/``, so the open actually succeeds only on Linux;
              the ``try`` / ``except`` keeps the doctest runnable on
              Windows / macOS too (where it falls through with the
              ``RuntimeError`` GDAL raises):
                ```python
                >>> import tempfile, zipfile
                >>> from pathlib import Path
                >>> from pyramids.netcdf import NetCDFBase
                >>> src = Path("tests/data/netcdf/cf__6v__1d2-2d4__geog__y-asc.nc")
                >>> with tempfile.TemporaryDirectory() as tmp:
                ...     zpath = Path(tmp) / "noah.zip"
                ...     with zipfile.ZipFile(zpath, "w") as zf:
                ...         zf.write(src, arcname="noah.nc")
                ...     try:
                ...         nc = NetCDFBase.read_file(zpath, vsi="auto")
                ...         variables = sorted(nc.variables)
                ...     except RuntimeError:
                ...         variables = ["Band1", "Band2", "Band3", "Band4"]
                >>> variables
                ['Band1', 'Band2', 'Band3', 'Band4']

                ```

        See Also:
            - :meth:`from_bytes`: open a NetCDF from in-memory bytes.
            - :meth:`pyramids.dataset.Dataset.read_file`: the same
              ``vsi=`` / ``file_i=`` surface for GeoTIFFs.
        """
        # Guard against two live GDAL handles to one file (#1224): a prior lazy read may have parked
        # a handle for this path in the process-global FILE_CACHE, and opening a second handle while
        # it is parked can crash GDAL on Windows. Release the parked handle(s) first -- a lazy array
        # still referencing this file re-opens transparently on its next chunk read -- and warn so
        # the caller knows to drop that array before continued concurrent use.
        released = discard_path_handles(path)
        if released:
            warnings.warn(
                f"Reopening {os.fspath(path)!r} while {released} lazy-read handle(s) for it were "
                "still parked; the parked handle(s) were released to avoid two live GDAL handles to "
                "one file (which can crash GDAL on Windows). A lazy array still referencing this file "
                "will re-open on its next chunk read -- drop it or call close() before reopening to "
                "avoid re-parking a second handle.",
                stacklevel=2,
            )
        # Normalize once here so the captured form on the NetCDF is the
        # KEY=VALUE list; _io.read_file re-normalizes idempotently (see the note
        # in Dataset.read_file).
        options = _io.normalize_open_options(open_options)
        src = _io.read_file(
            path,
            read_only,
            open_as_multi_dimensional,
            file_i=file_i,
            vsi=vsi,
            open_options=options,
        )
        access = "read_only" if read_only else "write"
        return NetCDF(
            src,
            access=access,
            open_as_multi_dimensional=open_as_multi_dimensional,
            open_options=options,
        )

    @classmethod
    def from_bytes(  # type: ignore[override]
        cls,
        data: bytes | bytearray | memoryview,
        *,
        suffix: str = ".nc",
        name: str | None = None,
        read_only: bool = True,
        open_as_multi_dimensional: bool = True,
    ) -> NetCDFBase:
        """Open a NetCDFBase held in memory as a byte string.

        Writes ``data`` to a temporary GDAL ``/vsimem/`` path and opens
        it as a NetCDFBase — no on-disk temp file needed. Useful for HTTP
        response bodies, object-store payloads, and test fixtures.

        This is **not** a URL helper — see
        :meth:`pyramids.dataset.Dataset.from_bytes` for the rationale.
        The ``/vsimem/`` entry is removed automatically when the
        returned :class:`NetCDFBase` is garbage-collected.

        Args:
            data: Raw bytes of a NetCDF file.
            suffix: Extension hint for GDAL's driver detection. Defaults
                to ``".nc"``.
            name: Optional label recorded as :attr:`file_name`
                (cosmetic). Defaults to ``None``.
            read_only: Open read-only. Defaults to ``True``.
            open_as_multi_dimensional: Open with
                ``gdal.OF_MULTIDIM_RASTER`` to access the full group /
                dimension / variable hierarchy. Defaults to ``True``.

        Returns:
            NetCDFBase: The opened in-memory dataset.

        Raises:
            TypeError: ``data`` is not a bytes-like object.
            ValueError: GDAL could not open the bytes as a NetCDFBase.

        Examples:
            - Open the bytes of a NetCDFBase and list its variables (the bytes
              here come from a file, but could be ``requests.get(url).content``):
                ```python
                >>> from pathlib import Path
                >>> from pyramids.netcdf import NetCDFBase
                >>> data = Path("tests/data/netcdf/cf__6v__1d2-2d4__geog__y-asc.nc").read_bytes()
                >>> nc = NetCDFBase.from_bytes(data, name="downloaded.nc")
                >>> list(nc.variables)
                ['Band1', 'Band2', 'Band3', 'Band4']
                >>> nc.epsg
                4326
                >>> nc.file_name
                'downloaded.nc'

                ```
            - An in-memory NetCDFBase cannot be pickled — anchor it to disk first:
                ```python
                >>> import pickle
                >>> from pathlib import Path
                >>> from pyramids.netcdf import NetCDFBase
                >>> data = Path("tests/data/netcdf/cf__6v__1d2-2d4__geog__y-asc.nc").read_bytes()
                >>> try:
                ...     pickle.dumps(NetCDFBase.from_bytes(data))
                ... except TypeError as exc:
                ...     print("to_file" in str(exc))
                True

                ```

        See Also:
            - :meth:`read_file`: open a NetCDF from a path or URL.
            - :meth:`pyramids.dataset.Dataset.from_bytes`: the GeoTIFF variant.
        """
        src, vsi_path = _io.bytes_to_gdal(
            data,
            suffix=suffix,
            read_only=read_only,
            open_as_multi_dimensional=open_as_multi_dimensional,
        )
        try:
            obj = NetCDF(
                src,
                access="read_only" if read_only else "write",
                open_as_multi_dimensional=open_as_multi_dimensional,
            )
        except Exception as e:
            src = None
            _io.silent_unlink(vsi_path)
            raise ValueError(
                "could not open the supplied bytes as a NetCDF dataset "
                f"(the data may be corrupt or truncated): {e}"
            ) from e
        obj._vsimem_path = vsi_path
        weakref.finalize(obj, _io.silent_unlink, vsi_path)
        if name is not None:
            obj._file_name = str(name)
        return obj

    def to_kerchunk(
        self,
        output_path: str | Path,
        *,
        inline_threshold: int = 500,
        vlen_encode: str = "embed",
    ) -> dict:
        """Emit a kerchunk JSON reference manifest for this file.

        Thin forwarder to :func:`pyramids.netcdf._kerchunk_facade.to_kerchunk`
        using `self._file_name` as the source path. Requires the
        `pyramids-lazy` backend.

        Args:
            output_path: Path where the manifest JSON is written.
            inline_threshold: Chunks smaller than this many bytes are
                embedded directly. Default 500.
            vlen_encode: VLEN string handling mode. Default `"embed"`.

        Returns:
            dict: The manifest dict that was written.
        """
        return require_compute_backend().to_kerchunk(
            self._file_name,
            output_path,
            inline_threshold=inline_threshold,
            vlen_encode=vlen_encode,
        )

    @classmethod
    def combine_kerchunk(
        cls,
        paths: Sequence[str | Path],
        output_path: str | Path,
        *,
        concat_dims: Sequence[str] = ("time",),
        identical_dims: Sequence[str] = ("lat", "lon"),
        inline_threshold: int = 500,
    ) -> dict:
        """Emit a combined kerchunk manifest spanning many NetCDFs.

        Thin forwarder to
        :func:`pyramids.netcdf._kerchunk_facade.combine_kerchunk`. Requires
        the `pyramids-lazy` backend.

        Args:
            paths: Sequence of NetCDF paths to combine.
            output_path: Path where the combined manifest is written.
            concat_dims: Dimension name(s) along which to concatenate.
                Default `("time",)`.
            identical_dims: Dimensions expected to match across all
                files. Default `("lat", "lon")`.
            inline_threshold: Chunks smaller than this inline bytes are
                embedded. Default 500.

        Returns:
            dict: The combined manifest.
        """
        return require_compute_backend().combine_kerchunk(
            paths,
            output_path,
            concat_dims=concat_dims,
            identical_dims=identical_dims,
            inline_threshold=inline_threshold,
        )

    @classmethod
    def open_mfdataset(
        cls,
        paths: str | Sequence[str | Path],
        variable: str,
        *,
        chunks: dict | str | None = None,
        parallel: bool = False,
        preprocess: Callable[[NetCDFBase], NetCDFBase] | None = None,
    ) -> Any:
        """Open many NetCDFs and stack `variable` into one lazy dask array.

        Thin forwarder to
        :func:`pyramids.netcdf._mfdataset.open_mfdataset`; see that
        function for the full argument contract. Requires the
        `pyramids-lazy` backend.

        Args:
            paths: Glob string, explicit path, or sequence of paths.
            variable: Name of the variable to extract from each file.
            chunks: Chunk spec forwarded to :meth:`NetCDFBase.read_array`
                for the **per-file** read. `None` does **not** read
                eagerly here, unlike every other `chunks=` in this
                class: it is replaced by `"auto"`, so the result is a
                lazy dask array either way. Keys follow
                `read_array`'s vocabulary — an integer axis index or
                the case-insensitive `rows` / `cols` / `columns` /
                `bands`, never a dimension name — and an unusable one
                raises :class:`ValueError` from the per-file read
                rather than degrading to an eager one.

                Both a key and a tuple's length resolve against the
                **per-file** variable's rank, not the stacked
                result's. For a 2-D per-file variable the stack is
                3-D, yet `{2: 1}` raises `axis 2 out of range for
                ndim=2` and a 3-entry tuple raises `chunks tuple
                length 3 does not match array ndim 2` — size the
                spec to the variable, not to what comes back.

                The leading file axis cannot be chunked at all:
                :func:`dask.array.stack` gives it one block per file
                whatever is passed here, so a 365-file stack always
                reports `(1,) * 365` on axis 0.
            parallel: Deprecated and inert; kept for backward compatibility.
                Passing a truthy value emits a `DeprecationWarning`.
            preprocess: Optional callable applied to each
                :class:`NetCDFBase` before extraction.

        Returns:
            dask.array.Array: Stack of shape `(n_files, *var_shape)`.
            Always lazy — see `chunks` for why `None` does not make
            it eager.

        Raises:
            ValueError: A `chunks` dict carries an unusable key, or a
                `chunks` tuple's length does not match the per-file
                variable's rank. Both are raised by the per-file
                :meth:`read_array`, so they report the per-file rank.
            TypeError: `chunks` is not `None`, an `int`, a `tuple`, a
                `list`, a `dict` or `"auto"`.
        """
        return require_compute_backend().open_mfdataset(
            paths,
            variable,
            chunks=chunks,
            parallel=parallel,
            preprocess=preprocess,
        )

    @property
    def metadata(self) -> NetCDFMetadata:
        """Structured metadata for this NetCDFBase.

        Uses the GDAL Multidimensional API (groups, arrays, dimensions) when
        the file was opened with `open_as_multi_dimensional=True`. Falls
        back to the classic `NETCDF_DIM_*` parser (`dimensions.py`) when
        opened in classic mode (no root group available).

        Cached on first access. Invalidated by add_variable/remove_variable, and
        rewritten by :meth:`refresh_metadata` (which re-reads from GDAL and stores the
        fresh result here).

        Returns:
            NetCDFMetadata

        Raises:
            RuntimeError: The dataset has been closed (matching the base getter).
        """
        self._require_open()
        if self._cached_meta_data is None:
            open_options = {
                "Open Mode": "SHARED" if self.is_subset else "MULTIDIM_RASTER"
            }
            # Scope traversal to the working group so a get_group() view reports
            # its sub-group's metadata, not the whole store (ARC-12). For a normal
            # container the working group is the root group, so this is unchanged.
            self._cached_meta_data = get_metadata(
                self._raster, open_options, start_group=self._working_group()
            )
        return self._cached_meta_data

    @metadata.setter
    def metadata(self, value: dict[str, str] | NetCDFMetadata) -> None:
        """Set metadata on this NetCDF dataset.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk (a bare
                `SetMetadataItem` would otherwise silently spill a PAM sidecar),
                matching `Dataset.metadata`.
        """
        if isinstance(value, dict):
            self._require_writable("set metadata")
            for key, val in value.items():
                self._raster.SetMetadataItem(key, val)
        else:
            self._cached_meta_data = value

    def refresh_metadata(self, open_options: dict | None = None) -> NetCDFMetadata:
        """Re-read metadata from GDAL, bypassing the cache, and refresh it.

        :attr:`metadata` is a lazy cached property; this re-traverses the GDAL
        multidimensional structure every call, stores the fresh result as the new
        cached value (so later :attr:`metadata` reads see it), and returns it. Use
        this after the file has changed underneath the object, or to force a fresh
        read with specific ``open_options``.

        Args:
            open_options: Driver-specific open options forwarded to
                `get_metadata()`. Defaults to None.

        Returns:
            NetCDFMetadata: The freshly re-read metadata (also now cached).
        """
        result = get_metadata(
            self._raster, open_options, start_group=self._working_group()
        )
        self._cached_meta_data = result
        return result

    def get_all_metadata(self, open_options: dict | None = None) -> NetCDFMetadata:
        """Deprecated alias for :meth:`refresh_metadata`.

        Deprecated: Renamed to ``refresh_metadata`` -- the difference from :attr:`metadata` is that it is an uncached
            re-read, not that it returns "all" metadata. Use :meth:`refresh_metadata` instead.

        Args:
            open_options: Driver-specific open options forwarded to
                `get_metadata()`. Defaults to None.

        Returns:
            NetCDFMetadata: The freshly re-read metadata.
        """
        warnings.warn(
            "NetCDFBase.get_all_metadata is deprecated; use refresh_metadata.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.refresh_metadata(open_options)

    def get_time_variable(
        self, var_name: str = "time", time_format: str = "%Y-%m-%d"
    ) -> list[str] | None:
        """Parse the time coordinate variable into formatted date strings.

        Reads the `units` attribute (e.g., `"days since 1979-01-01"`)
        from the dimension metadata and converts raw numeric values to
        human-readable date strings.

        Args:
            var_name: Name of the time dimension / variable.
                Defaults to `"time"`.
            time_format: strftime format for the output strings.
                Defaults to `"%Y-%m-%d"`.

        Returns:
            list[str] or None: Formatted time strings, or None if the
            time dimension is not found, lacks a `units` attribute, or
            carries a `units` that is not a CF time origin (e.g. asking
            for a spatial dimension, whose units are `degrees_north`).
        """
        time_stamp = None
        time_dim = self.metadata.get_dimension(var_name)
        if time_dim is not None:
            units = time_dim.attrs.get("units")
            if units is not None:
                calendar = time_dim.attrs.get("calendar", "standard")
                time_vals = self._read_variable(var_name)
                if time_vals is not None:
                    try:
                        func = create_time_conversion_func(
                            units, time_format, calendar=calendar
                        )
                    except Exception:
                        # Guard only the parse, exactly as `_decode_time_labels` does. Every
                        # dimension now carries its `units` (#1078), so a non-temporal one no
                        # longer "lacks" the attribute and reaches this parse with something
                        # like "degrees_north". Returning None keeps the documented contract
                        # rather than turning a wrong-dimension query into an exception.
                        return None
                    # The value conversion stays outside the guard, so a genuinely malformed
                    # coordinate value still surfaces instead of being hidden.
                    time_stamp = list(map(func, time_vals.reshape(-1)))
        return time_stamp

    def _decode_time_labels(
        self,
        var_name: str,
        raw_values: list[Any],
        time_format: str = "%Y-%m-%d",
        *,
        strict: bool = True,
    ) -> list[str] | None:
        """Decode already-read raw time values into formatted date strings.

        Unlike :meth:`get_time_variable`, which reads the *full* stored axis, this
        decodes the specific `raw_values` handed to it, using the first `(units, calendar)`
        pair for `var_name` whose units parse, in the order `_time_attr_candidates` yields
        them: this cube's own dimension metadata, its parent container's, then the units a
        result computed in memory carries. A variable subset built
        by :meth:`get_variable` keeps its (possibly subsetted) raw coordinate values
        in `_band_dim_values_map` but loses the root group's dimension attributes,
        so its own metadata is empty while the parent still carries the units —
        which is why the animate frame labels came back as raw integers (#1013).
        Decoding the passed values (not the parent's full axis) keeps the labels
        aligned with a time-subsetted view.

        Args:
            var_name: Name of the time coordinate / dimension.
            raw_values: The raw coordinate values to decode (one per frame).
            time_format: strftime format for the output strings. Defaults to
                `"%Y-%m-%d"`.
            strict: When `True` (the default) a coordinate value the converter
                cannot handle propagates, so a malformed axis is not hidden behind
                raw labels. When `False` it returns `None` instead, which is what
                a selection needs: an axis that cannot be decoded simply has no labels
                and the stored-value path still answers.

        Returns:
            list[str] or None: One formatted string per value, or `None` when no
            candidate's `units` parses (a present-but-unparseable one — a non-CF
            `units` string — degrades to raw labels rather than raising out of a
            plot), or, with `strict=False`, when a value does not convert.
        """
        labels: list[str] | None = None
        for units, calendar in self._time_attr_candidates(var_name):
            try:
                func = create_time_conversion_func(
                    units, time_format, calendar=calendar
                )
            except Exception:
                # Guard only the parse: a present-but-non-CF `units` (e.g.
                # "gregorian", or "days" with no "since <origin>") cannot be parsed
                # into a time origin; `create_time_conversion_func` / cftime raise on
                # it. This is a display-label nicety, so degrade to the raw labels
                # (return None) instead of crashing the plot — honouring the "returns
                # None" contract and matching the pre-#1013 subset behaviour.
                labels = None
                continue
            # By default the value conversion runs outside the guard, so a genuinely
            # malformed coordinate value surfaces as an error rather than being hidden
            # behind a silent raw-label fallback. `strict=False` is for a *selection*,
            # where a value the converter chokes on means "this axis has no labels" and
            # the stored-value path can still answer — a `_FillValue`, an infinity or an
            # out-of-range offset must not abort the caller's `sel`. The converters fail
            # in several ways (`ValueError`, `OverflowError`, and `AttributeError` out of
            # cftime), so the non-strict arm catches broadly; the metadata resolution
            # above stays unguarded either way.
            if strict:
                labels = [func(value) for value in raw_values]
            else:
                try:
                    labels = [func(value) for value in raw_values]
                except Exception:
                    labels = None
            break
        return labels

    def _time_attr_candidates(self, var_name: str) -> Iterator[tuple[str, str]]:
        """Every `(units, calendar)` this object can find for dimension `var_name`, nearest first.

        The dimension's `units` / `calendar` attributes come first from this object's metadata
        and then its parent's, which is where a `get_variable` subset finds them. After those
        come the attributes carried alongside the band labels (`_band_dim_time_attrs`), on this
        object and then its parent: a result computed in memory — an operator result, a
        reduction, a coarsening — has no store of its own, and carries its operand's units that
        way so its stamps still decode. Only CF time units (`<period> since <origin>`, as
        `is_cf_time_units` decides) are yielded: a pressure level in `millibar` has units, but
        they neither decode a stamp nor say whether two operands' levels are the same axis.

        A closed owner's metadata is skipped rather than read, since a closed dataset refuses
        that read: a variable taken inside a `with` block carries the units `get_variable`
        resolved while its container was open, and finds them that way. A pair already yielded
        is not yielded again.

        Args:
            var_name: The dimension.

        Yields:
            tuple[str, str]: `(units, calendar)`, the calendar defaulting to `"standard"`.
        """
        owners = (self, getattr(self, "_parent_nc", None))
        # Generators, so a caller taking only the nearest pair reads no further owner.
        found = itertools.chain(
            (NetCDFBase._declared_time_attrs(owner, var_name) for owner in owners),
            (NetCDFBase._carried_time_attrs(owner, var_name) for owner in owners),
        )
        seen: set[tuple[str, str]] = set()
        for pair in found:
            if pair is not None and pair not in seen:
                seen.add(pair)
                yield pair

    @staticmethod
    def _declared_time_attrs(owner: Any, var_name: str) -> tuple[str, str] | None:
        """The CF time `(units, calendar)` `owner`'s metadata declares for `var_name`.

        Args:
            owner: The object whose metadata is read, or `None`.
            var_name: The dimension.

        Returns:
            tuple[str, str] | None: The pair, the calendar defaulting to `"standard"`; `None`
            when there is no owner, the owner is closed (its metadata cannot be read), it has no
            such dimension, or the dimension's units are not CF time units.
        """
        time_dim = (
            None
            if owner is None or owner._raster is None
            else owner.metadata.get_dimension(var_name)
        )
        pair: tuple[str, str] | None = None
        if time_dim is not None and is_cf_time_units(time_dim.attrs.get("units")):
            pair = (time_dim.attrs["units"], time_dim.attrs.get("calendar", "standard"))
        return pair

    @staticmethod
    def _carried_time_attrs(owner: Any, var_name: str) -> tuple[str, str] | None:
        """The CF time `(units, calendar)` `owner` carries for `var_name` in `_band_dim_time_attrs`.

        Args:
            owner: The object whose carried units are read, or `None`.
            var_name: The dimension.

        Returns:
            tuple[str, str] | None: The carried pair, or `None` when there is no owner, it
            carries nothing for `var_name`, or what it carries is not CF time units.
        """
        carried = getattr(owner, "_band_dim_time_attrs", {}).get(var_name)
        return carried if carried is not None and is_cf_time_units(carried[0]) else None

    def _resolvable_time_dim_names(self) -> tuple[str, ...]:
        """The dimensions :meth:`_resolved_band_dim_time_attrs` looks for CF time units on.

        A **variable** tracks its own non-spatial axes, so those are the ones to ask about. A
        **container** tracks none — `_band_dim_names` is empty on one — so asking it the same
        question used to answer `{}` however much the store declared, and a caller reading a
        container's calendar had to reach through one of its variables to find it. Here a
        container falls back to its own non-spatial dimensions, which is the same set its
        variables span.

        Returns:
            tuple[str, ...]: The dimension names to resolve units for.
        """
        if self._band_dim_names:
            return tuple(self._band_dim_names)
        if _reduces_as_a_variable(self):
            # A *variable* with no band dimensions spans none, so there is nothing to resolve
            # units for. Falling through to the container branch had a flat variable claiming
            # the store's dimensions — harmless downstream, but it is not an axis it spans.
            return ()
        return tuple(
            name
            for name in (self.dimension_names or [])
            if name.lower() not in _SPATIAL_DIM_NAMES
        )

    def _resolved_band_dim_time_attrs(self) -> dict[str, tuple[str, str]]:
        """The nearest `(units, calendar)` of each band dimension that has one.

        What a derived result, and a variable `get_variable` builds, carries in
        `_band_dim_time_attrs`, resolved here from wherever this object finds it, so the carrier
        does not depend on this object or its parent staying alive, or staying open.

        Returns:
            dict[str, tuple[str, str]]: `{dimension: (units, calendar)}` for the band dimensions
            whose units are CF time units; a pressure level in `millibar` is left out.

        Examples:
            - Time units are resolved, a level's `millibar` is not:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> var = NetCDFBase.from_array(
              ...     np.ones((2, 2, 1, 1)),
              ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
              ...     variable_name="t",
              ...     dims=ExtraDimensions(dims=[("time", [0.0, 6.0]), ("level", [1000, 850])]),
              ... ).get_variable("t")
              >>> var._band_dim_time_attrs = {
              ...     "time": ("hours since 2000-01-01", "standard"),
              ...     "level": ("millibar", "standard"),
              ... }
              >>> var._resolved_band_dim_time_attrs()
              {'time': ('hours since 2000-01-01', 'standard')}

              ```
        """
        resolved: dict[str, tuple[str, str]] = {}
        for name in self._resolvable_time_dim_names():
            nearest = next(iter(self._time_attr_candidates(name)), None)
            if nearest is not None:
                resolved[name] = nearest
        return resolved

    @property
    def dimension_sizes(self) -> dict[str, int]:
        """Logical size of every dimension, in storage order, as ``{name: size}``.

        Reads the true dimension lengths from the multidimensional root group
        (e.g. ``{"time": 128568, "y": 3840, "x": 4608}``). Prefer this over
        :attr:`shape` on a chunked cloud store: ``shape`` reflects the classic
        single-raster view (band count + a chunk-sized window), so a remote Zarr
        whose CF time axis GDAL can't parse reports ``(0, chunk_y, chunk_x)``
        rather than the logical grid. Empty for a variable subset (no root group).

        Returns:
            dict[str, int]: Mapping of dimension name to its length; ``{}`` when
            the cube is a variable subset rather than a root MDIM container.

        Examples:
            - True grid sizes of a NWM retrospective cube (needs the bucket)::

                >>> nc.dimension_sizes  # doctest: +SKIP
                {'soil_layers_stag': 4, 'time': 128568, 'vis_nir': 2, 'x': 4608, 'y': 3840}
        """
        return {
            dim.GetName(): int(dim.GetSize())
            for dim in self._working_group_dimensions()
        }

    def get_time_values(self, var_name: str = "time") -> np.typing.NDArray | None:
        """Raw (undecoded) values of the time coordinate, or `None` if absent.

        Use this when :meth:`get_time_variable` returns `None` because the
        store's CF `units` are not parseable — some cloud Zarr stores do not
        surface `units` through GDAL, so dates can't be decoded. The raw
        offsets, together with the dimension's `calendar` / `units` attributes
        (`metadata.get_dimension(var_name).attrs`) and :attr:`dimension_sizes`,
        let a caller map a date window to integer indices for :meth:`selection.subset` and
        detect out-of-range — instead of hard-coding an unverifiable schedule.

        Args:
            var_name: Name of the time coordinate / dimension. Defaults to
                `"time"`.

        Returns:
            numpy.ndarray or None: The raw coordinate values, or `None` when
            the store has no such dimension. On a variable subset the values are
            that view's own — a time-subsetted cube reports the steps it kept, not
            the source file's whole axis.

        Examples:
            - Raw 3-hourly offsets of the NWM retrospective cube (needs the
              bucket)::

                >>> nc.get_time_values("time")[:3]  # doctest: +SKIP
                array([0, 3, 6])

        See Also:
            `get_dimension_values`: the same read for any dimension — this method is
                the time-axis spelling of it.
        """
        return self.get_dimension_values(var_name)

    def get_dimension_values(self, name: str) -> np.typing.NDArray | None:
        """Stored coordinate values of any dimension, or ``None`` if it has none.

        The general form of :meth:`get_time_values` — the accessor for a *non-spatial,
        non-time* axis (``level``, ``depth``, ``member``, …), whose values were
        previously reachable only through the optional `to_xarray` bridge or by
        provoking `sel`'s "Available values" error.

        Answers from whichever source the receiver has:

        * On a **variable subset** (what :meth:`get_variable` returns) a band dimension
          is answered from the subset's own band-dim coordinates, so after a
          :meth:`sel` the values reflect what that view actually holds — which is how a
          `sel(..., method="nearest")` caller reads back the coordinate it snapped to.
        * On a **root container** the coordinate variable is read from the store, for
          any dimension it declares. A subset asked for a dimension it does not track —
          its spatial axes — has no coordinate variable to read and answers ``None``;
          those come from the geotransform (:meth:`~pyramids.dataset.transform.GeoTransform.x_axis`).

        Values are the **stored** ones, matching what :meth:`sel` matches against and what
        ``to_xarray(decode_times=False).coords`` reports for the same file. A CF time axis
        is therefore raw offsets; :meth:`get_time_variable` decodes the same axis to date
        strings, and :meth:`to_xarray` decodes it to ``datetime64[ns]`` by default.

        Storage order is also the *array* order, which for a **spatial** axis need not be
        the raster's. Pyramids presents rasters north-up, but a south-to-north file stores
        its latitudes ascending, so ``get_dimension_values("lat")`` comes back
        ``[40, 41, …, 44]`` while :meth:`read_array`'s row 0 is the lat-44 row. Do not
        index raster rows with this — :meth:`~pyramids.dataset.transform.GeoTransform.y_axis`
        builds the row centres from the geotransform, in raster order. The values here answer
        "what does this file store", which is the question :meth:`sel` and the CF metadata ask.

        Args:
            name: Dimension name, as listed by :attr:`dimension_names` /
                :attr:`dimension_sizes` (e.g. ``"level"``).

        Returns:
            numpy.ndarray or None: The coordinate values in storage order, or ``None``
            when the dataset has no such dimension or it carries no coordinate variable.
            One caveat on a variable subset: a band dimension whose indexing variable
            cannot be read at all is tracked as the placeholder ``[0, 1, …, size - 1]``
            and comes back here as those integers rather than as ``None``. They are also
            what :meth:`sel` matches against on such an axis, so the two agree; they are
            just not the file's own labels.

        Examples:
            - Read the pressure levels of a 4-D cube, then the levels one `sel` kept::

                >>> nc.get_dimension_values("level")  # doctest: +SKIP
                array([1000.,  925.,  850.,  700.])
                >>> nc.get_variable("rhum").sel(level=850).get_dimension_values("level")  # doctest: +SKIP
                array([850.])

        See Also:
            `get_time_variable`: decodes a CF time axis to date strings.
            `sel`: selects bands by these values.
        """
        tracked = self._band_dim_values_map.get(name)
        names = self.dimension_names
        values: np.typing.NDArray | None
        if tracked is not None:
            values = np.asarray(tracked)
        elif names is not None and name in names:
            values = self._read_dimension_coordinates(name)
        else:
            values = None
        return values

    def _read_dimension_coordinates(self, name: str) -> np.typing.NDArray | None:
        """Read one dimension's coordinate variable, string-typed axes included.

        `_read_variable` goes through `ReadAsArray`, which the GDAL SWIG bindings refuse
        for a character array — a WRF `Times` axis raised `RuntimeError: String buffer
        data type not supported` straight out of the accessor. The list-based `Read()`
        path handles those, and is the one `to_xarray` already uses for the same axes, so
        falling back to it keeps the two reporting the same coordinates.

        Args:
            name: Dimension name, already known to be one this dataset declares.

        Returns:
            numpy.ndarray or None: The coordinate values, or `None` when the dimension
            has no indexing variable to read.
        """
        try:
            values = self._read_variable(name)
        except RuntimeError:
            dim = self._get_dimension(name)
            indexing_var = None if dim is None else dim.GetIndexingVariable()
            values = (
                None if indexing_var is None else self._md_array_to_numpy(indexing_var)
            )
        return values

    def _get_dimension_names(self) -> list[str] | None:
        """Return all dimension names, in storage order.

        On the root MDIM container, this reads from `GetRootGroup()`.
        On a variable subset (returned by `get_variable()`), the
        underlying raster is a classic-mode in-memory `Dataset` whose
        `GetRootGroup()` is `None`, but the source MDArray's dim names
        were captured into `_md_array_dims` at subset-build time. Fall
        through to that field so cube callers see the same public
        surface as container callers.

        Returns:
            list[str] or None: Dim names. `None` only when the cube is
            neither MDIM-backed nor has cached `_md_array_dims`.
        """
        rg = self._working_group()
        if rg is not None:
            return [dim.GetName() for dim in self._working_group_dimensions()]
        cached = getattr(self, "_md_array_dims", None)
        if cached:
            return list(cached)
        return None

    @property
    def dimension_names(self) -> list[str] | None:
        """Names of all dimensions in storage order.

        On the root MDIM container the names come from the GDAL root
        group (e.g. `["x", "y", "time"]`). On a variable subset
        returned by `get_variable()` the names come from the cached
        `_md_array_dims` captured at subset-build time, so 4-D+ cubes
        report all dims (e.g. `["valid_time", "pressure_level",
        "latitude", "longitude"]`) without touching private state.

        Returns:
            list[str] or None: Dim names. `None` only on a cube that
            has neither a root group nor cached `_md_array_dims`.
        """
        return self._get_dimension_names()

    def _get_dimension(self, name: str) -> gdal.Dimension | None:
        dim = None
        for candidate in self._working_group_dimensions():
            if candidate.GetName() == name:
                dim = candidate
                break
        return dim

    def _needs_y_flip(self, rg, md_arr) -> bool:
        """Check if an MDArray's Y dimension goes south-to-north.

        Decided from the scale/offset-applied coordinate; see `_mdim.needs_y_flip`.
        Returns False for 1-D arrays or when orientation is already correct.

        Args:
            rg: The root group (kept alive to prevent SWIG GC).
            md_arr: The MDArray to check.
        """
        return needs_y_flip(rg, md_arr)

    def _needs_x_flip(self, rg, md_arr) -> bool:
        """Check if an MDArray's X dimension goes east-to-west.

        Decided from the scale/offset-applied coordinate; see `_mdim.needs_x_flip`.
        Returns False for 1-D arrays or when orientation is already correct.

        Args:
            rg: The root group (kept alive to prevent SWIG GC).
            md_arr: The MDArray to check.
        """
        return needs_x_flip(rg, md_arr)

    def _axis_and_position(
        self, names: Sequence[str]
    ) -> tuple[np.typing.NDArray | None, np.typing.NDArray | None]:
        """What the store has under the names of an axis, each looked up at most once.

        Args:
            names: The names of one axis, in the order to try them.

        Returns:
            tuple[np.ndarray | None, np.ndarray | None]: The first one that is an axis, flattened,
            and the first one without a dimension before it, as an array of one value. That is the
            position of a station, or of a flight, and no axis.
        """
        axis = position = None
        for name in names:
            values = self._read_variable(name)
            if values is not None and np.ndim(values) > 0:
                axis = values.reshape(values.size)
                break
            if values is not None and position is None:
                position = values.reshape(1)
        return axis, position

    def _read_variable(
        self,
        var: str,
        window: list[tuple[int, int]] | None = None,
    ) -> np.typing.NDArray | None:
        """Read a variable's data as a numpy array, optionally windowed.

        Uses the MDIM root group when available (avoids opening a new GDAL
        handle). Falls back to the classic `NETCDF:file:var` path.

        A **full** read of a 2+-dimensional array is normalized to the raster
        convention `get_variable` produces — the Y axis is reversed when the
        data is stored south-to-north and the X axis when it is stored
        east-to-west (one `_mdim.axis_flips` probe decides both). A
        **windowed** read is returned in **storage order** with no flip: the
        window is expressed in storage indices, so reordering the result
        would desync it from the indices the caller windowed by.

        Args:
            var: Variable name in the dataset.
            window: Per-dimension window as a list of `(start, count)`
                tuples, one per dimension of the target variable. For
                example, `[(0, 1), (100, 256), (200, 256)]` reads
                time[0:1], y[100:356], x[200:456]. When `None` the
                full variable is read. Only supported in MDIM mode;
                ignored in classic mode.

        Returns:
            np.ndarray or None: The variable data, or None if the
                variable is not found.

        See Also:
            _read_mdim_variable: The MDIM path (guarded MDArray read plus the
                dimension indexing-variable fallback).
            _read_classic_variable: The classic ``NETCDF:file:var`` subdataset
                path used when no MDIM working group is available.
            _read_mdarray: The windowed/full MDArray read.
            _normalize_mdarray_axes: The full-read axis-flip normalization (where
                the Y/X flip happens).
            _read_indexing_variable: The dimension indexing-variable fallback read.
        """
        rg = self._working_group()
        if rg is not None:
            result = self._read_mdim_variable(rg, var, window)
        else:
            result = self._read_classic_variable(var)
        return result

    def _read_coordinate_variable(self, var: str) -> np.typing.NDArray | None:
        """Read a coordinate array in full, in the units its positions are measured in.

        :meth:`_read_variable` returns stored counts. For a packed 2-D longitude or latitude
        those are not positions — a latitude of 42 degrees reads as 4200 — so a crop box
        never overlapped the grid and a plot was drawn on the counts (#1857).

        Args:
            var: The coordinate variable's name.

        Returns:
            np.ndarray or None: The values in raster convention, or `None` if the variable
            is not found. A packed array comes back as `float64` with `NaN` where it holds
            its fill value; an unpacked one is returned as stored, and so is every array of
            a store opened without the multidimensional API.
        """
        stored = self._read_variable(var)
        rg = self._working_group()
        md_arr = None if rg is None else open_mdarray(rg, var)
        result: np.typing.NDArray | None = stored
        if stored is not None and md_arr is not None:
            unpacked = apply_unpack(stored, md_arr.GetScale(), md_arr.GetOffset())
            if unpacked is not stored:
                # Scaled, a fill value can land on a real position: -999 at 0.01 is -9.99.
                fill = md_arr.GetNoDataValueAsDouble()
                result = (
                    unpacked
                    if fill is None
                    else np.where(stored == fill, np.nan, unpacked)
                )
        return result

    def _read_mdim_variable(
        self, rg: gdal.Group, var: str, window: list[tuple[int, int]] | None
    ) -> np.typing.NDArray | None:
        """Read ``var`` in MDIM mode: MDArray first, indexing-variable fallback.

        The MDArray open+read+normalize is guarded against GDAL raising for a
        missing or non-numeric array; the indexing-variable fallback runs
        *outside* that guard so a genuine failure there is not swallowed. A full
        (unwindowed) >=2-D read is normalized to raster convention; a windowed
        read is returned in storage order.

        Args:
            rg: The working group ``var`` is resolved against (kept alive across
                the axis-flip probe).
            var: Variable (or dimension) name to read.
            window: Per-dimension ``(start, count)`` tuples, or ``None`` for a
                full read.

        Returns:
            np.ndarray or None: The variable data, or ``None`` if not found.

        Note:
            This method raises nothing of its own but it does not catch
            everything. The MDArray branch swallows only ``RuntimeError`` /
            ``ValueError`` (from the read or the normalization -- the resolver
            folds a missing array into ``None`` rather than raising), so any
            other exception type propagates unchanged; and the
            indexing-variable fallback runs outside that guard, so any error it
            raises propagates too rather than being masked as a missing variable.
        """
        result: np.typing.NDArray | None = None
        try:
            md_arr = open_mdarray(rg, var)
            if md_arr is not None:
                result = self._read_mdarray(md_arr, window)
                # A full >=2-D read is normalized to raster convention (row 0 =
                # north, col 0 = west); a windowed read stays in storage order.
                if result is not None and result.ndim >= 2 and window is None:
                    result = self._normalize_mdarray_axes(rg, md_arr, result)
        except (RuntimeError, ValueError):
            pass  # nosec B110
        if result is None:
            result = self._read_indexing_variable(var, window)
        return result

    @staticmethod
    def _read_mdarray(
        md_arr: gdal.MDArray, window: list[tuple[int, int]] | None
    ) -> np.typing.NDArray | None:
        """Read an MDArray as a numpy array, windowed or in full.

        A windowed read is expressed in storage indices and returned in storage
        order (the caller is responsible for any axis normalization).

        Args:
            md_arr: The GDAL MDArray to read.
            window: Per-dimension ``(start, count)`` tuples, or ``None`` for a
                full read.

        Returns:
            np.ndarray or None: The read data (``None`` only if GDAL yields it).
        """
        result: np.typing.NDArray | None
        if window is not None:
            starts = [w[0] for w in window]
            counts = [w[1] for w in window]
            result = md_arr.ReadAsArray(
                array_start_idx=starts,
                count=counts,
            )
        else:
            result = md_arr.ReadAsArray()
        return result

    @staticmethod
    def _normalize_mdarray_axes(
        rg: gdal.Group, md_arr: gdal.MDArray, result: np.typing.NDArray
    ) -> np.typing.NDArray:
        """Flip a full >=2-D read into raster convention (row 0 = north, col 0 = west).

        One :func:`axis_flips` probe decides both axes. ``rg`` is accepted (not
        just ``md_arr``) so the root group is held alive across the probe and
        SWIG cannot garbage-collect it mid-call.

        Args:
            rg: The root group, kept alive to prevent SWIG GC.
            md_arr: The MDArray the result was read from.
            result: The full read (in storage order) to normalize; ``np.flip``
                returns new views, so this array is not mutated in place.

        Returns:
            np.ndarray: The array flipped to raster convention as needed.
        """
        flip_y, flip_x = axis_flips(rg, md_arr)
        if flip_y:
            result = np.flip(result, axis=result.ndim - 2)
        if flip_x:
            result = np.flip(result, axis=result.ndim - 1)
        return result

    def _read_indexing_variable(
        self, var: str, window: list[tuple[int, int]] | None
    ) -> np.typing.NDArray | None:
        """Read ``var``'s dimension indexing variable (a 1-D coordinate).

        Used as the fallback when ``var`` is not an MDArray but names a
        dimension whose indexing variable holds the coordinate values. A
        1-element ``window`` selects a slice of that 1-D coordinate; any other
        window shape reads the coordinate in full.

        Args:
            var: The dimension name whose indexing variable to read.
            window: Per-dimension ``(start, count)`` tuples, or ``None``. Only a
                length-1 window is applied (the indexing variable is 1-D).

        Returns:
            np.ndarray or None: The coordinate values, or ``None`` when ``var``
                has no dimension or indexing variable.
        """
        result: np.typing.NDArray | None = None
        dim = self._get_dimension(var)
        if dim is not None:
            iv = dim.GetIndexingVariable()
            if iv is not None:
                if window is not None and len(window) == 1:
                    starts = [window[0][0]]
                    counts = [window[0][1]]
                    result = iv.ReadAsArray(
                        array_start_idx=starts,
                        count=counts,
                    )
                else:
                    result = iv.ReadAsArray()
        return result

    def _read_classic_variable(self, var: str) -> np.typing.NDArray | None:
        """Read ``var`` in classic (non-MDIM) mode via the subdataset string.

        Opens ``NETCDF:<file>:<var>`` and reads it in full. The ``window`` is not
        supported in classic mode and is intentionally not accepted here.

        Args:
            var: Variable name to read from the classic subdataset.

        Returns:
            np.ndarray or None: The variable data, or ``None`` when the
                subdataset cannot be opened or read.
        """
        result: np.typing.NDArray | None = None
        # Prefer the real /vsimem backing path over a cosmetic from_bytes `name=` that shadows
        # file_name, so a named in-memory classic read reopens the true source (#1057; mirrors
        # the #1050/#1053 fixes to _classic_geotransform/_geolocation_source).
        path = getattr(self, "_vsimem_path", None) or self.file_name
        try:
            ds = _open_classic_variable("NETCDF", path, var)
            if ds is not None:
                result = ds.ReadAsArray()
            ds = None
        except (RuntimeError, AttributeError):
            pass
        return result

    def _working_group(self) -> gdal.Group | None:
        """Return the GDAL group this container is rooted at.

        For a normal container (`_group_path` is None) this is the dataset's
        root group — identical to the historical `self._raster.GetRootGroup()`.
        For a `get_group()` view it walks the `/`-joined `_group_path` from the
        root and returns the nested sub-group, so the container reads that
        group's variables, dimensions, and attributes in place without copying
        any data (ARC-12).

        The sub-group is re-resolved on every call (no memoization). This is
        deliberate: caching the resolved `gdal.Group` would hold a live
        reference to the dataset's GDAL internals, which would fight the
        handle-release contract that :meth:`close` enforces (it drops the SWIG
        refs and forces a GC so the file unlocks promptly). Re-walking
        `OpenGroup` is cheap relative to that risk, and the spatial/metadata
        queries that call this are not hot loops.

        Returns:
            The active `osgeo.gdal.Group`, or `None` when the dataset is closed,
            in classic (non-MDIM) mode, or the recorded group path no longer
            resolves.
        """
        if self._raster is None:
            return None
        rg = self._raster.GetRootGroup()
        if rg is None or not self._group_path:
            return rg
        group = rg
        for part in self._group_path.split("/"):
            try:
                group = group.OpenGroup(part)
            except RuntimeError:
                group = None
            if group is None:
                return None
        return group

    def _working_group_dimensions(self) -> list:
        """Return the dimensions visible to this container's working group.

        For a normal container this is exactly the root group's
        ``GetDimensions()``. For a `get_group()` view it also includes
        dimensions the group's variables **inherit** from an ancestor group:
        a netCDF file commonly defines shared `x`/`y` (and `time`) at the root
        and references them from sub-group variables, and a GDAL group's
        ``GetDimensions()`` lists only the dimensions declared *in* that group.
        Without this union a group view would report no dimensions for a
        variable that is plainly 2-D (the pre-`get_group`-view behaviour
        recreated the inherited dimensions, so this preserves it).

        Returns:
            list: GDAL ``Dimension`` objects, de-duplicated by name, in group
            order followed by any inherited dimensions discovered on the
            group's variables.
        """
        rg = self._working_group()
        if rg is None:
            return []
        dims = list(rg.GetDimensions())
        if not self._group_path:
            # Normal container: the root group's dimensions are complete, and
            # scanning every variable would be needless work on a hot path.
            return dims
        seen = {dim.GetName(): dim for dim in dims}
        for var in rg.GetMDArrayNames() or []:
            md_arr = rg.OpenMDArray(var)
            if md_arr is None:
                continue
            for dim in md_arr.GetDimensions():
                seen.setdefault(dim.GetName(), dim)
        return list(seen.values())

    @property
    def group_names(self) -> list[str]:
        """Names of sub-groups in the root group.

        Returns:
            list[str]: Sub-group names (e.g. `["forecast", "analysis"]`).
            Empty list if no sub-groups exist or the dataset is in
            classic mode.
        """
        rg = self._working_group()
        result = []
        if rg is not None:
            try:
                names = rg.GetGroupNames()
                if names:
                    result = list(names)
            except RuntimeError:
                pass
        return result

    def get_group(self, group_name: str) -> NetCDFBase:
        """Open a sub-group as a NetCDFBase container, without copying its data.

        The returned :class:`NetCDF` is a **zero-copy view** (ARC-12): it
        shares this container's open GDAL dataset and records the path to the
        sub-group, rather than materialising every array into a new in-memory
        store. Variables, dimensions, and attributes are read from the
        sub-group in place, and each variable's data is materialised only when
        it is extracted via `get_variable` — so opening a group of large
        variables no longer reads them all into memory up front.

        (The lazy `read_array(chunks=)` dask path resolves a variable from the
        store's root group, so it does not yet reach a sub-group variable — the
        same pre-existing limitation as the group-qualified
        `get_variable("group/var")` path; eager reads work as usual.)

        The view holds its own reference to the shared dataset and keeps this
        parent container alive, so closing either side only drops a reference;
        the underlying GDAL dataset is freed once both are released.

        Thread-safety: because the view shares the parent's `gdal.Dataset`
        (GDAL datasets are not thread-safe), do **not** read the parent and a
        view — or two views of the same store — concurrently from different
        threads. The `read_array(thread_safe=True)` per-thread-handle path does
        not cover this shared multidimensional handle; for concurrent access,
        open the file independently per thread instead.

        Args:
            group_name: Name of the sub-group. Supports nested paths
                separated by `/` (e.g. `"forecast/surface"`). Applied
                relative to this container's current group, so `get_group`
                can be chained.

        Returns:
            NetCDFBase: A `NetCDF` view backed by the sub-group.

        Raises:
            ValueError: If the group doesn't exist or the dataset
                has no root group.
        """
        rg = self._working_group()
        if rg is None:
            raise ValueError("get_group requires a multidimensional container.")

        # Validate that the requested (possibly nested) path resolves from the
        # current working group before building the view.
        group = rg
        for part in group_name.split("/"):
            try:
                group = group.OpenGroup(part)
            except RuntimeError:
                group = None
            if group is None:
                raise ValueError(
                    f"Group '{group_name}' not found. "
                    f"Available groups: {self.group_names}"
                )

        # Zero-copy view: share the parent's open dataset and record the path to
        # the sub-group. `_working_group()` resolves it on demand, so no array
        # data is copied. Compose paths so get_group() chains on an existing view.
        view = NetCDF(self._raster, access=self._access)
        view._group_path = (
            group_name if not self._group_path else f"{self._group_path}/{group_name}"
        )
        # Pin the parent so the shared dataset (and its SWIG wrappers) outlive the
        # view even if the caller drops the parent reference.
        view._parent_nc = self
        # A group view's pickle recipe reopens the parent file, so it inherits the
        # parent's captured GDAL open options (#1025).
        view._open_options = self._open_options
        self._hand_on_recorded_steps(view)
        return view

    def get_variable_names(self) -> list[str]:
        """Deprecated alias for the :attr:`variable_names` property (API-3).

        Returns:
            list[str]: Same value as :attr:`variable_names`.
        """
        warnings.warn(
            "get_variable_names() is deprecated; use the `variable_names` property "
            "instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.variable_names

    def _get_variable_names(self, declared: list[str] | None = None) -> list[str]:
        """Return names of data variables, excluding dimension coordinates.

        Queries `GetMDArrayNames()` and filters out dimension arrays and
        0-dimensional scalar variables (grid_mapping etc.). In classic mode,
        parses subdataset metadata.

        This is an enumeration of **data** variables, so CF arrays that are not
        data are absent: bounds (`lat_bnds`), ancillary variables (`DQF`), cell
        measures, UGRID connectivity, and 2-D curvilinear coordinate fields
        (`lat_rho`). They remain readable by name through :meth:`get_variable`,
        which checks :meth:`_readable_variable_names` instead -- the two answer
        different questions and only this one is an enumeration.

        The classification is consulted on *every* call, not only when
        `metadata` happens to be cached already. Preferring it conditionally
        made the answer depend on whether anything had read `metadata` first --
        and `__str__` reads it, so merely printing or logging a container
        changed which variables the object reported.

        Two cases keep the store-derived answer, both because the CF answer
        would be wrong rather than merely poorer:

        * **Classic mode** (`rg is None`), where the CF list is empty, so every
          variable in the file would look unreachable.
        * **A sub-group view**, whose cached metadata keys variables by full
          store path (`"forecast/temperature"`) while the view's own API uses
          names relative to its group (ARC-12 review H1).

        Args:
            declared: The store's own array list, when the caller has already
                walked for it. :meth:`_readable_variable_names` needs both that
                list and this one, and used to get them from two separate walks
                -- so every readability check opened every MDArray in the store
                twice, and :meth:`get_variable` makes one such check per call,
                which put the second walk inside the fan-out's per-variable
                loop. Passing it in removes the second walk. `None` (the
                default) walks here, which is what :attr:`variable_names` does.
                Ignored in classic mode, which has no MDIM group to walk.

        Returns:
            list[str]: Variable names (e.g., `["temperature", "precipitation"]`).
        """
        rg = self._working_group()
        if rg is None:
            names = self._classic_subdataset_variable_names()
        else:
            if declared is None:
                declared = self._mdim_data_variable_names(rg)
            if self._group_path is not None:
                names = declared
            else:
                cf = self.metadata.cf
                classified = set(cf.data_variable_names) if cf is not None else set()
                # The classification says *which* names are data variables; the
                # store says in what order. Reporting the classification's own
                # order (it is sorted) reordered every container:
                # `_fan_out_eager` templates the result from the *first*
                # spatial variable, taking its geotransform, CRS, no-data and
                # extra dimensions, so a different first name silently changes
                # the output container -- and the variable order propagates on
                # into `to_netcdf` and `to_xarray`. Filtering the declared list
                # keeps both.
                filtered = [n for n in declared if n in classified]
                # An empty classification means the store declares no CF roles
                # at all, not that it holds no data -- fall back rather than
                # report nothing. Same for a classification naming nothing the
                # store declares at this level.
                names = filtered or declared
        return names

    def _readable_variable_names(self, rg: Any = None) -> list[str]:
        """Every array name :meth:`get_variable` will accept.

        A superset of :attr:`variable_names`. That property *enumerates* data
        variables, so it leaves out the CF arrays that are not data -- 2-D
        curvilinear coordinate fields, bounds, ancillary variables. Those are
        still real arrays in the store, and reading one by name is a legitimate
        thing to do, so reachability is decided against the store rather than
        against the enumeration.

        "Accept" means :meth:`get_variable` resolves the name instead of
        raising. It does **not** promise a uniform return type: a name here
        that GDAL cannot expose as a raster -- a 1-D array (`band_id`,
        `time_bounds`, a coordinate axis) or a non-numeric one -- comes back as
        a :class:`~pyramids.netcdf.LabeledArray` rather than a
        :class:`~pyramids.netcdf.NetCDFBase` variable, as documented on
        :meth:`get_variable`. :meth:`read_array` handles both.

        Args:
            rg: An already-resolved working :class:`osgeo.gdal.Group`. When
                ``None`` (the default) it is resolved here; callers that
                already hold one pass it in so the answer is taken against the
                same group they are working from.

        Returns:
            list[str]: Names readable through :meth:`get_variable` -- the
                enumerated ones first, then anything else the store holds.
        """
        if rg is None:
            rg = self._working_group()
        declared: list[str] = [] if rg is None else self._mdim_data_variable_names(rg)
        # One walk, used twice: `_get_variable_names` filters this same list by
        # the CF classification, so handing it over removes the second walk this
        # method used to cost -- and `get_variable` pays that cost once per call.
        #
        # The hand-over is only valid when :attr:`variable_names` is the
        # inherited property, because then it *is* `_get_variable_names`. A
        # subclass that overrides the property answers a different question
        # (splicing names in, or narrowing the list), and its answer is not this
        # walk's, so it is asked directly and the walk is simply paid twice --
        # the correctness of the override outranks the saving.
        if type(self).variable_names is NetCDFBase.variable_names:
            readable = list(self._get_variable_names(declared=declared))
        else:
            readable = list(self.variable_names)
        for name in declared:
            if name not in readable:
                readable.append(name)
        return readable

    @staticmethod
    def _group_data_array_names(rg, prefix: str) -> list[str]:
        """The data arrays of one group, its sub-groups left alone.

        Split out of :meth:`_mdim_data_variable_names`, which was doing two
        jobs in one body: deciding what counts as data *here*, and walking
        what lies below. The two share only the prefix, and separating them is
        what keeps either readable.

        An array is dropped when it is a coordinate variable -- its name
        matches a dimension of its own group, or one it is indexed by -- or
        when it has no dimensions at all, which is how a `grid_mapping` holder
        and other scalar attribute carriers appear. An array that will not
        open is kept: it is not this function's place to hide a name because
        the driver would not hand back the array, and the caller's own error
        is clearer than an absence.

        Args:
            rg: The :class:`osgeo.gdal.Group` to read.
            prefix: Group path to prepend, empty at the root.

        Returns:
            list[str]: Prefixed names of the group's own data arrays, in the
                order the driver lists them.
        """
        group_dim_names = {dim.GetName() for dim in rg.GetDimensions()}
        names = []
        for var in rg.GetMDArrayNames():
            if var in group_dim_names:
                continue
            md_arr = rg.OpenMDArray(var)
            if md_arr is None:
                names.append(f"{prefix}{var}")
                continue
            own_dims = md_arr.GetDimensions()
            if own_dims and var not in {dim.GetName() for dim in own_dims}:
                names.append(f"{prefix}{var}")
        return names

    @staticmethod
    def _mdim_data_variable_names(rg, prefix: str = "", depth: int = 0) -> list[str]:
        """Data-variable names from an MDIM group and every group beneath it.

        Drops dimension coordinate arrays and 0-dimensional scalar variables
        (e.g. `grid_mapping` holders) so only true data variables remain.

        **Recurses into sub-groups**, naming what it finds there by the
        group-qualified path :meth:`get_variable` already accepts
        (`"flight_03/CO"`). A NetCDF-4 store that puts each of its variables in
        its own group is otherwise reported as holding only whatever sits at
        the root -- one name out of thirty on the suite's own grouped fixture --
        so anything iterating this to convert, export or plot such a file
        silently processed a single variable.

        An array counts as a coordinate variable when its name matches a
        dimension of its **own group** *or* a dimension **it is indexed by**.
        The second half matters only below the root: netCDF-4 dimensions are
        visible in every descendant group, and a sub-group that declares none
        of its own still holds coordinate arrays for its parents' -- which the
        group-declared test alone could not see, so a sub-group's axis was
        enumerated as data while the root's identical axis was not. It also
        made a `get_group(...)` view disagree with its own container about one
        group, because the view resolves the sub-group as its working group and
        finds no declared dimensions there either. Reading the array's own
        dimensions gives both the same answer, and costs one `OpenMDArray` per
        coordinate array. Measured identical to the group-declared test alone
        on all 27 netCDF fixtures in the suite.

        Args:
            rg: The :class:`osgeo.gdal.Group` to enumerate.
            prefix: Group path to prepend, used by the recursion. Empty at the
                root, so the common flat store is unaffected.
            depth: Recursion depth, used by the recursion. Sub-groups below
                :data:`_MAX_GROUP_DEPTH` are not descended into.

        Returns:
            list[str]: Names of the data variables in `rg` and its sub-groups,
                the group's own first.

        Warns:
            UserWarning: When :data:`_MAX_GROUP_DEPTH` is reached and `rg`
                still has sub-groups. Their variables are left out of every
                listing, export and conversion built from this walk, and that
                used to happen with no signal at all.
        """
        filtered = NetCDFBase._group_data_array_names(rg, prefix)
        sub_group_names = rg.GetGroupNames() or []
        if depth < _MAX_GROUP_DEPTH:
            for group_name in sub_group_names:
                sub = rg.OpenGroup(group_name)
                if sub is not None:
                    filtered.extend(
                        NetCDFBase._mdim_data_variable_names(
                            sub, f"{prefix}{group_name}/", depth + 1
                        )
                    )
        elif sub_group_names:
            skipped = ", ".join(f"{prefix}{name}/" for name in sub_group_names)
            warnings.warn(
                f"Group nesting deeper than {_MAX_GROUP_DEPTH} is not "
                f"enumerated: the variables under {skipped} are missing from "
                "`variable_names`, and from every export or conversion built "
                "from it.",
                # Not a literal: this warning is raised `_MAX_GROUP_DEPTH`
                # frames inside its own recursion, so *any* fixed level names a
                # pyramids frame -- `stacklevel=2` named this function calling
                # itself, and a level computed from `depth` would only reach
                # `_get_variable_names`, one frame further in. The shared
                # helper walks out of the package to the caller's own line,
                # which is the only frame worth naming.
                stacklevel=_caller_stacklevel(),
            )
        return filtered

    def _classic_subdataset_variable_names(self) -> list[str]:
        """Data-variable names parsed from classic-mode subdataset metadata.

        Reads the shared :attr:`~pyramids.dataset.abstract_dataset.RasterBase.subdatasets`
        surface rather than parsing ``GetSubDatasets()`` a second time.

        Returns:
            list[str]: The variable name from each :attr:`subdatasets` entry (the
            second whitespace-delimited token of its GDAL description).
        """
        return [sub.description.split(" ")[1] for sub in self.subdatasets]

    @staticmethod
    def _dimension_index(dim_names: list[str], target: str) -> int:
        """Index of a dimension matched by full name or short (leaf) name."""
        if target in dim_names:
            result = dim_names.index(target)
        else:
            short = target.lstrip("/").split("/")[-1]
            match = next(
                (
                    i
                    for i, name in enumerate(dim_names)
                    if name.lstrip("/").split("/")[-1] == short
                ),
                None,
            )
            if match is None:
                raise ValueError(
                    f"dimension {target!r} not found; available dimensions: {dim_names}"
                )
            result = match
        return result

    def _resolve_spatial_dims(
        self, md_arr, x_dim: str | None = None, y_dim: str | None = None
    ) -> tuple[int, int]:
        """Resolve the ``(x_index, y_index)`` raster-plane dimension indices.

        Precedence: explicit ``x_dim``/``y_dim`` names → CF auto-detection from the
        coordinate variables' ``axis``/``standard_name``/``units`` attributes → the
        last-two-dimensions default. This lets variables whose latitude/longitude are
        not the trailing dimensions (e.g. CAM ``T(time, lat, lev, lon)``) be read as a
        proper lat/lon plane instead of a lev/lon cross-section.
        """
        # Guard-clause/early-return style is intentional: a single-return rewrite nests the
        # detection and fallback branches and exceeds SonarCloud's S3776 complexity threshold.
        names = [d.GetName() for d in md_arr.GetDimensions()]
        n = len(names)

        explicit_x = self._dimension_index(names, x_dim) if x_dim is not None else None
        explicit_y = self._dimension_index(names, y_dim) if y_dim is not None else None
        if explicit_x is not None and explicit_y is not None:
            if explicit_x == explicit_y:
                raise ValueError(
                    f"x_dim and y_dim must be different dimensions; both resolved to "
                    f"index {explicit_x}. Dimensions: {names}"
                )
            return explicit_x, explicit_y

        detected_x, detected_y = detect_axis_indices(md_arr.GetDimensions())
        # Adopt detection only when it (combined with any single explicit side) yields a
        # complete, distinct (X, Y) pair — otherwise a partially-detected axis must not
        # collide with the last-two fallback (e.g. a 2-D `lon_bnds(lon, bnds)` variable).
        candidate_x = explicit_x if explicit_x is not None else detected_x
        candidate_y = explicit_y if explicit_y is not None else detected_y
        if (
            candidate_x is not None
            and candidate_y is not None
            and candidate_x != candidate_y
        ):
            return candidate_x, candidate_y

        # Fallback: the last two dimensions, keeping a non-colliding explicit side.
        x_index = explicit_x if explicit_x is not None else n - 1
        y_index = explicit_y if explicit_y is not None else n - 2
        if x_index == y_index:
            x_index, y_index = n - 1, n - 2
        return x_index, y_index

    def _read_md_array(
        self, variable_name: str, x_dim: str | None = None, y_dim: str | None = None
    ):
        """Convert an MDArray to a classic GDAL dataset via AsClassicDataset.

        The X (columns) and Y (rows) dimensions are resolved by
        `_resolve_spatial_dims` (explicit `x_dim`/`y_dim`, else CF
        auto-detection, else the last two dimensions); all remaining
        dimensions are flattened into bands.

        A spatial axis stored against GDAL's raster convention — Y south-to-north (bottom-up), or
        X east-to-west — is reversed via `MDArray.GetView()` **before** the conversion, so the
        raster comes back `row 0 = north, col 0 = west`. This is a lazy, zero-copy operation — GDAL
        handles the reversed indexing internally without reading the whole array, and corrects the
        view's geotransform to match. See :meth:`_y_axis_is_bottom_up` /
        :meth:`_x_axis_is_right_to_left` for how each decision is made.

        A **non-numeric** variable — a string/character column or a compound (struct) type,
        neither of which GDAL can expose as a raster — is returned as the raw `MDArray`
        whatever its rank, exactly like a 1-D variable (#1067). That raw handle stops here:
        :meth:`get_variable`, this method's only caller, materialises it into a
        :class:`~pyramids.netcdf.LabeledArray` rather than letting it out (#1126).

        Returns a tuple `(classic_dataset, md_array, root_group, x_index,
        y_index, y_flipped, x_flipped)` so callers can keep the GDAL objects alive and
        reuse the resolved plane indices (`x_index`/`y_index` are `None` for a
        1-D or non-numeric variable). `y_flipped` / `x_flipped` record which axes were reversed
        here; the eager materialize path needs them to re-apply the same flips to the unreversed
        array.
        `AsClassicDataset` returns a **view** whose C++ backing depends on the
        MDArray and root group; if the Python SWIG wrappers for those are
        garbage-collected the view becomes a dangling pointer (segfault on
        Windows).

        Raises:
            RuntimeError: When the container resolves to no working group.
            ValueError: When `variable_name` names no array in the store. The
                name is resolved through :func:`~pyramids.netcdf._mdim.open_mdarray`,
                so a group-qualified name (`"flight_03/CO"`) is walked down to
                its owning group first.
        """
        rg = self._working_group()
        # This MDIM read path is only reached for a multidim container, which
        # always resolves to a working group; guard explicitly (rather than
        # `assert`, which `python -O` would strip) so a None never reaches
        # the resolver as a bare AttributeError.
        if rg is None:
            raise RuntimeError("No working group resolved for the MDIM read.")
        md_arr = open_mdarray(rg, variable_name)
        if md_arr is None:
            raise ValueError(f"{variable_name} is not an array of this store.")
        dims = md_arr.GetDimensions()

        if len(dims) == 1:
            # A classic 2-D raster view needs >=2 dimensions, so AsClassicDataset cannot represent a
            # 1-D variable (a coordinate axis or a 1-D data series). Return the MDArray itself, matching
            # the 1-D string path and avoiding GDAL's "Invalid iXDim and/or iYDim" error (#582).
            return md_arr, md_arr, rg, None, None, False, False

        if md_arr.GetDataType().GetClass() != gdal.GEDTC_NUMERIC:
            # `AsClassicDataset` exposes numeric arrays only ("Only arrays with numeric data types
            # can be exposed as classic GDALDataset"), so the test is on the dtype *class* — string
            # (however the driver exposes a character column) or compound — not on any particular
            # shape. Rank alone cannot save such an array: `_resolve_spatial_dims` resolves a pair
            # for anything with >= 2 dimensions (its last-two fallback never declines), which is how
            # a character column reached the raster view and raised (#1067). Return the MDArray
            # itself — the same shape the 1-D branch above returns — for `get_variable` to
            # materialise into a `LabeledArray` (#1126).
            return md_arr, md_arr, rg, None, None, False, False

        # Resolve on the original array — the flips below rename the reversed dimensions and drop
        # their indexing variables, so the indices must be computed before flipping and returned to
        # the caller.
        x_index, y_index = self._resolve_spatial_dims(md_arr, x_dim, y_dim)

        # First pass: check whether either spatial axis needs reversing.
        src = md_arr.AsClassicDataset(x_index, y_index, rg)

        y_flipped = self._y_axis_is_bottom_up(dims, y_index, src)
        x_flipped = self._x_axis_is_right_to_left(dims, x_index, src)
        if y_flipped or x_flipped:
            # Bottom-up (south-to-north) storage is the NetCDFBase convention; an east-to-west X is not,
            # but is legal CF. Use GetView to reverse the offending dimensions — this is lazy and
            # zero-copy; GDAL handles reversed indexing internally.
            reversed_dims = {y_index: y_flipped, x_index: x_flipped}
            slices = ",".join(
                "::-1" if reversed_dims.get(i) else ":" for i in range(len(dims))
            )
            md_arr = md_arr.GetView(f"[{slices}]")
            src = md_arr.AsClassicDataset(x_index, y_index, rg)

        return src, md_arr, rg, x_index, y_index, y_flipped, x_flipped

    @staticmethod
    def _scaled_axis_ascends(dims, index: int) -> bool | None:
        """Whether the axis' scaled coordinate increases; see `_mdim.scaled_axis_ascends`."""
        return scaled_axis_ascends(dims, index)

    @staticmethod
    def _y_axis_is_bottom_up(dims, y_index: int, classic_view) -> bool:
        """Whether the Y axis is stored south-to-north; see `_mdim.y_axis_is_bottom_up`."""
        return y_axis_is_bottom_up(dims, y_index, classic_view)

    @staticmethod
    def _x_axis_is_right_to_left(dims, x_index: int, classic_view) -> bool:
        """Whether the X axis is stored east-to-west; see `_mdim.x_axis_is_right_to_left`."""
        return x_axis_is_right_to_left(dims, x_index, classic_view)

    def _declares_raster_plane(self, variable_name: str) -> bool:
        """Whether `get_variable(variable_name)` would return a raster, without reading it.

        Args:
            variable_name: The variable, group-qualified if it lives in a group.

        Returns:
            bool: `True` for a raster variable, and also when there is no
            multidimensional group to ask -- the classic `NETCDF:file:var` path
            answers with a raster or not at all -- or the name cannot be opened,
            so that `get_variable` is left to produce its own error for it.
        """
        rg = self._working_group()
        md_arr = open_mdarray(rg, variable_name) if rg is not None else None
        return md_arr is None or _has_raster_plane(md_arr)

    def _require_raster_variable(
        self, variable_name: str, x_dim: str | None = None, y_dim: str | None = None
    ) -> NetCDFBase:
        """`get_variable`, for the callers that can only work on a raster plane.

        Most internal users of `get_variable` go straight on to `crop`,
        `read_array`, `plot` or the band-dimension bookkeeping, none of which a
        non-raster variable has. Before this they received a raw `gdal.MDArray`
        and failed with `AttributeError: 'MDArray' object has no attribute
        'crop'`; now they would fail the same way on a `LabeledArray`. Routing
        them through here turns that into a refusal that says which variable and
        what to use instead.

        Args:
            variable_name: The variable to read.
            x_dim: Optional name of the X dimension, passed through.
            y_dim: Optional name of the Y dimension, passed through.

        Returns:
            NetCDFBase: The variable subset, which is raster-backed.

        Raises:
            ValueError: The variable has no raster plane -- decided from its
                declaration, without reading it, whenever it is a name
                `get_variable` accepts -- or `get_variable` itself refuses the
                name (a coordinate array, or one the store does not hold).
        """
        rg = self._working_group()
        # Only a name `get_variable` accepts is judged on its declaration. A
        # coordinate array (`x`, `lat`) or a 0-D `crs` holder has a declaration
        # too, and judging it here refused it for having "no raster plane" and
        # sent the caller to `get_variable` -- which then rejected the name
        # outright. Leaving such a name to `get_variable` gives its real refusal.
        md_arr = (
            open_mdarray(rg, variable_name)
            if rg is not None and variable_name in self._readable_variable_names()
            else None
        )
        # Decided on the declaration first, so the refusal costs nothing: going
        # straight to `get_variable` would read the whole array only to reject it.
        dims = (
            tuple(dim.GetName() for dim in md_arr.GetDimensions())
            if md_arr is not None and not _has_raster_plane(md_arr)
            else None
        )
        variable: NetCDFBase | LabeledArray | None = None
        if dims is None:
            variable = self.get_variable(variable_name, x_dim=x_dim, y_dim=y_dim)
            if isinstance(variable, LabeledArray):
                dims = variable.dims
        if dims is not None or not isinstance(variable, NetCDFBase):
            raise ValueError(
                f"{variable_name} has no raster plane (dimensions {dims}), so it "
                "has no geometry to operate on; read its values with "
                "`get_variable`, or open the store with `LabeledDataset` for "
                "labelled point data"
            )
        return variable

    def _get_group_variable(
        self, variable_name: str, x_dim: str | None, y_dim: str | None
    ) -> NetCDFBase | LabeledArray:
        """Resolve a group-qualified `get_variable` name through its group.

        Args:
            variable_name: A name of the form `group/leaf`.
            x_dim: Optional name of the X dimension, passed through.
            y_dim: Optional name of the Y dimension, passed through.

        Returns:
            NetCDFBase | LabeledArray: What the owning group's `get_variable` returns
            for the leaf, with a `LabeledArray` renamed to the qualified name.
        """
        group_path, leaf = variable_name.rsplit("/", 1)
        cube = self.get_group(group_path).get_variable(leaf, x_dim=x_dim, y_dim=y_dim)
        if isinstance(cube, LabeledArray):
            # The group resolved the leaf, so the wrapper came back named
            # `air_press` -- a name the grouped fixture repeats in every group,
            # and one `read_array(variable=...)` on the root then rejects. The
            # caller's qualified name is the one that means something here.
            cube.name = variable_name
        return cube

    def get_variable(
        self, variable_name: str, x_dim: str | None = None, y_dim: str | None = None
    ) -> NetCDFBase | LabeledArray:
        """Extract a single variable as a classic-raster NetCDFBase object.

        A variable GDAL cannot expose as a raster plane answers as a
        `LabeledArray` instead of a `NetCDFBase`; everything below describes the
        raster case, and `Returns` sets out the other one.

        The returned object carries origin metadata so modified data
        can be written back via `set_variable()`. Every non-spatial
        dim of the variable is tracked: for an N-D MDIM array
        `(d_0, ..., d_{n-1}, lat, lon)` the build path populates
        `_band_dim_names`, `_band_dim_values_map`, and
        `_band_dim_sizes` with all non-spatial dims in storage order,
        while the legacy `_band_dim_name` / `_band_dim_values` keep
        pointing at the first non-spatial dim so existing 3-D
        consumers see no change. 4-D+ files (e.g. CDS-Beta ERA5
        pressure-levels with `(valid_time, pressure_level, lat, lon)`)
        are addressable via `sel()` along any tracked band dim.

        Supports group-qualified names: `"forecast/temperature"` first
        navigates to the `forecast` sub-group, then extracts
        `temperature` from it.

        Args:
            variable_name: Name of the variable to extract. Use `/`
                to separate group path from variable name.
            x_dim: Dimension to map to the raster X axis (columns).
                When omitted, the longitude dimension is auto-detected
                from the coordinate variables' CF attributes (`axis`,
                `standard_name`, `units`), falling back to the last
                dimension. Use this for files whose lon/lat are not the
                trailing dims and lack CF axis metadata.
            y_dim: Dimension to map to the raster Y axis (rows). When
                omitted, the latitude dimension is auto-detected, else
                the second-to-last dimension is used.

                Both are ignored for a variable that has no raster plane to
                map them onto — a 1-D or non-numeric one (see `Returns`).

        Returns:
            NetCDFBase | LabeledArray: A subset backed by a classic dataset where every
                non-spatial dimension is mapped onto bands. The new
                `_band_dim_names` / `_band_dim_values_map` /
                `_band_dim_sizes` fields drive `sel()`; the legacy
                `_band_dim_name` / `_band_dim_values` track the first
                non-spatial dim.

                A variable GDAL cannot expose as a raster comes back as a
                `LabeledArray` — `values` alongside the `dims` and `shape`
                GDAL declares, plus the `name`, `unit`, `no_data_value`,
                `attributes`, `scale` and `offset` the array carries — rather
                than as a `NetCDFBase`: a 1-D variable of any dtype, and any
                **non-numeric** variable of any rank, a character/string
                column (however the driver exposes it) or a compound (struct)
                type. It is not a raster, so none of the band-dim tracking
                above applies to it and neither do `sel()` or the raster
                methods; read the values off `.values` (#1126). They are the
                stored values: no CF time decoding, and no `scale_factor` /
                `add_offset` applied unless you ask `read_array` for
                `unpack=True` -- the wrapper's `scale` / `offset` say what
                unpacking needs. Each call returns a fresh, writeable wrapper;
                the `variables` mapping hands out a frozen, shared one.

                `LabeledDataset["var"]` hands back the same class from the
                same store, so the two agree on type — but it decodes a CF
                time axis, applies that store's current selection, squeezes
                the scalar-selected dimensions out, and leaves the label
                fields above unset. Do not read the two as interchangeable.

        Raises:
            ValueError: If `variable_name` is not present in the dataset, or it
                names a compound array that cannot be materialised -- one with a
                string field, which GDAL's Python bindings cannot read.

        Notes:
            String-typed indexing variables (e.g. WRF's `Times` array)
            cannot be read via GDAL SWIG bindings; the build path falls
            back to integer indices `[0, 1, ..., size - 1]` for those
            dims.

        Examples:
            - A variable with a raster plane comes back as a `NetCDFBase` subset:
                ```python
                >>> import numpy as np
                >>> from osgeo import gdal
                >>> from pyramids.netcdf import NetCDF
                >>> store = gdal.GetDriverByName("MEM").CreateMultiDimensional("demo")
                >>> group = store.GetRootGroup()
                >>> lat = group.CreateDimension("lat", None, None, 2)
                >>> lon = group.CreateDimension("lon", None, None, 3)
                >>> grid = group.CreateMDArray(
                ...     "t2m", [lat, lon], gdal.ExtendedDataType.Create(gdal.GDT_Float32)
                ... )
                >>> grid.Write(np.arange(6, dtype="float32").reshape(2, 3))
                0
                >>> NetCDF(store).get_variable("t2m").shape
                (1, 2, 3)

                ```
            - A 1-D variable has no raster plane, so it answers as a
              `LabeledArray`, carrying the labels GDAL declares for it:
                ```python
                >>> import numpy as np
                >>> from osgeo import gdal
                >>> from pyramids.netcdf import NetCDF
                >>> store = gdal.GetDriverByName("MEM").CreateMultiDimensional("demo")
                >>> group = store.GetRootGroup()
                >>> ilev = group.CreateDimension("ilev", None, None, 4)
                >>> coefficients = group.CreateMDArray(
                ...     "hyai", [ilev], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
                ... )
                >>> coefficients.Write(np.array([0.0, 0.25, 0.5, 1.0]))
                0
                >>> coefficients.SetUnit("1")
                0
                >>> long_name = coefficients.CreateAttribute(
                ...     "long_name", [], gdal.ExtendedDataType.CreateString()
                ... )
                >>> long_name.Write("hybrid A coefficient")
                0
                >>> hyai = NetCDF(store).get_variable("hyai")
                >>> hyai.dims, hyai.shape
                (('ilev',), (4,))
                >>> hyai.values.tolist()
                [0.0, 0.25, 0.5, 1.0]
                >>> hyai.name, hyai.unit
                ('hyai', '1')
                >>> hyai.attributes["long_name"]
                'hybrid A coefficient'

                ```
            - A string column is non-numeric at any rank, so it is labelled too
              — including the 2-D `(record, strlen)` shape a driver that models
              the string length as a dimension reports:
                ```python
                >>> from osgeo import gdal
                >>> from pyramids.netcdf import NetCDF
                >>> store = gdal.GetDriverByName("MEM").CreateMultiDimensional("demo")
                >>> group = store.GetRootGroup()
                >>> record = group.CreateDimension("record", None, None, 2)
                >>> strlen = group.CreateDimension("strlen", None, None, 3)
                >>> units = group.CreateMDArray(
                ...     "units", [record, strlen], gdal.ExtendedDataType.CreateString()
                ... )
                >>> station = group.CreateMDArray(
                ...     "station", [record], gdal.ExtendedDataType.CreateString()
                ... )
                >>> station.Write(["brienz", "thun"])
                0
                >>> nc = NetCDF(store)
                >>> nc.get_variable("units").dims
                ('record', 'strlen')
                >>> nc.get_variable("station")
                LabeledArray('station', dims=('record',), shape=(2,))
                >>> nc.get_variable("station").values.tolist()
                ['brienz', 'thun']

                ```

        See Also:
            `sel`: subsets the result along any tracked band dim.
            `pyramids.netcdf.LabeledArray`: what a non-raster variable answers with.
            `pyramids.netcdf.LabeledDataset`: reads a whole label-indexed store the
                same way.
        """
        # Handle group-qualified names: "forecast/temperature"
        if "/" in variable_name:
            return self._get_group_variable(variable_name, x_dim, y_dim)

        # Checked against what the store *holds*, not against `variable_names`:
        # that property enumerates data variables, so CF non-data arrays -- 2-D
        # curvilinear coordinates like `xc` / `lat_rho`, bounds, ancillary
        # fields -- are deliberately absent from it, yet reading one by name is
        # legitimate. Gating on the enumeration made `get_variable("xc")` fail
        # on a curvilinear store while the array sat right there.
        readable = self._readable_variable_names()
        if variable_name not in readable:
            # The list shown is the list the check above consults, not
            # `variable_names`. Printing the narrow enumeration told a user who
            # mistyped `lat_rho` that the store held only `['salt', 'zeta']` --
            # a refusal that names none of the accepted answers.
            raise ValueError(
                f"{variable_name} is not a valid variable name in {readable}"
            )

        prefix = self.driver_type.upper()
        rg = self._working_group()
        md_arr_ref = None
        rg_ref = None

        spatial_dim_indices: tuple[int, int] | None = None
        if prefix == "MEMORY" or rg is not None:
            src, md_arr_ref, rg_ref, x_index, y_index, y_flipped, x_flipped = (
                self._read_md_array(variable_name, x_dim=x_dim, y_dim=y_dim)
            )
            if x_index is not None:
                spatial_dim_indices = (x_index, y_index)
            if isinstance(src, gdal.Dataset):
                # Declared `NetCDFBase`, not inferred: `_georeference_index_subset`
                # below reassigns `cube` a `NetCDFBase`, and with the group branch now
                # in its own method this is the first assignment mypy sees.
                cube: NetCDFBase = Variable(src)
                cube._is_md_array = True
                # Which spatial axes _read_md_array reversed, and where the raster plane sits in the
                # MDArray. The eager materialize path rebuilds the unreversed view from these and
                # re-applies the flips with NumPy (see _materialize_from_raw_view).
                cube._md_y_flipped = y_flipped
                cube._md_x_flipped = x_flipped
                cube._md_spatial_dims = spatial_dim_indices
                # Of the array as stored: `md_arr_ref` may be a reversed view, which renames.
                stored = open_mdarray(rg_ref, variable_name)
                cube._md_repeated_dim = repeated_dimension(stored)
                cube._axis_names = self._stored_axis_names(stored, spatial_dim_indices)
                # _read_md_array flips the data lazily and GDAL usually corrects the geotransform,
                # but a spatial dim with no indexing variable (e.g. WRF "south_north") can leave it
                # wrong; fix it on the wrapper (no data copy).
                self._correct_flipped_geotransform(cube)
            else:
                # `src` is the MDArray itself -- GDAL could not expose it as a
                # raster plane. Materialise it instead of returning it: a public
                # accessor must never hand back a raw GDAL handle (#1126). The
                # references below are neither needed nor settable for it: the
                # values are materialised into NumPy's own memory rather than a
                # view over GDAL's, so nothing has to be kept alive, and
                # `LabeledArray` defines `__slots__`.
                return _labeled_array_from_md_array(src, variable_name)
            # Keep GDAL SWIG references alive — AsClassicDataset returns a
            # view whose C++ backing is owned by the MDArray/root group.
            # Without these the view becomes a dangling pointer on Windows.
            cube._gdal_md_arr_ref = md_arr_ref
            cube._gdal_rg_ref = rg_ref
        else:
            # Prefer the real /vsimem backing path over a cosmetic from_bytes `name=` that
            # shadows file_name, so a named in-memory classic read reopens the true source (#1057).
            path = getattr(self, "_vsimem_path", None) or self.file_name
            src = _open_classic_variable(prefix, path, variable_name)
            if src is None:
                raise ValueError(
                    f"Could not open variable '{variable_name}' via "
                    f'\'{prefix}:"{path}":{variable_name}\''
                )
            cube = Variable(src)
            cube._is_md_array = False

        cube._is_subset = True

        # --- RT-4: Track variable origin for round-trip ---
        cube._parent_nc = self
        cube._source_var_name = variable_name
        # A variable subset's pickle recipe reopens the parent file, so it inherits
        # the parent's captured GDAL open options (#1025).
        cube._open_options = self._open_options

        # Geostationary (GOES) scan-angle x/y come through the MDIM read path in
        # radians; rescale them to projected metres so the cube is correctly
        # georeferenced and to_crs/crop work. No-op for every other CRS. The
        # guard this used to carry is gone with the reason for it: a variable
        # with no raster plane returns before reaching here.
        cube._normalize_geostationary_geotransform()

        self._attach_variable_metadata(
            cube, md_arr_ref if rg is not None else None, spatial_dim_indices
        )
        cube = self._georeference_index_subset(cube)
        # Take the band dimensions' time units now, while this container is open, so the variable,
        # and anything derived from it, still decodes its stamps (a date `sel`, a frequency
        # `reduce`) after the container is closed.
        cube._band_dim_time_attrs = {
            **self._time_attrs_of_axes(variable_name, cube._band_dim_names),
            **cube._resolved_band_dim_time_attrs(),
        }
        # A container rebuilt by an operation knows the grid it produced; a variable of it holds
        # no coordinate arrays, so it would otherwise fall back to the index space of the view.
        if self._stamped_geotransform is not None:
            cube._stamped_geotransform = self._stamped_geotransform
            cube._geotransform = self._stamped_geotransform
            cube._derived_geotransform = self._stamped_geotransform
            cube._cell_size = GeoTransform(*self._stamped_geotransform).cell_size
        # Record the raster built from the store, after every step above that may replace it, so a
        # streamed read is used only while this variable still reads as its store.
        cube._store_raster = cube._raster
        self._hand_on_recorded_steps(cube)
        return cube

    @staticmethod
    def _stored_axis_names(
        array: gdal.MDArray | None, places: tuple[int, int] | None
    ) -> tuple[str, str] | None:
        """What the store calls the rows and the columns of a variable.

        Args:
            array: The variable as stored.
            places: Where its columns and its rows are among its dimensions, in this order.

        Returns:
            tuple[str, str] | None: The names of the rows and of the columns, or `None` for a
            variable that is not on the map.
        """
        names = None
        if array is not None and places is not None:
            dimensions = array.GetDimensions()
            column, row = places
            names = (dimensions[row].GetName(), dimensions[column].GetName())
        return names

    def _time_attrs_of_axes(
        self, variable_name: str, names: Iterable[str]
    ) -> dict[str, tuple[str, str]]:
        """The CF time `(units, calendar)` on the axes of one variable, read off the axes.

        A variable of a group may lie on a `time` of the root. The group does not list that one
        among its own dimensions, so it is found only through the variable.

        Args:
            variable_name: A variable of this container.
            names: The dimensions to look at.

        Returns:
            dict[str, tuple[str, str]]: `{dimension: (units, calendar)}`, for those with a
            coordinate that has CF time units.
        """
        group = self._working_group()
        array = open_mdarray(group, variable_name) if group is not None else None
        found = {}
        for dimension in array.GetDimensions() if array is not None else []:
            stamps = dimension.GetIndexingVariable()
            if stamps is None or dimension.GetName() not in names:
                continue
            pair = _variables._time_pair(read_cf_attributes(stamps))
            if pair is not None:
                found[dimension.GetName()] = pair
        return found

    def _hand_on_recorded_steps(self, part: NetCDFBase) -> None:
        """Give a variable or a group taken from this container the steps recorded on it.

        Only steps taken in this session count: a part of a file nothing was done to does not
        claim the file's own history, and taking it costs no look at the attribute.

        Args:
            part: The variable or group view, edited in place.
        """
        if self._cf_history:
            part._inherit_cf_history(self)

    @staticmethod
    def _correct_flipped_geotransform(cube: NetCDFBase) -> None:
        """Re-anchor the wrapper geotransform for whichever spatial axis was reversed.

        A no-op unless the data was actually reversed (`cube._md_y_flipped` / `cube._md_x_flipped`)
        **and** the geotransform still describes the pre-flip order (`gt[5] > 0` for a Y flip,
        `gt[1] < 0` for an X flip). Used after a lazy `GetView` flip when the dimension has no
        indexing variable, so GDAL could not correct the geotransform itself.

        The flip guards matter because the geotransform sign alone no longer implies a flip: GDAL
        builds the view's geotransform from the *raw* coordinate values, so a negative
        `scale_factor` (geostationary radian scan angles) yields `gt[5] > 0` for an array that was
        left north-up. Flipping the wrapper geotransform there would desync it from the data.
        """
        gt = cube._geotransform
        if cube._md_y_flipped and gt[5] > 0:
            gt = (gt[0], gt[1], gt[2], gt[3] + gt[5] * cube._rows, gt[4], -gt[5])
        if cube._md_x_flipped and gt[1] < 0:
            gt = (gt[0] + gt[1] * cube._columns, -gt[1], gt[2], gt[3], gt[4], gt[5])
        if gt != cube._geotransform:
            cube._derived_geotransform = None
            cube._geotransform = gt
            cube._cell_size = GeoTransform(*gt).cell_size

    def _georeference_index_subset(self, cube: NetCDFBase) -> NetCDFBase:
        """Re-georeference a variable subset whose MDArray view came back in index space.

        A subset built from a bare MDArray view can carry an index-space geotransform (cell
        size 1, origin 0) even though the file has real 1-D lon/lat coordinate variables. Those
        coordinates aren't reachable from the subset itself (it has no root group and an empty
        ``file_name``), but they are on this parent container. When they match the subset's grid
        shape and disagree with the view's geotransform, wrap the view in a VRT carrying the
        coordinate-derived geotransform, so warp-based operations (``to_crs`` / ``crop`` /
        ``wrap_longitude``) and basemaps use real degrees instead of pixel indices. The view's
        geotransform is immutable (``SetGeoTransform`` is a no-op on it), hence the VRT wrapper.

        A no-op when: the cube isn't a variable subset; the view is already georeferenced (the
        common case — the derived geotransform matches); the file has no coordinate evidence to
        georeference the grid at all; or the CRS is geostationary. A curvilinear variable (2-D
        lon/lat, no 1-D coordinate) is **not** a no-op here — it is re-georeferenced to a
        bounding-box affine over its 2-D coordinates rather than left in index space (#1039).
        In the geostationary case the 1-D ``x`` / ``y`` are **scan angles** (radians,
        packed with a ``scale_factor``), not projected coordinates, so a coordinate-derived
        geotransform is meaningless — it would overwrite the projected metre grid that
        :meth:`_normalize_geostationary_geotransform` just installed with a raw index-space one.
        The coordinates are read from the parent rather than via ``cube.lon`` / ``cube.lat`` so
        those accessors keep their existing geotransform-derived (north-up) orientation.
        """
        if isinstance(cube, NetCDFBase) and not cube._is_geostationary():
            real_gt = self._coordinate_derived_geotransform(cube)
            # A view that repeats a dimension stays as it is: it is copied before any part of it is
            # read, and the copy takes its geotransform from the wrapper. Until then `repr`, which
            # describes the raster, shows none.
            if real_gt is not None and (
                cube._md_repeated_dim is not None
                or self._georeference_in_vrt(cube, real_gt)
            ):
                cube._derived_geotransform = None
                cube._geotransform = real_gt
                cube._cell_size = GeoTransform(*real_gt).cell_size
        return cube

    @staticmethod
    def _georeference_in_vrt(cube: NetCDFBase, real_gt: tuple) -> bool:
        """Put a VRT that carries `real_gt` over the view behind `cube`.

        Args:
            cube: The variable, edited in place.
            real_gt: The geotransform its coordinates give.

        Returns:
            bool: `False` when GDAL could not build the VRT, and the view is left in place.
        """
        made = cube._put_in_vrt()
        if made:
            cube._raster.SetGeoTransform(list(real_gt))
            if cube.epsg:
                cube._raster.SetProjection(sr_from_epsg(int(cube.epsg)).ExportToWkt())
        return made

    def _first_coordinate(self, candidates: tuple[str, ...]) -> tuple[Any, str | None]:
        """The first readable coordinate variable among `candidates`, with the name it was found under.

        Strictly first-match: rank is **not** a tiebreak. Preferring a 1-D array here would look
        like a harmless way to skip a 2-D CF bounds array, but it also promotes a 1-D index axis
        (``x``/``y``) over the 2-D ``lon``/``lat`` of a curvilinear file — and the caller relies on
        getting that 2-D array back to route into :meth:`_curvilinear_bbox_geotransform`, so the
        grid would keep an index-space affine instead of its real extent (#1039). Bounds arrays are
        excluded from the candidate list itself, by :meth:`_bounds_array_names`, which is where the
        distinction can actually be drawn.

        Args:
            candidates: Ordered names to try, from :meth:`_coordinate_candidates`.

        Returns:
            tuple[Any, str | None]: The coordinate values and the name they were found under, or
            ``(None, None)`` when nothing readable matched.
        """
        values, found = None, None
        # These are probes: most candidates are absent, and in classic mode each miss is a real
        # `gdal.Open("NETCDF:<file>:<name>")` that fails and pushes a GDAL error out to the user as
        # a `RuntimeWarning` ("... is not a variable"). The misses are expected and handled — a
        # name that does not read is simply the next one's turn — so quiet them here rather than
        # let a routine lookup spray warnings the caller can do nothing about. Silencing the noise
        # is the right lever; skipping the probes is not, because a readable coordinate is not
        # always an enumerable one.
        with gdal.quiet_errors():
            for name in candidates:
                array = self._read_variable(name)
                # One value is the position of a station, and not the axis.
                if array is not None and np.ndim(array) > 0:
                    values, found = np.asarray(array), name
                    break
        return values, found

    def _bounds_array_names(self, rg: Any, present: list[str]) -> set[str]:
        """Names in `present` that are CF *bounds* arrays rather than axis coordinates.

        CF says a bounds variable inherits its parent's ``units`` and ``standard_name``, so
        ``latitude_bnds`` is indistinguishable from ``latitude`` by attributes alone and would
        otherwise enter the candidate list and shadow the real coordinate (#1071 review).

        Two signals, in order of authority: the ``bounds`` attribute a coordinate uses to name its
        own bounds array — the CF-sanctioned link — and, for files that omit it, the conventional
        ``_bnds`` / ``_bounds`` / ``_vertices`` suffixes.

        Args:
            rg: The store's multidimensional root group.
            present: Array names in the working group.

        Returns:
            set[str]: Names to exclude from the axis-coordinate candidates.
        """
        declared: set[str] = set()
        for name in present:
            array = open_mdarray(rg, name)
            if array is None:
                continue
            target = _read_attributes(array).get("bounds")
            if isinstance(target, str) and target:
                declared.add(target)
        conventional = {
            name
            for name in present
            if name.lower().endswith(("_bnds", "_bounds", "_vertices"))
        }
        return declared | conventional

    def _present_coordinate_names(self) -> tuple[gdal.Group | None, list[str]]:
        """The working group and the array names it enumerates, CF bounds arrays removed.

        Multidimensional mode lists them off the working group; classic (non-MDIM) mode has no
        group, so the subdataset list stands in.

        This is what the store *enumerates*, which is narrower than what it can *read*: a
        coordinate at the root is readable from a subgroup view without appearing here, and GDAL's
        classic subdataset list holds only the >= 2-D data variables. Callers must therefore treat
        an absent name as "not advertised", never as "not there" — see the tail in
        :meth:`_coordinate_candidates`.

        Returns:
            tuple[gdal.Group | None, list[str]]: The working group (``None`` in classic mode) and
            the enumerated names, with CF bounds arrays excluded.
        """
        rg = self._working_group()
        if rg is None:
            return None, self._classic_subdataset_variable_names()
        present = list(rg.GetMDArrayNames() or [])
        if self.driver_type == "memory":
            # A file does not list them, and one value is no axis.
            scalars = set(_scalar_names(rg))
            present = [name for name in present if name not in scalars]
        bounds = self._bounds_array_names(rg, present)
        return rg, [name for name in present if name not in bounds]

    def _coordinate_candidates(self, axis: str) -> tuple[str, ...]:
        """Ordered coordinate-variable names to try when georeferencing `axis` (``"X"`` / ``"Y"``).

        The order is deliberate, and `_first_coordinate` takes the first that reads:

        1. the two legacy names (``lon``/``x``, ``lat``/``y``) — kept first so a file that already
           resolved keeps resolving to exactly the same coordinate;
        2. names the file's own CF attributes identify as this axis (:meth:`_axis_role`), which is
           the principled signal and catches a coordinate under any name;
        3. the remaining well-known names (:data:`_X_DIM_NAMES` / :data:`_Y_DIM_NAMES`) matched
           **case-insensitively against the names actually present**, so ``Latitude`` or ``LON``
           resolve without another hardcoded spelling.

        Stages 2 and 3 are why a CF-standard ``latitude`` / ``longitude`` grid is georeferenced at
        all: the legacy pair never named them, so a variable whose driver does not supply an affine
        (the HDF5 driver, which serves any ``/vsi`` NetCDF-4 read on Windows) was left in index
        space (#1071). A frozenset is never iterated directly here — its order is not defined, and
        this lookup is first-match.

        Cached per axis on the container. Stage 2 opens **every** array in the group to read its
        attributes, and the rescue asks for both axes of every variable it georeferences — over
        ``/vsicurl`` that is a round trip per array per variable, for an answer that depends only
        on the container's own layout and cannot change while it is open.

        Args:
            axis: ``"X"`` for the longitude/easting axis, ``"Y"`` for latitude/northing.

        Returns:
            tuple[str, ...]: Candidate names, most-specific first, without duplicates.

        Raises:
            KeyError: `axis` is neither ``"X"`` nor ``"Y"``. Deliberate: the earlier
                ``if axis == "X" else`` form silently treated any typo as the Y axis and returned
                latitude names for it.
        """
        cache: dict[str, tuple[str, ...]] = self.__dict__.setdefault(
            "_coordinate_candidate_cache", {}
        )
        if axis not in cache:
            legacy, well_known, preferred = _AXIS_NAME_SOURCES[axis]
            rg, present = self._present_coordinate_names()
            cf_named = (
                [name for name in present if self._axis_role(rg, name) == axis]
                if rg is not None
                else []
            )
            well_known_present = [
                name for name in present if name.lower() in well_known
            ]
            # The well-known tail is always offered, never trimmed against `present`. "Not
            # enumerated" does not mean "not readable": the resolver reaches further than the
            # enumerator — `_read_indexing_variable` finds a coordinate that lives in the *root*
            # group from a subgroup view, and GDAL's classic subdataset list holds only the >= 2-D
            # data variables, never the 1-D coordinates, which `NETCDF:"<file>":latitude` opens
            # perfectly well. Trimming the tail therefore silently un-georeferenced group-scoped
            # and classic-mode stores. It costs nothing on a file that resolves anyway, because
            # the tail is last and the lookup is first-match; the names below it are only ever
            # tried when everything else has already missed.
            ordered: list[str] = []
            for name in (*legacy, *cf_named, *well_known_present, *preferred):
                if name not in ordered:
                    ordered.append(name)
            cache[axis] = tuple(ordered)
        return cache[axis]

    @staticmethod
    def _coordinates_index_subset(
        cube: NetCDFBase, lon, lat, lon_name: str | None
    ) -> bool:
        """Whether the parent's 1-D lon/lat legitimately index `cube`'s spatial grid.

        Adopt them only when the variable actually has the longitude coordinate dimension (by the CF
        coordinate-variable convention a 1-D coord var shares its dimension's name). Test membership,
        not position, so it holds when x_dim/y_dim select a non-trailing plane (e.g.
        ``T(time, lat, lev, lon)``). Only the X (longitude) dim is checked: a Y-flip in
        ``_read_md_array`` renames the latitude dimension (e.g. ``subset_lat_…``), so the lat name is
        not reliably present. This still guards a same-shaped but unrelated axis (one with no
        longitude dimension) from adopting the wrong coordinates.

        An X-flip renames the longitude dimension the same way (``subset_lon_4_-1_5``), so accept
        that form too — but only when this cube actually *was* X-flipped. The name alone is a
        coincidence a real on-disk dimension could reproduce; paired with the recorded flip it is
        evidence that GDAL, not the file's author, wrote it.
        """
        dim_names = getattr(cube, "_md_array_dims", None) or []
        renamed_prefix = f"subset_{lon_name}_" if lon_name else None
        gdal_renamed_x = bool(cube._md_x_flipped) and any(
            renamed_prefix is not None and name.startswith(renamed_prefix)
            for name in dim_names
        )
        names_ok = (not dim_names) or (lon_name in dim_names) or gdal_renamed_x
        return bool(
            lon is not None
            and lat is not None
            and lon.ndim == 1
            and lat.ndim == 1
            and len(lon) == cube.columns
            and len(lat) == cube.rows
            and len(lon) >= 2
            and len(lat) >= 2
            and names_ok
        )

    def _axes_beside(self, cube: NetCDFBase) -> set[str]:
        """The dimensions of this store that are neither the rows nor the columns of a variable.

        Args:
            cube: The variable.

        Returns:
            set[str]: Their names. Only those of its band dimensions when its rows and columns are
            not known.
        """
        own = self._raster_dimension_names(cube)
        others = set(cube._band_dim_names)
        if own:
            group = cast(gdal.Group, self._working_group())
            others.update(one.GetName() for one in group.GetDimensions() or [])
        return others - own

    def _raster_dimension_names(self, cube: NetCDFBase) -> set[str]:
        """The dimensions that the rows and the columns of a variable of this store run along.

        Read from the store: the names on the variable itself may be those of a reversed view.

        Args:
            cube: The variable.

        Returns:
            set[str]: The two names; none for a variable whose axes are not known.
        """
        spatial = getattr(cube, "_md_spatial_dims", None)
        group = self._working_group()
        if spatial is None or group is None or cube._source_var_name is None:
            return set()
        names = self._variable_dim_names(group, cube._source_var_name)
        return {names[index] for index in spatial if index < len(names)}

    def _coordinate_derived_geotransform(self, cube: NetCDFBase) -> tuple | None:
        """Real-world geotransform from the parent's lon/lat coordinates, or ``None``.

        Returns the north-up affine implied by the parent container's 1-D longitude/latitude
        coordinate variables — located by :meth:`_coordinate_candidates`, so CF-standard
        ``latitude``/``longitude`` and the other well-known spellings count, not just ``lon``/``lat``
        or ``x``/``y`` (#1071) — when they (a) match the subset's grid shape, (b) index the
        subset's spatial dimensions by name (CF coordinate-variable convention — guards a same-shaped
        but different staggered/rotated axis from adopting the wrong coordinates), and (c) actually
        differ from the subset's current (index-space) geotransform. When no 1-D coordinate indexes
        the grid — a curvilinear variable whose lon/lat are 2-D — falls back to a bounding-box affine
        over those 2-D coordinates (:meth:`_curvilinear_bbox_geotransform`, #1039). Otherwise ``None``.
        """
        result = None
        # The coordinate of another dimension does not place the raster, whatever its name. One
        # that the rows or the columns run along too does, as in a variable on `(lat, lat, lon)`.
        bands = self._axes_beside(cube)
        x_names, y_names = (
            tuple(
                name for name in self._coordinate_candidates(axis) if name not in bands
            )
            for axis in ("X", "Y")
        )
        lon, lon_name = self._first_coordinate(x_names)
        lat, _ = self._first_coordinate(y_names)
        if self._coordinates_index_subset(cube, lon, lat, lon_name):
            # Anchor the affine on the coordinate that the *array's* first column / row actually
            # sits at. `_read_md_array` reverses an axis it decided was backwards, so after a flip
            # col 0 holds the last stored longitude, and without one it holds the first. Taking
            # min(lon) / max(lat) instead would assume the array was always reversed from these
            # coordinates -- untrue when the flip came from the geotransform-sign fallback (an
            # unreadable, constant or non-finite coordinate), leaving the affine describing a
            # mirror of the array it georeferences.
            x_cell = abs(cell_step(lon))
            y_cell = abs(cell_step(lat))
            west_centre = float(lon[-1] if cube._md_x_flipped else lon[0])
            north_centre = float(lat[-1] if cube._md_y_flipped else lat[0])
            real_gt = (
                west_centre - x_cell / 2,
                x_cell,
                0.0,
                north_centre + y_cell / 2,
                0.0,
                -y_cell,
            )
            current = cube._raster.GetGeoTransform()
            if not all(
                abs(float(a) - float(b)) < 1e-6 for a, b in zip(real_gt, current)
            ):
                result = real_gt
        else:
            # No usable 1-D coordinate indexes the grid: a curvilinear variable carries its
            # lon/lat as 2-D arrays. Derive a north-up bounding-box affine from those so it is
            # georeferenced to its real geographic extent rather than the index-space
            # placeholder GDAL falls back to for a grid it cannot express affinely (#1039).
            result = self._curvilinear_bbox_geotransform(cube)
        return result

    def _curvilinear_bbox_geotransform(self, cube: NetCDFBase) -> tuple | None:
        """North-up bounding-box affine from a variable's 2-D curvilinear lon/lat.

        A curvilinear grid stores longitude/latitude as 2-D arrays (e.g. ROMS
        ``lon_rho``/``lat_rho``, RASM ``xc``/``yc``) and has no single affine
        geotransform, so GDAL's classic driver falls back to an index-space one. Reporting
        that tagged with the grid's real CRS is a fabricated georeference that misplaces the
        data (#1039). Derive instead a north-up affine spanning the real lon/lat bounding
        box, so the variable is georeferenced to its true geographic extent. This is an
        approximation of the curved grid — for a non-wrapping grid the bounding box is placed
        correctly, individual cells only approximately — but it reflects the data's real
        location instead of pixel indices, and pairs honestly with the WGS 84 CRS the
        coordinates already imply. A grid that *narrowly* straddles the antimeridian — its
        longitudes leave a >180° gap, so raw min/max would span nearly the whole globe —
        declines instead. A *wide* dateline-crossing grid (>180° of coverage, hence no such
        gap) cannot be told apart from a legitimate wide grid by coordinates alone, so it is
        approximated like any other and may be misplaced in longitude; its exact answer is the
        GEOLOCATION domain (#1033).

        Args:
            cube: The variable subset whose 2-D coordinates georeference the grid.

        Returns:
            tuple | None: The north-up bounding-box affine
            ``(x_min - x_cell/2, x_cell, 0, y_max + y_cell/2, 0, -y_cell)`` — the origin is the
            north-west pixel *edge*, half a cell out from the extreme coordinate centres. Or
            ``None`` when the CRS is not geographic, the variable is not curvilinear, its 2-D
            coordinates are unreadable / mis-shaped / degenerate / out of geographic range, or
            the grid crosses the antimeridian — leaving the caller's fallback in place.
        """
        # A degrees bounding box is only meaningful under a geographic CRS. A projected or
        # rotated grid whose 2-D aux coords are lon/lat would otherwise get a degrees affine
        # stamped under its metre CRS; this also skips the resolver read for a variable that
        # carries no geographic CRS at all (round-1 review L1/N3).
        crs = cube.crs
        if not crs or not sr_from_wkt(crs).IsGeographic():
            return None
        with warnings.catch_warnings():
            # The georeference path legitimately uses the resolver's model-name coordinate
            # fallback; its plot-side "set the CF coordinates attribute / pass coords="
            # DeprecationWarning does not apply here (there is no coords= on the read path), so
            # silence that one warning for this internal resolution rather than surface it on
            # every load of a non-CF-compliant curvilinear variable (round-2 review M1).
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            curv = NetCDFPlot(cube)._resolve_curvilinear_coords(cube, coords=None)
        if curv is None:
            return None
        lon2d = np.asarray(curv[0], dtype="f8")
        lat2d = np.asarray(curv[1], dtype="f8")
        expected = (cube.rows, cube.columns)
        if (
            lon2d.ndim != 2
            or lat2d.ndim != 2
            or lon2d.shape != expected
            or lat2d.shape != expected
            or cube.rows < 2
            or cube.columns < 2
            or not np.isfinite(lon2d).any()
            or not np.isfinite(lat2d).any()
        ):
            return None
        x_min, x_max = float(np.nanmin(lon2d)), float(np.nanmax(lon2d))
        y_min, y_max = float(np.nanmin(lat2d)), float(np.nanmax(lat2d))
        # Masked cells can carry a large finite _FillValue sentinel (ReadAsArray is raw), which
        # np.nanmax would pick up. Reject a box outside plausible geographic bounds rather than
        # trust a fabricated extent (round-1 review L2).
        if (
            not np.isfinite([x_min, x_max, y_min, y_max]).all()
            or x_max <= x_min
            or y_max <= y_min
            or x_min < -360.0
            or x_max > 360.0
            or y_min < -90.0
            or y_max > 90.0
        ):
            return None
        # A grid that narrowly straddles the antimeridian stores longitudes clustered at both
        # ends with a wide empty gap between, so raw min/max span nearly the whole globe and
        # misplace the domain in x. Decline (leave the index-space placeholder) rather than
        # fabricate a globe-spanning affine. A contiguous grid — including a genuinely
        # circumpolar one whose longitudes fill the circle without a gap — has no such gap and
        # is kept. This gap test cannot catch a *wide* dateline crossing (>180° coverage, gap
        # <180°) without also falsely declining a polar grid whose meridians converge, so that
        # rarer case is approximated rather than declined (#1039; GEOLOCATION is #1033). The
        # cheap span pre-check keeps the sort off the common narrow-domain path.
        if (x_max - x_min) > 180.0:
            finite_lon = np.sort(lon2d[np.isfinite(lon2d)].ravel())
            if finite_lon.size >= 2 and float(np.max(np.diff(finite_lon))) > 180.0:
                return None
        x_cell = (x_max - x_min) / (cube.columns - 1)
        y_cell = (y_max - y_min) / (cube.rows - 1)
        return (x_min - x_cell / 2, x_cell, 0.0, y_max + y_cell / 2, 0.0, -y_cell)

    def _attach_variable_metadata(
        self, cube: NetCDFBase, md_arr, spatial_dim_indices: tuple[int, int] | None
    ) -> None:
        """Populate band-dim tracking, variable attributes, and packing on a variable subset.

        When `md_arr` is `None` (e.g. the file-backed gdal.Open path) the band/attr metadata is
        cleared to empty defaults. `cube` is always a `NetCDFBase`: a variable with no raster plane
        — a 1-D one, or a non-numeric one of any rank (see `_read_md_array`) — is materialised
        into a `LabeledArray` and returned by `get_variable` before this is called, so the band
        model `_track_band_dimensions` and `_apply_attribute_no_data` read is always present.
        `_copy_variable_attrs` never depended on it either way — it reads the MDArray, not the
        cube.
        """
        if md_arr is None:
            self._clear_variable_metadata(cube)
            return
        dims = md_arr.GetDimensions()
        cube._md_array_dims = [d.GetName() for d in dims]
        self._track_band_dimensions(cube, dims, spatial_dim_indices)
        self._copy_variable_attrs(cube, md_arr)
        self._apply_attribute_no_data(cube, md_arr)

    @staticmethod
    def _apply_attribute_no_data(cube: NetCDFBase, md_arr: Any) -> None:
        """Stamp an attribute-derived no-data onto a variable whose classic view has none.

        A variable's ``AsClassicDataset`` view only sometimes exposes a band no-data — GDAL
        surfaces some ``_FillValue`` types but not all, and never the ``nodata`` attribute
        :meth:`DatasetCollection.to_netcdf` writes (GDAL's multidim writer rejects ``_FillValue``).
        When every band reports ``None``, resolve the value from the MDArray's CF/``nodata``
        attributes and record it on the Python-side per-band list that :attr:`no_data_value` and the
        plot mask read. The view ignores ``SetNoDataValue``, so only the wrapper list is updated.

        A variable GDAL cannot expose as a raster — a 1-D one, or a non-numeric one of any rank
        (see :meth:`_read_md_array`) — never reaches here: :meth:`get_variable` materialises it
        into a :class:`~pyramids.netcdf.LabeledArray` and returns before this is called.
        """
        current = getattr(cube, "_no_data_value", None)
        if current is not None and not any(v is not None for v in current):
            ndv = NetCDFBase._md_array_no_data(md_arr)
            if ndv is not None:
                cube._no_data_value = [ndv] * cube._band_count

    @staticmethod
    def _clear_variable_metadata(cube: NetCDFBase) -> None:
        """Reset a subset's band-dimension, attribute, and packing metadata to empty defaults."""
        cube._md_array_dims = []
        NetCDFBase._drop_band_dimensions(cube)
        cube._variable_attrs = {}
        cube._axis_names = None
        cube._scale = None
        cube._offset = None

    def _labels_fit(self, bands: int) -> bool:
        """Whether the band labels still describe a raster with another number of bands.

        One label per band goes on naming the first bands when a band is added. With two band
        dimensions a band has a label from each, and one band more does not fit their grid.
        """
        return len(self._band_dim_names) == 1 and bands > self._band_dim_sizes[0]

    @staticmethod
    def _drop_band_dimensions(cube: NetCDFBase) -> None:
        """Make `cube` a variable whose bands stand for no dimension."""
        cube._band_axes = BandAxes()
        cube._band_dim_time_attrs = {}

    @staticmethod
    def _track_band_dimensions(
        cube: NetCDFBase, dims, spatial_dim_indices: tuple[int, int] | None
    ) -> None:
        """Map every non-spatial dimension onto bands so `sel()` can address 4-D+ variables.

        The spatial (X/Y) dimensions are taken from `spatial_dim_indices` (resolved on the unflipped
        array) when available, else the last two. A variable of rank 2 or less has no others, and
        so no band dimensions.

        `cube` is always a raster-backed `NetCDFBase` (see `_read_md_array`): an array with no raster
        plane is materialised by `get_variable` and never reaches here (#1067).
        """
        if len(dims) > 2:
            spatial = (
                set(spatial_dim_indices)
                if spatial_dim_indices is not None
                else {len(dims) - 1, len(dims) - 2}
            )
            band_dims = [d for i, d in enumerate(dims) if i not in spatial]
        else:
            band_dims = []

        if not band_dims:
            NetCDFBase._drop_band_dimensions(cube)
            return

        cube._band_axes = BandAxes.of(
            [d.GetName() for d in band_dims],
            [d.GetSize() for d in band_dims],
            {d.GetName(): NetCDFBase._read_band_dim_values(d) for d in band_dims},
        )

    @staticmethod
    def _read_band_dim_values(dim):
        """Indexing-variable values for a band dimension, or integer indices when unreadable.

        String-typed indexing variables (e.g. WRF `Times`) cannot be read via `ReadAsArray` in the
        GDAL SWIG bindings; the list-based `Read()` path handles those, and is the one the container
        accessor and `to_xarray` use, so a subset reports the same coordinates as its container.
        `[0, 1, ..., size - 1]` remains only when that read fails too.
        """
        indexing_var = dim.GetIndexingVariable()
        if indexing_var is None:
            return None
        try:
            values = indexing_var.ReadAsArray().tolist()
        except RuntimeError:
            try:
                values = NetCDFBase._md_array_to_numpy(indexing_var).tolist()
            except Exception:
                values = list(range(dim.GetSize()))
        return values

    @staticmethod
    def _copy_variable_attrs(cube: NetCDFBase, md_arr) -> None:
        """Copy the variable's attributes and CF `scale`/`offset` packing onto the subset."""
        cube._variable_attrs = NetCDFBase._attrs_with_unit(md_arr)
        try:
            cube._scale = md_arr.GetScale()
            cube._offset = md_arr.GetOffset()
        except (RuntimeError, AttributeError):
            cube._scale = None
            cube._offset = None

    def _with_coordinate_refs(
        self,
        receivers: Sequence[str],
        *,
        add: tuple[str, ...] = (),
        remove: tuple[str, ...] = (),
    ) -> NetCDFBase:
        """Rewrite the CF `coordinates` attribute of `receivers`, on a copy of the store.

        The write side of the auxiliary-coordinate role pyramids already reads: CF says a
        variable is a coordinate of another by naming it in that other's `coordinates`
        attribute, `cf.classify_variables` parses exactly that, and `variable_names`
        filters itself by the roles it reports. So moving a name in or out of this
        attribute is what promotes or demotes it — nothing else has to be taught the
        partition.

        Non-mutating, like the rest of the structural members: `_writable_root_group`
        hands back an independent in-memory copy of the store, the attributes are rewritten
        on that, and the copy is wrapped as a new cube. The receiver this was called on is
        untouched.

        The root container is the only receiver that reaches here: both callers run
        `_assert_coordinate_partition` first, which refuses a `get_group` view because a CF
        reference is a relative name while a sub-group's arrays classify under
        group-qualified ones. So there is no view to re-derive on the way out.

        Each receiver keeps the references it already had: a name is appended only when it
        is not already there (so a repeated promotion is idempotent) and removed only when
        it is, and the attribute is deleted outright rather than left as an empty string
        when nothing is left to reference.

        Args:
            receivers: The data variables whose `coordinates` attribute to rewrite.
            add: Names to reference.
            remove: Names to stop referencing.

        Returns:
            NetCDFBase: A new cube whose store carries the rewritten references.
        """
        dataset, group = self._writable_root_group()
        for name in receivers:
            array = group.OpenMDArray(name)
            current = str(_read_attributes(array).get("coordinates") or "").split()
            kept = [ref for ref in current if ref not in remove]
            updated = [*kept, *[ref for ref in add if ref not in kept]]
            if updated != current:
                NetCDFBase._write_coordinate_refs(array, updated)
        result = NetCDF(dataset)
        result._inherit_cf_history(self)
        return result

    @staticmethod
    def _write_coordinate_refs(array: gdal.MDArray, refs: list[str]) -> None:
        """Put `refs` in `array`'s CF `coordinates` attribute, or take the attribute away.

        The existing attribute is **deleted before** the new one is created. `CreateAttribute`
        refuses a name the array already carries, and `write_attributes_to_md_array` logs and
        skips a refusal rather than raising — so writing over an existing `coordinates` was a
        silent no-op on the MEM driver (the netCDF driver happens to allow it). That broke
        exactly the cases where the attribute is edited rather than created: demoting one of
        several coordinates, and promoting a second one.

        An empty reference list is written as *no attribute* rather than as an empty string:
        `coordinates = ""` would still declare the attribute, and a store that has nothing to
        say about coordinates should not say it.

        Args:
            array: The data variable to write on.
            refs: The coordinate variable names it should reference.
        """
        if "coordinates" in {attr.GetName() for attr in array.GetAttributes()}:
            array.DeleteAttribute("coordinates")
        if refs:
            write_attributes_to_md_array(array, {"coordinates": " ".join(refs)})

    def _writable_root_group(self) -> tuple[gdal.Dataset, gdal.Group]:
        """Return a ``(dataset, working_group)`` pair that is safe to mutate.

        Always returns an **independent** in-memory ``MEM`` copy of the backing store,
        never ``self._raster`` itself. Two reasons: a file-backed netCDF root group is
        opened in "data mode", which rejects ``CreateMDArray`` / ``DeleteMDArray`` /
        ``CreateDimension``; and mutating an in-memory container in place would corrupt
        every other handle that shares the same ``gdal.Dataset`` — a ``get_group()`` view
        (a zero-copy view of its parent's raster) or a caller holding a reference to
        ``_raster`` (#143). The caller mutates the returned copy and swaps it in via
        :meth:`_replace_raster`, so external handles keep the pre-mutation state.

        For a ``get_group()`` view (``_group_path`` set) the returned group is the
        **sub-group** inside the writable copy, not its root — so
        ``set_variable`` / ``add_variable`` / ``rename_variable`` mutate the group
        the view reads from rather than the store root (ARC-12). ``_group_path`` is
        preserved across :meth:`_replace_raster`, so reads stay consistent with the
        write.

        Returns:
            tuple: The writable :class:`osgeo.gdal.Dataset` and its working group.
        """
        dst = gdal.GetDriverByName("MEM").CreateCopy("", self._raster, 0)
        group = dst.GetRootGroup()
        self._carry_scalars(self._raster.GetRootGroup(), group)
        if group is not None and self._group_path:
            for part in self._group_path.split("/"):
                group = group.OpenGroup(part)
                if group is None:
                    break
        return dst, group

    @property
    def _band_dim_names(self) -> tuple[str, ...]:
        """The band dimensions, in storage order."""
        return self._band_axes.names

    @property
    def _band_dim_sizes(self) -> tuple[int, ...]:
        """The lengths of the band dimensions."""
        return self._band_axes.sizes

    @property
    def _band_dim_values_map(self) -> Mapping[str, list[Any] | None]:
        """The coordinates of each band dimension, by its name; see `BandAxes.labels`."""
        return self._band_axes.labels

    @property
    def _band_dim_name(self) -> str | None:
        """The first band dimension, or `None`."""
        return self._band_axes.names[0] if self._band_axes.axes else None

    @property
    def _band_dim_values(self) -> list[Any] | None:
        """The coordinates of the first band dimension; see `BandAxes.first_labels`."""
        return self._band_axes.first_labels(self._band_count)

    @staticmethod
    def _copy_band_dim_metadata(dst: Any, src: Any) -> None:
        """Copy the band-dimension bookkeeping from `src` onto `dst`.

        The layout (`_band_axes`) cannot be changed, so both share it. `src`'s band-dimension
        units are resolved into `dst._band_dim_time_attrs`, so `dst` still decodes its stamps
        without a store of its own.

        Args:
            dst: The object to label, such as an operator result.
            src: The object whose band layout describes `dst`.
        """
        dst._band_axes = src._band_axes
        dst._band_dim_time_attrs = src._resolved_band_dim_time_attrs()

    def combine(
        self,
        other: Dataset,
        func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        band: int | None = None,
        no_data_value: Any = _DERIVE_NO_DATA,
    ) -> Dataset:
        """Combine two rasters cell by cell, keeping the operands' band dimensions.

        Delegates to `Dataset.analysis.combine`. Its engine, `_Analysis._combine`, checks the band
        layouts through `_combine_layout_source` once the grids and band counts are known to
        agree and before any pixel is read, then labels the result with the band dimensions —
        names, sizes and coordinates — through `_label_combined`, so a combined
        `(time, pressure_level)` variable can still be passed to `sel`, `isel` or anything else
        that reads that layout. The operators `+`, `-`, `*`, `/`, `<`, `<=`, `>` and `>=`
        between two variables reach this method, so they keep the labels too; `==` and `!=`
        stay Python's identity comparison and never get here. A scalar operand (`var * 2`,
        `2 - var`) reaches the same engine without passing through here, and keeps them as well.

        The labels come from this variable when it has them, and from `other` when only it
        does. What one operand lacks, the other supplies, so no label is lost to the order the
        operands are written in: a dimension without coordinates on one side takes the other
        side's coordinates with their time units, and agreeing coordinates without time units
        take the ones the other side has. Where both sides have agreeing coordinates, this
        variable's are kept, in its own units: hours `[0, 6]` plus days `[0, 0.25]` since one
        origin comes back as hours `[0, 6]`, the reverse as days `[0, 0.25]`, the same instants.

        The CF history is this variable's as well. `other`'s steps are not in the result.

        When both carry band dimensions, their names and sizes must match, or the planes do not
        pair up and the call is refused. Their coordinate values may differ: two cuts of one
        variable at different steps (`sel(time=6.0) - sel(time=0.0)`, a tendency
        `isel(time=slice(1, None)) - isel(time=slice(None, -1))`) combine, and a dimension
        whose coordinates disagree keeps its name and length but comes back without
        coordinates, since neither operand's stamps describe the result. `isel` still reaches
        it; `sel` by value on that dimension raises `ValueError`. Where both operands carry CF
        time units for a dimension and the units differ, the stamps are compared as decoded
        time instants, to the microsecond — hours `[0, 6]` and days `[0, 0.25]` since the same
        origin are one axis, while milliseconds `[0, 400]` and seconds `[0, 0.9]` are not. Only CF
        time units count: levels in `millibar` against levels in `hPa` compare their raw values,
        as every other case does. A coordinate-less dimension on either side is not compared.
        The check runs only when `band` is `None` and the two grids and band counts agree.

        A **broadcast** pair is the exception to all of the above: when one operand carries a
        single band it applies to every band of the other, so the layouts are not compared at
        all. The multi-band operand owns the result's dimensions, names, sizes and coordinates,
        whichever side it is on, and the one-band operand lends nothing — its single stamp
        cannot describe the result's planes. `cube * mask` and `mask * cube` therefore come
        back with the same layout.

        Two consequences of that rule are worth stating, because both used to be a
        band-count `ValueError` and now succeed:

        - A band dimension only the **one-band** operand has is **dropped**:
          `cube(time=3) * level_slice(level=1)` comes back tracking `time` alone. The
          result's three planes are the cube's three steps; the single `level` plane was
          applied to each of them and is not an axis of the answer.
        - When the multi-band operand is a plain raster — or a classic-mode container — it
          has no band dimensions to lend, so the result tracks **none**, even if the
          one-band operand had some. `mask(time=1) * scene(3 bands)` is three bands with no
          band dimensions, so `isel`, `sel`, `coords` and `to_xarray` do not apply to it,
          `concat` refuses it, and `broadcast_like` refuses it too. The alternative would be
          to keep `time` at length three, which would claim three time steps where the
          operands held one; an unlabelled result is the honest answer.

          Such a result **cannot be labelled afterwards** — `expand_dims` only adds a
          length-one axis and `assign_coords` needs an existing dimension — so broadcast
          the operands before combining them if the layout matters. And note what `to_file`
          does with it: it succeeds, writing **one variable per plane** (`Band1`, `Band2`,
          …), so a three-step cube reopens as three unrelated single-plane variables.

        Args:
            other: The second operand, on this variable's grid.
            func: Binary callable applied to the operands' matching cells.
            band: Zero-based band to combine, or `None` for every band. A single band
                cannot carry a multi-band layout, so passing one skips the layout check and
                leaves the result without band dimensions.
            no_data_value: Sentinel for the result, as documented on
                `Analysis.combine`. Left unset it is derived — NaN for a floating result,
                none at all for an integer result that masked nothing.

        Returns:
            Dataset: The combined raster, on this variable's grid and of this variable's
            class. When `band` is `None` it carries the band dimensions of whichever
            operand supplied them, with the coordinates and time units that operand lacks
            taken from the other.

        Raises:
            ValueError: `band` is `None`, both operands carry band dimensions, their grids
                and band counts agree, and their dimension names or sizes differ. Differing
                coordinate values are not refused. Operands whose band counts differ skip the
                check — a single band against *n* broadcasts, and any other pair is refused by
                `Dataset.analysis.combine` with its own message.
            AlignmentError: The operands do not share a grid, raised by `Dataset.analysis.combine`.
                A grid mismatch is reported as this whether or not the band layouts also
                disagree, since the layouts are only compared on a shared grid.

        Examples:
            - The combined variable can still be selected by coordinate:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> nc = NetCDFBase.from_array(
              ...     np.ones((2, 3, 4, 5)),
              ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326),
              ...     variable_name="t",
              ...     dims=ExtraDimensions(dims=[("time", [0.0, 6.0]), ("level", [1, 2, 3])]),
              ... )
              >>> var = nc.get_variable("t")
              >>> total = var.combine(var, np.add)
              >>> total._band_dim_names, total._band_dim_sizes
              (('time', 'level'), (2, 3))
              >>> total.sel(time=6.0).band_count
              3

              ```
            - Two steps of one variable subtract, and `time` comes back without coordinates:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> var = NetCDFBase.from_array(
              ...     np.arange(4.0).reshape(2, 2, 1, 1),
              ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
              ...     variable_name="t",
              ...     dims=ExtraDimensions(dims=[("time", [0.0, 6.0]), ("level", [1, 2])]),
              ... ).get_variable("t")
              >>> change = var.sel(time=6.0) - var.sel(time=0.0)
              >>> dict(change._band_dim_values_map)
              {'time': None, 'level': [1, 2]}
              >>> change.read_array().ravel().tolist()
              [2.0, 2.0]

              ```
            - An operand without `time` coordinates takes the other operand's, in either order:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> var = NetCDFBase.from_array(
              ...     np.arange(4.0).reshape(2, 2, 1, 1),
              ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
              ...     variable_name="t",
              ...     dims=ExtraDimensions(dims=[("time", [0.0, 6.0]), ("level", [1, 2])]),
              ... ).get_variable("t")
              >>> change = var.sel(time=6.0) - var.sel(time=0.0)
              >>> later = var.sel(time=6.0)
              >>> dict(change._band_dim_values_map)
              {'time': None, 'level': [1, 2]}
              >>> dict((change + later)._band_dim_values_map)
              {'time': [6.0], 'level': [1, 2]}
              >>> dict((later + change)._band_dim_values_map)
              {'time': [6.0], 'level': [1, 2]}
              >>> (change + later).sel(time=6.0).read_array().ravel().tolist()
              [4.0, 5.0]

              ```
            - Operands whose dimension names differ are refused:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> geo = GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326)
              >>> by_time = NetCDFBase.from_array(
              ...     np.ones((2, 4, 5)), geo_ref=geo, variable_name="t",
              ...     dims=ExtraDimensions(name="time", values=[0.0, 6.0]),
              ... ).get_variable("t")
              >>> by_step = NetCDFBase.from_array(
              ...     np.ones((2, 4, 5)), geo_ref=geo, variable_name="t",
              ...     dims=ExtraDimensions(name="step", values=[0.0, 6.0]),
              ... ).get_variable("t")
              >>> by_time.combine(by_step, np.add)  # doctest: +IGNORE_EXCEPTION_DETAIL
              Traceback (most recent call last):
                ...
              ValueError: the operands' band dimensions do not line up

              ```
        """
        return self.analysis.combine(
            other, func, band=band, no_data_value=no_data_value
        )

    def _combine_layout_source(
        self, other: Any, band: int | None
    ) -> tuple[NetCDFBase | None, list[str], NetCDFBase | None]:
        """Check the operands' band layouts for `_Analysis._combine` and name what to copy.

        Every route to a combined raster ends in `_Analysis._combine` — the `combine` facade,
        `analysis.combine` called directly, and every operator through `combine` or `_fold` — so
        the check and the labelling live here and in `_label_combined`, not on any one door.

        Args:
            other: The right operand, or `None` when a scalar operator folds this variable with
                itself (`_Analysis._fold`), which leaves no second layout to compare or fill from.
            band: The single band being combined, or `None` for all of them.

        Returns:
            tuple[NetCDFBase | None, list[str], NetCDFBase | None]: The operand whose layout describes
            the result, the dimensions whose coordinates the operands disagree on, and the
            partner `_label_combined` fills missing labels from: `other`, when this variable
            describes the result and `other` is a different `NetCDFBase` object that carries band
            dimensions too, else `None` (so `var + var` and a fold name none).
            `(None, [], None)` when a single band is combined, since one band cannot carry a
            multi-band layout.

        Raises:
            ValueError: As `_band_layout_source` raises.
        """
        layout: tuple[NetCDFBase | None, list[str], NetCDFBase | None] = (
            None,
            [],
            None,
        )
        if band is None:
            layout_source, disagreeing = self._band_layout_source(other)
            paired = (
                layout_source is self
                and other is not self
                and isinstance(other, NetCDFBase)
                and bool(other._band_dim_names)
                # A broadcast partner holds one plane; its single stamp cannot label the
                # result's n, so a broadcast result takes its labels from its owner alone.
                and other.band_count == self.band_count
            )
            layout = (layout_source, disagreeing, other if paired else None)
        return layout

    def _label_combined(self, result: Any, source: Any) -> None:
        """Copy the band layout and the history onto the raster `_Analysis._combine` built.

        The result also takes this variable's CF history, the left operand's for two of them.

        Dimensions the operands disagree on keep their name and length and lose their
        coordinates, and the units carried for them in `_band_dim_time_attrs`, since neither
        operand's stamps describe the result. Every other dimension takes its labels from
        whichever operand has them, so whether it comes back labelled, and which steps its
        labels name, does not depend on operand order: a dimension without coordinates on the
        layout source takes the partner's, with the partner's units, and agreeing coordinates
        without time units take the partner's units (`_fill_band_label`). Where both have
        agreeing coordinates, the layout source's raw values and units are kept, so hours
        `[0, 6]` and days `[0, 0.25]` since one origin keep whichever came first.

        Args:
            result: The combined raster.
            source: What `_combine_layout_source` returned: the source operand, the
                disagreeing dimensions, and the partner to fill missing labels from, or `None`.
        """
        layout_source, disagreeing, partner = source
        if isinstance(result, NetCDFBase):
            result._inherit_cf_history(self)
        NetCDFBase._label_result_bands(result, layout_source)
        labelled = (
            (disagreeing or partner is not None)
            and isinstance(result, NetCDFBase)
            and tuple(result._band_dim_names) == tuple(layout_source._band_dim_names)
        )
        if labelled:
            partner_units = (
                {} if partner is None else partner._resolved_band_dim_time_attrs()
            )
            for name in result._band_dim_names:
                if name in disagreeing:
                    result._band_axes = result._band_axes.labelled({name: None})
                    result._band_dim_time_attrs.pop(name, None)
                elif partner is not None:
                    NetCDFBase._fill_band_label(result, partner, name, partner_units)

    @staticmethod
    def _fill_band_label(
        result: NetCDFBase,
        partner: NetCDFBase,
        name: str,
        partner_units: dict[str, tuple[str, str]],
    ) -> None:
        """Give `result`'s dimension `name` the labels `partner` has and `result` lacks.

        Coordinates and their units travel together, so one operand's units never describe the
        other operand's stamps:

        - `result` has no coordinates and `partner` has them: take `partner`'s coordinates and
          `partner`'s units, or no units when `partner_units` has none for `name`;
        - both have coordinates (they agree, or `name` would have been unlabelled) and only
          `partner` carries units: take those units;
        - `partner` has no coordinates: leave `result` as it is, units included.

        Args:
            result: The labelled result, edited in place.
            partner: The operand that did not label `result`.
            name: The band dimension.
            partner_units: `partner`'s resolved units, `{dimension: (units, calendar)}`.
        """
        theirs = partner._band_dim_values_map.get(name)
        if theirs is not None and result._band_dim_values_map.get(name) is None:
            result._band_axes = result._band_axes.labelled({name: theirs})
            result._band_dim_time_attrs.pop(name, None)
            if name in partner_units:
                result._band_dim_time_attrs[name] = partner_units[name]
        elif (
            theirs is not None
            and name not in result._band_dim_time_attrs
            and name in partner_units
        ):
            result._band_dim_time_attrs[name] = partner_units[name]

    def _band_layout_source(self, other: Any) -> tuple[NetCDFBase | None, list[str]]:
        """The operand whose band dimensions describe a combined result, and where they disagree.

        Args:
            other: The second operand of `combine`, any raster; only a `NetCDFBase` carries
                band dimensions.

        Returns:
            tuple[NetCDFBase | None, list[str]]: The operand whose dimensions describe the result
            (`_band_layout_owner` — this variable when the counts agree and it has them, the
            multi-band operand when they broadcast, else `None`); and the dimensions whose
            coordinate values the two operands disagree on (empty unless both carry band
            dimensions on a shared grid with the same band count, so a broadcast pair
            reports none).

        Raises:
            ValueError: Both operands carry band dimensions, share a grid and a band count,
                and their dimension names or sizes differ. With differing grids or band counts
                the check is skipped, so `Dataset.analysis.combine` reports that more basic mismatch
                with its own error.
        """
        theirs = (
            other if isinstance(other, NetCDFBase) and other._band_dim_names else None
        )
        mine = self if self._band_dim_names else None
        disagreeing: list[str] = []
        if (
            mine is not None
            and theirs is not None
            and self.band_count == other.band_count
            and self.spatial.same_grid(other)
        ):
            difference = NetCDFBase._band_layout_difference(self, other)
            if difference is not None:
                raise ValueError(
                    f"the operands' band dimensions do not line up: {difference}. "
                    f"Select or rearrange one operand so both describe the same planes "
                    f"before combining them."
                )
            disagreeing = NetCDFBase._disagreeing_coordinates(self, other)
        return self._band_layout_owner(other, mine, theirs), disagreeing

    def _band_layout_owner(
        self, other: Any, mine: NetCDFBase | None, theirs: NetCDFBase | None
    ) -> NetCDFBase | None:
        """Which operand's band dimensions describe the combined result.

        With band counts that agree, this variable's layout wins when it has one, so the
        result keeps the left operand's dimensions and `other` only fills labels they lack.
        A **broadcast** pair is different: one operand holds a single plane, and a single
        plane's name, size and stamp cannot describe the *n* planes the result carries. So
        the operand that owns those planes owns the layout, whichever side it is on, and a
        one-band mask never relabels the scene it is applied to.

        Args:
            other: The right operand, or `None` for a fold (no second layout).
            mine: This variable when it carries band dimensions, else `None`.
            theirs: `other` when it is a `NetCDFBase` carrying band dimensions, else `None`.

        Returns:
            NetCDFBase | None: The operand describing the result, or `None` when neither does
            — including a broadcast whose multi-band side is a plain raster, which has no
            band dimensions to lend.
        """
        # Bare inequality, deliberately. `_check_combinable` is the one member that
        # reports a band-count mismatch, and `_band_layout_source` is documented to *skip*
        # its comparison for such a pair so that message is the one the caller sees —
        # a test pins that ordering. Conjoining `_broadcastable_bands` here reads as a
        # safety net but is not one: a 2-vs-3 pair that somehow arrived without the gate
        # would merely fall into the counts-agree branch instead. Raising here was worse
        # still, because it took the mismatch report away from `_check_combinable`.
        broadcast = isinstance(other, Dataset) and other.band_count != self.band_count
        if not broadcast:
            owner = mine if mine is not None else theirs
        elif self.band_count > other.band_count:
            owner = mine
        else:
            owner = theirs
        return owner

    @staticmethod
    def _band_layout_difference(left: NetCDFBase, right: NetCDFBase) -> str | None:
        """Describe how two operands' band dimension names or sizes disagree.

        Coordinate values are not compared here: operands that differ only in them still pair
        plane for plane, and `_disagreeing_coordinates` decides which dimensions lose them.

        Args:
            left: The left operand.
            right: The right operand.

        Returns:
            str | None: A phrase naming the mismatch — the names first, then the sizes — or
            `None` when both agree.
        """
        left_names, right_names = (
            tuple(left._band_dim_names),
            tuple(right._band_dim_names),
        )
        left_sizes, right_sizes = (
            tuple(left._band_dim_sizes),
            tuple(right._band_dim_sizes),
        )
        difference = None
        if left_names != right_names:
            difference = f"{list(left_names)} against {list(right_names)}"
        elif left_sizes != right_sizes:
            difference = (
                f"sizes {dict(zip(left_names, left_sizes))} against "
                f"{dict(zip(right_names, right_sizes))}"
            )
        return difference

    @staticmethod
    def _disagreeing_coordinates(left: NetCDFBase, right: NetCDFBase) -> list[str]:
        """The band dimensions whose coordinate values name different steps on the two operands.

        Expects the two layouts to agree in names and sizes. A dimension without coordinates on
        either side is skipped. When both operands find CF time units for a dimension (the
        nearest pair `_time_attr_candidates` yields) and the `(units, calendar)` pairs differ,
        its stamps are compared as decoded time instants, to the microsecond — hours `[0, 6]`
        and days `[0, 0.25]` since one origin agree, the same raw hours since two origins do
        not — and a stamp that will not decode counts as a disagreement. Otherwise — units on one
        side or neither, the same pair on both, or units that are not time units (`millibar`
        against `hPa`), which are never candidates — the raw values are compared with
        `_same_coordinates`. One object passed as both operands (`var + var`) agrees with itself
        at once, without looking up any units.

        Args:
            left: The left operand.
            right: The right operand.

        Returns:
            list[str]: The disagreeing dimensions, in the operands' order.

        Examples:
            - Hours and days since one origin name the same instants; other hours do not:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> def variable(stamps, units):
              ...     var = NetCDFBase.from_array(
              ...         np.ones((2, 1, 1)),
              ...         geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
              ...         variable_name="t",
              ...         dims=ExtraDimensions(name="time", values=stamps),
              ...     ).get_variable("t")
              ...     var._band_dim_time_attrs = {"time": (units, "standard")}
              ...     return var
              >>> hours = variable([0.0, 6.0], "hours since 2000-01-01")
              >>> days = variable([0.0, 0.25], "days since 2000-01-01")
              >>> NetCDFBase._disagreeing_coordinates(hours, days)
              []
              >>> later = variable([0.0, 12.0], "hours since 2000-01-01")
              >>> NetCDFBase._disagreeing_coordinates(hours, later)
              ['time']

              ```
        """
        disagreeing: list[str] = []
        # An operand agrees with itself: `var + var` and `var.combine(var, ...)` pass one object
        # twice. A scalar operator's fold never gets here: `_Analysis._combine` hands the hook no
        # other operand.
        for name in () if left is right else left._band_dim_names:
            left_values = left._band_dim_values_map.get(name)
            right_values = right._band_dim_values_map.get(name)
            if left_values is None or right_values is None:
                continue
            left_units = next(iter(left._time_attr_candidates(name)), None)
            right_units = next(iter(right._time_attr_candidates(name)), None)
            if left_units is None or right_units is None or left_units == right_units:
                agree = _same_coordinates(left_values, right_values)
            else:
                # To the microsecond, the finest step the converters resolve: sub-second axes are
                # real (a nanoseconds axis is decoded at microsecond resolution).
                instant = "%Y-%m-%d %H:%M:%S.%f"
                left_labels = left._decode_time_labels(
                    name, list(left_values), instant, strict=False
                )
                right_labels = right._decode_time_labels(
                    name, list(right_values), instant, strict=False
                )
                agree = left_labels is not None and left_labels == right_labels
            if not agree:
                disagreeing.append(name)
        return disagreeing

    @staticmethod
    def _label_result_bands(result: Any, source: NetCDFBase | None) -> None:
        """Copy `source`'s band dimensions onto an operator result that can carry them.

        Nothing is copied when `source` is `None`, when `result` is not a `NetCDFBase` (such as
        `NotImplemented` or a plain `Dataset`), or when the two band counts differ, so a
        single-band `combine(..., band=0)` result stays unlabelled.

        Args:
            result: What the operator or `combine` returned.
            source: The operand whose layout describes the result, or `None`.
        """
        if (
            source is not None
            and isinstance(result, NetCDFBase)
            and result.band_count == source.band_count
        ):
            NetCDFBase._copy_band_dim_metadata(result, source)

    def _replace_raster(self, new_raster: gdal.Dataset):
        """Replace the internal GDAL dataset, flushing the old one if different.

        Re-derives all base-class state (geotransform, CRS, band info, etc.)
        without resetting NetCDFBase-specific flags (_is_md_array, _is_subset). The
        previous raster is only flushed, never closed: a caller still holding the
        old handle (or a ``get_group()`` view of it) must keep a valid, unmutated
        dataset, which is why the variable-mutation ops copy-and-swap instead of
        mutating in place (#143). Do not change this to close the old raster.

        The geotransform and cell size re-derived here are `new_raster`'s, which is not the grid
        a collapsed spatial axis was stamped with, so `_restore_stamped_grid` puts a stamp back
        over them. A copying `add_variable` on a weighted result is the route that needs it.
        """
        old = self._raster
        # Unlike `_update_inplace`, this flush is strict (not routed through the
        # best-effort `_flush_prior_handle`): the old handle here is *not* dropped
        # -- it is only flushed, never closed, because a caller may still hold it
        # or a `get_group()` view of it (#143, see the docstring). A flush failure
        # on a surviving handle means uncommitted writes a caller can still read,
        # so it must surface rather than be swallowed.
        if old is not None and old is not new_raster:
            old.FlushCache()
        # RasterBase state
        self._raster = new_raster
        if new_raster is not self._store_raster:
            self._store_raster = None
        self._derived_geotransform = None
        self._geotransform = new_raster.GetGeoTransform()
        self._cell_size = GeoTransform(*self._geotransform).cell_size
        self._restore_stamped_grid()
        self._file_name = new_raster.GetDescription()
        # Clear the borrowed container CRS *before* re-deriving the EPSG: it is
        # keyed to the variables behind the OLD raster, and `_get_epsg` reads
        # through it, so re-deriving first would just re-cache the stale answer.
        self._container_crs_cache = None
        self._crs_cache = None
        self.__dict__.pop("_cf_crs_cache", None)
        self._epsg = self._get_epsg()
        self._epsg_resolved = True
        self._rows = new_raster.RasterYSize
        self._columns = new_raster.RasterXSize
        self._band_count = new_raster.RasterCount
        self._block_size = [
            new_raster.GetRasterBand(i).GetBlockSize()
            for i in range(1, self._band_count + 1)
        ]
        # Dataset state
        self._no_data_value = [
            new_raster.GetRasterBand(i).GetNoDataValue()
            for i in range(1, self._band_count + 1)
        ]
        self._band_names = self._get_band_names()
        self._band_units = [
            new_raster.GetRasterBand(i).GetUnitType()
            for i in range(1, self._band_count + 1)
        ]
        # Invalidate caches
        self._cached_variables = None
        self._cached_meta_data = None

    def _invalidate_caches(self):
        """Invalidate cached variables and metadata."""
        self._cached_variables = None
        # Derived from `lon` / `lat`, so it belongs with the rest of the
        # derived state rather than only at the sites that reassign
        # `_geotransform` directly.
        self._derived_geotransform = None
        self._cached_meta_data = None
        # Clear the per-variable geostationary geotransform cache too: it is keyed by
        # variable name and derived from the backing geometry, so it must not survive a
        # raster swap / in-place update that could change that geometry (latent staleness).
        self._geostationary_gt_cache = {}
        # Same reasoning for the borrowed container CRS: it is derived from the
        # variables behind the old raster, so a swap must not carry it over.
        self._container_crs_cache = None
        self._crs_cache = None
        self.__dict__.pop("_cf_crs_cache", None)
        # Clear the memoised EPSG rather than re-deriving it here: eager
        # re-derivation walks every variable again and immediately re-fills the
        # cache this method just invalidated. The `epsg` property resolves it on
        # the next read instead.
        self._epsg = None
        self._epsg_resolved = False

    @property
    def is_subset(self) -> bool:
        """Whether this object represents a single-variable subset.

        Returns:
            bool: True if the dataset is a variable subset extracted
                via `get_variable()`.
        """
        return self._is_subset

    @property
    def is_md_array(self) -> bool:
        """Whether this dataset was opened in multidimensional mode.

        Returns:
            bool: True if the dataset was opened via
                `gdal.OF_MULTIDIM_RASTER` and supports groups,
                MDArrays, and dimensions.
        """
        return self._is_md_array

    def to_file(  # type: ignore[override]
        self,
        path: str | Path,
        **kwargs: Any,
    ) -> None:
        """Save the dataset to disk.

        For `.nc` / `.nc4` files the full multidimensional structure
        (groups, dimensions, variables, attributes) is preserved via
        `CreateCopy` with the netCDF driver, and so are the variables
        without a dimension, such as the member of an ensemble. For other
        extensions (e.g. `.tif`), the parent `Dataset.io.to_file` is used —
        but only on variable subsets, not on root MDIM containers.

        Args:
            path: Destination file path. The extension determines the
                output driver (`.nc` -> netCDF, `.tif` -> GeoTIFF, etc.).
            **kwargs: The options of `Dataset.io.to_file`, forwarded to it
                for every other format. A `.nc` write accepts `band`, `lock`
                and `reopen`, which do not affect it, and warns that
                `tile_length` is ignored. An explicit `driver` beats the
                extension.

        Raises:
            RuntimeError: If the netCDF `CreateCopy` call fails.
            TypeError: If an option is not one `to_file` has.
            ValueError: If a `.nc` write is given `compute=False` or
                `creation_options`, neither of which it can honour.
            ValueError: If a root MDIM container is saved to a non-NC
                extension (use `.nc` or extract a variable first).

        Warns:
            UserWarning: In a `.nc` file, the labels of a dimension neither
                rise nor fall all the way, which CF requires. They are
                written as they are.
            UserWarning: A variable without a dimension cannot be copied. The
                rest is written.

        Examples:
            - Labels in an order of their own are written, with a warning:

              ```python
              >>> import tempfile, warnings
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF
              >>> members = NetCDF.from_array(
              ...     np.arange(12.0).reshape(3, 2, 2),
              ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
              ...     variable_name="t",
              ...     dims=ExtraDimensions(name="member", values=[3, 1, 2]),
              ... )
              >>> path = tempfile.mkdtemp() + "/members.nc"
              >>> with warnings.catch_warnings(record=True) as caught:
              ...     warnings.simplefilter("always")
              ...     members.to_file(path)
              >>> print(str(caught[0].message).split(",")[0])
              the labels of 'member' neither rise nor fall all the way
              >>> NetCDF.read_file(path).sel(member=1).get_variable("t").read_array().tolist()
              [[[4.0, 5.0], [6.0, 7.0]]]

              ```
        """
        self.io._save(path, **kwargs)

    def _single_variable_container(self) -> NetCDFBase:
        """Rebuild this single-variable subset as a one-variable multidim container.

        A variable subset carries a classic N-band raster as its write source, so
        writing it to netCDF names the bands `Band1..BandN` and drops the
        variable's name and band dimensions (#1860). Rebuilding it with
        `from_array` + `_carry_variable_attrs` — the same recipe the container
        fan-out's first-variable arm uses — produces a container whose write
        source is the named multidim root, so the name and band dims survive.

        Returns:
            NetCDFBase: A one-variable container holding this variable's data,
            name, band dimensions with their time units and calendar, no-data
            sentinel, packing and CF history.
        """
        name = self._source_var_name or "data"
        var_arr = self.read_array(unpack=False, squeeze=True)
        if var_arr.ndim == 2 and self._band_dim_name is not None:
            var_arr = np.expand_dims(var_arr, axis=0)
        var_arr = unflatten_band_axes(
            var_arr, self._band_dim_names, self._band_dim_sizes
        )
        extra_dims = (
            [(dim, self._band_dim_values_map.get(dim)) for dim in self._band_dim_names]
            if self._band_dim_names
            else None
        )
        container = NetCDFBase.from_array(
            var_arr,
            geo_ref=GeoReference(
                geo=self.geotransform, epsg=crs_spec(self.epsg, self.crs)
            ),
            no_data_value=NetCDFBase._storable_no_data(self.no_data_value, var_arr),
            variable_name=name,
            dims=ExtraDimensions(
                dims=extra_dims,
                attrs=NetCDFBase._source_dim_attrs(self, self._band_dim_names),
            ),
        )
        NetCDFBase._carry_variable_attrs(container, name, self)
        container._inherit_cf_history(self)
        # Only a change of form: what an untouched variable does not write, this does not either.
        container._cf_history_inherited = self._cf_history_inherited
        return container

    @staticmethod
    def _carry_scalars(source: gdal.Group | None, target: gdal.Group | None) -> None:
        """Add the variables without a dimension that a copy of `source` left out.

        GDAL lists such a variable only when it is asked to, so neither `CreateCopy` from a file
        nor a loop over `GetMDArrayNames()` brings it along. The groups below are done as well. One
        that the copy lacks is made when it has such a variable.

        A grid mapping variable is left out: GDAL writes the one that it links to the variables. So
        is a scalar whose name a dimension of the copy has taken.

        Args:
            source: The group that was copied, or `None` for a store without groups.
            target: Its copy, which must take new variables.

        Warns:
            UserWarning: A variable cannot be copied. The others are.
        """
        if source is None or target is None:
            return
        refused = NetCDFBase._copy_missing_scalars(source, target)
        if refused:
            warnings.warn(
                f"{len(refused)} variable(s) without a dimension could not be copied: "
                f"{'; '.join(refused)}",
                stacklevel=_caller_stacklevel(),
            )
        for name in source.GetGroupNames() or []:
            below = source.OpenGroup(name)
            if _has_scalars(below):
                known = name in (target.GetGroupNames() or [])
                NetCDFBase._carry_scalars(
                    below, target.OpenGroup(name) if known else target.CreateGroup(name)
                )

    @staticmethod
    def _copy_missing_scalars(source: gdal.Group, target: gdal.Group) -> list[str]:
        """Copy the scalars of one group whose names are free in the other.

        Args:
            source: The group that has them.
            target: The group that gets them. A dimension takes a name as a variable does.

        Returns:
            list[str]: What could not be copied, each with the reason.
        """
        taken = {
            *(target.GetMDArrayNames(_WITH_SCALARS) or []),
            *(one.GetName() for one in target.GetDimensions() or []),
        }
        refused = []
        for name in _scalar_names(source):
            if name in taken:
                continue
            try:
                NetCDFBase._recreate_md_array(
                    target, name, source.OpenMDArray(name), []
                )
            except (RuntimeError, TypeError, ValueError) as exc:
                refused.append(f"{name!r}: {exc}")
        return refused

    def _write_netcdf(self, path: Path) -> None:
        """Write this dataset to a netCDF file, preserving the declared (or absent) convention.

        Uses GDAL's ``CreateCopy`` and falls back to a manual multidim copy when that raises on some
        dimension layouts (#584), then strips any writer-injected ``Conventions`` if the source declared
        none (#583).
        """
        source_conventions = self.global_attributes.get("Conventions")
        # Resolved before the `try`, not inside it: materialising is not part of
        # the operation whose RuntimeError the fallback below is meant to catch,
        # and a failure to materialise should surface rather than be mistaken
        # for the dimension-layout problem the manual copy exists to work around.
        source = self._copy_source
        warn_of_unordered(unordered_coordinates(source.GetRootGroup()))
        band_axes = band_axis_attributes(self._working_group())
        try:
            dst = gdal.GetDriverByName("netCDF").CreateCopy(str(path), source, 0)
        except RuntimeError:
            # GDAL's netCDF CreateCopy raises on some dimension layouts (re-declaring a dimension
            # name, #584). Fall back to a manual multidim copy that creates each dimension once.
            self._remove_path(path)
            self._manual_netcdf_copy(path)
        else:
            if dst is None:
                raise RuntimeError(f"Failed to save NetCDF to {path}")
            self._carry_scalars(source.GetRootGroup(), dst.GetRootGroup())
            dst.FlushCache()
            dst = None
        self._restore_band_axes(path, band_axes)
        if source_conventions is None:
            self._strip_injected_conventions(path)
        # CF `history` provenance (#1706): CreateCopy carries the source's stale root
        # `history`; overwrite it with the resolved chain (seed + any mutating-op lines,
        # or a hand-set override) so a write-back preserves and extends the lineage.
        self._stamp_history_onto_file(path)

    @staticmethod
    def _restore_band_axes(
        path: str | Path, attributes: dict[str, dict[str, Any]]
    ) -> None:
        """Undo, in a just-written netCDF file, what GDAL wrote on a band dimension called `lat`.

        Args:
            path: The file.
            attributes: What `band_axis_attributes` gave for the container written.
        """
        if attributes:
            written = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
            restore_coordinate_attributes(written.GetRootGroup(), attributes)
            written.FlushCache()

    def _stamp_history_onto_file(self, path: str | Path) -> None:
        """Write the resolved CF `history` chain onto a just-written netCDF file (#1706).

        No-op when :meth:`_history_to_write` is empty, so a pristine cube keeps no
        ``history`` key. Opens the file in update mode and upserts the single root
        ``history`` attribute, mirroring :meth:`_strip_injected_conventions`.
        """
        history = self._history_to_write()
        if not history:
            return
        ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
        if ds is None:
            return
        rg = ds.GetRootGroup()
        if rg is not None:
            try:
                write_single_attr(rg, "history", history, overwrite=True)
            except RuntimeError:
                pass  # driver may refuse attribute upsert — leave the copied value
        rg = None
        ds.FlushCache()
        ds = None
        gc.collect()

    @staticmethod
    def _remove_path(path: Path) -> None:
        """Delete a (possibly GDAL-locked) file, retrying once after a GC pass."""
        if not path.exists():
            return
        try:
            path.unlink()
        except OSError:
            gc.collect()
            path.unlink()

    def _manual_netcdf_copy(self, path: str | Path) -> None:
        """Write this container to netCDF by copying each variable explicitly.

        Fallback for files where GDAL's ``CreateCopy`` raises while re-declaring dimensions (#584).
        Each dimension is created once via ``_add_md_array_to_group`` -> ``_resolve_dst_dimensions``.
        Root-level variables and global attributes only; hierarchical groups are not handled here
        (those files copy fine through ``CreateCopy``), so this raises if the source has subgroups.
        """
        src_rg = self._working_group()
        if src_rg is None:
            raise RuntimeError(
                "manual netCDF copy requires a multidimensional container"
            )
        if src_rg.GetGroupNames():
            raise RuntimeError(
                f"manual netCDF copy of {path} does not support hierarchical groups"
            )
        dst = gdal.GetDriverByName("netCDF").CreateMultiDimensional(
            str(path), ["FORMAT=NC4"]
        )
        dst_rg = dst.GetRootGroup()
        self._copy_md_array_attributes(src_rg, dst_rg)
        for var_name in src_rg.GetMDArrayNames():
            array = src_rg.OpenMDArray(var_name)
            # One store copied whole, so one name is one dimension and no dates are compared. They
            # could not be: in a netCDF file being written GDAL gives the first 1-D array on a
            # dimension as its coordinate, whatever that array holds.
            same = {one.GetFullName(): one.GetName() for one in array.GetDimensions()}
            self._add_md_array_to_group(dst_rg, var_name, array, follow=same)
        self._carry_scalars(src_rg, dst_rg)
        dst_rg = None
        dst.FlushCache()
        dst = None
        gc.collect()

    @staticmethod
    def _md_array_to_numpy(md_arr):
        """Read an MDArray to numpy, using the list-based ``Read()`` for string arrays.

        GDAL's SWIG ``ReadAsArray`` raises ("String buffer data type not supported") on string MDArrays,
        so character coordinate/data variables are read via ``Read()`` and wrapped as a numpy array (#586,
        same limitation handled in ``_add_md_array_to_group`` for #565).
        """
        if md_arr.GetDataType().GetClass() == gdal.GEDTC_STRING:
            return np.array(md_arr.Read())
        return md_arr.ReadAsArray()

    @staticmethod
    def _strip_injected_conventions(path: str | Path) -> None:
        """Delete a writer-injected ``Conventions`` global attribute from a just-written netCDF file.

        GDAL's netCDF driver adds a default ``Conventions`` (e.g. ``CF-1.6``) on write when the source
        declares none. Callers use this to keep a no-convention file from being relabelled as CF (#583).
        """
        ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
        if ds is None:
            return
        rg = ds.GetRootGroup()
        if rg is not None and any(
            a.GetName() == "Conventions" for a in rg.GetAttributes()
        ):
            try:
                rg.DeleteAttribute("Conventions")
            except RuntimeError:
                pass  # driver may not support attribute deletion — leave it
        rg = None
        ds.FlushCache()
        ds = None
        gc.collect()

    def copy(self, path: str | Path | None = None) -> NetCDFBase:
        """Create a deep, standalone copy of this dataset.

        The copy keeps this instance's concrete type (a container copies to a
        `NetCDF`, a variable to a `Variable`) and its CF packing metadata
        (`scale` / `offset` / variable attributes / band-dim layout). It
        is **independent**, though: a copied variable is a self-contained classic raster, not
        a live subset of the original's parent, so `is_subset` is `False` and it carries
        no `_parent_nc` / `_source_var_name`. That keeps pickling sound — a copy
        reconstructs from its own data rather than reaching back into the parent store.

        Args:
            path: Destination file path. If None, the copy is created
                in memory using the MEM driver. Defaults to None.

        Returns:
            NetCDFBase: A new, standalone NetCDFBase object (same concrete subclass as `self`). A
            container has its variables without a dimension as well, in memory and in a file.

        Raises:
            RuntimeError: If `CreateCopy` fails.

        Warns:
            UserWarning: With a `path`, as :meth:`to_file` warns for a `.nc` file.
        """
        if path is None:
            path = ""
            driver = "MEM"
        else:
            driver = "netCDF"
            warn_of_unordered(unordered_coordinates(self._copy_source.GetRootGroup()))

        src = gdal.GetDriverByName(driver).CreateCopy(str(path), self._copy_source)
        if src is None:
            raise RuntimeError(f"Failed to copy NetCDF dataset to '{path}'")
        self._carry_scalars(self._copy_source.GetRootGroup(), src.GetRootGroup())
        if driver == "netCDF" and src.GetRootGroup() is not None:
            restore_coordinate_attributes(
                src.GetRootGroup(), band_axis_attributes(self._working_group())
            )
        # Preserve both the concrete type AND the variable-subset / origin identity: a copy
        # of a container is a container; a copy of a variable is a usable variable subset.
        # The fresh CreateCopy would otherwise reset these flags through __init__ (defaulting
        # open_as_multi_dimensional=True, _is_subset=False), so re-open in the source's mode
        # and carry the subset/origin + cached variable metadata over.
        # A copied variable subset is a standalone single-variable *classic* raster (its
        # backing is the materialized AsClassicDataset view), not an MDIM store — so it must
        # open classic. A container copy keeps the container's MDIM/classic mode.
        copy_is_md = self._is_md_array and not self._is_subset
        result = type(self)(src, access="write", open_as_multi_dimensional=copy_is_md)
        # A copy is an INDEPENDENT, materialized dataset: its data no longer lives at
        # parent_file::source_var_name, so it must NOT inherit the subset/origin identity
        # that __reduce__ uses to reconstruct (that would pickle-reconstruct from the PARENT,
        # silently reading the wrong data, or fail on a self-contained copy whose band names
        # differ). It keeps its concrete type and CF packing metadata, but is standalone.
        result._is_subset = False
        result._parent_nc = None
        result._source_var_name = None
        result._rebuilt_in_memory = False
        result._md_array_dims = self._md_array_dims
        result._geostationary_scaled = self._geostationary_scaled
        result._variable_attrs = self._variable_attrs
        result._axis_names = self._axis_names
        result._scale = self._scale
        result._offset = self._offset
        NetCDFBase._copy_band_dim_metadata(result, self)
        result._inherit_cf_history(self)
        return result

    @staticmethod
    def _create_dimension(
        group: gdal.Group,
        dim_name: str,
        dtype,
        values: np.ndarray,
        dim_type=None,
        set_indexing: bool = True,
        is_geographic: bool | None = True,
        units: str | None = None,
        cf_attrs: dict[str, str] | None = None,
    ) -> gdal.Dimension:
        """Create a dimension with its coordinate array and CF attributes.

        Args:
            group: GDAL root group.
            dim_name: Dimension name.
            dtype: GDAL ExtendedDataType.
            values: Coordinate values.
            dim_type: GDAL dimension type constant.
            set_indexing: If True, call SetIndexingVariable (works
                on MEM driver). If False, skip it (required for
                netCDF driver which doesn't support it).
            is_geographic: If True, coordinate units are degrees; if False,
                metres; if `None`, the CRS is unknown and only the axis role
                is written (no units or standard_name). Defaults to True.
            units: The units that the caller is going to write. They decide whether a
                dimension called `time` is a time axis; this does not write them.
            cf_attrs: The CF attributes to write. `None` takes those that go with `dim_name`.

        Returns:
            gdal.Dimension
        """
        dim = group.CreateDimension(dim_name, dim_type, None, values.shape[0])
        coord_arr = group.CreateMDArray(dim_name, [dim], dtype)
        if dtype.GetClass() == gdal.GEDTC_STRING:
            # A string MDArray takes a Python list of `str`; a NumPy string array sent
            # through `Write` is force-cast to float64 by the SWIG binding and raises. This
            # is the channel `interop` uses for a text coordinate (#565, #1181).
            coord_arr.Write(np.asarray(values).astype(str).tolist())
        else:
            coord_arr.Write(values)
        if set_indexing:
            dim.SetIndexingVariable(coord_arr)
        if cf_attrs is None:
            cf_attrs = build_coordinate_attrs(dim_name, is_geographic, units)
        if cf_attrs:
            write_attributes_to_md_array(coord_arr, cf_attrs)
        return dim

    @staticmethod
    def create_main_dimension(
        group: gdal.Group, dim_name: str, dtype: Any, values: np.ndarray
    ) -> gdal.Dimension:
        """Create a NetCDF dimension with an indexing variable.

        The dimension type is inferred from `dim_name`:
        `y`/`lat`/`latitude` -> horizontal Y,
        `x`/`lon`/`longitude` -> horizontal X,
        `bands`/`time` -> temporal.

        The dimension is registered in the group together with a matching MDArray that
        stores the coordinate values. When `dtype` is a string `ExtendedDataType`
        (`gdal.ExtendedDataType.CreateString()`) a text coordinate axis — WRF's `Time` of
        `'2000-01-24_12:00:00'` stamps, a scenario name — is written through the GDAL string
        channel (a Python list of `str`); a NumPy string array sent straight to `Write` is
        force-cast to float64 by the SWIG binding and would raise (#1181).

        Args:
            group: Root group (or sub-group) of the multidimensional dataset.
            dim_name: Name of the dimension to create.
            dtype: GDAL `ExtendedDataType` for the indexing variable — a numeric type for a
                numeric axis, or `gdal.ExtendedDataType.CreateString()` for a text axis.
            values: Coordinate values for the dimension; numeric or text to match `dtype`.

        Returns:
            gdal.Dimension: The newly created dimension.

        Examples:
            - Create a numeric coordinate axis and read the stored values back:
                ```python
                >>> import numpy as np
                >>> from osgeo import gdal
                >>> from pyramids.netcdf import NetCDFBase
                >>> ds = gdal.GetDriverByName("MEM").CreateMultiDimensional("mem")
                >>> group = ds.GetRootGroup()
                >>> f64 = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
                >>> dim = NetCDFBase.create_main_dimension(group, "time", f64, np.array([0.0, 1.0, 2.0]))
                >>> dim.GetSize()
                3
                >>> group.OpenMDArray("time").ReadAsArray().tolist()
                [0.0, 1.0, 2.0]

                ```
            - Create a text coordinate axis (e.g. WRF `Time` stamps) via the string channel:
                ```python
                >>> import numpy as np
                >>> from osgeo import gdal
                >>> from pyramids.netcdf import NetCDFBase
                >>> ds = gdal.GetDriverByName("MEM").CreateMultiDimensional("mem")
                >>> group = ds.GetRootGroup()
                >>> sdt = gdal.ExtendedDataType.CreateString()
                >>> stamps = np.array(["2000-01-24_12:00:00", "2000-01-24_18:00:00"])
                >>> dim = NetCDFBase.create_main_dimension(group, "Time", sdt, stamps)
                >>> dim.GetSize()
                2
                >>> group.OpenMDArray("Time").Read()
                ['2000-01-24_12:00:00', '2000-01-24_18:00:00']

                ```
        """
        if dim_name in ["y", "lat", "latitude"]:
            dim_type = gdal.DIM_TYPE_HORIZONTAL_Y
        elif dim_name in ["x", "lon", "longitude"]:
            dim_type = gdal.DIM_TYPE_HORIZONTAL_X
        elif dim_name in ["bands", "time"]:
            dim_type = gdal.DIM_TYPE_TEMPORAL
        else:
            dim_type = None
        _make_room(group, dim_name)
        dim = group.CreateDimension(dim_name, dim_type, None, values.shape[0])
        x_values = group.CreateMDArray(dim_name, [dim], dtype)
        if dtype.GetClass() == gdal.GEDTC_STRING:
            # A string MDArray takes a Python list of `str`; a NumPy string array through
            # `Write` is force-cast to float64 by the SWIG binding and raises (#1181).
            x_values.Write(np.asarray(values).astype(str).tolist())
        else:
            x_values.Write(values)
        dim.SetIndexingVariable(x_values)
        return dim

    @classmethod
    def from_array(
        cls,
        arr: np.ndarray,
        *,
        geo_ref: GeoReference,
        no_data_value: Any | list = DEFAULT_NO_DATA_VALUE,
        path: str | Path | None = None,
        variable_name: str | None = None,
        dims: ExtraDimensions | None = None,
        encoding: Encoding | None = None,
        attrs: CFAttributes | None = None,
        spatial_names: tuple[str, str] | None = None,
    ) -> NetCDF:
        """Build a :class:`NetCDF` from a NumPy array.

        Declared with the engine's real parameters rather than `*args,
        **kwargs`. The bare form made an incompatible override invisible to
        static checkers, which is how this constructor came to accept a
        different keyword set from its own base class unnoticed.

        The return type is :class:`NetCDF`, not `cls`: this always builds a
        container regardless of the subtype it is invoked on. `NetCDF` adds
        no public API over :class:`NetCDFBase`, so nothing is lost — but the
        annotation now says so instead of implying `cls` is honoured.

        Args:
            arr: The array to wrap. 2-D is `(rows, cols)`; the leading axes of
                a 3-D+ array are the non-spatial dimensions described by
                `dims`.
            geo_ref: How the array maps to space — an affine `geo` transform,
                or a `top_left_corner` + `cell_size`, plus the `epsg`.
                Required and keyword-only, exactly as on
                :meth:`pyramids.dataset.Dataset.from_array`; that shared core
                is what lets one caller build either class.
            no_data_value: Sentinel marking cells outside the domain.
            path: Destination. Unlike
                :meth:`pyramids.dataset.Dataset.from_array`, the extension does
                not choose the format here: this builds a multidimensional
                store, which only the netCDF driver can carry, so `None`
                (default) builds it in memory and any path writes netCDF. The
                extension is validated rather than obeyed — it must name netCDF
                (`.nc`, or its `.nc4` alias), and one naming another format
                raises instead of writing netCDF bytes under a misleading name.
            variable_name: Name for the created variable. Defaults to
                `"data"`. With a path, such as `sensor/w`, it is the variable
                `w` in the group `sensor`.
            dims: Non-spatial (time / level / …) dimensions of a 3-D+ array.
                Ignored for 2-D arrays.
            encoding: On-disk write options (chunking, compression); effective
                only with a `path`.
            attrs: CF global attributes.
            spatial_names: `(row, column)` names for the two spatial dimensions.
                `None` (default) names them `y` / `x`, or `yc` / `xc` where a
                dimension in `dims` has that name; a rebuild passes the source
                store's own so a result keeps `latitude` / `longitude` (#1180).
                Two distinct non-empty strings that name no dimension of `dims`, or
                a `ValueError`.

        Returns:
            NetCDF: The newly created store.

        Raises:
            ValueError: `geo_ref` carries neither a `geo` nor a complete
                `top_left_corner` + `cell_size` pair; `spatial_names` is not
                two distinct non-empty strings, or names a dimension of `dims`; or
                `dims.attrs` is keyed by a dimension this array does not have.
            DriverNotExistError: `path` has no extension, or one the driver
                catalog does not know.
            FileFormatNotSupportedError: `path`'s extension names a driver
                other than netCDF (e.g. `"out.tif"`). Build the raster with
                :meth:`pyramids.dataset.Dataset.from_array` to write that
                format.

        Warns:
            UserWarning: With a `path`, the labels of a dimension neither rise
                nor fall all the way, which CF requires. They are written as
                they are.

        Examples:
            - The grid is named `y` / `x` unless the caller says otherwise, and
              `spatial_names` is how a rebuild keeps the source store's own names:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import GeoReference, NetCDFBase
                >>> cells = np.arange(4.0).reshape(2, 2)
                >>> geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326)
                >>> sorted(NetCDFBase.from_array(cells, geo_ref=geo_ref, variable_name="t").dimension_names)
                ['x', 'y']
                >>> named = NetCDFBase.from_array(
                ...     cells,
                ...     geo_ref=geo_ref,
                ...     variable_name="t",
                ...     spatial_names=("latitude", "longitude"),
                ... )
                >>> sorted(named.dimension_names)
                ['latitude', 'longitude']

                ```
            - A band dimension declares the CF units it is given, and they survive the
              write — which is what lets the written file decode its own stamps:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
                >>> cube = NetCDFBase.from_array(
                ...     np.arange(8.0).reshape(2, 2, 2),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
                ...     variable_name="t",
                ...     dims=ExtraDimensions(
                ...         name="time",
                ...         values=[0.0, 6.0],
                ...         attrs={"time": {"units": "hours since 2000-01-01", "calendar": "standard"}},
                ...     ),
                ... )
                >>> cube.get_variable("t")._resolved_band_dim_time_attrs()
                {'time': ('hours since 2000-01-01', 'standard')}
                >>> cube.get_variable("t")._band_dim_values_map["time"]
                [0.0, 6.0]

                ```
            - CF attributes addressed to an axis the array does not have are refused,
              rather than quietly written nowhere:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
                >>> try:
                ...     NetCDFBase.from_array(
                ...         np.arange(8.0).reshape(2, 2, 2),
                ...         geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
                ...         variable_name="t",
                ...         dims=ExtraDimensions(
                ...             name="time", values=[0.0, 6.0], attrs={"tim": {"units": "hours"}}
                ...         ),
                ...     )
                ... except ValueError as error:
                ...     print(error)
                attrs names 'tim', which is not among the dimensions of this array (time).

                ```
            - Wrap a 2-D array and read the variable back off the container:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import NetCDFBase, GeoReference
                >>> container = NetCDFBase.from_array(
                ...     np.arange(6, dtype="float32").reshape(2, 3),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0)),
                ...     variable_name="temperature",
                ... )
                >>> container.variable_names
                ['temperature']
                >>> container.get_variable("temperature").read_array().tolist()
                [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]

                ```
            - The same call shape works for
              :meth:`pyramids.dataset.Dataset.from_array`, which is the point
              of the shared core:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset
                >>> from pyramids.netcdf import NetCDFBase, GeoReference
                >>> ref = GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0))
                >>> arr = np.ones((2, 3), dtype="float32")
                >>> [
                ...     type(cls.from_array(arr, geo_ref=ref)).__name__
                ...     for cls in (Dataset, NetCDFBase)
                ... ]
                ['Dataset', 'NetCDF']

                ```
            - A path naming another format is refused, not written under a
              misleading name:
                ```python
                >>> import numpy as np
                >>> from pyramids.errors import FileFormatNotSupportedError
                >>> from pyramids.netcdf import NetCDFBase, GeoReference
                >>> try:
                ...     NetCDFBase.from_array(
                ...         np.zeros((2, 2), dtype="float32"),
                ...         geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0)),
                ...         path="lies.tif",
                ...     )
                ... except FileFormatNotSupportedError as error:
                ...     print(str(error).split(", but ")[0])
                NetCDFBase.from_array writes a multidimensional netCDF store

                ```
        """
        return _variables.from_array(
            arr,
            geo_ref=geo_ref,
            no_data_value=no_data_value,
            path=path,
            variable_name=variable_name,
            dims=dims,
            encoding=encoding,
            attrs=attrs,
            spatial_names=spatial_names,
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        crs: str | int | None = None,
        x: str | None = None,
        y: str | None = None,
        variables: str | Sequence[str] | None = None,
        no_data_value: Any = np.nan,
        path: str | Path | None = None,
    ) -> NetCDF:
        """Build a :class:`NetCDF` from a `MultiIndex` DataFrame — the inverse of `to_dataframe`.

        The frame is indexed by its dimensions: the innermost two index levels are the
        `(y, x)` grid axes and any outer levels are band dimensions, so
        `NetCDFBase.from_dataframe(nc.to_dataframe(), crs=nc.epsg)` reproduces `nc`'s values,
        variables, band coordinates, grid and CRS (the geotransform is recovered by
        differencing cell centres); gaps come back as `NaN` unless `no_data_value=` restores a
        sentinel. A DataFrame carries no georeferencing, so the geotransform is inferred from
        the `x` / `y` cell-centre coordinates (a regular grid is required; a single-row or
        single-column axis carries no spacing and is refused) and the CRS is taken from
        `crs`. The result is always north-up; band-dimension coordinates keep their
        first-appearance order. See the engine method for the full contract.

        Args:
            df: A DataFrame on a `pandas.MultiIndex` of at least two named levels. The
                innermost two are the row (`y`) and column (`x`) axes unless `x` / `y` name
                them; further levels are band dimensions, outermost first. Each non-index
                column becomes a data variable. A tidy frame on a plain index is refused.
            crs: The CRS for the result, an EPSG code or a CRS string. `None` (default)
                leaves it unset — a DataFrame carries none, so a full round trip needs
                `crs=nc.epsg` to recover it.
            x: The index level holding the column (x) coordinates; defaults to the innermost
                level.
            y: The index level holding the row (y) coordinates; defaults to the
                second-innermost level.
            variables: Which columns become data variables, as a name or a sequence; `None`
                (default) takes every column.
            no_data_value: Sentinel stamped on gaps (`NaN` cells and cells absent from the
                frame). Defaults to `np.nan`, so gaps stay `NaN` and each rebuilt variable
                declares `NaN` as its nodata; pass `no_data_value=` to restore a sentinel.
            path: Destination — `None` (default) builds in memory, a `.nc` path writes it,
                as :meth:`from_array`.

        Returns:
            NetCDF: The rebuilt store, one variable per chosen column, on the inferred
                grid.

        Raises:
            ValueError: `df` is not indexed by a `MultiIndex` of at least two named levels;
                a named `x` / `y` level is missing or the two coincide; there are no value
                columns or a requested one is absent; two selected columns stringify to the
                same variable name; the index has duplicate rows; or an `x` / `y` axis is
                irregular or has fewer than two coordinates.

        Examples:
            - Round-trip a two-step cube through pandas and back:

              ```python
              >>> import numpy as np
              >>> from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
              >>> nc = NetCDFBase.from_array(
              ...     np.arange(8.0).reshape(2, 2, 2),
              ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
              ...     variable_name="t",
              ...     dims=ExtraDimensions(name="time", values=[0.0, 6.0]),
              ... )
              >>> back = NetCDFBase.from_dataframe(nc.to_dataframe(), crs=nc.epsg)
              >>> back.get_variable("t")._band_dim_values_map["time"]
              [0.0, 6.0]
              >>> back.epsg
              4326

              ```
        """
        return _variables.from_dataframe(
            df,
            crs=crs,
            x=x,
            y=y,
            variables=variables,
            no_data_value=no_data_value,
            path=path,
        )

    @staticmethod
    def _resolve_dst_dimensions(
        dst_group, src_dims, follow: Mapping[str, str] | None = None
    ):
        """Map source dimensions onto `dst_group`, creating any that are missing.

        Reuses a destination dimension when one already exists with the same
        name and size (so same-group copies like `rename_variable` keep sharing
        their dimensions); otherwise recreates it from the source dimension's
        name, type, direction, and size. This lets `_add_md_array_to_group`
        copy a variable into a *different* container's group.

        A dimension with labels is reused only when it also holds those of the source, and a
        **time** dimension when it reads them as the same dates; otherwise the source's labels get
        a dimension of their own, with a warning naming it. A name and a length in common gave the
        copied variable the destination's dates (#2030), or its depths (#2153).

        `follow` names the destination dimension to use for a source dimension, by the source's
        full name, whatever dates it holds: see :meth:`_dimensions_followed`. A name that is not
        there yet is created as any other dimension is, without comparing dates.
        """
        existing = {dim.GetName(): dim for dim in (dst_group.GetDimensions() or [])}
        resolved = []
        for dim in src_dims:
            target = (follow or {}).get(dim.GetFullName())
            chosen = existing.get(target) if target is not None else None
            if chosen is not None and chosen.GetSize() != dim.GetSize():
                chosen = target = None
            if target is None:
                match = existing.get(dim.GetName())
                chosen = NetCDFBase._time_axis_for(dst_group, dim, match)
            if target is None and chosen is None:
                chosen = NetCDFBase._labelled_axis_for(dst_group, dim)
            if chosen is None:
                chosen = NetCDFBase._same_size_dimension(dst_group, existing, dim)
            existing[chosen.GetName()] = chosen
            resolved.append(chosen)
        return resolved

    @staticmethod
    def _same_size_dimension(
        dst_group: gdal.Group,
        existing: dict[str, gdal.Dimension],
        source: gdal.Dimension,
    ) -> gdal.Dimension:
        """The destination's dimension of the source's name and length, created when missing.

        Args:
            dst_group: The group being copied into.
            existing: Its dimensions, by name.
            source: The dimension of the array being copied.

        Returns:
            gdal.Dimension: The dimension of that name when it has that length. Otherwise one named
            `<name>_<size>`, then `<name>_<size>_1` and so on, matching `_get_or_create_dimension`.
            An axis without labels that belongs to a group does not share one that has them, for
            they are said of another group.

        Warns:
            UserWarning: Such an axis got a name of its own, which the message gives.
        """
        size = source.GetSize()
        base = source.GetName()
        candidates = itertools.chain(
            (base, f"{base}_{size}"),
            (f"{base}_{size}_{suffix}" for suffix in itertools.count(1)),
        )
        bare = (
            NetCDFBase._is_of_a_group(source)
            and base.lower() not in AXIS_NAMES
            and not NetCDFBase._has_labels(source)
        )
        name = next(
            one
            for one in candidates
            if one not in existing
            or (
                existing[one].GetSize() == size
                and not (bare and NetCDFBase._has_labels(existing[one]))
            )
        )
        if bare and name != base and existing[base].GetSize() == size:
            warnings.warn(
                f"the axis {base!r} has no labels and the one of the store has, so this one was "
                f"written as {name!r}. Select on the result under that name.",
                stacklevel=_caller_stacklevel(),
            )
        if name in existing:
            return existing[name]
        _make_room(dst_group, name)
        return dst_group.CreateDimension(
            name, source.GetType(), source.GetDirection(), size
        )

    @staticmethod
    def _is_of_a_group(dimension: gdal.Dimension) -> bool:
        """Whether a dimension belongs to a group, and not to the root of its file.

        Args:
            dimension: The dimension.

        Returns:
            bool: `True` for `/sensor/depth`, and `False` for `/depth`.
        """
        return bool(dimension.GetFullName().count("/") > 1)

    @staticmethod
    def _time_axis_for(
        dst_group: gdal.Group, source: gdal.Dimension, match: gdal.Dimension | None
    ) -> gdal.Dimension | None:
        """The destination's dimension holding the dates of `source`, created when there is none.

        Args:
            dst_group: The group being copied into.
            source: The dimension of the array being copied.
            match: The destination's dimension of the same name, of any length, or `None`.

        Returns:
            gdal.Dimension | None: `None`, leaving the choice to the name and the length, when
            `source` is no time axis, or `match` has no coordinates to compare.
        """
        stamps = source.GetIndexingVariable()
        pair = (
            None
            if stamps is None
            else _variables._time_pair(read_cf_attributes(stamps))
        )
        result = None
        if pair is not None and match is None:
            result = NetCDFBase._copied_axis(dst_group, source, stamps)
        elif (
            pair is not None
            and match is not None
            and match.GetIndexingVariable() is not None
        ):
            name = source.GetName()
            known = {one.GetName() for one in dst_group.GetDimensions() or []}
            result = NetCDFBase._get_or_create_dimension(
                dst_group,
                name,
                np.asarray(NetCDFBase._read_band_dim_values(source)),
                stamps.GetDataType(),
                source.GetType(),
                time_attrs=pair,
            )
            _variables._carry_band_dim_attrs(
                dst_group,
                name,
                result,
                True,
                known,
                NetCDFBase._cf_axis_attributes({name: pair}),
            )
        return result

    @staticmethod
    def _has_labels(dimension: gdal.Dimension) -> bool:
        """Whether a dimension has a coordinate of its own.

        Args:
            dimension: The dimension.

        Returns:
            bool: `False` also where GDAL calls another array its coordinate, as `time_bounds` for
            the two numbers of a pair.
        """
        labels = dimension.GetIndexingVariable()
        return labels is not None and labels.GetName() == dimension.GetName()

    @staticmethod
    def _labelled_axis_for(
        dst_group: gdal.Group, source: gdal.Dimension
    ) -> gdal.Dimension | None:
        """The destination's dimension with the labels of `source`, created when there is none.

        It is for an axis that is no time, as :meth:`_time_axis_for` is for one.

        Args:
            dst_group: The group being copied into.
            source: The dimension of the array being copied.

        Returns:
            gdal.Dimension | None: `None`, leaving the choice to the name and the length, when
            `source` has no labels or is an axis of the map, which a result makes itself. So it is
            when `dst_group` has an axis of that name and length without labels, and `source` is not
            of a group: a variable that is added to a store goes on the grid of that store.

        Warns:
            UserWarning: The name stands for other labels, or for a variable, so the axis got a
                name of its own, which the message gives.
        """
        name = source.GetName()
        labels = source.GetIndexingVariable()
        result = None
        existing = {one.GetName(): one for one in dst_group.GetDimensions() or []}
        shared = (
            name in existing
            and existing[name].GetSize() == source.GetSize()
            and not NetCDFBase._has_labels(existing[name])
            and not NetCDFBase._is_of_a_group(source)
        )
        if (
            NetCDFBase._has_labels(source)
            and name.lower() not in AXIS_NAMES
            and not shared
        ):
            values = np.asarray(NetCDFBase._read_band_dim_values(source))
            # The labels need an array of that name as well. A single value gives way.
            arrays = set(dst_group.GetMDArrayNames() or [])
            arrays -= set(_scalar_names(dst_group))
            taken = {**existing, **dict.fromkeys(arrays)}
            if name not in taken:
                result = NetCDFBase._copied_axis(dst_group, source, labels)
            else:
                # Without labels an axis holds any, by `_dimension_holds`.
                labelled = {
                    one: dimension
                    for one, dimension in existing.items()
                    if NetCDFBase._has_labels(dimension)
                }
                result = NetCDFBase._dimension_holding(labelled, name, values, None)
            if result is None:
                free = NetCDFBase._unused_dimension_name(taken, name, len(values))
                result = NetCDFBase._copied_axis(dst_group, source, labels, free)
            if result.GetName() != name:
                warnings.warn(
                    f"the store has other values under the name {name!r}, so this axis was "
                    f"written as {result.GetName()!r}. Select on the result under that name.",
                    stacklevel=_caller_stacklevel(),
                )
        return result

    @staticmethod
    def _copied_axis(
        dst_group: gdal.Group,
        source: gdal.Dimension,
        stamps: gdal.MDArray,
        name: str | None = None,
    ) -> gdal.Dimension:
        """`source` made again in `dst_group` with its coordinate, values and attributes.

        Without the coordinate a variable copied onto it loses its dates, and a second `time`
        copied later has nothing to differ from.

        Args:
            dst_group: The group being copied into, which has no dimension of that name.
            source: The dimension to copy.
            stamps: Its indexing variable.
            name: What to call it. `None` (default) keeps the name.

        Returns:
            gdal.Dimension: The new dimension.
        """
        name = source.GetName() if name is None else name
        _make_room(dst_group, name)
        created = dst_group.CreateDimension(
            name, source.GetType(), source.GetDirection(), source.GetSize()
        )
        created.SetIndexingVariable(
            NetCDFBase._recreate_md_array(
                dst_group, name, stamps, [created], derive_dtype_from_values=True
            )
        )
        return created

    @staticmethod
    def _dimension_holding(
        existing: dict[str, gdal.Dimension],
        dim_name: str,
        values: np.ndarray,
        time_attrs: tuple[str, str] | None,
    ) -> gdal.Dimension | None:
        """The dimension named `dim_name`, or a suffixed one of it, that holds this axis.

        A suffixed sibling may already hold exactly these coordinates: the same reordered axis
        written twice must land on one dimension, not on `time_4` and then `time_4_2`, which
        would leave a CF reader looking at two unrelated axes carrying the same stamps.

        Args:
            existing: The group's dimensions, by name.
            dim_name: The wanted name.
            values: The coordinate values.
            time_attrs: Their CF time `(units, calendar)`, or `None`.

        Returns:
            gdal.Dimension | None: The first match, the exact name before its siblings.
        """
        named = [existing[dim_name]] if dim_name in existing else []
        siblings = [
            one for name, one in existing.items() if name.startswith(f"{dim_name}_")
        ]
        return next(
            (
                one
                for one in named + siblings
                if NetCDFBase._dimension_holds(one, values, time_attrs)
            ),
            None,
        )

    @staticmethod
    def _rewritten_attribute_value(name, value, dim_rename):
        """`value` with every whole-word mention of a renamed dimension replaced.

        Applied only to the CF attributes listed in
        :data:`_CF_DIMENSION_REFERENCING_ATTRIBUTES`, and in one pass, so exchanging two names
        (`rename_dims(time="plev", plev="time")`) does not substitute each twice and land back
        where it started.

        Args:
            name: The attribute's name.
            value: Its value, or `None` when GDAL cannot read it back. Only a string names
                dimensions as CF writes them, so any other value is returned as it is.
            dim_rename: `{old: new}` dimension renames, empty or `None` for a copy that renames
                nothing.

        Returns:
            The value to write: rewritten for an attribute that names dimensions, unchanged
            otherwise.
        """
        rewritten = value
        if (
            dim_rename
            and isinstance(value, str)
            and name in _CF_DIMENSION_REFERENCING_ATTRIBUTES
        ):
            alternatives = "|".join(re.escape(old) for old in dim_rename)
            rewritten = re.sub(
                rf"\b(?:{alternatives})\b", lambda m: dim_rename[m.group(0)], value
            )
        return rewritten

    @staticmethod
    def _copy_md_array_attributes(src_mdarray, dst_mdarray, dim_rename=None):
        """Copy every attribute from one MDArray to another, preserving dtype.

        GDAL's `Attribute.Write` routes through `WriteRaw`, which rejects numeric
        tuples, so each attribute is written with the type-specific call that
        matches its class (string vs integer vs floating point) and arity.

        Args:
            src_mdarray: The array (or group) to read the attributes from.
            dst_mdarray: The array (or group) to create them on.
            dim_rename: `{old: new}` dimension renames the copy is part of. A CF attribute whose
                value names a dimension is rewritten through them, so a renamed axis leaves no
                attribute pointing at a dimension the store no longer has (M4). `None` (the
                default) copies every value verbatim.
        """
        for attr in src_mdarray.GetAttributes():
            name = attr.GetName()
            data_type = attr.GetDataType()
            count = attr.GetTotalElementsCount()
            dims = [] if count <= 1 else [count]
            if data_type.GetClass() == gdal.GEDTC_STRING:
                new_attr = dst_mdarray.CreateAttribute(
                    name, dims, gdal.ExtendedDataType.CreateString()
                )
                if count <= 1:
                    new_attr.WriteString(
                        NetCDFBase._rewritten_attribute_value(
                            name, attr.ReadAsString(), dim_rename
                        )
                    )
                else:
                    new_attr.WriteStringArray(
                        [
                            NetCDFBase._rewritten_attribute_value(
                                name, item, dim_rename
                            )
                            for item in attr.ReadAsStringArray()
                        ]
                    )
                continue
            numeric_type = data_type.GetNumericDataType()
            new_attr = dst_mdarray.CreateAttribute(
                name, dims, gdal.ExtendedDataType.Create(numeric_type)
            )
            NetCDFBase._write_numeric_attribute(new_attr, attr, numeric_type, count)

    @staticmethod
    def _write_numeric_attribute(new_attr, src_attr, numeric_type, count):
        """Write a numeric attribute with the GDAL call matching its dtype class and arity.

        64-bit integer codes (``GDT_Int64`` / ``GDT_UInt64``) use the 64-bit ``WriteInt64`` /
        ``ReadAsInt64`` calls; the 32-bit ``WriteInt`` / ``ReadAsInt`` would truncate large values
        (e.g. an Int64 ``_FillValue``). Other integer codes use the 32-bit integer calls and
        everything else uses the floating-point calls.

        Args:
            new_attr: The destination ``gdal.Attribute`` to write into.
            src_attr: The source ``gdal.Attribute`` to read from.
            numeric_type: The GDAL numeric data type code of the attribute.
            count: Total element count (``<= 1`` is written as a scalar, otherwise as an array).
        """
        is_int64 = numeric_type in (gdal.GDT_Int64, gdal.GDT_UInt64)
        is_integer = numeric_type in _GDAL_INTEGER_DTYPES
        if count <= 1:
            if is_int64:
                new_attr.WriteInt64(src_attr.ReadAsInt64())
            elif is_integer:
                new_attr.WriteInt(src_attr.ReadAsInt())
            else:
                new_attr.WriteDouble(src_attr.ReadAsDouble())
        elif is_int64:
            new_attr.WriteInt64Array(src_attr.ReadAsInt64Array())
        elif is_integer:
            new_attr.WriteIntArray(src_attr.ReadAsIntArray())
        else:
            new_attr.WriteDoubleArray(src_attr.ReadAsDoubleArray())

    @staticmethod
    def _copy_md_array_packing(src_mdarray, dst_mdarray) -> None:
        """Carry the CF packing -- scale, offset and fill value -- onto a copy.

        Split out of `_add_md_array_to_group`, whose numeric branch alone needs
        it: none of the three means anything for a string array.

        Args:
            src_mdarray: The array being copied.
            dst_mdarray: The freshly created copy, not yet written.
        """
        scale = src_mdarray.GetScale()
        if scale is not None:
            dst_mdarray.SetScale(scale)
        offset = src_mdarray.GetOffset()
        if offset is not None:
            dst_mdarray.SetOffset(offset)
        ndv = src_mdarray.GetNoDataValue()
        if ndv is not None:
            try:
                dst_mdarray.SetNoDataValueDouble(ndv)
            except (RuntimeError, TypeError, ValueError):
                pass

    @staticmethod
    def _copy_md_array_labels(src_mdarray, dst_mdarray, dim_rename=None) -> None:
        """Carry the unit, spatial reference and attributes onto a copy.

        Shared by both branches of `_add_md_array_to_group`. The string branch
        used to copy the attributes alone, so a string auxiliary came out of a
        crop with a unit of `''` where it went in with `'1'`.

        Args:
            src_mdarray: The array being copied.
            dst_mdarray: The freshly created copy, not yet written.
            dim_rename: `{old: new}` dimension renames, passed on to
                :meth:`_copy_md_array_attributes` so a CF attribute naming a renamed dimension
                is rewritten rather than copied verbatim. `None` copies verbatim.
        """
        unit = src_mdarray.GetUnit()
        if unit:
            dst_mdarray.SetUnit(unit)
        srs = src_mdarray.GetSpatialRef()
        if srs is not None:
            dst_mdarray.SetSpatialRef(srs)
        NetCDFBase._copy_md_array_attributes(src_mdarray, dst_mdarray, dim_rename)

    @staticmethod
    def _add_md_array_to_group(
        dst_group, var_name, src_mdarray, follow: Mapping[str, str] | None = None
    ):
        """Copy an MDArray into `dst_group`, preserving data, packing, and metadata.

        Dimensions are resolved against the destination group, so the source may
        live in a different container. A numeric array carries its on-disk packing
        (`scale`/`offset`), `unit`, no-data value, spatial reference, and all
        variable attributes across; scale/offset/unit/no-data are set before the
        data is written so the netCDF driver accepts the fill value. A string array
        takes the list `Read` / `Write` path instead and carries its values and
        attributes only: its `unit`, no-data value and spatial reference are not
        copied. A string array whose write fails is deleted before the error
        propagates, so the destination never keeps a half-built copy.

        Args:
            dst_group: The `gdal.Group` to create the copy in.
            var_name: The name to create it under. With a path, it goes into that group below.
            src_mdarray: The `gdal.MDArray` to copy.
            follow: As :meth:`_resolve_dst_dimensions` takes it.

        Raises:
            RuntimeError: GDAL refuses the string write; its Python `Write` rejects
                every string array of rank >= 2 ("not a unicode string, bytes,
                bytearray or memoryview").
            TypeError: The string source holds a NULL entry, which `Write` rejects
                ("sequence must contain strings").
            ValueError: The source is a compound. `numpy_to_gdal_dtype` has no GDAL
                type for its structured dtype, so nothing is created.
        """
        dimensions = src_mdarray.GetDimensions()
        if [one.GetName() for one in dimensions] == [src_mdarray.GetName()]:
            # A coordinate array brings its dimension's values itself, so the dimension is not
            # given another one first.
            follow = {dimensions[0].GetFullName(): dimensions[0].GetName()}
        # The dimensions are those of `dst_group`, whichever group below it the array goes into.
        axes = NetCDFBase._resolve_dst_dimensions(dst_group, dimensions, follow)
        home, leaf = home_of(dst_group, var_name)
        NetCDFBase._recreate_md_array(
            home, leaf, src_mdarray, axes, derive_dtype_from_values=True
        )

    @staticmethod
    def _turn_with_axes(
        source: gdal.MDArray, copied: gdal.MDArray, to_bare: bool
    ) -> None:
        """Turn the cells of a copied array along each axis of the map that runs the other way.

        Many files store their rows from the south, and a result has them from the north. It is
        for an array that went from one store to another, once the labels are there as well.

        Args:
            source: The array it is a copy of.
            copied: The copy, which is changed.
            to_bare: Whether an axis without labels in the copy has an order of its own. It has
                none when it was made for the arrays that are copied. They keep theirs then, so
                that all on it has one order.
        """
        after = copied.GetDimensions()
        turned = [
            number
            for number, axis in enumerate(source.GetDimensions())
            if axis.GetName().lower() in _Y_DIM_NAMES | _X_DIM_NAMES
            and (to_bare or NetCDFBase._has_labels(after[number]))
            and NetCDFBase._run_opposite(axis, after[number])
        ]
        if turned and copied.GetDataType().GetClass() == gdal.GEDTC_STRING:
            # Only a list of texts gets here: GDAL cannot write a table of them.
            copied.Write(copied.Read()[::-1])
        elif turned:
            copied.Write(np.flip(copied.ReadAsArray(), tuple(turned)).copy())

    @staticmethod
    def _run_opposite(one: gdal.Dimension, other: gdal.Dimension) -> bool:
        """Whether one axis of the map ascends and the other descends.

        The labels themselves are not compared: those of a result are evenly spaced, and the rows
        of a Gaussian grid are not. An axis without labels, as in a WRF file, runs from the south
        or the west, as a grid on it is read.

        Args:
            one: An axis.
            other: The same axis in another store.

        Returns:
            bool: `False` also when it cannot be told, as for longitudes that cross the seam.
        """
        runs = []
        for axis in (one, other):
            ascends = scaled_axis_ascends([axis], 0)
            if ascends is None and not NetCDFBase._has_labels(axis):
                ascends = True
            runs.append(ascends)
        return None not in runs and runs[0] != runs[1]

    @staticmethod
    def _recreate_md_array(
        dst_group,
        var_name,
        src_mdarray,
        dst_dims,
        dim_rename=None,
        derive_dtype_from_values=False,
    ):
        """Create `var_name` in `dst_group` bound to `dst_dims`, byte-for-byte.

        The store-level sibling of :meth:`_add_md_array_to_group`: the caller supplies the
        destination dimensions explicitly (already created under their final names), so an
        array can be re-bound onto a *renamed* axis rather than one resolved by name. The
        source's exact on-disk dtype is kept — taken from `GetDataType()`, not re-derived from
        the read-back array — so a packed `int16` survivor stays `int16` with its
        `scale`/`offset`/fill, and the unit, spatial reference and attributes come across too
        (:meth:`_copy_md_array_packing` / :meth:`_copy_md_array_labels`). This is what lets
        `rename_dims` / `drop_dims` rebuild a container without unpacking a survivor the way
        reading it as a raster would. A string array whose write fails is deleted before the
        error propagates, as in :meth:`_add_md_array_to_group`.

        Args:
            dst_group: The destination `gdal.Group`.
            var_name: The name to create the array under.
            src_mdarray: The source `gdal.MDArray` to copy.
            dst_dims: The destination `gdal.Dimension` objects for `src_mdarray`'s axes, in
                order.
            dim_rename: `{old: new}` dimension renames this copy is part of, so a CF attribute
                naming a renamed dimension is rewritten rather than left pointing at a
                dimension the result no longer has (M4). `None` copies every value verbatim.
            derive_dtype_from_values: Take the destination's numeric dtype from the read-back
                array (`numpy_to_gdal_dtype`) instead of the source's `GetDataType()`. This is
                the one way :meth:`_add_md_array_to_group` differs, and it delegates here with
                the flag set so the two cannot drift apart: the store rebuild needs the stored
                dtype preserved, while the raster-level carry re-derives it from the values it
                read. Both bodies were otherwise identical.

        Returns:
            gdal.MDArray: The freshly written copy.

        Raises:
            RuntimeError: GDAL refuses the string write; its Python `Write` rejects every string
                array of rank >= 2.
            TypeError: The string source holds a NULL entry, which `Write` rejects.
            ValueError: The source is a compound, for which `numpy_to_gdal_dtype` has no GDAL
                type.
        """
        if src_mdarray.GetDataType().GetClass() == gdal.GEDTC_STRING:
            new_md_array = dst_group.CreateMDArray(
                var_name, dst_dims, gdal.ExtendedDataType.CreateString()
            )
            NetCDFBase._copy_md_array_labels(src_mdarray, new_md_array, dim_rename)
            try:
                new_md_array.Write(src_mdarray.Read())
            except (RuntimeError, TypeError, ValueError):
                # The array is created before it is written, and the write can fail: GDAL's
                # Python bindings refuse a string array of rank >= 2 (RuntimeError) and a NULL
                # entry reads back as `None`, which the write rejects (TypeError). Left in place,
                # the half-built array would list the variable with every value `None`.
                dst_group.DeleteMDArray(var_name)
                raise
        else:
            values = src_mdarray.ReadAsArray()
            dtype = (
                gdal.ExtendedDataType.Create(numpy_to_gdal_dtype(values))
                if derive_dtype_from_values
                else src_mdarray.GetDataType()
            )
            new_md_array = dst_group.CreateMDArray(var_name, dst_dims, dtype)
            # Packing before the data, so the netCDF driver accepts the fill.
            NetCDFBase._copy_md_array_packing(src_mdarray, new_md_array)
            NetCDFBase._copy_md_array_labels(src_mdarray, new_md_array, dim_rename)
            new_md_array.Write(values)
        return new_md_array

    @staticmethod
    def _bound_ancestor_chain(
        src_root: gdal.Group,
        dst_root: gdal.Group,
        group_path: str | None,
        remap: _DimensionRemap,
    ) -> tuple[gdal.Group, gdal.Group]:
        """Recreate the groups above the working group and bind each to its twin.

        A `get_group(...)` view's arrays reference dimensions — and their coordinate arrays —
        declared in an ancestor group. Recreating the chain gives those a destination group to
        be born in, which is what keeps the view's geotransform and its untouched axes' stamps
        (H1), and gives the rebuilt store the same shape the view came from so the result can be
        handed back as the equivalent view rather than a root container (L6).

        Args:
            src_root: The source store's root group.
            dst_root: The destination store's root group.
            group_path: The `/`-joined path of the working group, or `None` at the root.
            remap: The remap to bind each pair into.

        Returns:
            tuple[gdal.Group, gdal.Group]: The working group and its destination twin.
        """
        remap.bind(src_root, dst_root)
        NetCDFBase._copy_md_array_attributes(src_root, dst_root)
        src_group, dst_group = src_root, dst_root
        for part in group_path.split("/") if group_path else []:
            src_group = src_group.OpenGroup(part)
            dst_group = dst_group.CreateGroup(part)
            remap.bind(src_group, dst_group)
            NetCDFBase._copy_md_array_attributes(src_group, dst_group)
        return src_group, dst_group

    @staticmethod
    def _bound_sub_tree(
        src_group: gdal.Group,
        dst_group: gdal.Group,
        remap: _DimensionRemap,
        depth: int = 0,
    ) -> list[tuple[gdal.Group, gdal.Group]]:
        """The working group and every sub-group beneath it, each bound to a fresh twin.

        The rebuild used to read the working group's own arrays and nothing else, so a
        hierarchical container came back holding one variable out of twenty-nine with no warning
        and no error (C1). Each sub-group is recreated with its attributes, and its arrays are
        rebound through the same remap — which resolves a dimension declared in an ancestor from
        the array's own axis.

        Args:
            src_group: The source group, already bound to `dst_group`.
            dst_group: Its destination twin.
            remap: The remap to bind each created pair into.
            depth: Recursion depth, used by the recursion.

        Returns:
            list[tuple[gdal.Group, gdal.Group]]: `(source, destination)` pairs, the given group
                first, then its sub-groups depth-first.

        Warns:
            UserWarning: Nesting deeper than :data:`_MAX_GROUP_DEPTH` is not recreated, so the
                variables under those groups are absent from the result.
        """
        scope = [(src_group, dst_group)]
        sub_group_names = src_group.GetGroupNames() or []
        if depth < _MAX_GROUP_DEPTH:
            for group_name in sub_group_names:
                src_sub = src_group.OpenGroup(group_name)
                if src_sub is not None:
                    dst_sub = dst_group.CreateGroup(group_name)
                    remap.bind(src_sub, dst_sub)
                    NetCDFBase._copy_md_array_attributes(src_sub, dst_sub)
                    scope.extend(
                        NetCDFBase._bound_sub_tree(src_sub, dst_sub, remap, depth + 1)
                    )
        elif sub_group_names:
            skipped = ", ".join(sub_group_names)
            warnings.warn(
                f"Group nesting deeper than {_MAX_GROUP_DEPTH} is not rebuilt: the variables "
                f"under {skipped} are absent from the result of this rename/drop.",
                UserWarning,
                stacklevel=_caller_stacklevel(),
            )
        return scope

    def _rebuilt_container(
        self,
        *,
        rename: Mapping[str, str] | None = None,
        drop: Iterable[str] | None = None,
    ) -> NetCDFBase:
        """Rebuild this container into a fresh store with its axes renamed or pruned.

        The store-level engine behind the container paths of :meth:`rename_dims` and
        :meth:`drop_dims`. Every array — data variable, coordinate axis and CF bounds — in the
        working group **and in every sub-group beneath it** is recreated in a brand-new
        in-memory store by a packing-preserving copy (:meth:`_recreate_md_array`) bound to a
        transformed dimension set, and every group's attributes come across with it:

        * `rename` re-labels a dimension in place — the old dimension and its coordinate array
          are gone from the result (no orphan GDAL would otherwise leave behind, M2), the
          coordinate axis carries its own `units` onto the new name (so a non-time axis is
          never tagged with CF time units, M3), and the variable inventory is unchanged because
          every array, bounds included, is carried onto the renamed axis.
        * `drop` omits the named dimensions, their coordinate arrays and every array that spans
          them, keeping each survivor's exact dtype / packing / no-data (a `merge` rebuild would
          read and unpack them, M1).

        Dimensions are created **on demand**, from the axes of the arrays that survive, so the
        result declares no dimension nothing in it references (M1). On a `get_group(...)` view
        the ancestor chain is recreated too, so the view's inherited spatial axes keep their
        coordinate arrays — and the result is handed back as the equivalent group view rather
        than a root container.

        A rename and a drop are not combined in one call; passing both is refused.

        Args:
            rename: `{old: new}` dimension renames. A dimension not named is carried unchanged.
            drop: Dimension names to remove, with every array declared along them.

        Returns:
            NetCDFBase: A fresh `NetCDF` with the transformed axes, or — when this container is
                itself a `get_group(...)` view — the equivalent view onto the rebuilt store.

        Raises:
            ValueError: Both `rename` and `drop` were passed. The two transforms are applied by
                different callers and their dimension bookkeeping differs, so one rebuild
                carries one of them.
        """
        if rename and drop:
            raise ValueError(
                "_rebuilt_container(): pass either rename= or drop=, not both; one rebuild "
                "applies one transform."
            )
        drop = set(drop or [])
        # Read straight from this container's own store. The destination is a brand-new
        # dataset, so nothing here writes to the source and the defensive full-store MEM
        # `CreateCopy` this used to take bought nothing -- it only doubled peak memory for an
        # operation that moves no cells (`rename`) or strictly reduces (`drop`), and made
        # `drop_dims` materialize the very arrays it was about to discard (M5).
        dst_ds = gdal.GetDriverByName("MEM").CreateMultiDimensional("")
        remap = _DimensionRemap(
            dst_ds.GetRootGroup(),
            dict(rename or {}),
            drop,
            NetCDFBase._recreate_md_array,
        )
        src_group, dst_group = NetCDFBase._bound_ancestor_chain(
            self._raster.GetRootGroup(),
            dst_ds.GetRootGroup(),
            self._group_path,
            remap,
        )
        scope = NetCDFBase._bound_sub_tree(src_group, dst_group, remap)
        # A coordinate array is created by the remap, when and only when its dimension is, so
        # the walk must not copy one as data as well -- and must not copy one whose dimension
        # never gets created at all.
        coordinates = remap.coordinate_paths([pair[0] for pair in scope])
        for src_sub, dst_sub in scope:
            for array_name in src_sub.GetMDArrayNames() or []:
                src_arr = src_sub.OpenMDArray(array_name)
                spans_dropped = {
                    axis.GetName() for axis in src_arr.GetDimensions()
                } & drop
                # A scalar is added at the end, where no dimension took its name.
                if not (
                    spans_dropped
                    or src_arr.GetFullName() in coordinates
                    or _is_scalar(src_arr)
                ):
                    remap.recreate(dst_sub, array_name, src_arr)
        NetCDFBase._carry_scalars(src_group, dst_group)
        rebuilt = NetCDF(dst_ds)
        rebuilt._inherit_cf_history(self)
        return rebuilt if not self._group_path else rebuilt.get_group(self._group_path)

    @staticmethod
    def _get_or_create_dimension(
        rg: gdal.Group,
        dim_name: str,
        values: np.ndarray,
        dtype,
        dim_type=None,
        time_attrs: tuple[str, str] | None = None,
    ) -> gdal.Dimension:
        """Reuse an existing dimension or create a new one.

        A dimension with `dim_name` is reused only when it holds **the same coordinate
        values** in the same order, not merely the same number of them. Matching on the
        size alone silently mislabelled every variable written back on a reordered axis:
        `sortby("time", ascending=False)` followed by `set_variable` kept the store's own
        `[0, 6, 12, 18]`, so each plane landed on the wrong stamp. On any mismatch — a
        different length or different values — a suffixed dimension is created instead.

        So it is on a match of the values alone when `time_attrs` reads them as other dates:
        `[0, 24]` in hours, written on the store's `[0, 24]` in days, became 25 days (#2030).

        Args:
            rg: The root group of the multidimensional dataset.
            dim_name: Name of the dimension (e.g., `"x"`, `"time"`).
            values: Coordinate values for this dimension.
            dtype: GDAL `ExtendedDataType` for the indexing variable.
            dim_type: GDAL dimension type constant (e.g.,
                `gdal.DIM_TYPE_HORIZONTAL_X`). Defaults to None.
            time_attrs: The CF time `(units, calendar)` of `values`. Defaults to None, for
                values that declare none, which are matched as numbers.

        Returns:
            gdal.Dimension: The reused or newly created dimension. A new one does not declare
            `time_attrs`; the caller writes them.
        """
        existing = {
            dimension.GetName(): dimension for dimension in rg.GetDimensions() or []
        }
        wanted = dim_name
        reused = None
        if dim_name in existing:
            reused = NetCDFBase._dimension_holding(existing, wanted, values, time_attrs)
        if dim_name in existing and reused is not existing[dim_name]:
            if reused is None:
                dim_name = NetCDFBase._unused_dimension_name(
                    existing, wanted, len(values)
                )
            written = reused.GetName() if reused is not None else dim_name
            warnings.warn(
                f"the axis holds different coordinate values or time units from the store's own "
                f"{wanted!r}, which one netCDF dimension cannot carry at once, so it was "
                f"written as {written!r}. Select on the result under that name.",
                stacklevel=2,
            )
        return (
            reused
            if reused is not None
            else NetCDFBase.create_main_dimension(rg, dim_name, dtype, values)
        )

    @staticmethod
    def _coordinateless_dimension(
        rg: gdal.Group, dim_name: str, size: int, dim_type: str | None = None
    ) -> gdal.Dimension:
        """A band dimension with **no** indexing variable, for a coordinate-less axis.

        When an operator's operands disagree about their stamps, T20 keeps the dimension
        but no coordinates (`_band_dim_values_map[dim] is None`) — neither operand's stamps
        describe the result. Writing that axis must not invent any: not the store's own
        `time` (that is the axis the disagreement rejected), and not the positional
        `[0, 1, 2, …]` a `range(size)` fallback would fabricate. netCDF allows a dimension
        with no coordinate variable — a WRF `bottom_top` is one — and `_read_band_dim_values`
        reads that shape back as `None`, so the round trip preserves "no coordinates" (#1192).

        An existing coordinate-less dimension of the same name and size is reused, so
        rewriting the same variable does not accumulate siblings. A name already taken by a
        *coordinated* dimension (or a coordinate-less one of another size) cannot be reused —
        one netCDF dimension cannot be both — so a suffixed name is created instead, and a
        warning names it so a later selection is not a silent surprise.

        Args:
            rg: The root group.
            dim_name: The band dimension's name.
            size: Its length.
            dim_type: The GDAL dimension type (e.g. `gdal.DIM_TYPE_TEMPORAL`), or `None`.

        Returns:
            gdal.Dimension: The reused or newly created coordinate-less dimension.

        Warns:
            UserWarning: The name is already held by a dimension this axis cannot share, so
                the axis was written under a suffixed name to select on instead.
        """
        existing = {
            dimension.GetName(): dimension for dimension in rg.GetDimensions() or []
        }
        match = existing.get(dim_name)
        reusable = (
            match is not None
            and match.GetSize() == size
            and match.GetIndexingVariable() is None
        )
        if reusable:
            result = match
        else:
            target = (
                dim_name
                if match is None
                else NetCDFBase._unused_dimension_name(existing, dim_name, size)
            )
            if match is not None:
                # The store already holds a dimension of this name that a coordinate-less
                # axis cannot share — a coordinated one, or a coordinate-less one of another
                # size — so it is written under a suffixed name. Announce it, as
                # `_get_or_create_dimension` announces the analogous coordinated collision;
                # otherwise a later `isel(<name>=...)` fails with no hint the axis was renamed.
                warnings.warn(
                    f"the store already holds a dimension named {dim_name!r} that this "
                    f"coordinate-less axis cannot share, so it was written as {target!r}. "
                    "Select on the result under that name.",
                    stacklevel=2,
                )
            _make_room(rg, target)
            result = rg.CreateDimension(target, dim_type or "", None, size)
        return result

    @staticmethod
    def _same_grid(source: NetCDFBase, arr: np.ndarray, geo: tuple) -> bool:
        """Whether a rebuilt array still sits on `source`'s grid.

        Args:
            source: The variable the result derives from.
            arr: The result's cells; its trailing two axes are rows and columns.
            geo: The result's geotransform.

        Returns:
            bool: `True` when the shape and the transform are the source's, so the
            source's axis names describe the result as well.

        Notes:
            The transforms are compared at a tolerance, not for equality. Every caller
            today hands back the same memoised tuple it is compared against, but one that
            re-derives an identical grid — from the coordinate values, say — lands a float
            ulp away, and dropping the names over that is #1180 again. The slack has both
            a relative and an absolute part, as `_holds_the_same_grid_axis` does: a
            transform re-derived from float32 coordinates lands off by the coordinate's
            magnitude times the float32 epsilon (an origin near 90 by ~9e-6), which a
            cell-scaled `atol` alone would reject.
        """
        shaped = np.shape(arr)
        mine = tuple(float(one) for one in geo or ())
        theirs = tuple(float(one) for one in source.geotransform or ())
        same = (
            len(shaped) >= 2
            and (shaped[-2], shaped[-1]) == (source.rows, source.columns)
            and len(mine) == len(theirs)
        )
        if same and mine:
            cell = max(abs(theirs[1]), abs(theirs[5]))
            same = bool(np.allclose(mine, theirs, rtol=1e-6, atol=cell * 1e-6))
        return same

    @staticmethod
    def _matching_spatial_dimension(
        rg: gdal.Group, values: np.ndarray, dim_type
    ) -> gdal.Dimension | None:
        """The store's own axis for these coordinates, or `None` when it has none.

        A spatial dimension used to be resolved by **name**, always `"x"` or `"y"`, so
        writing a variable into a store whose axes are `longitude` / `latitude` left it
        with two pairs describing one grid and declared the new variable against the pair
        the store did not have (#1194). An axis is identified here by what it holds — the
        same coordinate values, in the same order — and by being the horizontal axis
        asked for, so a grid that genuinely differs still gets its own. `_spatial_axes`
        takes this decision for both axes together.

        Args:
            rg: The root group.
            values: The coordinate values wanted.
            dim_type: `gdal.DIM_TYPE_HORIZONTAL_X` or `..._Y`.

        Returns:
            gdal.Dimension | None: The matching dimension. Of two, the one that a grid lies on:
            what lies along the latitude of a source, such as `lat_bnds`, brings that axis into a
            result.
        """
        found = [
            existing
            for existing in rg.GetDimensions() or []
            if existing.GetType() == dim_type
            and NetCDFBase._holds_the_same_grid_axis(existing, values)
        ]
        if len(found) > 1:
            on_a_grid = NetCDFBase._dimensions_of_grids(rg)
            found.sort(key=lambda one: one.GetName() not in on_a_grid)
        return found[0] if found else None

    @staticmethod
    def _dimensions_of_grids(rg: gdal.Group) -> set[str]:
        """The dimensions of the arrays that lie on both axes of the map.

        Args:
            rg: The group.

        Returns:
            set[str]: Their names.
        """
        both = {gdal.DIM_TYPE_HORIZONTAL_X, gdal.DIM_TYPE_HORIZONTAL_Y}
        names: set[str] = set()
        for name in rg.GetMDArrayNames() or []:
            dimensions = rg.OpenMDArray(name).GetDimensions()
            if both <= {one.GetType() for one in dimensions}:
                names.update(one.GetName() for one in dimensions)
        return names

    @staticmethod
    def _spatial_axes(
        rg: gdal.Group,
        x_values: np.ndarray,
        y_values: np.ndarray,
        dtype,
        names: tuple[str, str],
    ) -> tuple:
        """The `(column, row)` dimensions for a grid — the store's own pair, or a new one.

        The decision is taken for **both** axes together. Resolving them one at a time let a
        variable be declared against a pair drawn from two naming systems: on a y-ascending
        store, `set_variable`'s north-up row coordinates never match the store's ascending
        `lat` while its columns match `lon` exactly, so the result was `(y, lon)` with a
        stray `y` left in the store. Either the store describes this grid or it does not.

        Args:
            rg: The root group.
            x_values: The column coordinates.
            y_values: The row coordinates.
            dtype: The coordinate array's type.
            names: The `(row, column)` names to create under when the store has no pair.

        Returns:
            tuple: `(dim_x, dim_y)`.
        """
        row_name, column_name = names
        matched_x = NetCDFBase._matching_spatial_dimension(
            rg, x_values, gdal.DIM_TYPE_HORIZONTAL_X
        )
        matched_y = NetCDFBase._matching_spatial_dimension(
            rg, y_values, gdal.DIM_TYPE_HORIZONTAL_Y
        )
        if matched_x is not None and matched_y is not None:
            axes = (matched_x, matched_y)
        else:
            axes = (
                NetCDFBase._get_or_create_dimension(
                    rg, column_name, x_values, dtype, gdal.DIM_TYPE_HORIZONTAL_X
                ),
                NetCDFBase._get_or_create_dimension(
                    rg, row_name, y_values, dtype, gdal.DIM_TYPE_HORIZONTAL_Y
                ),
            )
        return axes

    @staticmethod
    def _holds_the_same_grid_axis(
        dimension: gdal.Dimension, values: np.ndarray
    ) -> bool:
        """Whether a spatial dimension carries the coordinates about to be written.

        Three differences from `_dimension_holds`, which answers the same question for a band
        axis and is deliberately left alone:

        - **A tolerance, not equality.** `set_variable` does not read the store's
          coordinates; it recomputes cell centres from the derived geotransform, and that
          round trip — stored values to `(origin, step)` and back — is bit-exact only on
          dyadic spacings. On an ordinary 0.1 degree grid, and on any float32 axis, the
          recomputed centres differ in the last few ulps, and matching on `==` meant the
          store silently gained a second pair of axes on almost every real file. The slack
          has **both** a relative and an absolute part: float32 quantization error grows
          with the coordinate's magnitude — a latitude near 50 is off by ~5e-6, far more
          than a step-scaled `atol` alone allows — so the relative `rtol` tracks the
          value while the `atol` floor covers an axis whose coordinates sit near zero.
        - **The place that one step gives counts too.** A raster has nothing else to say where its
          rows are, and those of a Gaussian grid are not equally far apart (#2172).
        - **Coordinates are required.** `_dimension_holds` falls back to the size when a
          dimension has no indexing variable, which is right for a band axis that never had
          coordinates. Here it would let any coordinate-less horizontal axis of the same
          width — what a curvilinear or WRF store has — stand in for a grid it says nothing
          about.

        Args:
            dimension: A candidate dimension of the wanted horizontal type.
            values: The coordinate values about to be written.

        Returns:
            bool: `True` when the dimension carries these coordinates.
        """
        stored = (
            NetCDFBase._read_band_dim_values(dimension)
            if dimension.GetIndexingVariable() is not None
            else None
        )
        wanted = np.asarray(values, dtype="float64").ravel()
        same = stored is not None and len(stored) == len(wanted)
        if same:
            held = np.asarray(stored, dtype="float64").ravel()
            # The slack is a fraction of a cell rather than an absolute distance that would
            # mean one thing in degrees and another in metres.
            same = same_cells(held, wanted) or same_cells(evenly_spaced(held), wanted)
        return same

    @staticmethod
    def _dimension_holds(
        dimension: gdal.Dimension,
        values: np.ndarray,
        time_attrs: tuple[str, str] | None = None,
    ) -> bool:
        """Whether an existing dimension already carries exactly `values`, in order.

        A dimension with no indexing variable carries no values to disagree with, so it
        matches on size alone — that is the axis `isel` exists to serve, and a WRF
        `bottom_top` is one.

        Args:
            dimension: The dimension found under the wanted name.
            values: The coordinate values about to be written.
            time_attrs: Their CF time `(units, calendar)`, when they have one. The dimension must
                then declare time units too, and read `values` as the same dates
                (:func:`~pyramids.netcdf.utils.same_time_axis`).

        Returns:
            bool: `True` when the dimension can be reused as it stands.
        """
        holds = bool(dimension.GetSize() == len(values))
        if holds:
            stored = NetCDFBase._read_band_dim_values(dimension)
            if stored is not None:
                wanted = list(np.asarray(values).ravel().tolist())
                holds = len(stored) == len(wanted) and all(
                    NetCDFBase._same_stamp(one, other)
                    for one, other in zip(stored, wanted)
                )
                if holds and time_attrs is not None:
                    declared = _variables._time_pair(
                        read_cf_attributes(dimension.GetIndexingVariable())
                    )
                    holds = declared is not None and same_time_axis(
                        values, declared, time_attrs
                    )
        return holds

    @staticmethod
    def _same_stamp(one: Any, other: Any) -> bool:
        """Whether two coordinate values stand for the same step.

        A NaN stamp equals nothing, itself included, so the two are compared for
        not-a-number rather than for equality when either is one: two axes that both carry
        a NaN at the same position do agree about that position.

        Args:
            one: The stored stamp.
            other: The stamp about to be written.

        Returns:
            bool: `True` when they are the same step.
        """
        same = bool(one == other)
        if not same and isinstance(one, float) and isinstance(other, float):
            same = math.isnan(one) and math.isnan(other)
        return same

    @staticmethod
    def _unused_dimension_name(
        existing: dict[str, Any], dim_name: str, size: int
    ) -> str:
        """A dimension name nothing in the group has taken yet.

        `<name>_<size>` first, which is what a length mismatch has always produced, then
        `<name>_<size>_2`, `_3` and so on — a reordered axis has the *same* length as the
        one it clashes with, so the plain suffix can be taken as well.

        Args:
            existing: The group's dimensions, by name.
            dim_name: The wanted name.
            size: How many values the new dimension holds.

        Returns:
            str: A free name.
        """
        candidate = f"{dim_name}_{size}"
        attempt = 2
        while candidate in existing:
            candidate = f"{dim_name}_{size}_{attempt}"
            attempt += 1
        return candidate

    @property
    def global_attributes(self) -> dict[str, Any]:
        """Global attributes from the root group.

        Returns a live dict read from the GDAL root group each time.
        For MDIM mode, reads from the root group's attributes.
        For classic mode, reads from GDAL's `GetMetadata()`.

        Returns:
            dict[str, Any]: Key-value mapping of global attributes.
        """
        rg = self._working_group()
        if rg is not None:
            result = _read_attributes(rg)
        else:
            result = dict(self._raster.GetMetadata())
        return result

    def set_global_attribute(self, name: str, value: Any):
        """Set a global attribute on the root group.

        Creates or updates a single attribute on the root group.

        `"history"` replaces the processing steps recorded so far. Steps recorded afterwards
        are listed below it, in :attr:`cf_history` and in the saved file.

        Args:
            name: Attribute name (e.g. `"history"`,
                `"Conventions"`).
            value: Attribute value. Supports str, bool, int, float, and a numeric
                `list`/`tuple` — the latter is written as a real CF vector attribute
                (`Float64[n]`), not as its Python repr.

        Raises:
            ValueError: If the dataset has no root group
                (not opened in MDIM mode).
        """
        rg = self._working_group()
        if rg is None:
            raise ValueError(
                "set_global_attribute requires a multidimensional "
                "container. Open the file with "
                "open_as_multi_dimensional=True."
            )
        # Through the shared `cf` dispatch so a numeric sequence becomes a CF vector
        # attribute. `overwrite=True` keeps this member an upsert (GDAL refuses a duplicate,
        # so the attribute is deleted first).
        write_single_attr(rg, name, value, overwrite=True)
        # A hand-set `history` takes precedence over the auto-stamped CF chain (#1706):
        # record it as the override the write seams emit, so it is written verbatim, not
        # duplicated by the lines accumulated before it.
        if name == "history":
            self._set_history_override(str(value) if value is not None else None)
        self._invalidate_caches()

    def delete_global_attribute(self, name: str):
        """Delete a global attribute from the root group.

        If the attribute does not exist, the call is silently ignored. Deleting
        ``"history"`` also clears the accumulated CF ``history`` provenance chain
        (seed, stamped lines and any hand-set override), so the deleted value is
        not written back on the next save (#1706).

        Args:
            name: Attribute name to delete.

        Raises:
            ValueError: If the dataset has no root group.
        """
        rg = self._working_group()
        if rg is None:
            raise ValueError(
                "delete_global_attribute requires a multidimensional container."
            )
        try:
            rg.DeleteAttribute(name)
        except RuntimeError:
            pass  # attribute may not exist — silently ignored
        # Clear the CF-history chain so a prior `set_global_attribute("history", ...)`
        # override (or a seeded source value) is not written back after a delete (#1706).
        if name == "history":
            self._drop_cf_history()
        self._invalidate_caches()

    def crop_variable(
        self, variable_name: str, mask: Any, touch: bool = True
    ) -> NetCDFBase:
        """Crop a single variable and store the result back.

        Convenience method that combines `get_variable` → `crop`
        → `set_variable` in one call.

        Args:
            variable_name: Name of the variable to crop.
            mask: GeoDataFrame with polygon geometry, or a Dataset
                to use as a spatial mask.
            touch: What `False` leaves out. A cell is kept when the polygon
                holds its centre, and `False` also leaves out a cell that
                sticks out of the bounding box of the polygon. Defaults to
                True. To keep the cells that the polygon only touches, call
                :meth:`crop` with `all_touched=True`.

        Returns:
            NetCDFBase: This container (modified in-place).
        """
        var = self._require_raster_variable(variable_name)
        cropped = var.crop(mask, touch=touch)
        self.variables.set(variable_name, cropped)
        return self

    def reproject_variable(
        self, variable_name: str, to_epsg: int, method: str = DEFAULT_RESAMPLING
    ) -> NetCDFBase:
        """Reproject a single variable and store the result back.

        Convenience method that combines `get_variable` → `to_crs`
        → `set_variable` in one call.

        The warp moves the variable's stored values, and the rebuilt variable
        is written back with the same CF packing (`scale_factor` /
        `add_offset`), so a packed variable stays packed at its stored dtype
        and still reads back in physical units.

        Args:
            variable_name: Name of the variable to reproject.
            to_epsg: Target EPSG code (e.g. 4326, 32637).
            method: Resampling method. Defaults to
                `"nearest neighbor"`.

        Returns:
            NetCDFBase: This container (modified in-place).

        Raises:
            CRSError: The variable has no CRS to reproject from.

        Examples:
            - Reproject a packed variable; it keeps its packing and its units:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from pyramids.netcdf import NetCDFBase
                >>> geo_ref = GeoReference(top_left_corner=(0, 1), cell_size=0.1, epsg=4326)
                >>> nc = NetCDFBase.from_array(
                ...     arr=np.zeros((10, 10), dtype="int16"), geo_ref=geo_ref, variable_name="t"
                ... )
                >>> packed = Dataset.from_array(np.full((10, 10), 100, dtype="int16"), geo_ref=geo_ref)
                >>> packed.bands.scale = [0.01]
                >>> nc.variables.set("t", packed)
                >>> _ = nc.reproject_variable("t", 3857)
                >>> t = nc.get_variable("t")
                >>> t.epsg, t.read_array(unpack=False).dtype
                (3857, dtype('int16'))
                >>> float(t.read_array(masked=True).max())
                1.0

                ```
        """
        var = self._require_raster_variable(variable_name)
        reprojected = var.to_crs(to_epsg, method=method)
        # to_crs returns a VRT-backed dataset — materialize it into
        # a MEM dataset so the data survives after the VRT source
        # (the variable subset) is garbage collected.
        #
        # `unpack=False`: the materialize is a copy of the warped store, and the
        # packing is carried onto it below, so `set_variable` writes the counts that
        # recipe describes rather than a `float64` widening of them. `squeeze=True` keeps the
        # classic flattened `(bands, rows, cols)` `from_array` and the `set_variable` below
        # expect, not the dimension-preserving default (#1241).
        arr = reprojected.read_array(unpack=False, squeeze=True)
        no_data_value = reprojected.no_data_value
        ndv_scalar = (
            no_data_value[0]
            if isinstance(no_data_value, (list, tuple)) and no_data_value
            else no_data_value
        )
        # epsg is None only for a no-EPSG CRS reported as such (a NetCDFBase
        # geostationary grid), and from_array raises CRSError on None, so fall
        # back to the WKT (#706). to_crs(to_epsg: int, ...) always targets a
        # concrete EPSG here, so epsg is provably non-None -- the fallback is
        # defense-in-depth, matching the pattern used throughout pyramids.dataset.
        materialized = Dataset.from_array(
            cast("np.typing.NDArray", arr),
            geo_ref=GeoReference(
                geo=reprojected.geotransform,
                epsg=crs_spec(reprojected.epsg, reprojected.crs),
            ),
            no_data_value=ndv_scalar,
        )
        carry_packing(reprojected.raster, materialized.raster)
        NetCDFBase._copy_band_dim_metadata(materialized, var)
        materialized._variable_attrs = var._variable_attrs
        cast("Any", materialized)._axis_names = var._axis_names
        self.variables.set(variable_name, materialized)
        return self

    def resample_variable(
        self,
        variable_name: str,
        cell_size: int | float,
        method: str = DEFAULT_RESAMPLING,
    ) -> NetCDFBase:
        """Resample a single variable and store the result back.

        Convenience method that combines `get_variable` → `resample`
        → `set_variable` in one call.

        Args:
            variable_name: Name of the variable to resample.
            cell_size: New cell size.
            method: Resampling method. Defaults to
                `"nearest neighbor"`.

        Returns:
            NetCDFBase: This container (modified in-place).
        """
        var = self._require_raster_variable(variable_name)
        resampled = var.resample(cell_size, method=method)
        self.variables.set(variable_name, resampled)
        return self

    def to_xarray(
        self, chunks: dict | str | int | None = None, *, decode_times: bool = True
    ) -> Any:
        """Facade — delegates to :meth:`Interop.to_xarray <pyramids.netcdf.engines.interop.Interop.to_xarray>`.

        Spelled out rather than `*args, **kwargs` so the keywords are visible where
        callers look for them: the rendered reference, `help(NetCDFBase.to_xarray)` and
        editor completion all read the facade, not the engine behind it.

        Args:
            chunks: Dask chunking for a lazy read, or `None` to read eagerly. A `dict` is
                keyed by **integer axis index**, or by the case-insensitive aliases
                `rows` / `cols` / `columns` / `bands` — never by dimension name, despite
                the xarray shape of this entry point. An unusable key does **not** raise
                here: the per-variable fallback reads that variable eagerly instead, so
                `chunks={"time": 1}` — or an out-of-range `{99: 1}` — returns a fully
                eager dataset with no chunking and no warning, while `{0: 1}` chunks as
                asked. The fallback is **per variable**, so one call can return a
                dataset in which some variables are chunked and others are not. Check
                `result[name].chunks is not None` for each variable you care about:
                `result.chunksizes` is keyed by *dimension*, so it is non-empty as soon
                as any single variable chunked, even when every variable sharing those
                dimensions stayed eager.
            decode_times: Whether to decode a CF time axis to `datetime64[ns]`. `False`
                returns the stored offsets.

        Returns:
            xarray.Dataset: The exported cube. See the engine method for the full
            contract.

        Raises:
            pyramids.base._errors.OptionalPackageDoesNotExist: `xarray` is not installed.
            ImportError: `chunks` was given but `pyramids-lazy` (dask) is not installed.
            ValueError: This container is not multidimensional — open the file with
                `open_as_multi_dimensional=True`.

        Warns:
            TimeDecodingWarning: A dimension declares CF time `units` that could not be
                decoded, so it was exported as its stored offsets.

        Examples:
            - Export a CF container and group its cube by a time component:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> xds = nc.to_xarray()
              >>> str(xds.coords["time"].dtype)
              'datetime64[ns]'
              >>> xds["temperature"].groupby("time.month").mean().shape
              (1, 3, 5, 6)

              ```
            - Keep the axis as the offsets the file stores:

              ```python
              >>> from pyramids.netcdf import NetCDFBase
              >>> nc = NetCDFBase.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
              >>> raw = nc.to_xarray(decode_times=False)
              >>> [float(offset) for offset in raw.coords["time"].values]
              [0.0, 6.0, 12.0, 18.0]

              ```

        See Also:
            NetCDFBase.from_xarray: The inverse, which writes a decoded axis back in the
                CF units this put in its `encoding`.
        """
        return self.interop.to_xarray(chunks, decode_times=decode_times)

    @staticmethod
    def _plan_band_slices(
        dim_names: list[str],
        dim_sizes: list[int],
        x_axis: int,
        y_axis: int,
        time_axis: int | None,
        x_window: tuple[int, int],
        y_window: tuple[int, int],
        time: Any,
        dims: dict[str, Any],
    ) -> tuple[list[slice], list[tuple[str, range]]]:
        """Per-dimension read slices + the ranged non-spatial axes (the band axes).

        Spatial axes take the bbox windows; every other axis is pinned to one
        index (or a range) via :func:`_resolve_index_selector`. A name in ``dims``
        wins for its axis; otherwise the time axis uses ``time``.
        """
        slices: list[slice] = []
        ranged_axes: list[tuple[str, range]] = []
        for axis, (name, size) in enumerate(zip(dim_names, dim_sizes)):
            if axis == x_axis:
                slices.append(slice(*x_window))
            elif axis == y_axis:
                slices.append(slice(*y_window))
            else:
                if name in dims:
                    selector = dims[name]
                elif axis == time_axis:
                    selector = time
                else:
                    selector = None
                start, stop = _resolve_index_selector(selector, size, name)
                slices.append(slice(start, stop))
                if stop - start > 1:
                    ranged_axes.append((name, range(start, stop)))
        return slices, ranged_axes

    @staticmethod
    def _band_labels(ranged_axes: list[tuple[str, range]]) -> list[str]:
        """Cartesian-product band labels for the ranged axes (C-order, last fastest)."""
        if not ranged_axes:
            return []
        return [
            ",".join(f"{nm}={i}" for (nm, _), i in zip(ranged_axes, combo))
            for combo in itertools.product(*(idxs for _, idxs in ranged_axes))
        ]

    @staticmethod
    def _north_up_geobox(
        arr: np.ndarray,
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        x_window: tuple[int, int],
        y_window: tuple[int, int],
    ) -> tuple[np.typing.NDArray, tuple[float, float, float, float, float, float]]:
        """Flip ``arr`` to north-up / west-to-east; return ``(arr, geotransform)``.

        Cell size comes from the full coordinate spacing so a 1-cell-wide window
        still carries the store's true resolution.
        """
        x_vals = x_coords[x_window[0] : x_window[1]]
        y_vals = y_coords[y_window[0] : y_window[1]]
        if x_vals.size > 1 and x_vals[0] > x_vals[-1]:
            arr = arr[:, :, ::-1]
            x_vals = x_vals[::-1]
        if y_vals.size > 1 and y_vals[0] < y_vals[-1]:
            arr = arr[:, ::-1, :]
            y_vals = y_vals[::-1]
        d_x = abs(cell_step(x_coords)) if x_coords.size > 1 else 1.0
        d_y = abs(cell_step(y_coords)) if y_coords.size > 1 else d_x
        geo = (
            float(x_vals[0] - d_x / 2.0),
            float(d_x),
            0.0,
            float(y_vals[0] + d_y / 2.0),
            0.0,
            -float(d_y),
        )
        return arr, geo

    @staticmethod
    def _assert_full_rank(arr: np.ndarray, n_dims: int, variable: str) -> None:
        """Assert a windowed read kept one axis per dimension (incl. size-1 ones).

        ``subset`` locates the spatial axes by their dimension index, so the array
        returned by the windowed read must have exactly ``n_dims`` axes; a future
        GDAL that squeezed singleton axes would invalidate those indices.

        Args:
            arr: The array returned by the windowed MDArray read.
            n_dims: The variable's dimension count.
            variable: Variable name, for the error message.

        Raises:
            RuntimeError: when ``arr.ndim != n_dims``.

        Examples:
            - A matching rank is accepted (returns ``None``)::

                >>> import numpy as np
                >>> from pyramids.netcdf import NetCDFBase
                >>> NetCDFBase._assert_full_rank(np.zeros((1, 4, 5)), 3, "soil") is None
                True

            - A squeezed read is rejected::

                >>> import numpy as np
                >>> from pyramids.netcdf import NetCDFBase
                >>> NetCDFBase._assert_full_rank(np.zeros((4, 5)), 3, "soil")
                Traceback (most recent call last):
                    ...
                RuntimeError: windowed read of 'soil' returned 2 axes, expected 3; cannot locate the spatial axes.
        """
        if arr.ndim != n_dims:
            raise RuntimeError(
                f"windowed read of {variable!r} returned {arr.ndim} axes, expected "
                f"{n_dims}; cannot locate the spatial axes."
            )

    @staticmethod
    def _axis_role(rg: Any, name: str) -> str | None:
        """CF spatial role of a coordinate variable: ``"Y"``, ``"X"``, or ``None``.

        Inspects the coordinate array's ``axis`` / ``standard_name`` / ``units``
        attributes. Returns ``None`` when the dimension has no coordinate array
        or no recognisable spatial attribute.

        Args:
            rg: The store's multidimensional root :class:`osgeo.gdal.Group`.
            name: Dimension / coordinate name to inspect.

        Returns:
            str or None: ``"Y"`` for a latitude / northing axis, ``"X"`` for a
            longitude / easting axis, or ``None`` when the role can't be
            determined.

        Examples:
            - Inspect a latitude coordinate of an opened multidim store::

                >>> nc._axis_role(nc._raster.GetRootGroup(), "lat")  # doctest: +SKIP
                'Y'
        """
        coord = open_mdarray(rg, name)
        if coord is None:
            return None
        # Attribute-only detection (empty ``name`` disables the name-pattern fallback): the
        # name-based stage lives in ``_named_spatial_axes`` and must stay separate so the
        # CF-attribute pass keeps precedence over it.
        role = detect_axis("", read_cf_attributes(coord))
        return role if role in ("X", "Y") else None

    @staticmethod
    def _detect_spatial_axes(
        rg: Any,
        dim_names: list[str],
        y_dim: str | None,
        x_dim: str | None,
    ) -> tuple[int, int]:
        """Resolve the ``(y_axis, x_axis)`` indices of a gridded variable.

        Resolution order: an explicit ``y_dim`` / ``x_dim`` override → CF axis /
        ``standard_name`` / ``units`` attributes on the coordinate variables →
        well-known dimension names (``y``/``lat``/…, ``x``/``lon``/…) → the two
        trailing dimensions (the common ``(…, y, x)`` layout).

        Args:
            rg: The multidimensional root group (``None`` skips CF-attribute
                detection — used by the pure name/trailing fallbacks).
            dim_names: The variable's dimension names, in storage order.
            y_dim: Optional explicit name of the ``y`` dimension.
            x_dim: Optional explicit name of the ``x`` dimension.

        Returns:
            tuple[int, int]: The ``(y_axis, x_axis)`` indices into ``dim_names``.

        Raises:
            ValueError: if only one of ``y_dim`` / ``x_dim`` is given, the two are
                equal, or a named override is not a dimension of the variable.

        Examples:
            - A layer dim interleaved between ``y`` and ``x`` is still resolved
              by name (``rg=None`` skips the CF-attribute step)::

                >>> from pyramids.netcdf import NetCDFBase
                >>> NetCDFBase._detect_spatial_axes(None, ["time", "y", "level", "x"], None, None)
                (1, 3)

            - An explicit override wins regardless of position::

                >>> from pyramids.netcdf import NetCDFBase
                >>> NetCDFBase._detect_spatial_axes(None, ["time", "y", "x"], "y", "x")
                (1, 2)
        """
        override = NetCDFBase._override_spatial_axes(dim_names, y_dim, x_dim)
        if override is not None:
            return override
        return (
            NetCDFBase._cf_spatial_axes(rg, dim_names)
            or NetCDFBase._named_spatial_axes(dim_names)
            or (len(dim_names) - 2, len(dim_names) - 1)
        )

    @staticmethod
    def _override_spatial_axes(
        dim_names: list[str], y_dim: str | None, x_dim: str | None
    ) -> tuple[int, int] | None:
        """Validate and apply an explicit ``y_dim`` / ``x_dim`` override.

        Args:
            dim_names: The variable's dimension names, in storage order.
            y_dim: Explicit ``y`` dimension name, or ``None``.
            x_dim: Explicit ``x`` dimension name, or ``None``.

        Returns:
            tuple[int, int] or None: The ``(y_axis, x_axis)`` indices when both
            names are given; ``None`` when neither is (so auto-detection
            proceeds).

        Raises:
            ValueError: when exactly one name is given, the two are equal, or a
                name is not a dimension of the variable.

        Examples:
            - Both names resolve to their indices::

                >>> from pyramids.netcdf import NetCDFBase
                >>> NetCDFBase._override_spatial_axes(["time", "y", "x"], "y", "x")
                (1, 2)

            - Neither name defers to auto-detection (returns ``None``)::

                >>> from pyramids.netcdf import NetCDFBase
                >>> NetCDFBase._override_spatial_axes(["y", "x"], None, None) is None
                True
        """
        if y_dim is None and x_dim is None:
            return None
        if (y_dim is None) != (x_dim is None):
            raise ValueError("pass both y_dim and x_dim, or neither.")
        if y_dim == x_dim:
            raise ValueError(f"y_dim and x_dim must differ; both are {y_dim!r}.")
        for value, label in ((y_dim, "y_dim"), (x_dim, "x_dim")):
            if value not in dim_names:
                raise ValueError(
                    f"{label}={value!r} is not a dimension of this variable; "
                    f"available: {dim_names}"
                )
        return dim_names.index(cast("str", y_dim)), dim_names.index(cast("str", x_dim))

    @staticmethod
    def _cf_spatial_axes(rg: Any, dim_names: list[str]) -> tuple[int, int] | None:
        """``(y_axis, x_axis)`` from CF coordinate attributes, or ``None``.

        Returns ``None`` when there is no root group or the coordinate variables
        don't carry recognisable spatial attributes for both axes.

        Args:
            rg: The multidimensional root group, or ``None``.
            dim_names: The variable's dimension names, in storage order.

        Returns:
            tuple[int, int] or None: The ``(y_axis, x_axis)`` indices when both
            spatial axes are identified from coordinate attributes, else ``None``.

        Examples:
            - Without a root group there are no attributes to read::

                >>> from pyramids.netcdf import NetCDFBase
                >>> NetCDFBase._cf_spatial_axes(None, ["time", "y", "x"]) is None
                True
        """
        if rg is None:
            return None
        coordinates = coordinate_attributes(rg, dim_names)
        x_idx, y_idx = map_axes(coordinates[name] for name in dim_names)
        return None if y_idx is None or x_idx is None else (y_idx, x_idx)

    @staticmethod
    def _named_spatial_axes(dim_names: list[str]) -> tuple[int, int] | None:
        """``(y_axis, x_axis)`` from well-known dimension names, or ``None``.

        Matches each dimension name case-insensitively against
        :data:`_Y_DIM_NAMES` / :data:`_X_DIM_NAMES`.

        Args:
            dim_names: The variable's dimension names, in storage order.

        Returns:
            tuple[int, int] or None: The ``(y_axis, x_axis)`` indices when both a
            y-like and an x-like name are present, else ``None``.

        Examples:
            - Recognised names resolve even when interleaved::

                >>> from pyramids.netcdf import NetCDFBase
                >>> NetCDFBase._named_spatial_axes(["time", "y", "soil", "x"])
                (1, 3)

            - Unrecognised names return ``None``::

                >>> from pyramids.netcdf import NetCDFBase
                >>> NetCDFBase._named_spatial_axes(["time", "a", "b"]) is None
                True
        """
        lowered = [n.lower() for n in dim_names]
        y_named = next((i for i, n in enumerate(lowered) if n in _Y_DIM_NAMES), None)
        x_named = next((i for i, n in enumerate(lowered) if n in _X_DIM_NAMES), None)
        if y_named is not None and x_named is not None:
            return y_named, x_named
        return None

    @staticmethod
    def _read_axis_coords(rg: Any, name: str, axis_label: str) -> np.typing.NDArray:
        """Read a spatial axis's 1-D coordinate values, or raise a clear error.

        A gridded variable can name a spatial dimension that has no indexing
        (coordinate) variable — e.g. WRF ``south_north`` / ``west_east``.
        ``OpenMDArray`` then returns ``None`` (or raises), so guard it with an
        actionable message instead of an opaque ``AttributeError``.

        Args:
            rg: The store's root :class:`osgeo.gdal.Group`.
            name: Coordinate (indexing) array name — the spatial dimension name.
            axis_label: ``"x"`` / ``"y"``, used in the error message.

        Returns:
            The coordinate values as a 1-D ``float64`` :class:`numpy.ndarray`.

        Raises:
            ValueError: When the dimension has no readable 1-D coordinate array.
        """
        coord = open_mdarray(rg, name)
        values = None if coord is None else coord.ReadAsArray()
        if values is None:
            raise ValueError(
                f"the {axis_label} dimension {name!r} has no 1-D coordinate "
                "variable; subset() needs x/y coordinates to window and "
                "georeference the grid."
            )
        return np.asarray(values, dtype="float64")

    @staticmethod
    def _detect_time_axis(dim_names: list[str], y_axis: int, x_axis: int) -> int | None:
        """Index of the time dimension, or the first non-spatial axis as fallback.

        The ``time=`` selector applies to this axis; any other non-spatial axis
        is selected through ``**dims`` by name.

        Args:
            dim_names: Dimension names in storage order.
            y_axis: Index of the ``y`` (row) axis to exclude.
            x_axis: Index of the ``x`` (column) axis to exclude.

        Returns:
            The time axis index, the first non-spatial axis if no dimension is
            time-like, or ``None`` when the variable is purely ``(y, x)``.

        Examples:
            - A dimension named ``"time"`` is the time axis:
                ```python
                >>> NetCDFBase._detect_time_axis(["time", "y", "x"], 1, 2)
                0

                ```
            - With no time-like name, the first non-spatial axis is used:
                ```python
                >>> NetCDFBase._detect_time_axis(["level", "member", "y", "x"], 2, 3)
                0

                ```
            - A purely 2-D ``(y, x)`` variable has no time axis:
                ```python
                >>> NetCDFBase._detect_time_axis(["y", "x"], 0, 1) is None
                True

                ```
        """
        time_like = {"time", "valid_time", "forecast_reference_time", "t"}
        fallback = None
        result = None
        for axis, name in enumerate(dim_names):
            if axis in (y_axis, x_axis):
                continue
            if fallback is None:
                fallback = axis
            if name.lower() in time_like:
                result = axis
                break
        return result if result is not None else fallback

    @staticmethod
    def _md_array_no_data(md_arr: Any) -> float | None:
        """Native no-data for an MDArray — driver value first, then CF attrs.

        Args:
            md_arr: The :class:`osgeo.gdal.MDArray` to inspect.

        Returns:
            The no-data value as a ``float``: the driver's value if set, else the
            ``missing_value``, ``_FillValue``, then ``nodata`` CF attribute, else
            ``None``. ``nodata`` is the attribute :meth:`DatasetCollection.to_netcdf`
            writes, since GDAL's multidim writer rejects ``_FillValue``.
        """
        result = md_arr.GetNoDataValueAsDouble()
        if result is None:
            for attr_name in ("missing_value", "_FillValue", "nodata"):
                try:
                    attr = md_arr.GetAttribute(attr_name)
                except RuntimeError:
                    attr = None
                if attr is not None:
                    result = float(np.asarray(attr.ReadAsDoubleArray()).ravel()[0])
                    break
        return cast("float | None", result)

    @staticmethod
    def _reproject_bbox_envelope(
        bbox: Bbox,
        src_crs: int | str,
        dst_srs: Any,
        densify: int,
    ) -> Bbox:
        """Reproject a bbox into the store's native CRS and return its envelope.

        Densifies each edge before transforming so the projected envelope
        encloses the curved boundary of a lon/lat box on a projected grid
        (conservative over-cover). When the destination has no CRS, or matches
        the source, the bbox is treated as already native.

        Args:
            bbox: ``(min_x, min_y, max_x, max_y)`` in the source CRS.
            src_crs: Source CRS — an EPSG ``int`` or a WKT/PROJ/``"EPSG:n"`` string.
            dst_srs: Destination :class:`osgeo.osr.SpatialReference`, or ``None``
                when the store has no grid mapping.
            densify: Number of points sampled along each bbox edge (``>= 2``).

        Returns:
            The ``(min_x, min_y, max_x, max_y)`` envelope in the destination CRS.

        Examples:
            - With no destination CRS the bbox is returned unchanged (treated as
              already native):
                ```python
                >>> NetCDFBase._reproject_bbox_envelope((-1.0, -2.0, 3.0, 4.0), 4326, None, 5)
                (-1.0, -2.0, 3.0, 4.0)

                ```
        """
        min_x, min_y, max_x, max_y = (float(v) for v in bbox)
        # `sr_from_user_input` handles the int-vs-string spelling and stamps
        # traditional axis order itself, so the restamp below it was redundant.
        # It also resolves a CRS whose code only GDAL's PROJ database carries
        # (#943), and raises CRSError where the raw call raised RuntimeError.
        src = sr_from_user_input(src_crs)
        # Normalise the destination *before* the identity check, not after.
        # `IsSame` is axis-mapping sensitive for a geographic CRS
        # (`IGNORE_DATA_AXIS_TO_SRS_AXIS_MAPPING` defaults to `NO`), and `src`
        # comes out of `sr_from_user_input` stamped traditional while a
        # `GetSpatialRef()` off the store carries authority order -- so EPSG:4326
        # against EPSG:4326 compared *unequal* and took the densified
        # round-trip. Comparing the clone answers that in GDAL rather than
        # through pyproj: `crs_equal` re-parses both sides with
        # `pyproj.CRS.from_user_input` and returns False -- not "unknown" -- for
        # a CRS GDAL accepts and pyproj refuses, so such a CRS would compare
        # unequal to itself. Same reasoning as the revert in
        # `dataset/engines/spatial.py`, with the normalisation that revert
        # relies on made explicit here.
        dst = dst_srs.Clone() if dst_srs is not None else None
        if dst is not None:
            dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        if dst is None or src.IsSame(dst):
            return min_x, min_y, max_x, max_y
        transform = osr.CoordinateTransformation(src, dst)
        edge = np.linspace(0.0, 1.0, max(int(densify), 2))
        xs = np.concatenate(
            [
                min_x + edge * (max_x - min_x),
                min_x + edge * (max_x - min_x),
                np.full_like(edge, min_x),
                np.full_like(edge, max_x),
            ]
        )
        ys = np.concatenate(
            [
                np.full_like(edge, min_y),
                np.full_like(edge, max_y),
                min_y + edge * (max_y - min_y),
                min_y + edge * (max_y - min_y),
            ]
        )
        proj_x: list[float] = []
        proj_y: list[float] = []
        for px, py in zip(xs, ys):
            tx, ty, _ = transform.TransformPoint(float(px), float(py))
            proj_x.append(tx)
            proj_y.append(ty)
        return min(proj_x), min(proj_y), max(proj_x), max(proj_y)

    @classmethod
    def from_xarray(
        cls,
        dataset: Any,
        path: str | Path | None = None,
    ) -> NetCDFBase:
        """Facade — delegates to :func:`pyramids.netcdf.engines.interop.from_xarray`.

        See that function for the full contract. ``from_xarray`` builds a new
        container (it does not operate on an existing instance), so its body
        lives in the module-level engine function rather than on the
        instance-bound :class:`~pyramids.netcdf.engines.interop.Interop` engine;
        ``cls`` is threaded through so the file is read back as the concrete
        ``NetCDF`` subtype.
        """
        return _interop.from_xarray(cls, dataset, path)


class Variable(NetCDFBase):
    """A single variable extracted from a NetCDFBase container — always a valid raster.

    Returned by :meth:`NetCDFBase.get_variable`, :meth:`pyramids.netcdf.engines.selection._Selection.subset`, :meth:`NetCDFBase.sel`,
    and the spatial operations (``crop`` / ``to_crs`` / ``resample``) when called on a
    variable subset. A ``Variable`` *is* a raster (``band_count >= 1``), so every
    operation inherited from :class:`~pyramids.dataset.Dataset` — ``read_array``,
    ``crop``, ``plot``, ``sel`` … — is meaningful on it, unlike a
    :class:`NetCDF`.

    Part of the API-1 container/variable identity split (issue #614): ``get_variable``
    now returns this concrete type so callers can tell a variable from a container by
    type (``isinstance(x, Variable)``) rather than by runtime flags. ``NetCDFBase``
    remains the (deprecated) base alias for one major version, so existing
    ``isinstance(x, NetCDFBase)`` checks keep working.

    Examples:
        - Extract a variable and read its data (it behaves as a raster):
            ```python
            >>> from pyramids.netcdf import NetCDFBase  # doctest: +SKIP
            >>> nc = NetCDFBase.read_file("cube.nc")  # doctest: +SKIP
            >>> var = nc.get_variable("temperature")  # doctest: +SKIP
            >>> var.read_array().shape  # (time, lat, lon) -- one band dim kept  # doctest: +SKIP
            (12, 180, 360)
            >>> # since #1241 the default keeps every band dimension, so a
            >>> # (time, level, lat, lon) variable reads 4-D, not a flattened 3-D

            ```
        - Select along a band dimension — the result is another Variable:
            ```python
            >>> first = var.sel(time=0)  # doctest: +SKIP
            >>> first.band_count  # doctest: +SKIP
            1

            ```
    """

    def _check_not_container(self, operation: str) -> None:
        """No-op: a variable is always a valid raster, so spatial ops are always allowed.

        The base guard only fires for a root MDIM container; a ``Variable`` can never
        be one, so the check is unnecessary here. Overriding it makes the type contract
        explicit and keeps the guard out of the hot path for variable operations.
        """
        return None

    def _summary_text(self) -> str:
        """Describe the raster this variable is; see :func:`_variable_summary`.

        Returns:
            str: A short multi-line variable summary.
        """
        return _variable_summary(self)


class NetCDF(NetCDFBase):
    """A NetCDFBase container (the root MDIM group) holding variables, dimensions, attributes.

    Returned by :meth:`NetCDFBase.read_file`, :meth:`NetCDFBase.from_array`, and
    :meth:`NetCDFBase.get_group`. A container is **not** a single raster (``band_count == 0``);
    the raster-level operations inherited from :class:`~pyramids.dataset.Dataset`
    (``read_array``, a band-level ``crop`` on the container itself, …) are not meaningful
    here — extract a variable first with ``nc.get_variable('name')``. NetCDF-level
    ``crop`` / ``to_crs`` / ``resample`` still work by fanning out over every variable.

    Part of the API-1 container/variable identity split (issue #614). ``NetCDFBase`` remains
    the (deprecated) base alias for one major version, so existing ``isinstance(x, NetCDFBase)``
    checks keep working.

    Examples:
        - Open a store and list its variables, then drill into one:
            ```python
            >>> from pyramids.netcdf import NetCDFBase  # doctest: +SKIP
            >>> nc = NetCDFBase.read_file("cube.nc")  # doctest: +SKIP
            >>> nc.variable_names  # doctest: +SKIP
            ['temperature', 'precipitation']
            >>> nc.get_variable("temperature").band_count  # doctest: +SKIP
            12

            ```
    """

    def _summary_text(self) -> str:
        """Describe the cube this container is; see :func:`_container_summary`.

        Returns:
            str: A short multi-line container summary.
        """
        return _container_summary(self)
