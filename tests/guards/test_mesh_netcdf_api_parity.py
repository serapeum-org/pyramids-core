"""`MeshDataset` and `NetCDFBase` must not drift apart (#1788, widened by #1802).

The comparison runs where the members are. #1645 took the mesh's flat facades away and left
`NetCDFBase`'s flat members standing, so the two flat surfaces share few names (47 when #1923
measured it), and most of the shared API sits on the nine engines both classes have. Three sweeps
together cover it:

* this file compares the parameter names of every member the two share, flat or on an engine, and
  classifies every flat member of `NetCDFBase` the mesh lacks (#1840);
* `test_mesh_netcdf_engine_census.py` does the rest (#1923): the engine members only one side has,
  the defaults of the parameters both take, and what the shared members return.

Every difference is recorded with a reason, and a record that no longer holds fails as well.

The two share no base class -- `NetCDFBase(CFHistoryMixin, Dataset)` versus
`MeshDataset(_MeshFacades)` -- but the mesh API is deliberately aligned with the NetCDF one: the
same member name is meant to mean the same thing on both. Nothing enforced that. There is no
inheritance to carry a change across, and the only other parity test in the repo
(`tests/base/test_timeseries_parity.py`) pins *numerical* parity, not API parity.

So they drifted silently, and the divergence was found by audit rather than by a failing test:
`mesh.variables["x"]` raised `TypeError` where `nc.variables["x"]` returned a variable, and
`MeshDataset.data_vars` carried no `DeprecationWarning` while `NetCDFBase.data_vars` did.

#1788 closed those two with a five-name allowlist and said what it was deferring: "widening it to
every shared member would need a rule for the members that legitimately differ". #1802 is that
widening. The guard is now a reflection sweep plus a documented divergence set, so the obligation
is inverted: a shared member that is not classified MUST agree, and a new divergence fails by name.

**What the sweep reaches** is counted, not assumed. A property has no signature to compare and an
`*args`/`**kwargs` facade has a meaningless one, so the floor test asserts how many members are
really COMPARED as well as how many are shared: turning methods into facades shrinks what is guarded,
and the shared total would not notice.

The rule for "legitimately differ" is `DIVERGENT` below, and writing it is where the real work
went -- each differing member needed a judgement, in one of four kinds:

- a **model difference** a mesh forces (it indexes by element and time, not by arbitrary
  dimension name), which is permanent;
- a **capability gap** on the mesh side, marked `GAP:` -- missing features that apply just as
  well to a mesh's time axis. Making them visible is this guard's point; closing them is not
  (each needs its own issue);
- **vocabulary drift** for one concept (`band=` versus `variable_name=`), a rename nobody has
  done;
- one **semantic collision**, marked `COLLISION:` -- `spatial.resample` changes the cell size on
  `NetCDFBase` (`cell_size=`) and bins time on `MeshDataset` (`freq=`), where it is a deprecated
  alias of `selection.resample`. No signature rule can catch that, which is why it is written down.

Reasons are prose, and the guard only checks they are present and non-placeholder. It deliberately
does not pattern-match a reason against the measured parameter names: that would push the reasons
toward satisfying a matcher rather than informing a reader. Keeping them accurate is review work,
and review has already caught two rounds of it (`1a8202474`, and the four reasons L2 found).

Members absent on one side are now explicit entries in `ABSENT_ON_MESH` rather than the
`pytest.skip` the first version emitted, so "is that intentional or a gap" has a recorded answer.
"""

from __future__ import annotations

import inspect
import re
import warnings

import numpy as np
import pytest

from pyramids.netcdf import NetCDFBase
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.engines.selection import _MeshSelection

#: The xarray-compatibility aliases. Each is deprecated in favour of an engine accessor, and
#: #1645 removed all four at 0.90.0, from `NetCDFBase` as well as the mesh, so there is no longer a
#: pair to compare or a deprecation window to describe. The constants and the two test classes that
#: swept them are gone with the members; `TestTheVocabularyIsReachable` below keeps the part that
#: still means something -- that each class reports its dimensions and attributes under some name.
XARRAY_ALIASES: tuple[str, ...] = ()

pytestmark = pytest.mark.core

#: A rectangular CF file with several variables.
NETCDF = "tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc"
#: The committed UGRID fixture.
MESH = "tests/data/netcdf/ugrid/ugrid.nc"


def _public_members(cls: type) -> set[str]:
    """Return the public attribute names a class exposes.

    Args:
        cls: The class to inspect.

    Returns:
        Every name on the class that does not start with an underscore.
    """
    return {name for name in dir(cls) if not name.startswith("_")}


def _parameters(cls: type, name: str) -> list[str] | None:
    """Return a member's parameter names, or None when there is no signature to compare.

    Uses `inspect.getattr_static` so a property is returned as the descriptor rather than being
    evaluated against an instance.

    Args:
        cls: The class holding the member.
        name: The member name.

    Returns:
        The parameter names with `self`/`cls` removed, or ``None`` for a property or anything
        whose signature cannot be read.
    """
    member = inspect.getattr_static(cls, name)
    # A raw `classmethod`/`staticmethod` object is not callable, so `inspect.signature` raises
    # TypeError on it and the member would be silently exempt. Unwrap to the underlying function
    # first -- this is what recovers `read_file`, `open_mfdataset`, `from_bytes`, `from_xarray`
    # and `from_zarr`, five members the first version of this sweep never compared.
    member = getattr(member, "__func__", member)
    parameters = None
    if not isinstance(member, property):
        try:
            signature = inspect.signature(member)
        except (TypeError, ValueError):
            signature = None
        if signature is not None:
            parameters = [p for p in signature.parameters if p not in ("self", "cls")]
    return parameters


def _forwards_everything(parameters: list[str]) -> bool:
    """Whether a parameter list is nothing but `*args`/`**kwargs`.

    The membership test must require at least one forwarding parameter. `set() <= {"args",
    "kwargs"}` is ``True`` -- the empty set is a subset of everything -- so a plain
    ``subset`` check treats a **zero-argument** signature as a forwarding facade and exempts it
    from the sweep. That hole hid 11 genuine divergences where `MeshDataset` takes no parameters
    at all and `NetCDFBase` takes real ones (`argmax`, `cumsum`, `sortby`, `to_xarray`, ...).
    A zero-argument signature is perfectly comparable, and it is compared.

    Args:
        parameters: One side's parameter names, `self`/`cls` already removed.

    Returns:
        ``True`` only when the list is non-empty and holds nothing but `args`/`kwargs`.
    """
    return bool(parameters) and set(parameters) <= {"args", "kwargs"}


def _is_facade(netcdf_parameters: list[str], mesh_parameters: list[str]) -> bool:
    """Whether either side only takes `*args`/`**kwargs`, leaving nothing to compare.

    Args:
        netcdf_parameters: `NetCDFBase`'s parameter names.
        mesh_parameters: `MeshDataset`'s parameter names.

    Returns:
        ``True`` when a signature comparison would be meaningless.
    """
    return _forwards_everything(netcdf_parameters) or _forwards_everything(
        mesh_parameters
    )


#: Shared members whose signature cannot be read even after unwrapping, each with the reason.
#: Without this the `except TypeError` below would exempt them silently -- which is how five
#: classmethods escaped the first version of this sweep.
UNREADABLE: dict[str, str] = {
    "concat": "a `_joins_cubes`/`_joins_meshes` descriptor object, not a function",
    "merge": "a `_joins_cubes`/`_joins_meshes` descriptor object, not a function",
}

SHARED_MEMBERS = sorted(_public_members(NetCDFBase) & _public_members(MeshDataset))

#: The flat members the mesh lacks. `NetCDFBase` keeps them as shortcuts to its engines; the mesh
#: does not grow them back (#1840, settled in #1923).
NC_ONLY_MEMBERS = sorted(_public_members(NetCDFBase) - _public_members(MeshDataset))

SHARED_ENGINES = sorted(
    name
    for name in (
        "io",
        "spatial",
        "analysis",
        "selection",
        "variables",
        "glyph",
        "interop",
        "terrain",
        "vector",
    )
    if getattr(NetCDFBase, name, None) is not None
    and getattr(MeshDataset, name, None) is not None
)


#: Shared members whose signatures legitimately differ, each with the reason it is allowed to.
#: This is the inverse of the old five-name allowlist: a shared member NOT listed here MUST agree,
#: and a new divergence fails by name. Grouped by the kind of difference, because the three kinds
#: call for different follow-ups -- a model difference is permanent, a capability gap is a missing
#: feature, and vocabulary drift is a rename nobody has done yet.
#:
#: The classification is the work #1788 deferred ("a rule for the members that legitimately
#: differ"). Reasons are written from the measured signatures, not from the docstrings.
#: A reason holds wherever the member is reached: most of these are on an engine on the mesh, where
#: ENGINE_BASELINE holds the parameters they explain.
DIVERGENT: dict[str, str] = {
    # the mesh addresses a variable where the NetCDF addresses a band or an axis
    "animate": (
        "NetCDF animates `variable` along `dim`; a mesh animates its one time axis, so it "
        "takes `variable_name`, `interval` and `backend` instead"
    ),
    "aspect": "`band=`/`chunks=` are raster concepts; a mesh selects by `variable_name=`",
    "convert_units": "vocabulary: `band=` versus `variable_name=` for the same concept",
    "cumulative_integrate": "NetCDF integrates along `dim`; a mesh integrates its one time axis",
    "curvefit": (
        "the mesh fits over its time axis, so it selects a variable instead of a `dim`"
    ),
    "differentiate": "NetCDF differentiates along `dim`; a mesh has only its time axis",
    "focal_apply": "a mesh neighbourhood is `rings`/`reach` over topology, not a raster `radius`",
    "focal_mean": "a mesh neighbourhood is `rings`/`reach` over topology, not a raster `radius`",
    "focal_std": "a mesh neighbourhood is `rings`/`reach` over topology, not a raster `radius`",
    "integrate": "NetCDF integrates along `dim`; a mesh integrates its one time axis",
    # `plot` was here with this measurement, taken when the mesh's flat plot was the real
    # method: "a mesh draws cells and edges, so the raster-only options do not apply: it lacks
    # `animate`, `axes`, `cells`, `chunks`, `exclude_value`, `facet`, `fig`, `selectors` and
    # `variable`, and adds `cmap` and `variable_name`." #1855 made `MeshDataset.plot` a thin
    # `*args`/`**kwargs` facade over `glyph.plot`, because a runtime_checkable protocol resolves
    # attributes on the object itself -- so `_is_facade` now exempts the flat pair and the entry
    # could no longer be true of it. The option difference is between the two `glyph.plot`, and
    # ENGINE_BASELINE holds it since #2059 gave the NetCDF one a signature of its own.
    "polyfit": "the mesh fits over its time axis, so it selects a variable instead of a `dim`",
    "rank": "NetCDF ranks along `dim`; a mesh ranks a named variable over time",
    "weighted": (
        "a mesh weights every face by its area at one `time_index`; `weights=`/`dims=` are "
        "the rectangular form"
    ),
    # constructors and readers. Recovered by the `__func__` unwrap above; the first version
    # of this sweep never compared them, because `inspect.signature` refuses a raw classmethod.
    "from_bytes": (
        "the mesh reader is narrower: no `name`, `read_only` or "
        "`open_as_multi_dimensional`, which are MDIM-container concerns"
    ),
    "from_xarray": "vocabulary: `dataset=` versus `ds=` for the same argument",
    "from_zarr": (
        "the mesh forwards `**kwargs`; `chunks`/`storage_options`/`level`/`data_name` are "
        "MDIM-container concerns"
    ),
    "open_mfdataset": (
        "a mesh opens UGRID files by `mesh_name`/`driver`/`sort`; the NetCDF reader takes "
        "`variable`/`parallel`/`preprocess`"
    ),
    "read_file": (
        "a mesh reads UGRID by `mesh_name`/`driver`/`lazy`/`options`; the NetCDF reader takes "
        "`read_only`, `open_options` and the MDIM options "
        "`open_as_multi_dimensional`/`vsi`/`file_i`"
    ),
    # the mesh's own form of the same operation: an axis it need not name, a superset, or
    # a vocabulary difference. None of these is a missing feature.
    "convert_calendar": "the mesh has one time axis, so it needs no `dim` to name",
    "interp_calendar": "the mesh has one time axis, so it needs no `dim` to name",
    "info": "the mesh also reports `drivers`; a superset, not a conflict",
    "to_dask_dataframe": "vocabulary: `chunks=` versus `npartitions=` for the same partitioning",
    "to_file": "a mesh writes UGRID through `driver`/`options`; the NetCDF form is `**kwargs`",
    "to_zarr": (
        "the mesh forwards `**kwargs` to xarray's `Dataset.to_zarr`, so `mode`, `compute`, "
        "`storage_options`, `chunks` and `compressor` are reachable undeclared; "
        "`overview_factors`/`overview_resampling` are raster-only"
    ),
    # same parameter names, different ORDER: the mesh makes `dim` keyword-only and optional
    # because its dimension vocabulary is fixed. The consequence is a silent positional foot-gun,
    # pinned by TestTheMeshRefusesTheRectangularPositionalCall below.
    "bfill": "`dim` is keyword-only and optional on a mesh: its vocabulary is fixed",
    "dropna": "`dim` is keyword-only and optional on a mesh: its vocabulary is fixed",
    "ffill": "`dim` is keyword-only and optional on a mesh: its vocabulary is fixed",
    "interpolate_na": "`dim` is keyword-only and optional on a mesh: its vocabulary is fixed",
    "rolling": "`dim` is keyword-only and optional on a mesh: its vocabulary is fixed",
    "reduce": "`dim` is absent entirely: a mesh reduces over time or elements, and `groupby` moves",
    # a different data model: a mesh indexes by element and time, not by arbitrary dimension
    "drop_isel": "a mesh drops by `indices` along one axis, not by `**indexers`",
    "drop_sel": "a mesh drops by `values`; `errors=`/`labels=` are the xarray-shaped form",
    "get": "parameter name only (`name=` versus `key=`); both take one lookup and a default",
    "head": "a mesh takes `n` along its one axis, not per-dimension `**indexers`",
    "isel": (
        "a mesh indexes by `time`/`element`, not by `**indexers`; it also lacks `drop`, "
        "which only means anything for a dropped scalar coordinate"
    ),
    "sel": "a mesh selects on `time`; a rectangular container selects on any coordinate",
    "tail": "a mesh takes `n` along its one axis, not per-dimension `**indexers`",
    "thin": "a mesh thins by `step` along its one axis, not per-dimension `**indexers`",
    # The four capability gaps #1816 closed. `interp_like`'s entry is gone entirely -- its
    # signatures are now identical, so it is swept like any other member and a future
    # divergence fails by name. The three below still diverge, but only by `dim` (and
    # `variable_name` on `coarsen`), which the model forces: a mesh has one time axis, so there
    # is nothing to name. They are therefore MODEL entries now, not GAP entries -- deleting
    # them would make the sweep flag an undeclared divergence.
    "coarsen": (
        "the mesh has one time axis, so it drops `dim`; `variable_name` is a mesh-only "
        "capability. `boundary`, `skipna` and `q` were added by #1816"
    ),
    "diff": (
        "the mesh has one time axis, so it drops `dim`. `label` was added by #1816"
    ),
    "shift": (
        "the mesh has one time axis, so it drops `dim`. `fill_value` was added by #1816"
    ),
    # the mesh takes NO parameters where the NetCDF takes real ones. Recovered by fixing
    # `_is_facade`, which treated an empty parameter list as a forwarding facade and exempted all
    # eleven. Each loses `dim` for the usual model reason, and most also lose an axis-agnostic
    # option that a mesh's time axis would use just as well -- those are marked GAP: and belong
    # with #1816.
    "argmax": "the mesh has one time axis, so it drops `dim`. `skipna` was added by #1816",
    "argmin": "the mesh has one time axis, so it drops `dim`. `skipna` was added by #1816",
    "copy": "the NetCDF copy can write to `path`; a mesh copy is in-memory only",
    "cumprod": "the mesh has one time axis, so it drops `dim`. `skipna` was added by #1816",
    "cumsum": "the mesh has one time axis, so it drops `dim`. `skipna` was added by #1816",
    "cumulative": "the mesh has one time axis, so it drops `dim` (#1840)",
    "extract_series": (
        "a mesh reads one NAMED variable rather than reducing pixels under a feature, so it "
        "takes `variable_name` instead of the raster `reducer`/`name` pair (#1840)"
    ),
    "write_array": (
        "a mesh has no pixel grid, so no `top_left_corner`, `window` or `band` to target; "
        "it names the `variable` whose element-indexed values it replaces (#1840)"
    ),
    "groupby_bins": "the mesh has one time axis, so it drops `dim` (#1840)",
    "stats": (
        "a mesh has no bands and no GDAL `approx_ok`, so it takes neither; the mask a raster "
        "takes as a GeoDataFrame is `analysis.zonal_stats` on a mesh (#1840)"
    ),
    "to_xyz": (
        "a mesh dumps one row per ELEMENT, so it names a `variable` rather than `bands`; "
        "writing to `path` is `io.to_file` on a mesh (#1840)"
    ),
    "rolling_exp": "the mesh has one time axis, so it drops `dim` (#1840)",
    "drop_duplicates": "the mesh has one time axis, so it drops `dim`. `keep` was added by #1816",
    "idxmax": "the mesh has one time axis, so it drops `dim`. `skipna` was added by #1816",
    "idxmin": "the mesh has one time axis, so it drops `dim`. `skipna` was added by #1816",
    "sortby": "the mesh has one time axis, so it drops `dim`. `ascending` was added by #1816",
    "squeeze": "`dim` only: a mesh has no arbitrary dimension to squeeze",
    "to_xarray": (
        "GAP: no `decode_times` and no `chunks` on the mesh bridge. NOT the same shape as "
        "the eight above: on NetCDFBase both are read-path options (a dask read, CF time "
        "decoding), while the mesh's `to_xarray` exports an in-memory mesh -- mirroring "
        "them would mean inventing export semantics, not copying the twin's. `chunks` also "
        "needs the dask extra. Left recorded deliberately (#1816)"
    ),
    "to_crs": (
        "a mesh reprojects its nodes, so the warp options (`method`, `maintain_alignment`, "
        "`cell_size`, `bbox`, `multithread`) have no pixels to act on"
    ),
    # one name, two different operations. The sharpest entry here: this is not a signature
    # difference but a semantic collision, and no signature rule can catch it.
    "resample": (
        "COLLISION: NetCDFBase resamples SPACE to a new cell size; on the mesh the name is a "
        "deprecated alias of `selection.resample`, which bins TIME. The mesh form of the "
        "spatial one is `spatial.regrid` (#1923)"
    ),
}

#: Engine-level signature differences AS MEASURED: `engine.member` -> (`NetCDFBase`'s parameters,
#: `MeshDataset`'s parameters), as `_parameters` reads them: names in order, not defaults or kinds.
#: A NEW disagreement fails, and so does a recorded one whose parameters change on either side. Until
#: #1863 only the member names were stored, so a recorded member could change to anything that still
#: disagreed. Each has a reason, in ENGINE_REASONS or, by member name, in DIVERGENT.
ENGINE_BASELINE: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "analysis.apply": (
        ('func', 'band', 'inplace', 'elementwise'),
        ('func', 'variable_name'),
    ),
    "analysis.astype": (
        ('dtype', 'no_data_value'),
        ('dtype', 'variable_name', 'no_data_value'),
    ),
    "analysis.calc": (
        ('expr', 'others', 'dtype'),
        ('expr', 'others', 'variable_name', 'dtype'),
    ),
    "analysis.clip": (
        ('min', 'max', 'bound_names'),
        ('min', 'max', 'variable_name', 'bound_names'),
    ),
    "analysis.combine": (
        ('other', 'func', 'band', 'no_data_value'),
        ('other', 'func', 'variable_name', 'no_data_value'),
    ),
    "analysis.count_domain_cells": (('band',), ('variable_name', 'time_index')),
    "analysis.data_extent": (('band',), ('variable_name',)),
    "analysis.domain_area": (('band', 'unit'), ('variable_name', 'unit', 'time_index')),
    "analysis.extract": (
        ('band', 'exclude_value', 'mask'),
        ('x', 'y', 'variable_name', 'exclude_value'),
    ),
    "analysis.extract_series": (
        ('features', 'reducer', 'name'),
        ('features', 'variable_name'),
    ),
    "analysis.fill_domain": (('value', 'inplace', 'path'), ('value', 'variable_name')),
    "analysis.fillna": (('value',), ('value', 'variable_name')),
    "analysis.focal_apply": (
        ('func', 'radius', 'chunks', 'band'),
        ('func', 'rings', 'variable_name', 'reach'),
    ),
    "analysis.focal_mean": (
        ('radius', 'chunks', 'band'),
        ('rings', 'variable_name', 'reach'),
    ),
    "analysis.focal_std": (
        ('radius', 'chunks', 'band'),
        ('rings', 'variable_name', 'reach'),
    ),
    "analysis.footprint": (
        ('band', 'exclude_values', 'max_samples'),
        ('variable_name', 'exclude_values'),
    ),
    "analysis.get_histogram": (
        ('band', 'bins', 'min_value', 'max_value', 'include_out_of_range', 'approx_ok'),
        (
            'bins',
            'value_range',
            'variable_name',
            'min_value',
            'max_value',
            'include_out_of_range',
        ),
    ),
    "analysis.isin": (('test_elements',), ('test_elements', 'variable_name')),
    "analysis.isnull": ((), ('variable_name',)),
    "analysis.match_histogram": (
        ('reference', 'band', 'reference_band', 'bins'),
        ('reference', 'variable_name', 'reference_variable', 'bins'),
    ),
    "analysis.normalize": ((), ('variable_name',)),
    "analysis.notnull": ((), ('variable_name',)),
    "analysis.percentile_stretch": (
        ('lower', 'upper', 'band'),
        ('lower', 'upper', 'variable_name'),
    ),
    "analysis.proximity": (
        ('band', 'target_values', 'distance_units', 'max_distance', 'nodata'),
        (
            'target_faces',
            'variable_name',
            'target_values',
            'distance_units',
            'max_distance',
        ),
    ),
    "analysis.round": (('decimals',), ('decimals', 'variable_name')),
    "analysis.sample": (
        (
            'points',
            'points_crs',
            'bands',
            'masked',
            'on_out_of_bounds',
            'unpack',
            'as_series',
        ),
        ('variable_name', 'x', 'y', 'points', 'method', 'time_index'),
    ),
    "analysis.sieve": (
        ('threshold', 'band', 'connectedness', 'mask'),
        ('threshold', 'variable_name', 'method', 'mask'),
    ),
    "analysis.stats": (('band', 'mask', 'approx_ok'), ()),
    "analysis.where": (
        ('cond', 'other', 'drop'),
        ('cond', 'other', 'variable_name', 'drop'),
    ),
    "glyph.animate": (
        (
            'variable',
            'dim',
            'kwargs',
        ),
        (
            'variable_name',
            'interval',
            'backend',
            'kwargs',
        ),
    ),
    "glyph.plot": (
        (
            'variable',
            'backend',
            'selectors',
            'facet',
            'axes',
            'kind',
            'animate',
            'chunks',
            'basemap',
            'exclude_value',
            'title',
            'colorbar',
            'points',
            'color',
            'contour',
            'cells',
            'data_style',
            'fig',
            'ax',
            'kwargs',
        ),
        (
            'variable_name',
            'ax',
            'cmap',
            'title',
            'basemap',
            'colorbar',
            'points',
            'kind',
            'color',
            'contour',
            'data_style',
            'backend',
            'kwargs',
        ),
    ),
    "interop.to_dask_dataframe": (
        ('variables', 'dropna', 'chunks'),
        ('variables', 'dropna', 'npartitions'),
    ),
    "interop.to_xarray": (('chunks', 'decode_times'), ()),
    "io.to_bytes": (('driver', 'creation_options'), ()),
    "io.to_file": (
        (
            'path',
            'band',
            'tile_length',
            'creation_options',
            'driver',
            'compute',
            'lock',
            'reopen',
        ),
        ('path', 'driver', 'network', 'options'),
    ),
    "io.to_stac_item": (
        (
            'item_id',
            'asset_href',
            'datetime',
            'start_datetime',
            'end_datetime',
            'asset_key',
            'asset_media_type',
            'asset_roles',
            'bands',
            'footprint',
            'extensions',
            'time',
            'asset',
        ),
        (
            'item_id',
            'asset_href',
            'datetime',
            'start_datetime',
            'end_datetime',
            'asset_key',
            'asset_media_type',
            'asset_roles',
            'footprint',
            'variable_name',
            'time',
            'asset',
        ),
    ),
    "io.to_xyz": (('bands', 'path'), ('variable',)),
    "io.to_zarr": (('store', 'chunks', 'kwargs'), ('store', 'kwargs')),
    "io.write_array": (
        ('array', 'top_left_corner', 'band', 'window'),
        ('variable', 'array'),
    ),
    "selection.anomaly": (
        ('dim', 'climatology', 'z'),
        ('variable_name', 'climatology', 'z'),
    ),
    "selection.argmax": (('dim', 'skipna'), ('skipna',)),
    "selection.argmin": (('dim', 'skipna'), ('skipna',)),
    "selection.bfill": (('dim', 'limit'), ('limit', 'dim')),
    "selection.coarsen": (
        ('dim', 'window', 'how', 'boundary', 'skipna', 'q'),
        ('window', 'how', 'variable_name', 'boundary', 'skipna', 'q'),
    ),
    "selection.convert_calendar": (
        ('calendar', 'dim', 'align_on'),
        ('calendar', 'align_on'),
    ),
    "selection.cumprod": (('dim', 'skipna'), ('skipna',)),
    "selection.cumsum": (('dim', 'skipna'), ('skipna',)),
    "selection.cumulative": (('dim',), ()),
    "selection.cumulative_integrate": (('dim',), ('variable_name',)),
    "selection.curvefit": (
        ('dim', 'func', 'p0', 'bounds', 'full'),
        ('func', 'p0', 'variable_name', 'bounds', 'full'),
    ),
    "selection.diff": (('dim', 'n', 'label'), ('n', 'label')),
    "selection.differentiate": (('dim',), ('variable_name',)),
    "selection.dropna": (('dim', 'how', 'thresh'), ('how', 'thresh', 'dim')),
    "selection.ffill": (('dim', 'limit'), ('limit', 'dim')),
    "selection.groupby_bins": (
        ('dim', 'bins', 'how', 'right', 'include_lowest', 'skipna', 'q'),
        ('bins', 'how', 'right', 'include_lowest', 'skipna', 'q'),
    ),
    "selection.harmonic": (
        ('dim', 'n_harmonics', 'period'),
        ('variable_name', 'n_harmonics', 'period'),
    ),
    "selection.head": (('indexers', 'indexers_kwargs'), ('n',)),
    "selection.idxmax": (('dim', 'skipna'), ('skipna',)),
    "selection.idxmin": (('dim', 'skipna'), ('skipna',)),
    "selection.integrate": (('dim',), ('variable_name',)),
    "selection.interp_calendar": (('target', 'dim'), ('target',)),
    "selection.interpolate_na": (
        ('dim', 'method', 'limit', 'use_coordinate'),
        ('method', 'limit', 'use_coordinate', 'dim'),
    ),
    "selection.isel": (('drop', 'indexers'), ('time', 'element')),
    "selection.mann_kendall": (('dim', 'alpha'), ('variable_name', 'alpha')),
    "selection.polyfit": (('dim', 'deg'), ('deg', 'variable_name')),
    "selection.rank": (('dim', 'pct'), ('variable_name', 'pct')),
    "selection.reduce": (
        ('dim', 'how', 'groupby', 'skipna', 'q', 'min_count'),
        ('how', 'skipna', 'q', 'groupby', 'min_count'),
    ),
    "selection.rolling": (
        ('dim', 'window', 'how', 'center', 'min_periods', 'q'),
        ('window', 'how', 'center', 'min_periods', 'q', 'dim'),
    ),
    "selection.rolling_exp": (('dim', 'alpha', 'how'), ('alpha', 'how')),
    "selection.sel": (
        ('method', 'tolerance', 'kwargs'),
        ('time', 'method', 'tolerance'),
    ),
    "selection.shift": (('dim', 'periods', 'fill_value'), ('periods', 'fill_value')),
    "selection.sortby": (('dim', 'ascending'), ('ascending',)),
    "selection.squeeze": (('dim',), ()),
    "selection.subset": (
        ('variable', 'time', 'bbox', 'crs', 'densify', 'y_dim', 'x_dim', 'dims'),
        ('variable', 'time', 'bbox', 'crs', 'densify'),
    ),
    "selection.tail": (('indexers', 'indexers_kwargs'), ('n',)),
    "selection.thin": (('indexers', 'indexers_kwargs'), ('step',)),
    "selection.weighted": (
        ('weights', 'dims', 'how', 'skipna', 'q'),
        ('variable_name', 'how', 'time_index', 'skipna', 'q'),
    ),
    "spatial.crop": (
        ('mask', 'touch', 'bbox', 'epsg', 'all_touched', 'path'),
        ('mask', 'touch', 'bbox', 'epsg'),
    ),
    "spatial.resample": (
        ('cell_size', 'method', 'path'),
        ('freq', 'how', 'skipna', 'q'),
    ),
    "spatial.to_crs": (
        (
            'crs',
            'method',
            'maintain_alignment',
            'cell_size',
            'bbox',
            'multithread',
            'to_epsg',
            'path',
        ),
        ('crs', 'to_epsg'),
    ),
    "terrain.aspect": (('chunks', 'band'), ('variable_name',)),
    "terrain.hillshade": (
        ('azimuth', 'altitude', 'chunks', 'band'),
        ('azimuth', 'altitude', 'variable_name'),
    ),
    "terrain.slope": (('chunks', 'band', 'units'), ('units', 'variable_name')),
    "vector.cluster": (
        ('lower_bound', 'upper_bound'),
        ('lower_bound', 'upper_bound', 'variable_name'),
    ),
    "vector.contour": (
        ('interval', 'fixed_levels', 'base', 'band', 'attribute', 'polygonize'),
        (
            'fixed_levels',
            'variable_name',
            'interval',
            'base',
            'attribute',
            'polygonize',
        ),
    ),
    "vector.to_geodataframe": (
        (
            'bands',
            'geometry',
            'location',
            'values',
            'dropna',
            'mask',
            'touch',
            'tile',
            'tile_size',
            'crs',
        ),
        ('variable_name', 'location', 'geometry', 'dropna', 'mask', 'touch', 'crs'),
    ),
    "vector.trace_particles": (
        ('u_bands', 'v_bands', 'times', 'seeds', 'duration', 'step', 'rng', 'wrap'),
        ('u', 'v', 'times', 'seeds', 'duration', 'step', 'rng'),
    ),
    "vector.trace_streamlines": (
        ('u_band', 'v_band', 'seeds', 'duration', 'step', 'rng'),
        ('u', 'v', 'seeds', 'duration', 'step', 'rng', 'time_index'),
    ),
}

#: Why each member of ENGINE_BASELINE that DIVERGENT does not explain takes other parameters. Any
#: raster option missing on the mesh is named here, so a new one cannot hide behind an old reason.
ENGINE_REASONS: dict[str, str] = {
    "analysis.apply": (
        "names the variable; a mesh is never changed in place, and `elementwise` is deprecated"
    ),
    "analysis.astype": "names the variable to cast where a raster casts every band",
    "analysis.calc": "names the variable read from each mesh; a raster reads every band",
    "analysis.clip": "names the variable to clamp where a raster clamps every band",
    "analysis.combine": "`variable_name` for `band`; the options are the same",
    "analysis.count_domain_cells": "`variable_name` for `band`, and the step of a temporal one",
    "analysis.data_extent": "`variable_name` for `band`: the face variable whose box is measured",
    "analysis.domain_area": "`variable_name` for `band`, and the step of a temporal one",
    "analysis.extract": (
        "`variable_name` for `band`; `x`/`y` are the deprecated point reading, and the raster's "
        "point `mask` is deprecated in favour of `sample` too"
    ),
    "analysis.fill_domain": (
        "names the variable; a mesh is never changed in place, and is in memory, so no `path`"
    ),
    "analysis.fillna": "names the variable to fill where a raster fills every band",
    "analysis.footprint": (
        "`variable_name` for `band`; `max_samples` thins a pixel read, which a mesh has none of"
    ),
    "analysis.get_histogram": (
        "`variable_name` for `band`; `value_range` is the deprecated pair, and `approx_ok` reads "
        "overviews, which a mesh has none of"
    ),
    "analysis.isin": "names the variable to test where a raster tests every band",
    "analysis.isnull": "names the variable to test where a raster tests every band",
    "analysis.match_histogram": "`variable_name`/`reference_variable` for the two bands",
    "analysis.normalize": "names the variable to rescale where a raster rescales every band",
    "analysis.notnull": "names the variable to test where a raster tests every band",
    "analysis.percentile_stretch": "`variable_name` for `band`; the options are the same",
    "analysis.proximity": (
        "`variable_name` for `band`, with the targets nameable by face; the result marks a face "
        "out of reach itself, so there is no `nodata` to choose"
    ),
    "analysis.round": "names the variable to round where a raster rounds every band",
    "analysis.sample": (
        "reads one named variable at one step, by containing face or nearest element; the "
        "features' own CRS stands for `points_crs`, a miss is NaN, and `extract_series` answers "
        "the series"
    ),
    "analysis.sieve": (
        "`variable_name` for `band`; faces share sides alone, so no `connectedness`, and "
        "`method` keeps the older blanking beside the raster's merging"
    ),
    "analysis.where": "names the variable to mask where a raster masks every band",
    "glyph.plot": (
        "a mesh draws cells and edges of one variable at one step, so the options for slicing a "
        "cube (`selectors`, `facet`, `axes`, `animate`, `chunks`) and for a grid of cells do not "
        "apply"
    ),
    "io.to_bytes": "a mesh is written in one format, so there is no driver or option to choose",
    "io.to_stac_item": (
        "`variable_name` for the outlined band; `bands` and `extensions` describe a pixel grid"
    ),
    "selection.anomaly": "one time axis, so no `dim`; names the variable instead",
    "selection.harmonic": "one time axis, so no `dim`; names the variable instead",
    "selection.mann_kendall": "one time axis, so no `dim`; names the variable instead",
    "selection.subset": (
        "a mesh has no row and column axes to name (`y_dim`, `x_dim`), and layers are selected "
        "with `sel_layer`, not `**dims`"
    ),
    "spatial.crop": (
        "a mesh keeps the faces that a polygon touches unless `touch` is false; a raster goes by "
        "the cell centres, and `all_touched` asks for the touched cells (#2145)"
    ),
    "terrain.hillshade": "`variable_name` for `band`; computed in memory, so no `chunks`",
    "terrain.slope": "`variable_name` for `band`; computed in memory, so no `chunks`",
    "vector.cluster": "names the variable to label where a raster labels its first band",
    "vector.contour": "`variable_name` for `band`; the options are the same, in another order",
    "vector.to_geodataframe": (
        "`variable_name` for `bands`, and leaving it out stands for `values=False`; a mesh is "
        "tabulated in memory, so there is nothing to tile"
    ),
    "vector.trace_particles": (
        "names the two variables where a raster lists a band per step; a path stops at the "
        "mesh's own cut, so no `wrap`"
    ),
    "vector.trace_streamlines": (
        "names the two variables where a raster numbers two bands, and the step to read"
    ),
}

#: The entries of DIVERGENT that are flat on both classes, which the flat staleness tests can check.
DIVERGENT_SHARED: dict[str, str] = {
    name: reason for name, reason in DIVERGENT.items() if name in SHARED_MEMBERS
}

#: Members `NetCDFBase` has that `MeshDataset` does not, each an explicit decision rather than the
#: silent `pytest.skip` the first version of this guard emitted. Adding one of these to the mesh
#: without a `DeprecationWarning` now fails `TestEverySharedXarrayAliasIsDeprecatedOnBothSides`.
ABSENT_ON_MESH: dict[str, str] = {
    # Emptied by #1645: every entry was one of the four xarray aliases, and they are absent from
    # `NetCDFBase` too now. An absence is only worth recording while the other class still has it.
}


# The NetCDFBase/MeshDataset gap, classified (#1840).
#
# `NetCDFBase` declares members `MeshDataset` does not. #1840 asks for each to be put in one of
# these tables with a one-line reason, so that "parity" has a definition to test against. The
# completeness test below makes the classification an obligation: a member that is in the gap and
# in no table fails by name, so the tables cannot silently fall behind `NetCDFBase`.
#
# Raster concepts a mesh has no use for. An entry here asserts the member must NEVER appear on a
# mesh -- the staleness test fails if one becomes reachable, flat or on an engine.
RECTANGULAR_ONLY: dict[str, str] = {
    "access": "reports the GDAL handle's open mode; no GDAL handle is exposed on a mesh",
    "attach_gdal_env": "attaches a GDAL environment to the handle; no handle on a mesh",
    "band_count": "bands are a raster concept; a mesh variable is located on nodes/edges/faces",
    "band_names": "bands are a raster concept; mesh variables are named, not numbered",
    "bands": "the band engine itself -- one of the four accessors a mesh has no use for",
    "block_size": "a block is a pixel tile; a mesh has no tiling",
    "block_windows": "enumerates pixel windows; a mesh has no pixel grid",
    "broadcast_like": "broadcasts onto another grid's shape; meshes align by topology",
    "cell": "the cell engine -- one of the four raster-only accessors",
    "cell_size": "pixel resolution; mesh elements have no uniform size",
    "close": "releases every GDAL handle the container holds; no handle on a mesh to close",
    "cog": "the COG engine -- one of the four raster-only accessors",
    "columns": "raster width in pixels; a mesh has n_node/n_edge/n_face instead",
    "create": "allocates a new raster with a driver, size and band count",
    "create_main_dimension": "takes a `gdal.Group` and returns a `gdal.Dimension`; no GDAL handle on a mesh",
    "crop_variable": "per-variable cropping needs a pixel window; a mesh crops as a whole via `spatial.crop`",
    "curvilinear_coords": "per-cell coordinates of a rows x columns grid; a mesh has `node_x` / `face_x`",
    "dataset_like": "clones a raster's grid",
    "default_no_data_value": "the per-band fallback sentinel",
    "driver_type": "the GDAL driver that opened the raster",
    "dtype": "the raster band type; mesh variables each carry their own dtype",
    "dtypes": "per-band types; mesh variables each carry their own dtype",
    "empty_like": "allocates an empty raster on the same grid",
    "expand_dims": "inserts a length-1 axis; the mesh's element axis is not reshapeable",
    "from_array": "builds a raster from a 2-D array; a mesh needs topology, see `from_arrays`",
    "from_archive": "hands an archive's raster files to `from_band_files`; a zipped mesh reads by its path",
    "from_band_files": "stacks per-band raster files",
    "from_dataframe": "rasterizes a table onto a grid; a mesh has `from_geodataframe`",
    "from_features": "rasterizes vector features onto a grid",
    "from_ogc_coverages": "OGC API Coverages serves rasters",
    "from_point_arrays": "rasterizes point arrays onto a grid",
    "from_points": "rasterizes point features onto a grid",
    "from_wcs": "OGC Web Coverage Service serves rasters",
    "from_wms": "OGC Web Map Service serves raster tiles",
    "from_wmts": "OGC Web Map Tile Service serves raster tiles",
    "gdal_dtype": "the GDAL band type enum; mesh variables carry a numpy dtype",
    "gdal_env": "the GDAL environment of the handle; no handle on a mesh",
    "georef": "the georeferencing engine -- one of the four raster-only accessors",
    "geotransform": "the six-coefficient affine pixel->world map; a mesh stores explicit coordinates",
    "get_group": "opens an HDF5 storage group; `mesh.groups` already means named sets of elements",
    "get_metadata": "reads a GDAL metadata domain; a mesh carries flat `global_attributes` instead",
    "group_names": "lists HDF5 storage groups; `mesh.groups` already means named sets of elements",
    "is_md_array": "asks whether the GDAL handle is a multidim array",
    "is_subset": "asks if the object is one variable of a container; that is a `MeshVariable` on a mesh",
    "iter_blocks": "iterates pixel tiles; a mesh has no tiling",
    "lat": "the 1-D latitude axis; a mesh has scattered coordinates, not an axis",
    "lon": "the 1-D longitude axis; a mesh has scattered coordinates, not an axis",
    "metadata_domains": "lists GDAL metadata domains; a mesh has no domains, only `global_attributes`",
    "no_data_value": "a per-band sentinel; mesh variables carry their own nodata",
    "numpy_dtype": "the band's numpy type; mesh variables each carry their own dtype",
    "offset": "per-band scaling offset; a raster band concept",
    "open_options": "the GDAL open options the handle was created with",
    "open_subdataset": "opens a GDAL subdataset; on a mesh use the variable name",
    "raster": "returns the underlying gdal.Dataset",
    "reproject_variable": "topology is shared by every variable, so reprojection is whole-mesh: `spatial.to_crs`",
    "resample_variable": "topology is shared by every variable, so resampling is whole-mesh: `spatial.resample`",
    "rows": "raster height in pixels; a mesh has n_node/n_edge/n_face instead",
    "scale": "per-band scale factor; a raster band concept",
    "set_metadata": "writes a GDAL metadata domain; a mesh carries flat `global_attributes` instead",
    "shape": "the (rows, columns) pixel shape; a mesh is not rectangular",
    "subdatasets": "GDAL subdataset descriptors; on a mesh these are its variables",
    "to_cog": "Cloud-Optimized GeoTIFF is a tiled raster format",
    "transform": "the affine pixel->world map; a mesh stores explicit coordinates",
    "transpose": "reorders axes; a mesh variable's element axis is not interchangeable",
    "x": "the 1-D x axis vector; a mesh has scattered `node_x`, not an axis",
    "y": "the 1-D y axis vector; a mesh has scattered `node_y`, not an axis",
}


# Genuinely undecided: these need a maintainer's call, not a guess. Kept as their own table rather
# than being forced into one of the other two, because a wrong verdict here is worse than an
# admitted gap -- #1840's own wording is that "nobody has said which".
UNDECIDED_ON_MESH: dict[str, str] = {
    # Emptied once each entry was decided from a code fact rather than a guess. The six metadata
    # and per-variable members went to RECTANGULAR_ONLY: three read or write a GDAL metadata
    # domain, which a mesh does not have, and three ask for a per-variable spatial operation that
    # cannot exist because topology is shared by every variable on the dataset. `is_subset` followed
    # in #1885: one variable of a mesh is a `MeshVariable`, so a mesh is never a subset.
}


# Capabilities the mesh should expose. Most already exist on an engine -- #1645 removed the flat
# facades, not the behaviour -- and the reason records where, so the staleness test can confirm it
# is still there. "ABSENT -- a real gap" marks one with no implementation yet; none is left.
SHOULD_EXIST_ON_MESH: dict[str, str] = {
    "animate": "reachable today as `mesh.glyph.animate`",
    "anomaly": "reachable today as `mesh.selection.anomaly`",
    "argmax": "reachable today as `mesh.selection.argmax`",
    "argmin": "reachable today as `mesh.selection.argmin`",
    "assign_coords": "reachable today as `mesh.selection.assign_coords`",
    "bfill": "reachable today as `mesh.selection.bfill`",
    "broadcast_equals": "reachable today as `mesh.analysis.broadcast_equals`",
    "coarsen": "reachable today as `mesh.selection.coarsen`",
    "combine": "reachable today as `mesh.analysis.combine`",
    "combine_kerchunk": "reachable today as `mesh.io.combine_kerchunk`",
    "convert_calendar": "reachable today as `mesh.selection.convert_calendar`",
    "crop": "reachable today as `mesh.spatial.crop`",
    "cumprod": "reachable today as `mesh.selection.cumprod`",
    "cumsum": "reachable today as `mesh.selection.cumsum`",
    "cumulative": "reachable today as `mesh.selection.cumulative`",
    "cumulative_integrate": "reachable today as `mesh.selection.cumulative_integrate`",
    "curvefit": "reachable today as `mesh.selection.curvefit`",
    "diff": "reachable today as `mesh.selection.diff`",
    "differentiate": "reachable today as `mesh.selection.differentiate`",
    "drop_dims": "reachable today as `mesh.selection.drop_dims`",
    "dropna": "reachable today as `mesh.selection.dropna`",
    "extract_series": "reachable today as `mesh.analysis.extract_series`",
    "ffill": "reachable today as `mesh.selection.ffill`",
    "groupby_bins": "reachable today as `mesh.selection.groupby_bins`",
    "harmonic": "reachable today as `mesh.selection.harmonic`",
    "head": "reachable today as `mesh.selection.head`",
    "hillshade": "reachable today as `mesh.terrain.hillshade`",
    "idxmax": "reachable today as `mesh.selection.idxmax`",
    "idxmin": "reachable today as `mesh.selection.idxmin`",
    "integrate": "reachable today as `mesh.selection.integrate`",
    "interp": "reachable today as `mesh.selection.interp`",
    "interp_calendar": "reachable today as `mesh.selection.interp_calendar`",
    "interp_like": "reachable today as `mesh.selection.interp_like`",
    "interpolate_na": "reachable today as `mesh.selection.interpolate_na`",
    "isel": "reachable today as `mesh.selection.isel`",
    "mann_kendall": "reachable today as `mesh.selection.mann_kendall`",
    "pad": "reachable today as `mesh.selection.pad`",
    "polyfit": "reachable today as `mesh.selection.polyfit`",
    "rank": "reachable today as `mesh.selection.rank`",
    "reduce": "reachable today as `mesh.selection.reduce`",
    "rename_dims": "reachable today as `mesh.selection.rename_dims`",
    "reset_coords": "reachable today as `mesh.selection.reset_coords`",
    "rolling": "reachable today as `mesh.selection.rolling`",
    "rolling_exp": "reachable today as `mesh.selection.rolling_exp`",
    "sample": "reachable today as `mesh.analysis.sample`",
    "sel": "reachable today as `mesh.selection.sel`",
    "set_coords": "reachable today as `mesh.selection.set_coords`",
    "set_crs": "reachable today as `mesh.spatial.set_crs`",
    "shift": "reachable today as `mesh.selection.shift`",
    "slope": "reachable today as `mesh.terrain.slope`",
    "sortby": "reachable today as `mesh.selection.sortby`",
    "squeeze": "reachable today as `mesh.selection.squeeze`",
    "stats": "reachable today as `mesh.analysis.stats`",
    "tail": "reachable today as `mesh.selection.tail`",
    "thin": "reachable today as `mesh.selection.thin`",
    "to_crs": "reachable today as `mesh.spatial.to_crs`",
    "to_dask_dataframe": "reachable today as `mesh.interop.to_dask_dataframe`",
    "to_dataframe": "reachable today as `mesh.interop.to_dataframe`",
    "to_dict": "reachable today as `mesh.interop.to_dict`",
    "to_file": "reachable today as `mesh.io.to_file`",
    "to_geodataframe": "reachable today as `mesh.vector.to_geodataframe`",
    "to_kerchunk": "reachable today as `mesh.io.to_kerchunk`",
    "to_xarray": "reachable today as `mesh.interop.to_xarray`",
    "to_xyz": "reachable today as `mesh.io.to_xyz`",
    "update": "reachable today as `mesh.selection.update`",
    "weighted": "reachable today as `mesh.selection.weighted`",
    "write_array": "reachable today as `mesh.io.write_array`",
    "zonal_stats": "reachable today as `mesh.analysis.zonal_stats`",
}


# One name on each side for the same capability -- the mesh grew its own spelling rather than the
# NetCDF one. `total_bounds` left this table when #1855 gave the mesh the real member, and
# `top_left_corner` left RECTANGULAR_ONLY at the same time: both are
# `pyramids.base.protocols.SpatialObject` members, not raster concepts, and classifying them as
# raster-only was the same conflation #1855 set out to fix.
#
# What remains here is neither a gap nor raster-only: the capability is there under a different
# name, which is why these cannot use the "reachable today as" wording above -- that test asserts
# the member keeps the SAME name on the engine. Tracked for alignment by #1855.
RENAMED_ON_MESH: dict[str, tuple[str, str]] = {
    # #1855 removed the first two renames by aligning the names. These five were checked for #1885:
    # the capability is on the mesh, and a second name for it would add nothing.
    "align": (
        "regrid",
        "`mesh.spatial.regrid(target)`: this data on another object's cells",
    ),
    "chunk": (
        "open_mfdataset",
        "`open_mfdataset(path, chunks=...)` reads one file lazily too",
    ),
    "get_time_values": (
        "get_dimension_values",
        "`get_dimension_values('time')` answers the same raw numbers",
    ),
    "get_time_variable": (
        "time_stamp",
        "the decoded stamps themselves, which format to any text",
    ),
    "get_variable": ("variables", "`mesh.variables[name]`, or `mesh[name]`"),
    "resample": (
        "regrid",
        "`mesh.spatial.regrid(target)` moves a variable to another resolution (#1923)",
    ),
    "read_array": (
        "variables",
        "`mesh.variables[name].data`, one step through its `isel(time=...)`",
    ),
}


# Deprecated on `NetCDFBase` itself, so the mesh is right not to have them: growing a deprecated
# alias on a class that never carried it would be adding debt, not parity. Each entry is checked
# against the live docstring, so when the alias is finally removed the entry fails and must go.
DEPRECATED_ON_NETCDF: dict[str, str] = {
    "get_all_metadata": "deprecated alias for `refresh_metadata`; the mesh never grew it",
    "get_variable_names": "deprecated alias for the `variable_names` property (API-3)",
}


def _compared_members() -> list[str]:
    """Return the shared members this sweep actually compares.

    Returns:
        The names with a readable signature on both sides that are not `*args`/`**kwargs`
        facades -- the set the "must agree unless DIVERGENT" obligation really covers.
    """
    compared = []
    for name in SHARED_MEMBERS:
        netcdf_parameters = _parameters(NetCDFBase, name)
        mesh_parameters = _parameters(MeshDataset, name)
        if netcdf_parameters is None or mesh_parameters is None:
            continue
        if _is_facade(netcdf_parameters, mesh_parameters):
            continue
        compared.append(name)
    return compared


def _unreadable_members() -> list[str]:
    """Return shared members whose signature cannot be read on either side.

    Returns:
        The names `_parameters` gives up on, excluding properties, which have no signature by
        definition and are a declared exclusion rather than a failure.
    """
    unreadable = []
    for name in SHARED_MEMBERS:
        both = (
            inspect.getattr_static(NetCDFBase, name),
            inspect.getattr_static(MeshDataset, name),
        )
        if any(isinstance(member, property) for member in both):
            continue
        if (
            _parameters(NetCDFBase, name) is None
            or _parameters(MeshDataset, name) is None
        ):
            unreadable.append(name)
    return unreadable


def _compared_on(netcdf_engine: object, mesh_engine: object) -> list[str]:
    """Return the members of a shared engine whose signatures are really compared.

    Args:
        netcdf_engine: `NetCDFBase`'s accessor object.
        mesh_engine: `MeshDataset`'s accessor object.

    Returns:
        The names both engines have with a readable signature that is not a facade's.
    """
    compared = []
    for name in sorted(
        _public_members(type(netcdf_engine)) & _public_members(type(mesh_engine))
    ):
        netcdf_parameters = _parameters(type(netcdf_engine), name)
        mesh_parameters = _parameters(type(mesh_engine), name)
        if netcdf_parameters is None or mesh_parameters is None:
            continue
        if not _is_facade(netcdf_parameters, mesh_parameters):
            compared.append(name)
    return compared


def _engine_disagreements(
    engine: str, netcdf_engine: object, mesh_engine: object
) -> dict[str, dict[str, list[str] | None]]:
    """Return the members of a shared engine that disagree in a way not on record.

    A member in `ENGINE_BASELINE` must match its recorded pair exactly. That check runs before the
    property and facade exemptions, so a recorded member cannot escape by turning into either.

    Args:
        engine: The accessor name, as used in the `ENGINE_BASELINE` keys.
        netcdf_engine: `NetCDFBase`'s accessor object.
        mesh_engine: `MeshDataset`'s accessor object.

    Returns:
        Each offending `engine.member` with both sides' parameters, plus the recorded pair under
        `recorded` when the member is baselined.
    """
    found = {}
    for name in sorted(
        _public_members(type(netcdf_engine)) & _public_members(type(mesh_engine))
    ):
        entry = f"{engine}.{name}"
        netcdf_parameters = _parameters(type(netcdf_engine), name)
        mesh_parameters = _parameters(type(mesh_engine), name)
        measured = {"NetCDFBase": netcdf_parameters, "MeshDataset": mesh_parameters}
        if entry in ENGINE_BASELINE:
            recorded = [list(side) for side in ENGINE_BASELINE[entry]]
            if [netcdf_parameters, mesh_parameters] != recorded:
                found[entry] = {**measured, "recorded": recorded}
        elif netcdf_parameters is None or mesh_parameters is None:
            continue
        elif _is_facade(netcdf_parameters, mesh_parameters):
            continue
        elif netcdf_parameters != mesh_parameters:
            found[entry] = measured
    return found


def _differing_members() -> dict[str, tuple[list[str], list[str]]]:
    """Return every shared member whose comparable signatures disagree.

    Returns:
        A mapping of member name to its `(NetCDFBase, MeshDataset)` parameter lists, excluding
        properties and `*args`/`**kwargs` facades, where the two differ.
    """
    differing = {}
    for name in SHARED_MEMBERS:
        netcdf_parameters = _parameters(NetCDFBase, name)
        mesh_parameters = _parameters(MeshDataset, name)
        if netcdf_parameters is None or mesh_parameters is None:
            continue
        if _is_facade(netcdf_parameters, mesh_parameters):
            continue
        if netcdf_parameters != mesh_parameters:
            differing[name] = (netcdf_parameters, mesh_parameters)
    return differing


class TestTheSharedSurfaceIsFullyClassified:
    """Every shared member either agrees or has a written reason not to."""

    def test_no_shared_member_differs_without_a_recorded_reason(self):
        """A differing signature must be in `DIVERGENT`, naming why.

        Test scenario:
            Sweeps all shared members. A member that starts differing -- a parameter added to one
            class and not the other, or a rename -- fails here by name, which is the drift #1788
            could not see beyond its five.
        """
        unexplained = sorted(
            set(_differing_members()) - set(DIVERGENT)
        )  # full table: a
        # deferred entry still explains a difference if both sides somehow keep the member
        detail = "\n".join(
            f"  {name}: NetCDFBase{_differing_members()[name][0]} vs "
            f"MeshDataset{_differing_members()[name][1]}"
            for name in unexplained
        )
        assert not unexplained, (
            f"{len(unexplained)} shared member(s) diverged with no recorded reason:\n{detail}\n"
            "Either align the signatures, or add an entry to DIVERGENT stating which kind of "
            "difference it is (model / GAP / vocabulary / COLLISION)."
        )

    def test_the_census_accounts_for_every_shared_member(self):
        """Every shared member falls into exactly one bucket, and the buckets sum to the total.

        Test scenario:
            The module docstring prints a census; an off-by-one there is how a silently-exempt
            group hides. Recomputes it and asserts it sums, so a member cannot be counted twice
            or fall through the gaps unnoticed.
        """
        properties = [
            name
            for name in SHARED_MEMBERS
            if any(
                isinstance(inspect.getattr_static(cls, name), property)
                for cls in (NetCDFBase, MeshDataset)
            )
        ]
        unreadable = _unreadable_members()
        compared = _compared_members()
        facades = (
            set(SHARED_MEMBERS) - set(properties) - set(unreadable) - set(compared)
        )
        total = len(properties) + len(unreadable) + len(facades) + len(compared)
        assert total == len(SHARED_MEMBERS), (
            f"census does not sum: {len(properties)} properties + {len(unreadable)} unreadable + "
            f"{len(facades)} facades + {len(compared)} compared = {total}, "
            f"but {len(SHARED_MEMBERS)} members are shared"
        )

    def test_the_sweep_actually_covers_the_shared_surface(self, netcdf_container, mesh):
        """The sweep sees the whole shared surface, so it cannot pass by inspecting nothing.

        Test scenario:
            A reflection guard that silently resolves to an empty set passes every assertion
            above it. Pins a floor instead: #1802 measured 113 shared members and 63 compared
            ones, so a refactor that guts `dir()` fails rather than going quietly green.
        """
        compared = len(_compared_members()) + sum(
            len(_compared_on(getattr(netcdf_container, engine), getattr(mesh, engine)))
            for engine in SHARED_ENGINES
        )
        # The mesh keeps most of the shared API on its engines, so a member counts wherever the
        # mesh reaches it under the same name (#1923).
        reached = [name for name in NC_ONLY_MEMBERS if _mesh_reaches(mesh, name)]
        shared = len(SHARED_MEMBERS) + len(reached)
        assert shared >= 100, (
            f"only {shared} members of NetCDFBase are reachable on a mesh "
            f"({len(SHARED_MEMBERS)} flat, {len(reached)} on an engine); the sweep is not seeing "
            "the surface it is supposed to guard"
        )
        assert len(SHARED_ENGINES) >= 9, (
            f"only {len(SHARED_ENGINES)} shared engine accessors found; the engine surface is "
            "what the two classes still genuinely share, so losing one is the regression that "
            "matters now"
        )
        assert compared >= 60, (
            f"only {compared} shared members have comparable signatures; converting methods to "
            "`*args`/`**kwargs` facades shrinks what this guard actually checks, and the shared "
            "count alone would not notice"
        )

    def test_nothing_is_silently_unreadable(self):
        """Every member with an unreadable signature is declared in `UNREADABLE`.

        Test scenario:
            `_parameters` returns None for anything `inspect.signature` refuses, and the sweep
            then skips it. Five classmethods escaped that way in the first version. A new
            unreadable member must be declared with its reason, not absorbed.
        """
        undeclared = sorted(set(_unreadable_members()) - set(UNREADABLE))
        assert not undeclared, (
            f"shared member(s) with an unreadable signature and no UNREADABLE entry: "
            f"{undeclared}. They are exempt from the whole sweep, so record why."
        )

    @pytest.mark.parametrize("name", sorted(UNREADABLE), ids=sorted(UNREADABLE))
    def test_each_declared_unreadable_member_is_still_unreadable(self, name):
        """A member listed as unreadable still is, so the exemption cannot go stale.

        Args:
            name: One declared-unreadable member.

        Test scenario:
            If it becomes readable it must rejoin the sweep, which means deleting its entry.
        """
        assert name in _unreadable_members(), (
            f"`{name}` is readable now; remove its UNREADABLE entry so the sweep compares it"
        )


class TestTheDivergenceSetIsNotStale:
    """`DIVERGENT` must describe today's code, not last year's."""

    @pytest.mark.parametrize(
        "name", sorted(DIVERGENT_SHARED), ids=sorted(DIVERGENT_SHARED)
    )
    def test_each_recorded_divergence_is_still_shared(self, name):
        """A member listed as divergent is still present on both classes.

        Args:
            name: One recorded divergence.

        Test scenario:
            A rename or deletion on either side should retire its entry, not leave a line that
            documents a member nobody has.
        """
        assert name in SHARED_MEMBERS, (
            f"`{name}` is in DIVERGENT but no longer shared; remove the entry"
        )

    @pytest.mark.parametrize(
        "name", sorted(DIVERGENT_SHARED), ids=sorted(DIVERGENT_SHARED)
    )
    def test_each_recorded_divergence_still_diverges(self, name):
        """A member listed as divergent still actually differs.

        Args:
            name: One recorded divergence.

        Test scenario:
            Once the signatures are aligned -- a capability gap closed, a rename done -- the entry
            must go, or it licenses a future divergence nobody reviewed.
        """
        assert name in _differing_members(), (
            f"`{name}` no longer diverges; delete its DIVERGENT entry so the member is guarded "
            "again"
        )

    @pytest.mark.parametrize(
        "name", sorted(DIVERGENT_SHARED), ids=sorted(DIVERGENT_SHARED)
    )
    def test_each_reason_is_written_out(self, name):
        """Every entry carries a real sentence, not a placeholder.

        Args:
            name: One recorded divergence.

        Test scenario:
            The reason is the whole deliverable of this set; an empty or `TODO` string would make
            the guard a rubber stamp.
        """
        reason = DIVERGENT_SHARED[name]
        assert len(reason) >= 20, f"{name}: reason too short to be one: {reason!r}"
        assert "TODO" not in reason, f"{name}: reason is a placeholder: {reason!r}"


class TestMembersAbsentOnTheMeshAreDeclared:
    """An absent member is a recorded decision, not a skip."""

    @pytest.mark.parametrize("name", sorted(ABSENT_ON_MESH), ids=sorted(ABSENT_ON_MESH))
    def test_the_declared_absences_are_really_absent(self, name):
        """A member listed as absent is still absent on `MeshDataset`.

        Args:
            name: One declared absence.

        Test scenario:
            If the mesh grows the member, the entry is wrong and the alias-warning tests take
            over -- so this must fail rather than keep asserting a stale absence.
        """
        assert not hasattr(MeshDataset, name), (
            f"MeshDataset now has `{name}`; drop it from ABSENT_ON_MESH so the deprecation and "
            "parity checks apply to it"
        )

    def test_every_missing_xarray_alias_is_declared(self):
        """No xarray alias is missing from the mesh without being written down.

        Test scenario:
            The three silent `pytest.skip`s this guard used to emit ("MeshDataset has no
            `attrs`") become a checked list, so the question #1802 raised -- intentional or a
            gap? -- has one answer in the repo.
        """
        undeclared = sorted(
            name
            for name in XARRAY_ALIASES
            if not hasattr(MeshDataset, name) and name not in ABSENT_ON_MESH
        )
        assert not undeclared, (
            f"xarray alias(es) absent from MeshDataset and undeclared: {undeclared}"
        )


class TestTheMeshRefusesTheRectangularPositionalCall:
    """The order divergence has a consequence, and it is pinned rather than described."""

    @pytest.mark.parametrize(
        "name", ["bfill", "ffill", "dropna", "interpolate_na", "rolling"]
    )
    def test_a_dim_first_positional_call_is_rejected(self, name):
        """`nc.<member>("time")` works, `mesh.selection.<member>("time")` raises `TypeError`.

        Args:
            name: A member whose `dim` is positional on `NetCDFBase` and keyword-only on
                `MeshDataset`.

        Test scenario:
            Checked on the signatures rather than by calling, so no fixture is needed and the
            assertion holds for every member in the set. `NetCDFBase` must accept `dim`
            positionally; `MeshDataset` must not, which is exactly why these entries are in
            DIVERGENT.
        """
        netcdf_first = inspect.signature(inspect.getattr_static(NetCDFBase, name))
        # #1645 moved these off the mesh's flat surface onto its selection engine; the
        # divergence they pin (dim positional on NetCDFBase, keyword-only on the mesh) is
        # unchanged, so the guard follows the member rather than dropping the case.
        mesh_parameters = inspect.signature(
            inspect.getattr_static(_MeshSelection, name)
        ).parameters
        positional = (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        netcdf_positional = [
            p.name
            for p in netcdf_first.parameters.values()
            if p.name not in ("self", "cls") and p.kind in positional
        ]
        mesh_positional = [
            p.name
            for p in mesh_parameters.values()
            if p.name not in ("self", "cls") and p.kind in positional
        ]
        assert netcdf_positional, (
            f"NetCDFBase.{name} takes no positional parameter at all: {netcdf_positional}"
        )
        assert netcdf_positional[0] == "dim", (
            f"NetCDFBase.{name} no longer takes `dim` positionally: {netcdf_positional}"
        )
        assert "dim" not in mesh_positional, (
            f"MeshDataset.{name} now takes `dim` positionally ({mesh_positional}); the signatures "
            "may have converged -- re-check its DIVERGENT entry"
        )


@pytest.fixture
def netcdf_container() -> NetCDFBase:
    """A `NetCDFBase` carrying variables."""
    return NetCDFBase.read_file(NETCDF)


@pytest.fixture
def mesh() -> MeshDataset:
    """A `MeshDataset` carrying variables."""
    return MeshDataset.read_file(MESH)


class TestVariablesMeansTheSameThingOnBoth:
    """The drift #1788 fixed: `.variables` is a read mapping on both classes."""

    @pytest.mark.parametrize(
        "protocol", ["__getitem__", "__iter__", "__len__", "__contains__"]
    )
    def test_both_accessors_support_the_mapping_protocol(
        self, netcdf_container, mesh, protocol
    ):
        for label, accessor in (
            ("netcdf", netcdf_container.variables),
            ("mesh", mesh.variables),
        ):
            assert hasattr(accessor, protocol), f"{label}.variables lacks {protocol}"

    def test_both_subscript_to_their_variable_type(self, netcdf_container, mesh):
        """Each side hands back its own variable type, not merely something non-None.

        The first version of this test asserted `is not None`, which its name did not earn: a
        subscript returning `True` or `0` would have satisfied it. Round 1 caught that.
        """
        nc_name = next(iter(netcdf_container.variables))
        mesh_name = next(iter(mesh.variables))
        # `NetCDFBase` is deliberately NOT in this set. Measured, the subscript returns
        # `Variable`; accepting the container class would let exactly the #1788 regression --
        # a subscript handing back the container instead of a variable -- pass this test.
        # `LabeledArray` stays: it is the lazy backend's return for the same call.
        assert type(netcdf_container.variables[nc_name]).__name__ in {
            "Variable",
            "LabeledArray",
        }, type(netcdf_container.variables[nc_name]).__name__
        assert type(mesh.variables[mesh_name]).__name__ == "MeshVariable", type(
            mesh.variables[mesh_name]
        ).__name__

    def test_both_report_a_length_matching_their_names(self, netcdf_container, mesh):
        assert len(mesh.variables) == len(mesh.variable_names)
        assert len(netcdf_container.variables) == len(netcdf_container.variable_names)

    def test_neither_raises_type_error_on_subscript(self, netcdf_container, mesh):
        """The literal symptom from #1788, pinned on both sides.

        Subscripts directly rather than wrapping in `try`/`except TypeError`: the regression
        this guards against *is* a `TypeError`, so letting it propagate fails the test with the
        real traceback, which is strictly more informative than a `pytest.fail` message
        (SonarCloud `python:S8714`).
        """
        for instance in (netcdf_container, mesh):
            name = next(iter(instance.variables))
            assert instance.variables[name] is not None


CLASSIFICATION_TABLES = {
    "RECTANGULAR_ONLY": RECTANGULAR_ONLY,
    "UNDECIDED_ON_MESH": UNDECIDED_ON_MESH,
    "SHOULD_EXIST_ON_MESH": SHOULD_EXIST_ON_MESH,
    "RENAMED_ON_MESH": RENAMED_ON_MESH,
    "DEPRECATED_ON_NETCDF": DEPRECATED_ON_NETCDF,
}


def _classified_once() -> dict[str, list[str]]:
    """Map each classified name to the tables holding it.

    Returns:
        dict[str, list[str]]: Name to the table names it appears in.
    """
    seen: dict[str, list[str]] = {}
    for label, table in CLASSIFICATION_TABLES.items():
        for name in table:
            seen.setdefault(name, []).append(label)
    return seen


def _mesh_reaches(mesh: MeshDataset, name: str) -> list[str]:
    """Return where `name` is reachable on `mesh`.

    Args:
        mesh: The mesh to probe.
        name: The member name to look for.

    Returns:
        list[str]: `["flat"]` plus every engine accessor exposing it; empty when absent.
    """
    found = ["flat"] if hasattr(type(mesh), name) else []
    found += [e for e in SHARED_ENGINES if hasattr(getattr(mesh, e, None), name)]
    return found


#: Shared properties whose declared return type legitimately differs, with the reason. #1855 asked
#: for this sweep by name: the guard compared parameter names only, and a property has none, so a
#: shared name could return incompatible types -- `bounds` returned a `GeoDataFrame` from one class
#: and a `tuple` from the other -- and nothing failed. Ten of these are the parallel engine and
#: metadata types, which differ BY DESIGN; three are real and are recorded rather than fixed here.
PROPERTY_RETURN_DIVERGENCE: dict[str, str] = {
    "analysis": "parallel engines: `_Analysis` vs `_MeshAnalysis`, by design",
    "glyph": "parallel engines: `_Glyph` vs `_MeshGlyph`, by design",
    "interop": "parallel engines: `_Interop` vs `_MeshInterop`, by design",
    "io": "parallel engines: `_NetCDFIO` vs `_MeshIO`, by design",
    "selection": "parallel engines: `_Selection` vs `_MeshSelection`, by design",
    "spatial": "parallel engines: `_Spatial` vs `_MeshSpatial`, by design",
    "terrain": "parallel engines: `_Terrain` vs `_MeshTerrain`, by design",
    "variables": "parallel engines: `_LazyVariableDict` vs `_MeshVariables`, by design",
    "vector": "parallel engines: `_Vector` vs `_MeshVector`, by design",
    "metadata": "parallel models: `NetCDFMetadata` vs `MeshMetadata`, by design",
    "file_name": (
        "REAL: `str` on NetCDFBase, `str | None` on the mesh. A raster always has a GDAL dataset "
        "to name; a mesh built from arrays has no source file, and None says so (#1856)"
    ),
    "crs": (
        "REAL: `str` on NetCDFBase, `CRS | None` on the mesh. A raster always has a projection "
        "string; a mesh may carry none. Not #1855's to change -- it would widen NetCDFBase"
    ),
    "time_stamp": (
        "REAL: `list[str] | None` vs `list | None`, and the ELEMENT types differ too -- formatted "
        "strings against decoded datetime64/cftime. Pinned by "
        "TestTimeStampDivergesByElementType; #1381 made the mesh's decoded objects deliberate"
    ),
    "top_left_corner": (
        "REAL but one-sided: `NetCDFBase.top_left_corner` carries NO return annotation at all, so "
        "there is nothing to compare against the mesh's `NDArray`. Annotating it is a NetCDFBase "
        "change, not #1855's"
    ),
}


def _return_annotation(cls: type, name: str) -> str | None:
    """Return a member's declared return annotation, normalised, or None if it is not a property.

    Read from the source annotation rather than `typing.get_type_hints`, which raises `NameError`
    on `NetCDFBase.bounds` (its `GeoDataFrame` import is `TYPE_CHECKING`-only) -- the very member
    #1855 is about. Module qualifiers are stripped so `gpd.GeoDataFrame` and `GeoDataFrame` compare
    equal, since those are one type spelled two ways, and whitespace is removed so `int | None` and
    `int|None` do too.

    Args:
        cls: The class holding the member.
        name: The member name.

    Returns:
        str | None: The normalised annotation, `""` when a property carries none, or `None` when
        the member is not a property on this class.
    """
    member = inspect.getattr_static(cls, name)
    if not isinstance(member, property):
        return None
    annotation = inspect.signature(member.fget).return_annotation
    if annotation is inspect.Signature.empty:
        return ""
    return re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\.", "", str(annotation)).replace(" ", "")


def _shared_properties() -> list[str]:
    """Return the names that are a property on BOTH classes.

    Returns:
        list[str]: The shared property names, sorted.
    """
    return sorted(
        name
        for name in SHARED_MEMBERS
        if _return_annotation(NetCDFBase, name) is not None
        and _return_annotation(MeshDataset, name) is not None
    )


class TestTheGapIsFullyClassified:
    """#1840 item 1: every member in the gap carries a verdict and a reason."""

    def test_every_gap_member_is_classified(self):
        """A member `NetCDFBase` has and the mesh lacks must sit in exactly one table.

        Test scenario:
            This is the obligation that keeps the classification honest: when `NetCDFBase` grows a
            member, it lands in the gap unclassified and fails here by name, rather than the tables
            quietly describing a surface that has moved on.
        """
        unclassified = sorted(set(NC_ONLY_MEMBERS) - set(_classified_once()))

        assert not unclassified, (
            f"{len(unclassified)} member(s) of the {len(NC_ONLY_MEMBERS)}-member gap are in no "
            f"classification table: {unclassified}. Put each in RECTANGULAR_ONLY, "
            f"SHOULD_EXIST_ON_MESH, RENAMED_ON_MESH, DEPRECATED_ON_NETCDF or "
            f"UNDECIDED_ON_MESH with a one-line reason."
        )

    def test_no_member_is_classified_twice(self):
        """The five tables are disjoint.

        Test scenario:
            A name in two tables carries two contradictory verdicts, and which one a reader
            believes would depend on which they read first.
        """
        doubled = {n: w for n, w in _classified_once().items() if len(w) > 1}

        assert not doubled, f"classified in more than one table: {doubled}"

    def test_nothing_is_classified_that_is_not_in_the_gap(self):
        """A table entry that has left the gap is stale.

        Test scenario:
            When the mesh gains a member, its entry here stops describing anything. #1844 moved 18
            such members, and without this test their entries would have survived as fiction.
        """
        stray = sorted(set(_classified_once()) - set(NC_ONLY_MEMBERS))

        assert not stray, (
            f"classified but no longer in the gap (the mesh has them now, or `NetCDFBase` lost "
            f"them): {stray}. Drop the entry."
        )

    @pytest.mark.parametrize("label", sorted(CLASSIFICATION_TABLES))
    def test_every_reason_is_a_real_reason(self, label):
        """No placeholder reasons.

        Args:
            label: The table under test.

        Test scenario:
            The reason is the whole deliverable of the classification; `TODO` or a bare restatement
            of the name would make these tables a rubber stamp, exactly as for `DIVERGENT_SHARED`.
        """
        for name, value in CLASSIFICATION_TABLES[label].items():
            # `RENAMED_ON_MESH` stores `(mesh_name, reason)`; every other table stores the reason.
            reason = value[-1] if isinstance(value, tuple) else value
            assert len(reason) >= 20, f"{label}[{name}]: reason too short: {reason!r}"
            assert "TODO" not in reason, (
                f"{label}[{name}]: placeholder reason: {reason!r}"
            )


class TestTheClassificationIsNotStale:
    """A verdict that reality has overtaken must fail, not linger."""

    @pytest.mark.parametrize("name", sorted(RECTANGULAR_ONLY))
    def test_a_rectangular_only_member_is_absent_from_the_mesh(self, mesh, name):
        """`RECTANGULAR_ONLY` claims the member must never appear on a mesh -- hold it to that.

        Args:
            mesh: A mesh carrying variables.
            name: The member claimed to be raster-only.

        Test scenario:
            If one of these turns up on the mesh, either it was misclassified or someone added a
            raster concept to the mesh. Both are worth failing for, and neither is visible from
            `dir(MeshDataset)` alone because engines hide it.
        """
        where = _mesh_reaches(mesh, name)

        assert not where, (
            f"{name} is classified RECTANGULAR_ONLY ({RECTANGULAR_ONLY[name]}) but is reachable at "
            f"{where} -- reclassify it, or take it off the mesh."
        )

    @pytest.mark.parametrize(
        "name",
        sorted(
            n
            for n, r in SHOULD_EXIST_ON_MESH.items()
            if r.startswith("reachable today as")
        ),
    )
    def test_a_member_recorded_on_an_engine_is_still_there(self, mesh, name):
        """A reason naming an engine must keep pointing at a real member.

        Args:
            mesh: A mesh carrying variables.
            name: The member whose reason names its engine.

        Test scenario:
            These reasons are what tell a reader the capability was relocated rather than lost. A
            rename on the engine would leave the reason pointing nowhere, so the pointer is checked
            rather than trusted.
        """
        engine = SHOULD_EXIST_ON_MESH[name].split("`mesh.")[1].split(".")[0]

        assert hasattr(getattr(mesh, engine, None), name), (
            f"{name}: the reason says `mesh.{engine}.{name}`, which does not exist. Update the "
            f"reason to where it moved, or to 'ABSENT -- a real gap'."
        )


class TestTheRenamedAndDeprecatedTablesAreNotStale:
    """`RENAMED_ON_MESH` and `DEPRECATED_ON_NETCDF` must keep describing today's classes.

    Test scenario:
        Both tables excuse a member from the gap on a claim about the *other* class -- "the mesh
        has it under another name", "the NetCDF one is deprecated anyway". An unchecked excuse is
        a suppression, so each is held to the claim it makes: the renamed target has to exist, and
        the deprecated alias has to still be deprecated.
    """

    @pytest.mark.parametrize(
        ("name", "mesh_name"),
        sorted((n, v[0]) for n, v in RENAMED_ON_MESH.items()),
        ids=sorted(RENAMED_ON_MESH),
    )
    def test_the_renamed_member_exists_on_the_mesh(self, mesh, name, mesh_name):
        """The mesh name a rename points at must be reachable.

        Args:
            mesh: A mesh carrying variables.
            name: The `NetCDFBase` member.
            mesh_name: The name the mesh gives the same capability.
        """
        assert _mesh_reaches(mesh, mesh_name), (
            f"{name} is recorded as renamed to `{mesh_name}` on the mesh, which is not reachable "
            f"flat or on any engine. Update the entry, or move {name} to SHOULD_EXIST_ON_MESH."
        )

    @pytest.mark.parametrize("name", sorted(DEPRECATED_ON_NETCDF))
    def test_the_deprecated_alias_is_still_deprecated(self, name):
        """An entry stops being true the moment `NetCDFBase` drops the alias.

        Args:
            name: The `NetCDFBase` member recorded as a deprecated alias.

        Test scenario:
            Read from the live docstring rather than trusted, so the 0.90.0 removal of these
            aliases fails here and the entry is deleted instead of silently excusing a member
            `NetCDFBase` no longer has.
        """
        member = inspect.getattr_static(NetCDFBase, name, None)
        member = getattr(member, "__func__", member)
        documentation = (getattr(member, "__doc__", "") or "").lower()

        assert "deprecated alias" in documentation, (
            f"{name} is recorded as a deprecated alias on NetCDFBase, but its docstring no longer "
            f"says so. If the alias was removed, delete the DEPRECATED_ON_NETCDF entry."
        )


class TestSharedPropertiesAgreeOnTheirReturnType:
    """#1855: a shared property name must not mean two different types.

    Test scenario:
        The signature sweep compares parameter names, and a property has none -- so it was exempt
        by construction, and `bounds` could return a `GeoDataFrame` from one class and a `tuple`
        from the other with nothing failing. This closes that hole, which #1855 records as the
        piece #1840 item 2 does not cover.
    """

    @pytest.mark.parametrize("name", _shared_properties(), ids=_shared_properties())
    def test_a_shared_property_returns_the_same_declared_type(self, name):
        """Both classes must declare the same return type, or carry a reason for differing.

        Args:
            name: One property both classes expose.
        """
        netcdf_annotation = _return_annotation(NetCDFBase, name)
        mesh_annotation = _return_annotation(MeshDataset, name)
        if name in PROPERTY_RETURN_DIVERGENCE:
            pytest.skip(f"declared divergence: {PROPERTY_RETURN_DIVERGENCE[name]}")

        assert netcdf_annotation == mesh_annotation, (
            f"`{name}` returns `{netcdf_annotation}` on NetCDFBase and `{mesh_annotation}` on "
            f"MeshDataset. Align them, or add an entry to PROPERTY_RETURN_DIVERGENCE with the "
            f"reason -- a shared name with two meanings is what #1855 was filed about."
        )

    @pytest.mark.parametrize(
        "name",
        sorted(PROPERTY_RETURN_DIVERGENCE),
        ids=sorted(PROPERTY_RETURN_DIVERGENCE),
    )
    def test_every_declared_divergence_still_diverges(self, name):
        """An entry whose types have since converged must be deleted, not left exempting a member.

        Args:
            name: One recorded divergence.

        Test scenario:
            The same rule `ENGINE_BASELINE` is held to: a table that only ever grows stops being a
            measurement and becomes a suppression list.
        """
        netcdf_annotation = _return_annotation(NetCDFBase, name)
        mesh_annotation = _return_annotation(MeshDataset, name)

        assert netcdf_annotation != mesh_annotation, (
            f"`{name}` no longer diverges -- both declare `{mesh_annotation}`. Delete its "
            f"PROPERTY_RETURN_DIVERGENCE entry so the member is swept again."
        )


class TestTimeStampDivergesByElementType:
    """`time_stamp` is one name for two element types, and no signature rule can see it.

    Test scenario:
        #1855 renamed the mesh's `time_values` to `time_stamp` to match `NetCDFBase`, which
        removed a NAMING divergence and left a SEMANTIC one in its place: the two return different
        element types. The sweep above cannot catch that -- `_parameters` returns `None` for every
        property, and the guard makes no return-type comparisons at all -- so the divergence is
        pinned here by measurement instead. #1381 made the mesh's decoded objects deliberate, so
        this records the difference rather than asserting it away.
    """

    def test_the_netcdf_side_gives_formatted_strings(self, netcdf_container):
        """`NetCDFBase.time_stamp` is typed `list[str] | None` and answers strings.

        Args:
            netcdf_container: A `NetCDFBase` carrying variables.
        """
        stamps = netcdf_container.time_stamp

        assert stamps, (
            "the fixture must carry a time coordinate for this to mean anything"
        )
        assert all(isinstance(s, str) for s in stamps), (
            f"expected formatted strings, got {[type(s).__name__ for s in stamps]}"
        )

    def test_the_mesh_side_does_not_give_strings(self):
        """`MeshDataset.time_stamp` answers decoded objects or positional ints, never strings.

        Test scenario:
            Built in memory rather than read, because the committed `ugrid.nc` carries no time
            axis at all and would make this vacuous -- `time_stamp` is `None` there.
        """
        timed = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"depth": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
            data_locations={"depth": "face"},
        )
        timed["depth"].dimensions = ("time", "mesh2d_nFaces")

        stamps = timed.time_stamp

        assert stamps, f"the constructed mesh should report its steps, got {stamps!r}"
        assert not any(isinstance(s, str) for s in stamps), (
            f"the mesh side is documented as NOT strings, got {[type(s).__name__ for s in stamps]}"
        )


class TestTheEngineSurfacesAgree:
    """The comparison #1645 left possible: same engine accessor, same members on both classes.

    Test scenario:
        #1645 removed the mesh's flat facades, so most of what the two classes share is the engine
        layer -- nine accessors present on both. An engine that exists on both must not quietly
        mean different things.
    """

    @pytest.mark.parametrize("engine", SHARED_ENGINES, ids=SHARED_ENGINES)
    def test_a_shared_engine_is_a_real_accessor_on_both(
        self, engine, netcdf_container, mesh
    ):
        """Each shared engine name resolves to an object with public members on both classes.

        Args:
            engine: One accessor present on both classes.
            netcdf_container: A `NetCDFBase` carrying variables.
            mesh: A `MeshDataset` carrying variables.
        """
        netcdf_engine = getattr(netcdf_container, engine)
        mesh_engine = getattr(mesh, engine)
        for label, obj in (("NetCDFBase", netcdf_engine), ("MeshDataset", mesh_engine)):
            members = [name for name in dir(obj) if not name.startswith("_")]
            assert members, f"{label}.{engine} exposes no public member"

    @pytest.mark.parametrize("engine", SHARED_ENGINES, ids=SHARED_ENGINES)
    def test_members_shared_by_a_shared_engine_agree_on_their_signature(
        self, engine, netcdf_container, mesh
    ):
        """A member both engines expose must take the same parameters on both.

        Args:
            engine: One accessor present on both classes.
            netcdf_container: A `NetCDFBase` carrying variables.
            mesh: A `MeshDataset` carrying variables.

        Test scenario:
            Scoped to members the two engines BOTH expose, so an engine that is deliberately
            richer on one side is not failed for it -- the same contract the flat sweep applies,
            at the altitude the API now lives at. A member in `ENGINE_BASELINE` must match its
            record; for any other, a facade taking only `*args`/`**kwargs` is skipped for the
            reason `_is_facade` gives: there is nothing to compare.
        """
        disagreements = _engine_disagreements(
            engine, getattr(netcdf_container, engine), getattr(mesh, engine)
        )
        assert not disagreements, (
            f"`{engine}` members differ from what is on record: {disagreements}. Align the two "
            "sides, or record both sides' parameters in ENGINE_BASELINE and the reason in "
            "ENGINE_REASONS if the difference is intended. If a recorded member now matches, delete its entry."
        )


class TestTheEngineBaselineRecordsHow:
    """A baselined member may only disagree in exactly the way that was recorded (#1863)."""

    def test_the_baseline_holds_the_measured_count(self):
        """Growing or shrinking the baseline has to be a visible edit here too."""
        assert len(ENGINE_BASELINE) == 88, f"now {len(ENGINE_BASELINE)} entries"

    def test_every_entry_has_one_reason(self):
        """A recorded difference is explained once: by `engine.member`, or by name in DIVERGENT."""
        unexplained = [
            entry
            for entry in ENGINE_BASELINE
            if (entry in ENGINE_REASONS) == (entry.partition(".")[2] in DIVERGENT)
        ]
        assert not unexplained, (
            f"no reason, or two, for: {unexplained}. Say why the mesh takes other parameters in "
            "ENGINE_REASONS."
        )

    def test_every_reason_has_its_entry(self):
        """A reason for a difference that is gone must go with it, and none is a placeholder."""
        stray = sorted(set(ENGINE_REASONS) - set(ENGINE_BASELINE))
        assert not stray, f"reasons for members that no longer differ: {stray}"
        short = [entry for entry, reason in ENGINE_REASONS.items() if len(reason) < 20]
        assert not short, f"reason too short to be one: {short}"

    def test_the_recorded_pair_is_the_parameters_of_both_sides(self):
        """The pair is ordered `NetCDFBase` first, mesh second."""
        assert ENGINE_BASELINE["selection.cumulative"] == (("dim",), ())

    @pytest.mark.parametrize("side", ["netcdf_container", "mesh"])
    @pytest.mark.parametrize(
        "replacement",
        [
            lambda self, bogus_parameter="x": None,
            lambda self, *args, **kwargs: None,
            property(lambda self: None),
        ],
        ids=["new-parameter", "facade", "property"],
    )
    def test_a_change_to_a_recorded_member_is_reported(
        self, side, replacement, netcdf_container, mesh, monkeypatch
    ):
        """New parameter names, a facade or a property on either side of a recorded member is caught.

        Args:
            side: The fixture whose engine is changed.
            replacement: What `cumulative` becomes on that engine.
            netcdf_container: A `NetCDFBase` carrying variables.
            mesh: A `MeshDataset` carrying variables.
            monkeypatch: Restores the engine class afterwards.
        """
        engines = {
            "netcdf_container": netcdf_container.selection,
            "mesh": mesh.selection,
        }
        monkeypatch.setattr(type(engines[side]), "cumulative", replacement)
        found = _engine_disagreements("selection", *engines.values())
        assert list(found) == ["selection.cumulative"], found

    @pytest.mark.parametrize(
        "replacement, expected",
        [
            (lambda self, bogus_parameter="x": None, ["selection.cumulative"]),
            (lambda self, *args, **kwargs: None, []),
            (property(lambda self: None), []),
        ],
        ids=["new-parameter", "facade", "property"],
    )
    def test_an_unrecorded_member_is_reported_if_it_can_be_compared(
        self, replacement, expected, netcdf_container, mesh, monkeypatch
    ):
        """Without a record, a disagreement is reported; a facade or a property is exempt.

        Args:
            replacement: What `cumulative` becomes on the mesh engine.
            expected: The members that should be reported.
            netcdf_container: A `NetCDFBase` carrying variables.
            mesh: A `MeshDataset` carrying variables.
            monkeypatch: Restores the baseline and the engine class afterwards.
        """
        monkeypatch.delitem(ENGINE_BASELINE, "selection.cumulative")
        monkeypatch.setattr(type(mesh.selection), "cumulative", replacement)
        found = _engine_disagreements(
            "selection", netcdf_container.selection, mesh.selection
        )
        assert list(found) == expected, found


class TestTheEngineBaselineIsNotStale:
    """`ENGINE_BASELINE` must describe today's engines, not the day it was measured.

    Test scenario:
        `TestTheEngineSurfacesAgree` holds each entry to its recorded parameters, but only for
        members both engines still expose, and it accepts any pair as long as it matches. These
        tests cover the rest: an entry whose member is gone, and one whose two sides are equal.
    """

    def test_every_entry_still_names_a_member_both_engines_expose(
        self, netcdf_container, mesh
    ):
        """An entry naming a member one engine dropped is stale and must go.

        Args:
            netcdf_container: A `NetCDFBase` carrying variables.
            mesh: A `MeshDataset` carrying variables.
        """
        unknown = []
        for entry in sorted(ENGINE_BASELINE):
            engine, _, member = entry.partition(".")
            netcdf_engine = getattr(netcdf_container, engine, None)
            mesh_engine = getattr(mesh, engine, None)
            if netcdf_engine is None or mesh_engine is None:
                unknown.append(f"{entry} (engine absent)")
            elif not (hasattr(netcdf_engine, member) and hasattr(mesh_engine, member)):
                unknown.append(f"{entry} (member absent)")
        assert not unknown, (
            f"ENGINE_BASELINE entries no longer name a shared engine member: {unknown}. Remove "
            "them -- a baseline that outlives what it described stops being a measurement."
        )

    def test_every_entry_still_disagrees(self, netcdf_container, mesh):
        """An entry whose signatures have since converged must be removed, not re-recorded.

        Args:
            netcdf_container: A `NetCDFBase` carrying variables.
            mesh: A `MeshDataset` carrying variables.

        Test scenario:
            Closing a divergence also takes the member off its record, so
            `TestTheEngineSurfacesAgree` fails too. Updating the record to two equal sides would
            satisfy that comparison and leave the baseline listing a disagreement that is not
            there; this is the test that refuses it.
        """
        converged = []
        for entry in sorted(ENGINE_BASELINE):
            engine, _, member = entry.partition(".")
            netcdf_engine, mesh_engine = (
                getattr(netcdf_container, engine, None),
                getattr(mesh, engine, None),
            )
            if netcdf_engine is None or mesh_engine is None:
                continue
            netcdf_parameters = _parameters(type(netcdf_engine), member)
            mesh_parameters = _parameters(type(mesh_engine), member)
            if netcdf_parameters is None or mesh_parameters is None:
                continue
            if netcdf_parameters == mesh_parameters:
                converged.append(entry)
        assert not converged, (
            f"these ENGINE_BASELINE entries no longer disagree: {converged}. Drop them: "
            "TestTheEngineSurfacesAgree already requires an unrecorded member to match."
        )
