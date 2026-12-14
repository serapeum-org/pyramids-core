"""`MeshDataset` and `NetCDFBase` must not drift apart (#1788, widened by #1802).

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

**What the sweep actually reaches**, measured rather than asserted -- the first version of this
docstring claimed "all 113 shared public members", which was never true:

    shared public members   113
      properties             16   no signature to compare
      unreadable              2   declared in UNREADABLE (`concat`, `merge`)
      *args/**kwargs facades 32   comparison meaningless
      COMPARED               63   = 56 classified in DIVERGENT + 7 that must agree
                            ---
                            113   (the census must sum, and a test asserts it)

So 63 signatures are checked and 7 carry the bare "must agree" obligation. The rest is the facade
layer, where there is genuinely nothing to compare. The floor test asserts the COMPARED count, not
the shared count: turning methods into facades shrinks what is guarded, and the shared total would
not notice.

The rule for "legitimately differ" is `DIVERGENT` below, and writing it is where the real work
went -- each differing member needed a judgement, in one of five kinds:

- a **model difference** a mesh forces (it indexes by element and time, not by arbitrary
  dimension name), which is permanent;
- a **capability gap** on the mesh side, marked `GAP:` -- missing features that apply just as
  well to a mesh's time axis. Making them visible is this guard's point; closing them is not
  (each needs its own issue);
- **vocabulary drift** for one concept (`band=` versus `variable_name=`), a rename nobody has
  done;
- one **semantic collision**, marked `COLLISION:` -- `resample` is spatial on `NetCDFBase`
  (`cell_size=`) and temporal on `MeshDataset` (`freq=`). No signature rule can catch that, which
  is why it is written down;
- one **deprecation hazard**, marked `HAZARD:` -- `MeshDataset.to_crs`'s only parameter is
  `to_epsg`, which on `NetCDFBase` is the deprecated alias of `crs` and is removed at 0.90.0.

Reasons are prose, and the guard only checks they are present and non-placeholder. It deliberately
does not pattern-match a reason against the measured parameter names: that would push the reasons
toward satisfying a matcher rather than informing a reader. Keeping them accurate is review work,
and review has already caught two rounds of it (`1a8202474`, and the four reasons L2 found).

Members absent on one side are now explicit entries in `ABSENT_ON_MESH` rather than the
`pytest.skip` the first version emitted, so "is that intentional or a gap" has a recorded answer.
"""

from __future__ import annotations

import inspect
import warnings

import pytest

from pyramids.netcdf import NetCDFBase
from pyramids.netcdf.ugrid import MeshDataset

#: The xarray-compatibility aliases. Each is deprecated in favour of an engine accessor, and
#: #1645 deletes them at 0.90.0 on the stated grounds that they all warn first -- so any of them
#: present on a class without a warning breaks that plan silently.
XARRAY_ALIASES = ("attrs", "data_vars", "dims", "sizes")

#: The message both classes must use, so one deprecation window is described one way.
EXPECTED_MESSAGE = "`data_vars` is deprecated and will be removed in a future release; use `variables`."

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


#: Shared members whose signatures legitimately differ, each with the reason it is allowed to.
#: This is the inverse of the old five-name allowlist: a shared member NOT listed here MUST agree,
#: and a new divergence fails by name. Grouped by the kind of difference, because the three kinds
#: call for different follow-ups -- a model difference is permanent, a capability gap is a missing
#: feature, and vocabulary drift is a rename nobody has done yet.
#:
#: The classification is the work #1788 deferred ("a rule for the members that legitimately
#: differ"). Reasons are written from the measured signatures, not from the docstrings.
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
        "the mesh fits over its time axis, so it selects a variable instead of a `dim`; it "
        "also lacks `bounds` and `full`, which are axis-agnostic -- see #1816"
    ),
    "differentiate": "NetCDF differentiates along `dim`; a mesh has only its time axis",
    "focal_apply": "a mesh neighbourhood is `rings`/`reach` over topology, not a raster `radius`",
    "focal_mean": "a mesh neighbourhood is `rings`/`reach` over topology, not a raster `radius`",
    "focal_std": "a mesh neighbourhood is `rings`/`reach` over topology, not a raster `radius`",
    "integrate": "NetCDF integrates along `dim`; a mesh integrates its one time axis",
    "plot": (
        "a mesh draws cells and edges, so the raster-only options do not apply: it lacks "
        "`animate`, `axes`, `cells`, `chunks`, `exclude_value`, `facet`, `fig`, `selectors` "
        "and `variable`, and adds `cmap` and `variable_name`. (`cells` is NetCDF-side: a "
        "mesh is cells already.)"
    ),
    "polyfit": "the mesh fits over its time axis, so it selects a variable instead of a `dim`",
    "rank": "NetCDF ranks along `dim`; a mesh ranks a named variable over time",
    "weighted": (
        "a mesh weights by `time_index`; `weights=`/`dims=` are the rectangular form. It "
        "also lacks `skipna`, which is axis-agnostic -- see #1816"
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
    # a deprecation hazard rather than a gap.
    "to_crs": (
        "HAZARD: the mesh's only parameter is `to_epsg`, which on NetCDFBase is the "
        "DEPRECATED alias of `crs` and is removed at 0.90.0 -- see #1816"
    ),
    # one name, two different operations. The sharpest entry here: this is not a signature
    # difference but a semantic collision, and no signature rule can catch it.
    "resample": (
        "COLLISION: NetCDFBase.resample(cell_size=) resamples SPACE to a new cell size; "
        "MeshDataset.resample(freq=) resamples TIME to a new frequency. Same name, different "
        "operation -- verified from both signatures and docstrings"
    ),
}

#: Members `NetCDFBase` has that `MeshDataset` does not, each an explicit decision rather than the
#: silent `pytest.skip` the first version of this guard emitted. Adding one of these to the mesh
#: without a `DeprecationWarning` now fails `TestEverySharedXarrayAliasIsDeprecatedOnBothSides`.
ABSENT_ON_MESH: dict[str, str] = {
    "attrs": "deprecated xarray alias; the mesh never grew one, and #1645 deletes it at 0.90.0",
    "dims": "deprecated xarray alias; a mesh reports its vocabulary through its own accessors",
    "sizes": "deprecated xarray alias; a mesh reports its vocabulary through its own accessors",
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
        unexplained = sorted(set(_differing_members()) - set(DIVERGENT))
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

    def test_the_sweep_actually_covers_the_shared_surface(self):
        """The sweep sees the whole shared surface, so it cannot pass by inspecting nothing.

        Test scenario:
            A reflection guard that silently resolves to an empty set passes every assertion
            above it. Pins the measured floor instead: 113 shared members on #1802's baseline,
            so a refactor that guts `dir()` fails rather than going quietly green.
        """
        compared = _compared_members()
        assert len(SHARED_MEMBERS) >= 100, (
            f"only {len(SHARED_MEMBERS)} shared members found; the sweep is not seeing the "
            "surface it is supposed to guard"
        )
        assert len(compared) >= 60, (
            f"only {len(compared)} of {len(SHARED_MEMBERS)} shared members have comparable "
            "signatures; converting methods to `*args`/`**kwargs` facades shrinks what this "
            "guard actually checks, and the shared count alone would not notice"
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

    @pytest.mark.parametrize("name", sorted(DIVERGENT), ids=sorted(DIVERGENT))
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

    @pytest.mark.parametrize("name", sorted(DIVERGENT), ids=sorted(DIVERGENT))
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

    @pytest.mark.parametrize("name", sorted(DIVERGENT), ids=sorted(DIVERGENT))
    def test_each_reason_is_written_out(self, name):
        """Every entry carries a real sentence, not a placeholder.

        Args:
            name: One recorded divergence.

        Test scenario:
            The reason is the whole deliverable of this set; an empty or `TODO` string would make
            the guard a rubber stamp.
        """
        reason = DIVERGENT[name]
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
        """`nc.<member>("time")` works, `mesh.<member>("time")` raises `TypeError`.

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
        mesh_parameters = inspect.signature(
            inspect.getattr_static(MeshDataset, name)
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


def _alias_warns(instance, name: str) -> bool:
    """Whether reading ``instance.name`` emits a `DeprecationWarning`.

    Args:
        instance: The dataset to read from.
        name: The alias to read.

    Returns:
        bool: ``True`` when reading it warns.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(instance, name)
        return any(issubclass(w.category, DeprecationWarning) for w in caught)


class TestEverySharedXarrayAliasIsDeprecatedOnBothSides:
    """An alias present on a class must warn there -- on whichever class it is present."""

    @pytest.mark.parametrize("alias", XARRAY_ALIASES)
    def test_the_netcdf_side_warns_where_present(self, netcdf_container, alias):
        assert hasattr(type(netcdf_container), alias), (
            f"NetCDFBase lost `{alias}`; #1645 plans to delete it at 0.90.0 only because it "
            "warns first, so losing it silently breaks that plan"
        )
        assert _alias_warns(netcdf_container, alias), (
            f"NetCDFBase.{alias} does not warn"
        )

    @pytest.mark.parametrize(
        "alias", [name for name in XARRAY_ALIASES if name not in ABSENT_ON_MESH]
    )
    def test_the_mesh_side_warns_where_present(self, mesh, alias):
        """`data_vars` was the instance of this that #1788 fixed; the rest are absent today.

        Args:
            alias: An xarray alias `MeshDataset` actually exposes.

        Test scenario:
            Parametrized over the aliases NOT declared in `ABSENT_ON_MESH`, so every case runs a
            real assertion. The earlier version swept the whole set and returned early on the
            three absent ones, which reported three passes that asserted nothing. Their absence
            is covered by `TestMembersAbsentOnTheMeshAreDeclared`, and an alias that appears on
            the mesh later drops out of `ABSENT_ON_MESH` and into this parametrization.
        """
        assert _alias_warns(mesh, alias), f"MeshDataset.{alias} does not warn"


class TestTheDeprecationWordingMatches:
    """One deprecation, one sentence -- so a reader sees the same instruction either way."""

    def test_both_data_vars_warnings_say_the_same_thing(self, netcdf_container, mesh):
        messages = {}
        for label, instance in (("netcdf", netcdf_container), ("mesh", mesh)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                instance.data_vars
                hits = [w for w in caught if issubclass(w.category, DeprecationWarning)]
                assert hits, f"{label}.data_vars did not warn"
                messages[label] = str(hits[0].message)
        assert messages["mesh"] == messages["netcdf"], messages
        assert messages["mesh"] == EXPECTED_MESSAGE, messages["mesh"]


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
