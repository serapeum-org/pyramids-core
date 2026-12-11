"""`mesh.variables` must read like `nc.variables` reads (#1788).

`MeshDataset` and `NetCDFBase` share no base class, but the mesh API is deliberately aligned with
the NetCDF one -- the same member name is meant to mean the same thing on both. `.variables`
drifted: on `NetCDFBase` it is an indexable mapping, on `MeshDataset` it was an edit-only engine,
so `mesh.variables["mesh2d_node_z"]` raised
`TypeError: '_MeshVariables' object is not subscriptable`.

That divergence was load-bearing. #1644 tells downstream repos to rewrite `data_vars` ->
`.variables`, naming three Digital-Earth mesh sites where that rewrite raised; and #1645 deletes
`data_vars` at 0.90.0 on the stated grounds that the aliases "get a `DeprecationWarning` now",
which was false on the mesh side -- `data_vars` was the only `{name: MeshVariable}` mapping
reachable through an accessor, and it warned about nothing. (`MeshDataset` itself has always been
a read mapping over the same objects, so a single lookup never needed `data_vars`; the gap was
accessor parity with `nc.variables`.)
"""

import warnings

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset

MESH = "tests/data/netcdf/ugrid/ugrid.nc"
#: The variables `ugrid.nc` actually carries, in the order the reader reports them.
NAMES = ["mesh2d_node_z", "mesh2d_edge_type"]


@pytest.fixture
def mesh() -> MeshDataset:
    """The committed UGRID fixture."""
    return MeshDataset.read_file(MESH)


class TestTheReadHalfExists:
    """The mapping protocol `nc.variables` has, now on the mesh."""

    def test_subscripting_returns_a_mesh_variable(self, mesh):
        """Measured before the fix: TypeError: not subscriptable."""
        assert type(mesh.variables["mesh2d_node_z"]).__name__ == "MeshVariable"

    def test_iterating_yields_the_names(self, mesh):
        """`list(nc.variables)` gives names, so `list(mesh.variables)` must too."""
        assert list(mesh.variables) == NAMES

    def test_len_is_the_variable_count(self, mesh):
        assert len(mesh.variables) == 2

    def test_membership_works(self, mesh):
        assert "mesh2d_node_z" in mesh.variables
        assert "nope" not in mesh.variables

    def test_get_returns_the_variable_or_the_default(self, mesh):
        assert type(mesh.variables.get("mesh2d_node_z")).__name__ == "MeshVariable"
        assert mesh.variables.get("nope") is None
        assert mesh.variables.get("nope", "fallback") == "fallback"

    def test_keys_and_items_agree_with_the_names(self, mesh):
        assert list(mesh.variables.keys()) == NAMES
        assert [name for name, _ in mesh.variables.items()] == NAMES

    def test_a_missing_name_raises_key_error(self, mesh):
        """A mapping raises `KeyError`, not `TypeError` -- that is the point of the change."""
        with pytest.raises(KeyError):
            mesh.variables["nope"]

    def test_the_values_are_the_same_objects_data_vars_returns(self, mesh):
        """One mapping, two spellings -- the very same objects, not merely equal arrays.

        The name says "the same objects" and the first version compared array values, which a
        separate-but-equal copy would also have satisfied. `data_vars` builds a fresh dict around
        the same values, so identity is the stronger claim and the one the name earns.
        """
        with pytest.warns(DeprecationWarning, match="`data_vars` is deprecated"):
            legacy = mesh.data_vars
        assert mesh.variables["mesh2d_node_z"] is legacy["mesh2d_node_z"]
        np.testing.assert_array_equal(
            np.asarray(mesh.variables["mesh2d_node_z"].data),
            np.asarray(legacy["mesh2d_node_z"].data),
        )


class TestTheMutateHalfIsUntouched:
    """The read half is additive; the four existing verbs must behave exactly as before."""

    def test_with_variable_still_returns_a_new_dataset(self, mesh):
        added = mesh.variables.with_variable(
            "extra", np.zeros(mesh.n_face, dtype="float64"), location="face"
        )
        assert "extra" in added.variable_names
        assert "extra" not in mesh.variable_names, "must not mutate in place"

    def test_drop_variables_still_returns_a_new_dataset(self, mesh):
        dropped = mesh.variables.drop_variables("mesh2d_node_z")
        assert "mesh2d_node_z" not in dropped.variable_names
        assert "mesh2d_node_z" in mesh.variable_names

    def test_rename_variable_still_returns_a_new_dataset(self, mesh):
        renamed = mesh.variables.rename_variable("mesh2d_node_z", "depth")
        assert "depth" in renamed.variable_names
        assert "mesh2d_node_z" in mesh.variable_names

    def test_the_read_half_tracks_a_mutation(self, mesh):
        """The mapping reads through to the dataset, so a derived dataset reads differently."""
        dropped = mesh.variables.drop_variables("mesh2d_node_z")
        assert len(dropped.variables) == len(mesh.variables) - 1


class TestTruthiness:
    """Adding `__len__` changes `bool(...)`, so pin what it now means."""

    def test_a_mesh_with_variables_is_truthy(self, mesh):
        assert bool(mesh.variables) is True

    def test_a_mesh_with_no_variables_is_falsy(self, mesh):
        """Before `__len__` existed this was unconditionally True.

        Pinned deliberately, because an `if mesh.variables:` written against the old object
        would silently flip meaning. It is one of FOUR behaviour changes the `Mapping` base
        brings, not the only one -- see `TestEveryBehaviourTheMappingBaseBrings` for the rest
        (`hash`, `reversed`, `==`). The original wording here claimed it was the only one, which
        round 1 measured as false.
        """
        emptied = mesh.variables.drop_variables(NAMES)
        assert len(emptied.variables) == 0
        assert bool(emptied.variables) is False


class TestDataVarsIsDeprecated:
    """The mesh alias must warn like the NetCDF one, now that `variables` can replace it."""

    def test_it_warns(self, mesh):
        """Measured before the fix: NO WARNING, while NetCDFBase.data_vars warned."""
        with pytest.warns(DeprecationWarning, match="`data_vars` is deprecated"):
            mesh.data_vars

    def test_it_names_variables_as_the_replacement(self, mesh):
        with pytest.warns(DeprecationWarning, match="use `variables`"):
            mesh.data_vars

    def test_it_still_returns_the_mapping(self, mesh):
        """Deprecated is not removed -- #1645 deletes it at 0.90.0, not this change."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            assert sorted(mesh.data_vars) == sorted(NAMES)


class TestTheReadHalfStaysLazy:
    """Reading the mapping must not materialise data.

    `ugrid.nc`'s variables are file-backed (`has_data_source` is `True`, `_data` is `None` until
    something asks for it). The mapping is a *view*, so a `__getitem__` implemented by loading
    would make `len(mesh.variables)` or a membership test quietly read the whole file. Delegating
    to the existing dict keeps that cheap, and these tests keep it that way.
    """

    def test_the_fixture_really_is_file_backed(self, mesh):
        """Guard the premise: without a lazy source the rest of this class proves nothing."""
        variable = mesh.variables["mesh2d_node_z"]
        assert variable.has_data_source is True
        assert variable._data is None, (
            "fixture already materialised; these tests are vacuous"
        )

    def test_subscripting_does_not_materialise(self, mesh):
        """Handing back the variable is not the same as reading it."""
        assert mesh.variables["mesh2d_node_z"]._data is None

    def test_len_iter_and_membership_do_not_materialise(self, mesh):
        """The three cheap operations must stay cheap."""
        assert len(mesh.variables) == 2
        assert list(mesh.variables) == NAMES
        assert "mesh2d_node_z" in mesh.variables
        assert mesh.variables["mesh2d_node_z"]._data is None

    def test_values_yields_mesh_variables(self, mesh):
        """`values()` comes free from `Mapping`; pin that it yields the variables themselves."""
        assert [type(v).__name__ for v in mesh.variables.values()] == [
            "MeshVariable",
            "MeshVariable",
        ]

    def test_asking_for_data_still_works(self, mesh):
        """Lazy must not mean unreadable -- the data is one attribute away."""
        assert mesh.variables["mesh2d_node_z"].data is not None


class TestEveryBehaviourTheMappingBaseBrings:
    """All four consequences of subclassing `Mapping`, not just truthiness (round 1: M2).

    Round 1 found the `Note:` on `_MeshVariables` and a test docstring here both claiming
    truthiness was "the one behaviour change". `collections.abc.Mapping` also supplies
    `__eq__`, `__hash__ = None` and `__reversed__ = None`, and `_MeshEngine` defines none of
    them, so the mixin's versions win the MRO.

    Which of those is *correct* is decided by the twin, `NetCDFBase.variables`, since the whole
    point of #1788 is that the two must not drift. Measured on both:

        op                           NetCDFBase          MeshDataset (before)
        hash()                       TypeError           TypeError            aligned
        reversed()                   ['ua', 'tas', ...]  TypeError            DRIFT
        == an equal distinct mapping False               True                 differs

    So `reversed` was a real new divergence introduced by this change and is fixed. The
    equality difference is not the accessor's: `NetCDFBase`'s values are `Variable` (identity
    equality), the mesh's are `MeshVariable` (a dataclass, field equality), so the same mapping
    comparison legitimately answers differently. That belongs to the value types, not here.
    """

    def test_the_accessor_is_unhashable_and_so_is_the_twin(self, mesh):
        """Unhashable on both sides, so this is alignment rather than a regression."""
        from pyramids.netcdf import NetCDFBase

        with pytest.raises(TypeError, match="unhashable"):
            hash(mesh.variables)
        container = NetCDFBase.read_file(
            "tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc"
        )
        with pytest.raises(TypeError, match="unhashable"):
            hash(container.variables)

    def test_the_accessor_is_reversible(self, mesh):
        """Measured before the fix: TypeError: not reversible, while the twin reversed fine."""
        assert list(reversed(mesh.variables)) == list(reversed(NAMES))

    def test_the_twin_is_reversible_too(self):
        """The reason `__reversed__` exists -- `nc.variables` has always supported it.

        Asserts only that it does NOT raise, which is the property the drift was about. The twin
        is a lazily-filled `dict` subclass, and `reversed()` does not trigger the fill, so it
        yields nothing until something has iterated it -- measured, and left alone as a
        pre-existing NetCDF-side quirk outside this change.
        """
        from pyramids.netcdf import NetCDFBase

        container = NetCDFBase.read_file(
            "tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc"
        )
        assert isinstance(list(reversed(container.variables)), list)

    def test_reversed_does_not_materialise_data(self, mesh):
        """`__reversed__` must stay a key operation, like the other three."""
        assert list(reversed(mesh.variables))[0] == NAMES[-1]
        assert mesh.variables["mesh2d_node_z"]._data is None

    def test_equality_answers_on_a_lazy_mesh(self, mesh):
        """A deep copy of an unread mesh: both sides hold `None` data, so this answers."""
        import copy

        distinct = {name: copy.deepcopy(v) for name, v in dict(mesh.variables).items()}
        assert (mesh.variables == distinct) is False

    def test_equality_answers_on_a_materialised_mesh(self, mesh):
        """Round 2, R2-M1 -- where round 1's fix was wrong, and why it looked right.

        Round 1 asserted `==` "answers rather than raises" using the lazy fixture, where every
        `_data` is `None`, so `MeshVariable`'s dataclass `__eq__` compared `None` with `None` and
        answered. That test was green by accident of fixture state. One ordinary `.data` read
        puts real ndarrays in those fields, and `dict(self) == dict(other)` then evaluates
        `array == array` in a boolean context:

            ValueError: The truth value of an array with more than one element is ambiguous

        from a public accessor, for an ordinary `==`. The twin, `NetCDFBase.variables`, answers
        `False` and never raises.
        """
        import copy

        mesh.variables["mesh2d_node_z"].data
        distinct = {name: copy.deepcopy(v) for name, v in dict(mesh.variables).items()}
        assert (mesh.variables == distinct) is False

    def test_equality_answers_on_a_from_arrays_mesh(self):
        """The constructor this module's own doctests use builds materialised variables."""
        import copy

        built = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"depth": np.array([2.0, 4.0])},
        )
        distinct = {name: copy.deepcopy(v) for name, v in dict(built.variables).items()}
        assert (built.variables == distinct) is False

    def test_the_same_objects_still_compare_equal(self, mesh):
        """Equality must stay useful, not merely non-raising."""
        mesh.variables["mesh2d_node_z"].data
        assert (mesh.variables == dict(mesh.variables)) is True

    def test_comparing_against_a_non_mapping_is_false_not_an_error(self, mesh):
        """`__eq__` returns `NotImplemented` for a non-mapping, so Python falls back.

        Covers the branch `/test` measurement flagged as the only uncovered line after `__eq__`
        was added (97% -> 100%). Returning `NotImplemented` rather than `False` is what lets the
        other operand's `__eq__` try, and lets `!=` stay consistent.
        """
        assert (mesh.variables == 42) is False
        assert (mesh.variables != 42) is True
        assert (mesh.variables == "not a mapping") is False
        assert (mesh.variables == None) is False  # noqa: E711

    def test_the_twin_answers_the_same_way(self):
        """The point of #1788 -- both must give the same kind of answer."""
        import copy

        from pyramids.netcdf import NetCDFBase

        container = NetCDFBase.read_file(
            "tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc"
        )
        distinct = {n: copy.deepcopy(v) for n, v in dict(container.variables).items()}
        assert (container.variables == distinct) is False

    def test_equality_against_a_different_mapping_is_false(self, mesh):
        """The ordinary negative case still answers."""
        assert (mesh.variables == {}) is False

    def test_truthiness_is_still_what_it_was_pinned_to_be(self, mesh):
        """The behaviour change the original Note named -- unchanged by this fix."""
        assert bool(mesh.variables) is True
        assert bool(mesh.variables.drop_variables(NAMES).variables) is False
