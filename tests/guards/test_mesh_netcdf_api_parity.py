"""`MeshDataset` and `NetCDFBase` must not drift apart (#1788).

The two share no base class -- `NetCDFBase(CFHistoryMixin, Dataset)` versus
`MeshDataset(_MeshFacades)` -- but the mesh API is deliberately aligned with the NetCDF one: the
same member name is meant to mean the same thing on both. Nothing enforced that. There is no
inheritance to carry a change across, and the only parity test in the repo
(`tests/base/test_timeseries_parity.py`) pins *numerical* parity, not API parity.

So they drifted silently, and the divergence was found by audit rather than by a failing test:
`mesh.variables["x"]` raised `TypeError` where `nc.variables["x"]` returned a variable, and
`MeshDataset.data_vars` carried no `DeprecationWarning` while `NetCDFBase.data_vars` did. The
root cause was mechanical -- the commit that deprecated the aliases added ten warnings to
`netcdf.py` and none to `ugrid/dataset.py`, while still touching eighteen ugrid docs files.

This guard is the mechanism that was missing -- for a named list, not for the whole surface. It
checks five members: the four xarray aliases in `XARRAY_ALIASES` and `.variables`. It is an
allowlist, NOT a reflection sweep, so a member outside those five can still drift silently; the
honest claim is that it closes the two gaps #1788 found and freezes the alias set against the
next one. Widening it to every shared member would need a rule for the members that legitimately
differ, which is a larger decision than this change.

It deliberately does not demand that the two classes expose identical surfaces, because a mesh
genuinely has members a rectangular NetCDF does not (and the reverse); members absent on one
side skip rather than fail.
"""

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


#: A rectangular CF file with several variables.
NETCDF = "tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc"
#: The committed UGRID fixture.
MESH = "tests/data/netcdf/ugrid/ugrid.nc"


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
        if not hasattr(type(netcdf_container), alias):
            pytest.skip(f"NetCDFBase has no `{alias}`")
        assert _alias_warns(netcdf_container, alias), (
            f"NetCDFBase.{alias} does not warn"
        )

    @pytest.mark.parametrize("alias", XARRAY_ALIASES)
    def test_the_mesh_side_warns_where_present(self, mesh, alias):
        """`data_vars` was the instance of this that #1788 fixed; the rest are absent today.

        Written over the whole alias set rather than just `data_vars`, so adding `attrs`, `dims`
        or `sizes` to `MeshDataset` later without a warning fails here instead of being
        discovered when #1645 deletes it.
        """
        if not hasattr(type(mesh), alias):
            pytest.skip(f"MeshDataset has no `{alias}`")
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
        assert type(netcdf_container.variables[nc_name]).__name__ in {
            "Variable",
            "LabeledArray",
            "NetCDFBase",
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
