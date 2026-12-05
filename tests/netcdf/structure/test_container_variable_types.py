"""Contract tests for the API-1 container/variable type split (issue #614).

``NetCDFBase`` is now the (deprecated) base of two concrete public types:

* :class:`pyramids.netcdf.NetCDF` — returned by the file-open / build entry
  points (``read_file`` / ``from_bytes`` / ``from_array`` / ``get_group``).
* :class:`pyramids.netcdf.Variable` — returned by ``get_variable`` and the
  variable-level operations (``subset`` / ``sel`` / ``crop`` / ``to_crs`` / ``resample``).

Both subclass ``NetCDFBase`` so existing ``isinstance(x, NetCDFBase)`` checks keep working.
These tests pin the routing, the deprecation of direct base construction, the
type-preservation across copy / in-place updates, and the formalized container guard.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF, NetCDFBase, Variable

pytestmark = pytest.mark.core

THREE_D = "tests/data/netcdf/cf__4v__1d3-3d1__proj__y-desc.nc"


@pytest.fixture(scope="function")
def container() -> NetCDF:
    """An MDIM container opened from the 3-D fixture."""
    return NetCDFBase.read_file(THREE_D, open_as_multi_dimensional=True)


@pytest.fixture(scope="function")
def variable(container) -> Variable:
    """A single variable extracted from the container."""
    return container.get_variable(container.variable_names[0])


def _make_container() -> NetCDF:
    """Build a small in-memory container via from_array."""
    arr = np.arange(2 * 4 * 5, dtype=np.float64).reshape(2, 4, 5)
    return NetCDFBase.from_array(
        arr=arr,
        geo_ref=GeoReference(geo=(0.0, 1.0, 0, 4.0, 0, -1.0), epsg=4326),
        variable_name="t",
        dims=ExtraDimensions(dims=[("time", [0, 1])]),
    )


class TestContainerRouting:
    """The file-open / build entry points return NetCDF."""

    def test_read_file_mdim_returns_container(self, container):
        """``read_file(open_as_multi_dimensional=True)`` returns a NetCDF.

        Test scenario:
            The MDIM open yields the canonical container type, which is still an
            ``isinstance`` of ``NetCDFBase`` so legacy checks keep passing.
        """
        assert type(container) is NetCDF, f"got {type(container)}"
        assert isinstance(container, NetCDFBase), (
            "container must remain a NetCDFBase instance"
        )

    def test_read_file_classic_returns_container(self, noah_nc_path: str):
        """``read_file(open_as_multi_dimensional=False)`` also returns a NetCDF.

        Args:
            noah_nc_path: Path to the cf__6v__1d2-2d4__geog__y-asc.nc fixture.

        Test scenario:
            Opening a file is a container operation regardless of mode; the classic-mode
            handle is still a NetCDF (and a NetCDFBase).
        """
        nc = NetCDFBase.read_file(noah_nc_path, open_as_multi_dimensional=False)
        assert type(nc) is NetCDF, f"got {type(nc)}"
        assert isinstance(nc, NetCDFBase)

    def test_from_bytes_returns_container(self, noah_nc_path: str):
        """``from_bytes`` returns a NetCDF.

        Args:
            noah_nc_path: Path to the cf__6v__1d2-2d4__geog__y-asc.nc fixture.

        Test scenario:
            Opening from in-memory bytes is a file-open, so it yields a NetCDF.
        """
        nc = NetCDFBase.from_bytes(Path(noah_nc_path).read_bytes())
        assert type(nc) is NetCDF, f"got {type(nc)}"

    def test_from_array_returns_container(self):
        """``from_array`` returns a NetCDF.

        Test scenario:
            Building a store from arrays produces a container holding the variable(s).
        """
        nc = _make_container()
        assert type(nc) is NetCDF, f"got {type(nc)}"
        assert "t" in nc.variable_names, "the built variable should be present"


class TestVariableRouting:
    """get_variable and variable-level ops return Variable."""

    def test_get_variable_returns_variable(self, variable):
        """``get_variable`` returns a Variable that is also a NetCDFBase.

        Test scenario:
            A single extracted variable is the raster-bearing type; callers can dispatch
            on ``isinstance(x, Variable)``.
        """
        assert type(variable) is Variable, f"got {type(variable)}"
        assert isinstance(variable, NetCDFBase)

    def test_crop_on_variable_returns_variable(self, variable):
        """A spatial op on a variable returns a Variable.

        Test scenario:
            Cropping the variable to its own bounding box keeps every cell and must
            return a Variable (consistent-return-type contract).
        """
        cropped = variable.crop(bbox=variable.bbox)
        assert isinstance(cropped, Variable), f"crop returned {type(cropped)}"

    def test_subset_returns_variable(self, container):
        """``subset`` returns a Variable.

        Test scenario:
            A windowed variable subset is a raster, so it is a Variable.
        """
        sub = container.selection.subset("values", time=0)
        assert isinstance(sub, Variable), f"subset returned {type(sub)}"


class TestDirectConstructionDeprecation:
    """Direct base NetCDFBase construction is deprecated; subclass construction is silent."""

    def test_direct_base_construction_warns(self, container):
        """Constructing the base ``NetCDFBase`` directly emits a DeprecationWarning.

        Test scenario:
            ``NetCDFBase(gdal_dataset)`` is the deprecated path; it must warn and point at the
            typed entry points.
        """
        with pytest.warns(DeprecationWarning, match="Directly constructing NetCDFBase"):
            NetCDFBase(container._raster)

    def test_subclass_construction_is_silent(self, container):
        """Constructing a subclass directly does not warn.

        Test scenario:
            ``NetCDF(gdal_dataset)`` / ``Variable(...)`` are the canonical
            types; their construction must be warning-free even under ``error`` filtering.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            c = NetCDF(container._raster)
            assert isinstance(c, NetCDFBase)


class TestTypePreservation:
    """copy() and in-place updates keep the concrete subclass."""

    def test_copy_preserves_container_type(self, container):
        """Copying a container yields a container.

        Test scenario:
            ``container.copy()`` (in-memory MEM copy) must return a NetCDF, not
            the base NetCDFBase.
        """
        assert type(container.copy()) is NetCDF, "copy downgraded the type"

    def test_copy_preserves_variable_type(self, variable):
        """Copying a variable yields a variable.

        Test scenario:
            ``variable.copy()`` must return a Variable.
        """
        assert type(variable.copy()) is Variable, "copy downgraded the type"

    def test_copy_is_standalone_not_a_parent_subset(self, variable):
        """A copied variable keeps its type + CF packing but is a STANDALONE raster (review C1).

        Test scenario:
            A copy is an independent, materialized dataset — its data no longer lives at
            ``parent_file::source_var_name``. So ``copy()`` must NOT carry the subset/origin
            identity (doing so poisons the ``__reduce__`` pickle recipe, which would
            reconstruct from the parent). The copy preserves its concrete type, stays in the
            source's MDIM mode, keeps CF scale/offset, reads its own data — but is no longer a
            parent subset (``is_subset`` is False, no ``_source_var_name``/``_parent_nc``).
        """
        assert variable.is_subset is True, (
            "precondition: the extracted variable is a subset"
        )
        copied = variable.copy()
        assert isinstance(copied, Variable), "copy must keep the variable type"
        assert copied.is_subset is False, (
            "a copy is standalone, not a live parent subset"
        )
        assert copied.is_md_array is False, (
            "a copied variable is a standalone classic raster"
        )
        assert copied._source_var_name is None, (
            "a copy must not carry the parent's var name"
        )
        assert copied._parent_nc is None, (
            "a copy must not reference the parent container"
        )
        assert copied.scale == variable.scale, "copy lost the CF scale"
        assert copied.read_array() is not None, "copy must be a readable raster"

    def test_on_disk_copy_pickle_recipe_is_standalone_not_parent(
        self, variable, tmp_path
    ):
        """A copied variable's pickle recipe targets its own file, never the parent (review C1).

        Test scenario:
            The C1 regression was that a copy inherited ``_is_subset``/``_source_var_name``/
            ``_parent_nc``, so ``__reduce__`` reconstructed it by drilling the parent
            (``read_file(parent).get_variable(name)``) — silently reading the parent's data
            instead of the copy's. Assert the on-disk copy's reduce recipe is standalone: it
            points at the copy's own path, is not flagged a subset, and carries no source
            variable name — so a round-trip can never reach back into the parent.
        """
        out = tmp_path / "var_copy.nc"
        copied = variable.copy(str(out))
        _func, args = copied.__reduce__()
        path, _access, _is_md, is_subset, source_var, group_path, open_opts = args
        assert Path(path).name == "var_copy.nc", (
            f"recipe must target the copy, got {path!r}"
        )
        assert is_subset is False, "a copy must not be pickled as a parent subset"
        assert source_var is None, "a copy must not carry a parent source-variable name"
        assert group_path is None, "a copy must not be pickled as a group view"
        assert open_opts == (), (
            "a copy opened without options carries none in its recipe"
        )

    def test_epsg_setter_inplace_preserves_variable_type(self, variable):
        """An in-place op (the ``epsg`` setter) does not downgrade a Variable.

        Test scenario:
            The ``epsg`` setter rebuilds the instance via ``_update_inplace`` → ``type(self)``;
            re-setting the EPSG on a variable must keep it a Variable rather than
            reverting to the base ``NetCDFBase``.
        """
        current_epsg = variable.epsg
        variable.epsg = current_epsg
        assert type(variable) is Variable, f"in-place op downgraded to {type(variable)}"


class TestContainerGuard:
    """The container rejects band-level ops; the variable allows them."""

    def test_mdim_container_rejects_read_array(self, container):
        """Calling a band-level op on an MDIM container raises a guiding ValueError.

        Test scenario:
            ``read_array`` on the root MDIM container (band_count == 0) must raise and tell
            the user to extract a variable first.
        """
        with pytest.raises(ValueError, match="get_variable"):
            container.read_array()

    @pytest.mark.parametrize(
        "method",
        [
            "stats",
            "slope",
            "hillshade",
            "to_cog",
            "to_geodataframe",
            "zonal_stats",
            "sample",
            "write_array",
            "to_xyz",
        ],
    )
    def test_mdim_container_rejects_raster_only_methods(self, container, method):
        """The inherited single-raster facade raises the guiding ValueError on a container (ARC-35).

        Args:
            method: A raster-only method inherited from Dataset.

        Test scenario:
            Each raster-only method (band_count == 0 store) must reject the container with the
            "use get_variable(...)" message instead of an opaque GDAL error.
        """
        bound_method = getattr(container, method)
        with pytest.raises(ValueError, match="get_variable"):
            bound_method()

    def test_variable_allows_read_array(self, variable):
        """A Variable's container guard is a no-op, so read_array works.

        Test scenario:
            ``read_array`` on the extracted variable returns a real array — the variable
            is always a valid raster.
        """
        arr = variable.read_array()
        assert arr is not None and arr.size > 0, (
            "variable read_array should return data"
        )

    def test_variable_allows_to_xyz(self, variable):
        """A Variable passes the to_xyz container guard and returns a table.

        Test scenario:
            ``to_xyz`` on the extracted variable (band_count > 0) is a guard no-op and delegates
            to the io engine, returning a non-empty DataFrame -- the #1679 facade's happy path.
        """
        df = variable.to_xyz()
        assert len(df) > 0, f"variable.to_xyz should return rows, got {len(df)}"

    def test_variable_check_not_container_is_noop(self, variable):
        """``Variable._check_not_container`` returns None and never raises.

        Test scenario:
            The override makes the type contract explicit — a variable is never a
            container, so the guard is a no-op.
        """
        assert variable._check_not_container("read_array") is None


class TestPublicExports:
    """Both types are importable from the documented paths and are identical objects."""

    def test_exports_from_package_and_variable_module(self):
        """``pyramids.netcdf`` and ``pyramids.netcdf.variable`` expose the same classes.

        Test scenario:
            The re-export module must hand back the very same class objects (no shadow
            copies), and both must subclass ``NetCDFBase``.
        """
        from pyramids.netcdf.variable import NetCDF as VC
        from pyramids.netcdf.variable import Variable as VV

        assert VC is NetCDF, "variable.NetCDF must be the same object"
        assert VV is Variable, "variable.Variable must be the same object"
        assert issubclass(NetCDF, NetCDFBase) and issubclass(Variable, NetCDFBase)


class TestTheContainerRename:
    """Pin #1759: NetCDF is the container, NetCDFBase the base, Container a deprecated alias."""

    def test_variable_is_not_the_container_type(self, variable):
        """``isinstance(variable, NetCDF)`` is False after the rename (#1759).

        Test scenario:
            ``NetCDF`` now names the concrete whole-file container, so a ``Variable`` is
            no longer an instance of it -- the breaking change #1759 documents. Callers
            that meant "any netcdf object" must switch to ``NetCDFBase``, which still
            answers True.
        """
        assert not isinstance(variable, NetCDF), (
            "a Variable must not be an instance of the container type NetCDF"
        )
        assert isinstance(variable, NetCDFBase), (
            "NetCDFBase remains the any-netcdf-object isinstance check"
        )

    def test_container_alias_resolves_to_netcdf_with_a_warning(self):
        """``pyramids.netcdf.Container`` warns and yields ``NetCDF`` (#1759).

        Test scenario:
            ``Container`` is kept as a deprecated alias of the renamed ``NetCDF`` so old
            imports keep working for one release; accessing it emits a
            ``DeprecationWarning`` and hands back the very same class object.
        """
        import pyramids.netcdf as ncpkg

        with pytest.warns(DeprecationWarning, match="Container is renamed"):
            alias = ncpkg.Container
        assert alias is NetCDF, "Container must be a deprecated alias of NetCDF"
