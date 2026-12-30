"""Tests for the NetCDFBase engine collaborators (issue #615, STR-1).

The engine bodies (the interop export / import → ``Interop``;
``set_variable`` / ``add_variable`` / ``remove_variable`` /
``rename_variable`` / ``from_array`` → ``Variables``;
``crop`` / ``sel`` / ``subset`` / ``reduce`` → ``Selection``) are exercised
end-to-end through the public ``NetCDFBase`` façades by the topic-specific
suites (``test_netcdf_interop.py``, ``test_set_variable.py``, ``test_crop*.py``,
``test_sel*.py``, ``test_subset.py``, ``test_reduce.py``).

This module adds what those suites don't: the **wiring invariant** introduced
by the extraction (each façade delegates to the right engine, and the engines'
weakref back-reference survives in-place updates), the **curvilinear crop
path** (previously uncovered), and the cheap **error / edge branches** of the
engine methods.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.dataset.engines.io import _IO
from pyramids.feature import FeatureCollection
from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
from pyramids.netcdf.engines.interop import _Interop
from pyramids.netcdf.engines.selection import _Selection
from pyramids.netcdf.engines.variables import _Variables
from pyramids.netcdf.netcdf import _NetCDFIO
from tests._marks import requires_interop

try:
    import xarray as xr
except ImportError:  # the `interop` marker skips the tests that need it
    xr = None

pytestmark = pytest.mark.core

CURVILINEAR_PATH = "tests/data/netcdf/none__4v__1d1-2d2-3d1__curv.nc"
THREE_D_PATH = "tests/data/netcdf/cf__4v__1d3-3d1__proj__y-desc.nc"


@pytest.fixture
def mdim_container():
    """An MDIM root container opened from the 3-D pyramids fixture."""
    return NetCDFBase.read_file(THREE_D_PATH, open_as_multi_dimensional=True)


@pytest.fixture
def classic_container(noah_nc_path: str):
    """A classic-mode (non-MDIM) container — has no GDAL root group.

    Args:
        noah_nc_path: Path to the cf__6v__1d2-2d4__geog__y-asc.nc fixture.
    """
    return NetCDFBase.read_file(noah_nc_path, open_as_multi_dimensional=False)


@pytest.fixture
def curvilinear_container():
    """A container with 2-D ``xc`` / ``yc`` coordinates (genuine curvilinear grid)."""
    return NetCDFBase.read_file(CURVILINEAR_PATH, open_as_multi_dimensional=True)


class TestEngineWiring:
    """The façade ↔ engine wiring introduced by the STR-1 extraction."""

    def test_engines_are_wired_with_distinct_attrs(self, mdim_container):
        """Each NetCDFBase carries the three netcdf engines under their own attrs.

        Test scenario:
            A freshly opened container exposes ``interop`` / ``varops`` /
            ``selection`` bound to the matching engine classes, and ``varops``
            does not shadow the read-side ``variables`` property.
        """
        assert isinstance(mdim_container.interop, _Interop), "interop engine missing"
        assert isinstance(mdim_container._varops, _Variables), "varops engine missing"
        assert isinstance(mdim_container.selection, _Selection), (
            "selection engine missing"
        )
        assert not isinstance(mdim_container.variables, _Variables), (
            "`variables` must stay the read-side property, not the engine"
        )

    def test_engine_back_reference_points_at_owner(self, mdim_container):
        """Each engine's weakref back-reference resolves to its owning container.

        Test scenario:
            ``engine._ds`` is a transparent ``weakref.proxy`` of the container,
            so identity-comparable attributes (the file name) match.
        """
        for engine in (
            mdim_container.interop,
            mdim_container._varops,
            mdim_container.selection,
        ):
            assert engine._ds.file_name == mdim_container.file_name, (
                "engine back-reference does not resolve to its owner"
            )

    def test_engines_rebind_after_inplace_update(self):
        """The netcdf engines are re-bound after an in-place state swap.

        Test scenario:
            Setting the ``epsg`` on an in-memory container runs
            ``_update_inplace`` (rebuilds internal state via a temporary
            instance); afterwards every engine's back-reference must resolve to
            the surviving container — and stay the right engine type — so a
            subsequent façade call still reaches the live instance. Identity is
            checked through the proxy by comparing engine types and a delegated
            attribute rather than ``is`` (``_ds`` is a ``weakref.proxy``).
        """
        nc = NetCDFBase.from_array(
            np.arange(24.0).reshape(2, 3, 4),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0, 2.0, 0, -1.0), epsg=4326),
            variable_name="data",
        )
        nc.epsg = 3857
        assert isinstance(nc.selection, _Selection), "selection engine lost on update"
        assert isinstance(nc._varops, _Variables), "varops engine lost on update"
        assert isinstance(nc.interop, _Interop), "interop engine lost on update"
        # A façade call must still reach the live instance after the swap.
        assert nc.selection._ds.epsg == nc.epsg, "engine back-ref points at stale state"

    def test_update_inplace_flushes_prior_handle(self):
        """The NetCDFBase `_update_inplace` override flushes the prior handle (#815).

        Test scenario:
            The override reimplements the swap without chaining ``super()``, so it
            must flush the handle it drops just like the base ``Dataset``. With the
            prior raster replaced by a sentinel and a distinct new source swapped in,
            ``FlushCache`` must be invoked on the prior handle exactly once.
        """
        nc = NetCDFBase.from_array(
            np.arange(24.0).reshape(2, 3, 4),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0, 2.0, 0, -1.0), epsg=4326),
            variable_name="data",
        )
        src_nc = NetCDFBase.from_array(
            np.arange(24.0).reshape(2, 3, 4),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0, 2.0, 0, -1.0), epsg=4326),
            variable_name="data",
        )
        prior = mock.MagicMock(name="prior_raster")
        nc._raster = prior

        nc._update_inplace(src_nc.raster)

        prior.FlushCache.assert_called_once()
        # The flush must not have aborted the override's swap: `_raster` must have
        # been rebound off the sentinel to a real GDAL handle, and the engines
        # re-bound to the surviving instance (the override's post-swap work ran).
        assert nc._raster is not prior, (
            "swap did not complete; handle still the sentinel"
        )
        assert isinstance(nc._raster, gdal.Dataset), (
            "handle not rebound to a real dataset"
        )
        assert nc.selection._ds.epsg == nc.epsg, (
            "engine back-ref stale after flush+swap"
        )

    @requires_interop
    @pytest.mark.interop  # the facade call lands on to_xarray
    def test_facade_delegates_to_engine(self, mdim_container, monkeypatch):
        """The interop export façade forwards to ``self.interop``.

        The façade ``to_xarray()`` requires xarray before it delegates, so this only runs where
        the interop extra is installed (it fails in the pure-wheel core env otherwise).

        Test scenario:
            Patching the engine method makes the façade return the sentinel,
            proving the façade is a thin delegator rather than a reimplementation.
        """
        monkeypatch.setattr(
            mdim_container.interop, "to_xarray", lambda *a, **k: "SENTINEL"
        )
        assert mdim_container.to_xarray() == "SENTINEL", "façade did not delegate"


class TestInteropEngine:
    """Edge / error branches of :class:`Interop` and the module functions."""

    @pytest.mark.core_only  # asserts the absence error; must run extras-free
    def test_to_xarray_missing_xarray_raises(self, mdim_container, monkeypatch):
        """The interop export raises OptionalPackageDoesNotExist when it is absent.

        Test scenario:
            Masking the interop engine in ``sys.modules`` makes its import fail;
            the engine surfaces the optional-dependency error.
        """
        from pyramids.base._errors import OptionalPackageDoesNotExist

        monkeypatch.setitem(sys.modules, "xarray", None)
        with pytest.raises(OptionalPackageDoesNotExist, match="xarray is required"):
            mdim_container.to_xarray()

    @pytest.mark.core_only
    def test_from_xarray_missing_xarray_raises(self, monkeypatch):
        """The interop import raises OptionalPackageDoesNotExist when it is absent.

        Test scenario:
            With the interop engine masked, the classmethod façade's engine call
            fails on the optional-dependency import before any conversion happens.
        """
        from pyramids.base._errors import OptionalPackageDoesNotExist

        monkeypatch.setitem(sys.modules, "xarray", None)
        with pytest.raises(OptionalPackageDoesNotExist, match="xarray is required"):
            NetCDFBase.from_xarray(object())

    @pytest.mark.interop
    def test_from_xarray_writes_cf_coords_from_crs(self, tmp_path):
        """from_xarray of a CRS-bearing bare xarray writes CF x/y + a grid_mapping (#1017).

        Test scenario:
            A bare xarray with a ``crs_wkt`` global attribute — expected: the written
            NetCDFBase's ``x``/``y`` carry CF ``units``/``standard_name`` and the data variable
            references a ``grid_mapping`` variable, and the CRS round-trips (``variable_names
            == ["temp"]``, no grid-mapping var leak).
        """
        from osgeo import gdal, osr

        srs = osr.SpatialReference()
        srs.ImportFromEPSG(4326)
        ds = xr.Dataset(
            {"temp": (("y", "x"), np.arange(20, dtype="float32").reshape(4, 5))},
            coords={"x": np.arange(5) * 0.25 + 5.0, "y": 52.0 - np.arange(4) * 0.25},
            attrs={"crs_wkt": srs.ExportToWkt()},
        )
        out = tmp_path / "fx.nc"
        NetCDFBase.from_xarray(ds, path=str(out))
        md = gdal.Open(str(out)).GetMetadata()
        assert md.get("x#units") == "degrees_east", f"x#units={md.get('x#units')!r}"
        assert md.get("x#standard_name") == "longitude"
        assert md.get("temp#grid_mapping"), "data var should reference a grid_mapping"
        reopened = NetCDFBase.read_file(str(out))
        assert reopened.epsg == 4326, f"CRS did not round-trip: {reopened.epsg}"
        assert reopened.variable_names == ["temp"], reopened.variable_names


class TestVariablesEngine:
    """Edge / error branches of :class:`Variables`."""

    def test_set_variable_requires_multidimensional(self, classic_container):
        """``set_variable`` on a classic container raises ValueError.

        Test scenario:
            Writing a variable back needs a GDAL root group; a non-MDIM
            container has none, so a guiding ValueError is raised before any
            mutation is attempted.
        """
        from pyramids.dataset import Dataset

        donor = Dataset.from_array(
            np.ones((4, 5), dtype=np.float32),
            geo_ref=GeoReference(geo=(0, 1, 0, 4, 0, -1), epsg=4326),
        )
        with pytest.raises(ValueError, match="multidimensional container"):
            classic_container.variables.set("new", donor)

    def test_rename_variable_unknown_old_name_raises(self, mdim_container):
        """``rename_variable`` raises ValueError for an unknown source name.

        Test scenario:
            Renaming a variable that does not exist names the missing variable
            and lists the available ones.
        """
        with pytest.raises(ValueError, match="not found"):
            mdim_container.variables.rename("does_not_exist", "whatever")

    def test_rename_variable_existing_target_raises(self, mdim_container):
        """``rename_variable`` raises ValueError when the target name is taken.

        Test scenario:
            Renaming onto an existing variable name would clobber it, so the
            engine refuses with a clear error.
        """
        names = mdim_container.variable_names
        if len(names) < 2:
            pytest.skip("fixture needs at least two variables")
        with pytest.raises(ValueError, match="already exists"):
            mdim_container.rename_variable(names[0], names[1])

    def test_from_array_requires_geo_ref(self):
        """``from_array`` rejects a missing ``geo_ref`` at the call site.

        Test scenario:
            ``geo_ref`` is a required keyword-only argument, so omitting it is a
            ``TypeError`` raised before the body runs -- earlier and clearer
            than the old ``ValueError`` from inside ``resolve_geotransform``.
        """
        arr = np.zeros((2, 3))
        with pytest.raises(TypeError, match="geo_ref"):
            NetCDFBase.from_array(arr)

    def test_from_array_rejects_an_empty_geo_ref(self):
        """A ``GeoReference`` carrying no transform is still a ValueError.

        Test scenario:
            Supplying the argument but leaving it empty cannot be caught by the
            signature, so ``resolve_geotransform`` raises and names both forms.
        """
        arr = np.zeros((2, 3))
        empty = GeoReference()
        with pytest.raises(ValueError, match="geo.*top_left_corner|top_left_corner"):
            NetCDFBase.from_array(arr, geo_ref=empty)

    def test_add_variable_copies_all_from_netcdf_source(self):
        """``add_variable`` with no name copies every variable from a NetCDFBase source.

        Test scenario:
            Passing another container and ``variable_name=None`` copies all of
            its data variables into the destination, alongside the destination's
            own variable.
        """
        geo = (0.0, 1.0, 0, 4.0, 0, -1.0)
        src = NetCDFBase.from_array(
            np.ones((4, 5), dtype=np.float32),
            geo_ref=GeoReference(geo=geo),
            variable_name="a",
        )
        dst = NetCDFBase.from_array(
            np.zeros((4, 5), dtype=np.float32),
            geo_ref=GeoReference(geo=geo),
            variable_name="b",
        )
        dst.variables.add(src)
        assert sorted(dst.variable_names) == [
            "a",
            "b",
        ], f"copy-all did not merge variables: {dst.variable_names}"

    def test_from_array_4d_uses_anonymous_extra_dims(self):
        """A 4-D array with no ``extra_dims`` materialises anonymous dimensions.

        Test scenario:
            With two non-spatial axes and neither ``extra_dims`` nor the legacy
            single-dim params given, the two leading axes become ``dim_0`` /
            ``dim_1`` and flatten onto the band axis (2 × 3 = 6 bands).
        """
        geo = (0.0, 1.0, 0, 4.0, 0, -1.0)
        nc = NetCDFBase.from_array(
            np.zeros((2, 3, 4, 5), dtype=np.float32),
            geo_ref=GeoReference(geo=geo),
            variable_name="v",
        )
        var = nc.get_variable("v")
        assert var._band_dim_names == (
            "dim_0",
            "dim_1",
        ), f"anonymous dim names not assigned: {var._band_dim_names}"
        assert var.band_count == 6, f"expected 6 flattened bands, got {var.band_count}"

    def test_from_array_extra_dims_none_values_fill_indices(self):
        """An ``extra_dims`` entry with ``None`` values is filled with integer indices.

        Test scenario:
            ``extra_dims=[("lev", None)]`` on a 3-D array leaves the dimension
            name explicit but fills its coordinate values with ``range(size)``,
            so the variable is created without an explicit coordinate list.
        """
        geo = (0.0, 1.0, 0, 4.0, 0, -1.0)
        nc = NetCDFBase.from_array(
            np.zeros((3, 4, 5), dtype=np.float32),
            geo_ref=GeoReference(geo=geo),
            variable_name="w",
            dims=ExtraDimensions(dims=[("lev", None)]),
        )
        assert "w" in nc.variable_names, (
            "variable not created with None-filled dim values"
        )

    def test_from_array_corner_and_cell_size(self):
        """``from_array`` builds ``geo`` from ``top_left_corner`` + ``cell_size``.

        Test scenario:
            With no explicit ``geo`` but both corner and cell size given, the
            geotransform is synthesised and a NetCDF is returned.
        """
        nc = NetCDFBase.from_array(
            np.arange(12.0).reshape(3, 4),
            geo_ref=GeoReference(top_left_corner=(0.0, 10.0), cell_size=1.0),
        )
        assert "data" in nc.variable_names, "default variable not created"


class TestSelectionEngine:
    """Crop (incl. the curvilinear path), and selection error branches."""

    def _middle_bbox(self, nc):
        """Return a ``(x0, y0, x1, y1)`` covering the middle of the curv grid."""
        xc = nc.get_variable("xc").read_array()
        yc = nc.get_variable("yc").read_array()
        x0, x1 = float(np.min(xc)), float(np.max(xc))
        y0, y1 = float(np.min(yc)), float(np.max(yc))
        return (
            x0 + 0.25 * (x1 - x0),
            y0 + 0.25 * (y1 - y0),
            x0 + 0.75 * (x1 - x0),
            y0 + 0.75 * (y1 - y0),
        )

    def test_curvilinear_crop_returns_windowed_subset(self, curvilinear_container):
        """Cropping a curvilinear variable masks + windows on its 2-D coords.

        Test scenario:
            A bbox over the middle of the grid yields a smaller variable that
            carries its windowed 2-D ``_curvilinear_coords`` (stays curvilinear),
            with the band axis preserved.
        """
        var = curvilinear_container.get_variable("Tair")
        full_shape = var.read_array().shape
        bbox = self._middle_bbox(curvilinear_container)
        fc = FeatureCollection.from_bbox(bbox, epsg=var.epsg)
        cropped = var.crop(mask=fc)
        assert cropped._curvilinear_coords is not None, "lost curvilinear coords"
        out = cropped.read_array()
        assert out.shape[0] == full_shape[0], "band axis must be preserved"
        assert out.shape[-1] < full_shape[-1], "crop did not shrink the column window"

    def test_curvilinear_crop_no_overlap_raises(self, curvilinear_container):
        """A bbox disjoint from the grid raises ValueError.

        Test scenario:
            A polygon placed far outside the coordinate extent contains no cell
            centre, so the curvilinear path raises a guiding ValueError.
        """
        var = curvilinear_container.get_variable("Tair")
        xc = curvilinear_container.get_variable("xc").read_array()
        yc = curvilinear_container.get_variable("yc").read_array()
        far_x, far_y = float(np.max(xc)) + 100.0, float(np.max(yc)) + 100.0
        fc = FeatureCollection.from_bbox(
            (far_x, far_y, far_x + 10.0, far_y + 10.0), epsg=var.epsg
        )
        with pytest.raises(ValueError, match="does not overlap the curvilinear grid"):
            var.crop(mask=fc)

    def test_crop_chunks_on_root_container_raises(self, curvilinear_container):
        """``crop(chunks=…)`` on a root container is rejected.

        Test scenario:
            ``chunks`` is a per-variable, curvilinear-only knob; a root container
            fans out over its variables and cannot honour it, so it raises.
        """
        bbox = self._middle_bbox(curvilinear_container)
        with pytest.raises(ValueError, match="not supported on a root container"):
            curvilinear_container.crop(bbox=bbox, chunks="auto")

    def test_crop_chunks_on_rectilinear_raises(self, mdim_container):
        """``crop(chunks=…)`` on a rectilinear variable is rejected.

        Test scenario:
            The affine (rectilinear) crop path is eager; passing ``chunks`` there
            is a usage error and raises a guiding ValueError.
        """
        var = mdim_container.get_variable(mdim_container.variable_names[0])
        bbox = (0.5, 0.5, 2.0, 2.0)
        fc = FeatureCollection.from_bbox(bbox, epsg=var.epsg or 4326)
        with pytest.raises(ValueError, match="only supported for curvilinear"):
            var.crop(mask=fc, chunks="auto")

    def test_crop_requires_mask_or_bbox(self, mdim_container):
        """``crop`` with neither ``mask`` nor ``bbox`` raises TypeError.

        Test scenario:
            Exactly one selector is required; supplying none is a usage error.
        """
        with pytest.raises(TypeError, match="requires a `mask`"):
            mdim_container.crop()

    def test_crop_mask_and_bbox_mutually_exclusive(self, mdim_container):
        """``crop`` rejects both ``mask`` and ``bbox`` together.

        Test scenario:
            Supplying both selectors is ambiguous and raises ValueError.
        """
        bbox = (0.5, 0.5, 2.0, 2.0)
        fc = FeatureCollection.from_bbox(bbox, epsg=mdim_container.epsg or 4326)
        with pytest.raises(ValueError, match="either .* or .* not both"):
            mdim_container.crop(mask=fc, bbox=bbox)

    def test_subset_unknown_variable_raises(self, mdim_container):
        """``subset`` of an absent variable raises ValueError listing the names.

        Test scenario:
            The requested variable is not in the store, so subset names the
            available variables instead of failing opaquely.
        """
        with pytest.raises(ValueError, match="not a variable in this store"):
            mdim_container.selection.subset("no_such_variable")

    def test_subset_rejects_variable_below_two_dims(self, mdim_container):
        """``subset`` of a 1-D variable raises ValueError naming the dim count.

        Test scenario:
            The ``x`` coordinate array has a single dimension; subset needs at
            least ``(y, x)``, so it rejects it with a message stating how many
            dimensions the variable actually has. (Coordinate arrays are openable
            via the multidimensional API even though they are not data variables.)
        """
        with pytest.raises(ValueError, match=r"dimension\(s\); subset\(\) needs"):
            mdim_container.selection.subset("x")

    def test_subset_requires_multidimensional(self, classic_container):
        """``subset`` on a classic container raises ValueError.

        Test scenario:
            Windowed reads need a multidimensional store; a classic container
            has no root group and is rejected.
        """
        with pytest.raises(ValueError, match="requires a multidimensional store"):
            classic_container.selection.subset("anything")

    def test_reduce_unknown_how_raises(self, mdim_container):
        """``reduce`` with an unknown reducer name raises ValueError.

        Test scenario:
            ``how`` must be one of the registered reducers; an unknown value is
            rejected with the list of valid options.
        """
        with pytest.raises(ValueError, match="how must be one of"):
            mdim_container.reduce("time", how="mode")


class TestVariableIOAccessorLazyRouting:
    """``var.io.read_array(chunks=…)`` must reach the variable-aware reader (#1697).

    A ``Variable`` is an MDArray-derived view with no file on disk (its backing
    raster's ``GetDescription()`` / ``_file_name`` is ``''``). The base ``_IO``
    lazy arm keys its per-chunk reopen on that empty path, so each chunk would
    call ``gdal.Open('')`` and die at ``.compute()``. ``NetCDFBase.read_array``
    routes a variable through the MDArray reader instead, so the two spellings
    used to disagree. These tests pin that ``nc.io`` now delegates the lazy,
    path-less case to that same reader — provable without the ``pyramids-lazy``
    backend, since they spy at the reader boundary rather than compute a graph.
    """

    def test_variable_io_is_the_netcdf_io_engine(self, mdim_container):
        """A variable's ``io`` accessor is the NetCDFBase IO engine, a plain ``_IO`` subclass.

        Test scenario:
            ``get_variable`` yields a ``Variable`` whose ``io`` is a
            ``_NetCDFIO`` (so the lazy override below is reachable), and that
            class still is-a ``_IO`` so every inherited read keeps working.
        """
        var = mdim_container.get_variable("values")
        assert isinstance(var.io, _NetCDFIO), (
            "variable io must be the NetCDFBase IO engine"
        )
        assert isinstance(var.io, _IO), "the NetCDFBase IO engine must still be an _IO"

    def test_lazy_accessor_routes_through_the_variable_reader(self, mdim_container):
        """``var.io.read_array(chunks=…)`` delegates to ``_read_array_lazy_processed``.

        Test scenario:
            With the variable-aware lazy reader spied (so no backend is needed),
            the accessor's chunked read lands on it exactly once and returns its
            result — before the fix the accessor took the raster ``_IO`` arm and
            never reached this reader.
        """
        var = mdim_container.get_variable("values")
        sentinel = object()
        with mock.patch.object(
            NetCDFBase, "_read_array_lazy_processed", return_value=sentinel
        ) as spy:
            result = var.io.read_array(chunks="auto")
        spy.assert_called_once()
        assert result is sentinel, (
            "the accessor must return the variable reader's result"
        )

    def test_lazy_accessor_and_override_issue_the_same_underlying_read(
        self, mdim_container
    ):
        """``var.io.read_array(chunks=…)`` and ``var.read_array(chunks=…)`` are one read.

        Test scenario:
            Both spellings, with the lazy reader spied, call it with identical
            arguments — the equivalence the deprecation shim's advice assumes.
        """
        var = mdim_container.get_variable("values")
        with mock.patch.object(
            NetCDFBase, "_read_array_lazy_processed", return_value=object()
        ) as spy:
            var.read_array(chunks="auto")
            via_override = spy.call_args
            spy.reset_mock()
            var.io.read_array(chunks="auto")
            via_accessor = spy.call_args
        assert via_accessor == via_override, (
            "the accessor must issue the same lazy read as NetCDFBase.read_array"
        )

    def test_eager_accessor_stays_on_the_io_raster_path(self, mdim_container):
        """Eager ``var.io.read_array()`` is unchanged — it never routes to the lazy reader.

        Test scenario:
            With no ``chunks`` the accessor keeps the proven eager ``_IO`` path
            (the lazy reader is not touched) and returns the fixture's native
            ``(3, 13, 14)`` shape, as it did before the fix.
        """
        var = mdim_container.get_variable("values")
        with mock.patch.object(NetCDFBase, "_read_array_lazy_processed") as spy:
            eager = np.asarray(var.io.read_array())
        spy.assert_not_called()
        assert eager.shape == (3, 13, 14), "eager accessor read shape must be unchanged"

    def test_lazy_accessor_on_a_file_backed_view_stays_on_the_io_raster_path(
        self, mdim_container, monkeypatch
    ):
        """A lazy read whose owner has a file path is NOT routed to the variable reader.

        Test scenario:
            The route is gated on an empty `_file_name` (a path-less variable view).
            With a non-empty path the guard's false branch keeps the base `_IO` arm, so
            the variable-aware lazy reader is never reached. Pins the discriminator
            against a future regression that would route every lazy read to the override.

            Updated for issue #2003. The arm now refuses a source it cannot prove
            reopenable before it reaches the absent lazy backend, so the error a
            dask-less environment sees for this fixture changed from
            `OptionalPackageDoesNotExist` to the reopen `ValueError` -- this fixture
            monkeypatches a FAKE path onto an in-memory container, which is exactly the
            cosmetic label that issue is about. What the test pins is unchanged: the base
            `_IO` arm is taken and the override is not, whichever of the two it raises.
        """
        var = mdim_container.get_variable("values")
        monkeypatch.setattr(var, "_file_name", "fake.nc")
        with mock.patch.object(NetCDFBase, "_read_array_lazy_processed") as spy:
            with pytest.raises((OptionalPackageDoesNotExist, ValueError)):
                var.io.read_array(chunks="auto")
        spy.assert_not_called()


class TestClassicModeReopen:
    """A netCDF opened in classic mode can be reopened by name, whatever its axes say."""

    @pytest.mark.parametrize(
        "name",
        [
            "coards__4v__1d3-3d1__y-desc.nc",
            "none__4v__1d1-2d2-3d1__curv.nc",
            "ugrid__1v__3d1.nc",
            "ugrid__6v__1d5-2d1.nc",
        ],
    )
    def test_a_thread_safe_read_matches_the_plain_one(self, name):
        """The reopen check compares files, not the geotransform derived from `lon`/`lat`.

        Test scenario:
            `NetCDFBase.geotransform` comes from the coordinate arrays, so for these files
            it differs from the one GDAL reports for the same handle (x origin 198.75
            against -161.25 in the first). Comparing the reopened file with it refused a
            read of a file that had not changed.
        """
        path = Path("tests/data/netcdf") / name
        nc = NetCDFBase.read_file(str(path), open_as_multi_dimensional=False)
        np.testing.assert_array_equal(
            nc.io.read_array(thread_safe=True), nc.io.read_array()
        )

    @pytest.mark.parametrize(
        "name",
        ["coards__4v__1d3-3d1__y-desc.nc", "none__4v__1d1-2d2-3d1__curv.nc"],
    )
    def test_an_overview_keeps_the_parent_georeferencing(self, name, tmp_path):
        """An overview is placed where its parent is, not where GDAL alone would put it.

        Test scenario:
            A level described by file name takes GDAL's geotransform. For these files that
            is not the parent's, so the level has to be copied out and stamped instead.
        """
        path = tmp_path / name
        shutil.copy(Path("tests/data/netcdf") / name, path)
        nc = NetCDFBase.read_file(str(path), open_as_multi_dimensional=False)
        nc.io.create_overviews(overview_levels=[2])
        overview = nc.io.get_overview_dataset(0)
        corner = (overview.geotransform[0], overview.geotransform[3])
        assert corner == (nc.geotransform[0], nc.geotransform[3])
        extent = overview.bounds.total_bounds
        assert extent == pytest.approx(nc.bounds.total_bounds)
