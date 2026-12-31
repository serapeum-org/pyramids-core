"""The composers behind the optional-dependency install hints.

Every guard for an optional dependency raised the same two-line install block
with only the extra's name changing, and each had written it out. `extra_hint`
composes that block for one of core's own extras.

The lazy backend is not an extra -- it is the separate `pyramids-lazy`
distribution -- so its guards use `lazy_backend_hint`, which names the package.
"""

from __future__ import annotations

import builtins
import sys
from types import ModuleType

import pytest

from pyramids.base import _optional_deps
from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.base._optional_deps import (
    extra_hint,
    import_xarray,
    lazy_backend_hint,
)

pytestmark = pytest.mark.core


class TestExtraHint:
    """The lead is the caller's; the install commands are not."""

    def test_the_lead_sentence_is_preserved_verbatim(self):
        """The lead says which operation needed the dependency."""
        lead = "Zarr IO requires the optional 'zarr' dependency."

        assert extra_hint(lead, "lazy").startswith(lead)

    @pytest.mark.parametrize("extra", ["lazy", "stac", "parquet", "viz"])
    def test_both_commands_name_the_extra(self, extra: str):
        """PyPI and conda-forge instructions both track the extra."""
        hint = extra_hint("Needs something.", extra)

        assert f"pyramids-core[{extra}]" in hint
        assert f"conda-forge pyramids-{extra}" in hint

    def test_the_header_line_is_stable(self):
        """Call sites and their tests match on this wording."""
        assert extra_hint("X.", "lazy").splitlines()[0] == "X. Install with one of:"


class TestLazyBackendHint:
    """The hint core's own lazy guards raise: it names a package, not an extra."""

    def test_the_whole_message_is_pinned(self):
        """The full rendered string, since this is what users read on a missing backend.

        Test scenario:
            A lead sentence produces the lead, the header, and exactly one PyPI
            command naming the plugin distribution.
        """
        hint = lazy_backend_hint("Lazy reads need the compute backend.")

        assert hint == (
            "Lazy reads need the compute backend. Install it with:\n"
            "  - PyPI:        pip install pyramids-lazy"
        ), f"rendered hint changed: {hint!r}"

    def test_the_lead_sentence_is_preserved_verbatim(self):
        """The caller's lead opens the message untouched.

        Test scenario:
            The lead says which operation needed the backend, so it must not be
            reworded or truncated.
        """
        lead = "open_mfdataset requires the optional 'dask' dependency."
        hint = lazy_backend_hint(lead)

        assert hint.startswith(lead), f"lead not preserved: {hint!r}"

    def test_it_never_names_a_core_extra(self):
        """No core extra can install the backend, so none may be suggested.

        Test scenario:
            `[lazy]` was removed and the backend is a plugin, so a hint naming
            `pyramids-core[...]` would send the user somewhere that cannot help.
        """
        hint = lazy_backend_hint("X needs the backend.")

        assert "pyramids-core[" not in hint, f"hint names a core extra: {hint!r}"

    def test_it_offers_no_conda_line(self):
        """Deliberately PyPI-only, unlike `extra_hint`'s two-line block.

        Test scenario:
            conda-forge's `pyramids-lazy` output is core's old lazy extra -- the
            raw dask/zarr libraries with no backend in them -- so naming it would
            not resolve the error. The omission is the point, so it is pinned.
        """
        hint = lazy_backend_hint("X needs the backend.")

        assert "conda" not in hint, f"unexpected conda remediation: {hint!r}"
        assert len(hint.splitlines()) == 2, (
            f"expected a lead line and one command line, got {hint.splitlines()!r}"
        )

    @pytest.mark.parametrize(
        "lead",
        ["", "Trailing space. ", "Braces {not} a placeholder.", "Unicode — dash."],
        ids=["empty", "trailing-space", "braces", "unicode"],
    )
    def test_the_command_survives_any_lead(self, lead: str):
        """The install command is appended whatever the lead looks like.

        Args:
            lead: Lead sentence variant, including empty and format-special text.

        Test scenario:
            The lead is interpolated as a value, so braces must not be treated as
            a format placeholder, and an empty lead must still yield the command.
        """
        hint = lazy_backend_hint(lead)

        assert "pip install pyramids-lazy" in hint, f"command missing for {lead!r}"
        assert hint.startswith(lead), f"lead {lead!r} not preserved in {hint!r}"

    def test_it_is_pure(self):
        """Repeated calls return the same string and keep no state.

        Test scenario:
            The composer is used at module scope by several guards, so it must be
            a pure function of its argument.
        """
        first = lazy_backend_hint("X needs the backend.")
        second = lazy_backend_hint("X needs the backend.")

        assert first == second, f"not deterministic: {first!r} vs {second!r}"


@pytest.mark.core_only  # exercises import_xarray itself; must run where xarray is absent
class TestImportXarray:
    """The two xarray guards share one importer.

    Both call sites need the live module back -- one to build a `Dataset`, the
    other to type-check the argument it was handed -- so this importer returns
    it rather than only asserting the import worked.
    """

    # Needs the live module back, which a bare core install lacks. The interop
    # mark is what `tests/conftest.py` turns into a skip when xarray is absent,
    # so the pure-wheel core job (no extras) selects it under `-m core` but
    # skips rather than fails. The sibling `test_a_missing_xarray_raises...`
    # stays unmarked: it monkeypatches the import away and must run everywhere.
    @pytest.mark.interop
    def test_it_returns_the_module_itself(self):
        """A guard that returned None would force a second import.

        Test scenario:
            With xarray installed, the call yields the module, and the module
            is usable: constructing a `DataArray` from it works.
        """
        xr = import_xarray("unused: xarray is installed in this environment")

        assert xr.__name__ == "xarray"
        assert xr.DataArray([1, 2, 3]).shape == (3,)

    @pytest.mark.interop
    def test_calling_it_twice_returns_the_same_module(self):
        """Guards run per call; re-importing must not build a new module.

        Test scenario:
            Python caches modules in `sys.modules`, so two guarded imports have
            to yield the identical object -- otherwise an `isinstance` check
            against a type from one would fail for a value made by the other.
        """
        first = import_xarray("unused")
        second = import_xarray("unused")

        assert first is second

    def test_a_missing_xarray_raises_the_hint_it_was_given(self, monkeypatch):
        """The message is the caller's, so the guard must not rewrite it.

        Args:
            monkeypatch: Fixture used to make the import fail.

        Test scenario:
            `builtins.__import__` is patched to reject xarray, simulating an
            environment without the package. The raised error must carry the
            caller's own install hint verbatim -- that hint names the operation
            that needed xarray, which a generic message would lose.
        """
        hint = "to_xarray() needs xarray. Install with: pip install xarray"
        real_import = builtins.__import__

        def refuse(name, *args, **kwargs):
            if name == "xarray":
                raise ImportError("No module named 'xarray'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", refuse)

        with pytest.raises(OptionalPackageDoesNotExist) as exc_info:
            import_xarray(hint)

        assert hint in str(exc_info.value), f"hint not carried: {exc_info.value}"


@pytest.mark.core_only  # reaches the gates on purpose, with stand-ins for the packages
class TestImportHelpersReturnTheModule:
    """Each `import_<package>` helper hands back the module, so no caller imports it a second time."""

    _HELPERS = [
        ("import_zarr", "zarr", ()),
        ("import_cleopatra", "cleopatra", ()),
        ("import_dask_geopandas", "dask_geopandas", ()),
        ("import_pyarrow", "pyarrow", ()),
        ("import_pystac_client", "pystac_client", ()),
        ("import_basemap", "cleopatra.basemap.tiles", ()),
        (
            "import_cleopatra_module",
            "cleopatra.styling.colors",
            ("cleopatra.styling.colors",),
        ),
    ]

    @pytest.mark.parametrize("helper, module_name, arguments", _HELPERS)
    def test_it_returns_the_module_it_names(
        self, monkeypatch, helper, module_name, arguments
    ):
        """The result is the named module itself, not its top-level package.

        Args:
            monkeypatch: Puts stand-ins for the package and the module in `sys.modules`.
            helper: Name of the helper.
            module_name: The module it should return.
            arguments: What it takes before the message.

        Test scenario:
            A caller reads its classes from the result, so `None` or the top-level package
            would fail there and not here.
        """
        monkeypatch.setitem(sys.modules, module_name.split(".")[0], ModuleType("top"))
        module = ModuleType(module_name)
        monkeypatch.setitem(sys.modules, module_name, module)

        assert getattr(_optional_deps, helper)(*arguments, "unused") is module

    @pytest.mark.parametrize("helper, module_name, arguments", _HELPERS)
    def test_a_missing_package_raises_the_message(
        self, monkeypatch, helper, module_name, arguments
    ):
        """The install hint of the caller is raised verbatim.

        Args:
            monkeypatch: Makes the package fail to import.
            helper: Name of the helper.
            module_name: The module it asks for.
            arguments: What it takes before the message.
        """
        monkeypatch.delitem(sys.modules, module_name, raising=False)
        monkeypatch.setitem(sys.modules, module_name.split(".")[0], None)

        with pytest.raises(OptionalPackageDoesNotExist, match="^the hint$"):
            getattr(_optional_deps, helper)(*arguments, "the hint")

    @pytest.mark.parametrize("is_loadable", [True, False])
    def test_stac_asset_comes_with_its_blocking_module(self, monkeypatch, is_loadable):
        """`stac_asset` does not load `stac_asset.blocking`, which holds the downloaders.

        Args:
            monkeypatch: Puts stand-ins for both modules in `sys.modules`.
            is_loadable: Whether the second one can be imported.

        Test scenario:
            The helper asks for both, so a caller does not have to ask a second time.
        """
        package = ModuleType("stac_asset")
        blocking = ModuleType("stac_asset.blocking") if is_loadable else None
        monkeypatch.setitem(sys.modules, "stac_asset", package)
        monkeypatch.setitem(sys.modules, "stac_asset.blocking", blocking)

        if is_loadable:
            assert _optional_deps.import_stac_asset("unused") is package
        else:
            with pytest.raises(OptionalPackageDoesNotExist, match="^the hint$"):
                _optional_deps.import_stac_asset("the hint")

    def test_a_cleopatra_module_has_the_hint_of_the_guard(self, monkeypatch):
        """`import_cleopatra_module` replaced `require_cleopatra` in most callers.

        Test scenario:
            Without a message of their own, both name the `[viz]` extra in the same words.
        """
        monkeypatch.setitem(sys.modules, "cleopatra", None)
        with pytest.raises(OptionalPackageDoesNotExist) as guard:
            _optional_deps.require_cleopatra()
        with pytest.raises(OptionalPackageDoesNotExist) as module:
            _optional_deps.import_cleopatra_module("cleopatra.styling.colors")

        assert "pyramids-core[viz]" in str(module.value)
        assert str(module.value) == str(guard.value)
