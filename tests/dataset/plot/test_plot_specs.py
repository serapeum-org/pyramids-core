"""Tests for `pyramids.plot`, the lazy re-export of cleopatra plot specs."""

import builtins
import importlib
from unittest.mock import patch

import pytest

import pyramids.plot as plot_specs
from pyramids.base._errors import OptionalPackageDoesNotExist

# Declared explicitly: these tests need no extra, and `core` is NOT auto-applied -- the
# bare-wheel job selects it POSITIVELY, so an unmarked module runs in the main matrix and
# nowhere else. Until #1803 these were gated by the parent directory's name instead.
pytestmark = pytest.mark.core
# No module-scope cleopatra import: most tests here exercise the lazy re-export
# without cleopatra (and so run in the extras-free core job); only the
# resolve-to-cleopatra test needs it, gated with its own `plot` marker.


class TestPlotSpecReExports:
    """`pyramids.plot` lazily re-exports cleopatra's plot spec classes."""

    def test_all_and_dir_list_the_specs(self):
        """`__all__` advertises the specs; `dir()` adds them to the module's real members (#2021)."""
        expected = [
            "Basemap",
            "CellValues",
            "Classify",
            "ColorBar",
            "ColorScaling",
            "Contour",
            "DataStyle",
            "Feature",
            "FrameLabel",
            "PanelLabels",
            "PointOverlay",
        ]
        assert plot_specs.__all__ == expected
        listing = set(dir(plot_specs))
        assert set(expected) <= listing, (
            "dir() must advertise every lazily re-exported spec"
        )
        assert {"require_optional", "extra_hint", "__getattr__"} <= listing, (
            "dir() must also keep the module's real members, like pyramids.io / pyramids.netcdf"
        )

    @pytest.mark.plot
    @pytest.mark.parametrize(
        "name, module_name, attribute",
        [
            ("ColorBar", "cleopatra.styling.colorbar", "ColorBar"),
            ("FrameLabel", "cleopatra.glyphs.gridded.array_glyph", "FrameLabel"),
            ("PointOverlay", "cleopatra.glyphs.gridded.array_glyph", "PointOverlay"),
            ("PanelLabels", "cleopatra.glyphs.gridded.array_glyph", "PanelLabels"),
            ("Basemap", "cleopatra.basemap.geo", "Basemap"),
            ("Feature", "cleopatra.basemap.geo", "Feature"),
            ("ColorScaling", "cleopatra.styling.scaling", "ColorScaling"),
            ("Contour", "cleopatra.styling.params", "Contour"),
            ("CellValues", "cleopatra.styling.params", "CellValues"),
            ("DataStyle", "cleopatra.styling.params", "DataStyle"),
            ("Classify", "cleopatra.styling.params", "Classify"),
        ],
    )
    def test_spec_resolves_to_cleopatra_class(self, name, module_name, attribute):
        """Each name resolves to the identical cleopatra class object."""
        module = importlib.import_module(module_name)
        assert getattr(plot_specs, name) is getattr(module, attribute)

    def test_unknown_attribute_raises_attribute_error(self):
        """An unknown attribute raises AttributeError, not the install hint."""
        with pytest.raises(AttributeError, match="Nonexistent"):
            plot_specs.Nonexistent

    @pytest.mark.core_only  # simulates the missing package, so it must run extras-free
    def test_missing_cleopatra_raises_the_viz_install_hint(self):
        """Accessing a spec without cleopatra raises the [viz] install hint."""
        real_import = builtins.__import__

        def _no_cleopatra(name, *args, **kwargs):
            if name.startswith("cleopatra"):
                raise ImportError("simulated missing cleopatra")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_no_cleopatra):
            with pytest.raises(OptionalPackageDoesNotExist, match="viz"):
                plot_specs.ColorBar

    def test_too_old_cleopatra_raises_upgrade_hint(self):
        """An importable-but-old cleopatra lacking a spec raises the upgrade hint."""

        class _OldCleopatraModule:
            """Stands in for a cleopatra too old to carry the spec."""

        with patch(
            "pyramids.plot.require_optional", return_value=_OldCleopatraModule()
        ):
            with pytest.raises(OptionalPackageDoesNotExist, match="0.30"):
                plot_specs.ColorBar
