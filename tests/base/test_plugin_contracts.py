"""The nine plugin seams each carry a PluginContract descriptor, and none drifts (#2017).

The descriptors in `base/_driver_discovery.PLUGIN_CONTRACTS` record every seam's contract as data, so
the policies that differ between drivers and backends live in one place. This guard pins that the
descriptor set is complete, that no descriptor's published group string drifts from the live seam
constant, and that every seam is documented in `extending-pyramids.md` -- so a tenth seam cannot be
added without a descriptor or left out of the catalogue. (The conformance-kit and `plugins list`
dimensions are closed and guarded in the hook-refactor commit.)
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import pytest

from pyramids.base._driver_discovery import PLUGIN_CONTRACTS
from pyramids.cli_plugins import add_plugins_commands

# descriptor key -> (module, attribute that holds the live published group string)
_LIVE_GROUP = {
    "raster_drivers": ("pyramids.dataset._drivers", "ENTRY_POINT_GROUP"),
    "vector_drivers": ("pyramids.feature._drivers", "ENTRY_POINT_GROUP"),
    "sampling_drivers": ("pyramids.feature._sampling_drivers", "ENTRY_POINT_GROUP"),
    "mesh_drivers": ("pyramids.netcdf.ugrid._drivers", "ENTRY_POINT_GROUP"),
    "compute_backend": ("pyramids.base._compute_backend", "ENTRY_POINT_GROUP"),
    "plot_backends": ("pyramids.base._plot_backends", "ENTRY_POINT_GROUP"),
    "gpu_backend": ("pyramids.base._gpu_backend", "GPU_BACKEND_GROUP"),
    "gdal_plugin_path": ("pyramids.base._gdal_plugins", "ENTRY_POINT_GROUP"),
    "cli_commands": ("pyramids.cli_plugins", "PLUGIN_GROUP"),
}
_DOCS = Path(__file__).resolve().parents[2] / "docs" / "extending-pyramids.md"

# The kinds that promise an authorable contract and so must ship a conformance kit. Backends
# (compute/gpu) validate their duck-typed ops at the call site; a module path and a CLI command
# have no protocol to conform to -- those are exempt, recorded here so the exemption is explicit.
_KIT_REQUIRED = [
    key for key, c in PLUGIN_CONTRACTS.items() if c.kind in {"driver", "renderer"}
]


def _import_dotted(path: str):
    module, _, attr = path.rpartition(".")
    return getattr(importlib.import_module(module), attr)


class TestPluginContracts:
    """Descriptor set complete, group strings undrifted, every seam documented."""

    def test_every_known_seam_has_a_descriptor(self):
        assert set(PLUGIN_CONTRACTS) == set(_LIVE_GROUP), (
            "a plugin seam is missing (or has a stray) PluginContract descriptor"
        )

    @pytest.mark.parametrize("key", list(_LIVE_GROUP))
    def test_descriptor_group_matches_the_live_constant(self, key):
        module, attr = _LIVE_GROUP[key]
        live = getattr(importlib.import_module(module), attr)
        assert PLUGIN_CONTRACTS[key].group == live, (
            f"{key}: descriptor group {PLUGIN_CONTRACTS[key].group!r} drifted from live {live!r}"
        )

    def test_gdal_plugin_path_stays_out_of_registry_discovery(self):
        """`gdal_plugin_path` resolves at import time before GDAL registers drivers (recorded data)."""
        assert PLUGIN_CONTRACTS["gdal_plugin_path"].registry_discovery is False
        assert all(
            c.registry_discovery
            for k, c in PLUGIN_CONTRACTS.items()
            if k != "gdal_plugin_path"
        )

    def test_every_seam_is_documented(self):
        text = _DOCS.read_text(encoding="utf-8")
        missing = sorted(
            c.group for c in PLUGIN_CONTRACTS.values() if c.group not in text
        )
        assert not missing, f"seams absent from extending-pyramids.md: {missing}"

    @pytest.mark.parametrize("key", _KIT_REQUIRED)
    def test_driver_and_renderer_seams_ship_an_importable_kit(self, key):
        contract = PLUGIN_CONTRACTS[key]
        assert contract.conformance_kit, (
            f"{key}: a {contract.kind} seam must declare a conformance kit"
        )
        kit = _import_dotted(contract.conformance_kit)
        assert callable(kit), (
            f"{key}: conformance kit {contract.conformance_kit} is not callable"
        )

    def test_every_declared_kit_is_importable(self):
        for key, contract in PLUGIN_CONTRACTS.items():
            if contract.conformance_kit:
                assert callable(_import_dotted(contract.conformance_kit)), (
                    f"{key}: kit not importable"
                )

    def test_plugins_seams_command_lists_every_seam(self, capsys):
        parser = argparse.ArgumentParser()
        add_plugins_commands(parser.add_subparsers(dest="command"))
        namespace = parser.parse_args(["plugins", "seams"])
        assert namespace.func(namespace) == 0
        out = capsys.readouterr().out
        missing = sorted(
            c.group for c in PLUGIN_CONTRACTS.values() if c.group not in out
        )
        assert not missing, f"`plugins seams` does not list: {missing}"
