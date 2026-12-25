"""Unit tests for :mod:`pyramids.processing.registry`."""

import pytest

import pyramids.processing.registry as reg
from pyramids._cli_config import _iter_subparsers
from pyramids.cli import _build_parser
from pyramids.processing.schema import (
    INPUT_TYPES,
    OUTPUT_TYPES,
    Parameter,
    ToolMetadata,
    validate_parameters,
)

EXPECTED_ALLOWLIST = {
    "slope",
    "aspect",
    "hillshade",
    "to_crs",
    "resample",
    "fill",
    "sieve",
    "focal_mean",
    "focal_std",
    "interpolate_to_raster",
    "to_h3",
    "voronoi",
    "quadtree",
    "with_centroid",
    "with_coordinates",
}


class TestRegistry:
    """Tests for the tool registry surface (register/resolve/tool_names/catalog)."""

    def test_allowlist_names(self):
        """The curated v1 allowlist is exactly the expected set of tools.

        Test scenario:
            tool_names() returns the registered ops (the ~15 v1 allowlist).
        """
        assert set(reg.tool_names()) == EXPECTED_ALLOWLIST, reg.tool_names()

    def test_resolve_returns_spec(self):
        """resolve returns the ToolMetadata for a known tool.

        Test scenario:
            resolve('slope') is a Dataset->Array ToolMetadata named 'slope'.
        """
        spec = reg.resolve("slope")
        assert isinstance(spec, ToolMetadata), spec
        assert spec.name == "slope", spec

    def test_resolve_unknown_raises_and_lists_tools(self):
        """resolve raises for an unknown tool and lists the registered names.

        Test scenario:
            resolve('nope') raises ValueError whose message includes a known tool.
        """
        with pytest.raises(ValueError, match="unknown tool") as exc:
            reg.resolve("nope")
        assert "slope" in str(exc.value), f"error should list tools: {exc.value}"

    def test_registry_view_is_readonly(self):
        """catalog() returns a read-only mapping.

        Test scenario:
            Assigning into the returned mapping raises TypeError.
        """
        view = reg.catalog()
        with pytest.raises(TypeError):
            view["x"] = None  # type: ignore[index]

    def test_catalog_is_live_view(self):
        """catalog() is a live view — a later register() shows up in it.

        Test scenario:
            A tool registered after catalog() was called appears in the earlier
            view (it proxies the registry, not a snapshot).
        """
        view = reg.catalog()
        reg.register(ToolMetadata("__live__", "Dataset", "Dataset"))
        try:
            assert "__live__" in view, "catalog() should reflect later registrations"
        finally:
            reg._REGISTRY.pop("__live__", None)

    @pytest.mark.parametrize(
        "name, input_type, output_type",
        [
            ("slope", "Dataset", "Array"),
            ("interpolate_to_raster", "FeatureCollection", "Dataset"),
            ("to_h3", "FeatureCollection", "FeatureCollection"),
        ],
    )
    def test_input_and_output_type_metadata(self, name, input_type, output_type):
        """Each tool declares the right input and output types.

        Args:
            name: Tool name.
            input_type: Expected input type.
            output_type: Expected output type.

        Test scenario:
            The cross-input op (interpolate_to_raster) is FeatureCollection->Dataset.
        """
        spec = reg.resolve(name)
        assert (spec.input_type, spec.output_type) == (input_type, output_type), spec

    def test_all_specs_have_valid_types(self):
        """Every registered spec has valid input_type/output_type.

        Test scenario:
            Iterating the registry, each spec's input_type is in INPUT_TYPES and output_type in OUTPUT_TYPES.
        """
        for name, spec in reg.catalog().items():
            assert spec.input_type in INPUT_TYPES, f"{name} bad input {spec.input_type}"
            assert spec.output_type in OUTPUT_TYPES, (
                f"{name} bad output_type {spec.output_type}"
            )

    def test_register_and_resolve_roundtrip(self):
        """register adds a tool that resolve can then return.

        Test scenario:
            A throwaway tool registers and resolves; cleaned up afterwards so the
            global registry is left as found.
        """
        temp = ToolMetadata(
            "__tmp_tool__", "Dataset", "Dataset", (Parameter("x", "Integer"),)
        )
        reg.register(temp)
        try:
            assert reg.resolve("__tmp_tool__") is temp, "registered tool should resolve"
        finally:
            reg._REGISTRY.pop("__tmp_tool__", None)
        assert "__tmp_tool__" not in reg.tool_names(), (
            "cleanup should remove the temp tool"
        )

    def test_interpolate_required_column(self):
        """interpolate_to_raster declares a required 'column' Field parameter.

        Test scenario:
            The 'column' param exists, is a Field, and is not optional.
        """
        column = reg.resolve("interpolate_to_raster").param("column")
        assert column is not None, "column param should exist"
        assert column.parameter_type == "Field", column
        assert not column.optional, column

    @pytest.mark.parametrize("value", [5, 0, -1])
    def test_sieve_rejects_undefined_connectedness(self, value):
        """The sieve schema admits only the connectedness values GDAL defines."""
        parameters = {"threshold": 10, "connectedness": value}
        with pytest.raises(ValueError, match="connectedness"):
            validate_parameters(reg.resolve("sieve"), parameters)


#: The CLI verb that exposes each registry tool.
CLI_VERBS = {
    "slope": ("raster", "slope"),
    "aspect": ("raster", "aspect"),
    "hillshade": ("raster", "hillshade"),
    "to_crs": ("raster", "reproject"),
    "resample": ("raster", "resample"),
    "fill": ("raster", "fill-domain"),
    "sieve": ("raster", "sieve"),
    "focal_mean": ("raster", "focal-mean"),
    "focal_std": ("raster", "focal-std"),
    "interpolate_to_raster": ("vector", "tess", "interpolate-to-raster"),
    "to_h3": ("vector", "tess", "to-h3"),
    "voronoi": ("vector", "tess", "voronoi"),
    "quadtree": ("vector", "tess", "quadtree"),
    "with_centroid": ("vector", "advanced", "with-centroid"),
    "with_coordinates": ("vector", "advanced", "with-coordinates"),
}

#: CLI arguments that say where data comes from or goes, not how the op behaves.
IO_ARGUMENTS = {"help", "input", "src", "output", "dst", "layer", "driver", "overwrite"}

#: Parameters the CLI spells differently: the flag names the engine's `method`.
CLI_NAMES = {("to_crs", "method"): "resampling", ("resample", "method"): "resampling"}

#: Parameters deliberately declared by the registry alone.
REGISTRY_ONLY = {
    # Deprecated alias kept so an old pipeline file still loads (#1753); the CLI has
    # no saved files to keep loading.
    ("to_crs", "to_epsg"),
    # `raster reproject` lets GDAL choose the output resolution and has no flag for it.
    ("to_crs", "cell_size"),
}

#: CLI options with no registry parameter type to hold them (a bbox, a mask layer).
CLI_ONLY = {
    ("interpolate_to_raster", "bounds"),
    ("voronoi", "clip"),
    ("quadtree", "clip"),
}

#: Choices the CLI leaves to the engine, which matches them case-insensitively or
#: raises its own error, so argparse declares none.
ENGINE_CHECKED_CHOICES = {
    ("to_crs", "method"),
    ("resample", "method"),
    ("interpolate_to_raster", "method"),
    ("quadtree", "agg"),
}

ARGPARSE_TYPES = {"Integer": int, "Float": float}


class TestRegistryMatchesCli:
    """The registry and the CLI declare one schema per op (issue #1968)."""

    @pytest.fixture(scope="class")
    @classmethod
    def parsers(cls):
        """Every CLI verb's parser, keyed by its command path."""
        return dict(_iter_subparsers(_build_parser()))

    @pytest.mark.parametrize("tool", reg._BUILTINS, ids=lambda tool: tool.name)
    def test_parameters_match_cli_verb(self, parsers, tool):
        """A tool's parameters match its CLI verb's arguments.

        Test scenario:
            Names agree outside the documented one-sided sets; each shared parameter
            agrees on default, required-ness, numeric type and choices.
        """
        arguments = {
            action.dest: action
            for action in parsers[CLI_VERBS[tool.name]]._actions
            if action.dest not in IO_ARGUMENTS
            and (tool.name, action.dest) not in CLI_ONLY
        }
        shared = {
            CLI_NAMES.get((tool.name, param.name), param.name): param
            for param in tool.parameters
            if (tool.name, param.name) not in REGISTRY_ONLY
        }
        assert shared.keys() == arguments.keys(), "parameter names differ"
        for name, param in shared.items():
            action = arguments[name]
            assert param.default == action.default, f"{name}: defaults differ"
            assert param.optional is not action.required, f"{name}: required differs"
            assert ARGPARSE_TYPES.get(param.parameter_type) is action.type, (
                f"{name}: {param.parameter_type} vs argparse type {action.type}"
            )
            if (tool.name, param.name) in ENGINE_CHECKED_CHOICES:
                assert action.choices is None, f"{name}: drop the stale exemption"
            else:
                assert param.choices == action.choices, f"{name}: choices differ"
