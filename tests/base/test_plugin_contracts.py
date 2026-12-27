"""Every plugin seam has a descriptor, a working conformance kit, a docs row and a listing.

`PLUGIN_CONTRACTS` records the rules of each seam. These tests hold the rest of the package to it,
so a tenth seam cannot be added without being described, documented, listed and checkable.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from pyramids import cli_plugins
from pyramids.base._compute_backend import ComputeBackend, protocol_members
from pyramids.base._driver_discovery import PLUGIN_CONTRACTS, EntryPointRegistry
from pyramids.cli import main

pytestmark = pytest.mark.core

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src" / "pyramids"
_DOCS = _ROOT / "docs" / "extending-pyramids.md"

# seam -> (module, attribute holding its group, attribute holding its version or None)
_LIVE = {
    "raster_drivers": (
        "pyramids.dataset._drivers",
        "ENTRY_POINT_GROUP",
        "RASTER_DRIVER_API_VERSION",
    ),
    "vector_drivers": (
        "pyramids.feature._drivers",
        "ENTRY_POINT_GROUP",
        "VECTOR_DRIVER_API_VERSION",
    ),
    "sampling_drivers": (
        "pyramids.feature._sampling_drivers",
        "ENTRY_POINT_GROUP",
        "SAMPLING_DRIVER_API_VERSION",
    ),
    "mesh_drivers": (
        "pyramids.netcdf.ugrid._drivers",
        "ENTRY_POINT_GROUP",
        "MESH_DRIVER_API_VERSION",
    ),
    "compute_backend": (
        "pyramids.base._compute_backend",
        "ENTRY_POINT_GROUP",
        "COMPUTE_BACKEND_API_VERSION",
    ),
    "plot_backends": ("pyramids.base._plot_backends", "ENTRY_POINT_GROUP", None),
    "gpu_backend": (
        "pyramids.base._gpu_backend",
        "GPU_BACKEND_GROUP",
        "GPU_BACKEND_API_VERSION",
    ),
    "gdal_plugin_path": ("pyramids.base._gdal_plugins", "ENTRY_POINT_GROUP", None),
    "cli_commands": ("pyramids.cli_plugins", "PLUGIN_GROUP", None),
}

# The published spellings, written out so that editing a descriptor cannot rename a group.
_PUBLISHED_GROUPS = {
    "pyramids.raster_drivers",
    "pyramids.vector_drivers",
    "pyramids.sampling_drivers",
    "pyramids.mesh_drivers",
    "pyramids.compute_backend",
    "pyramids.plot_backends",
    "pyramids.gpu_backend",
    "pyramids.gdal_plugin_path",
    "pyramids.cli_commands",
}

_VERSION = {"exact": "exactly {}", "at_least": "{} or newer", "none": "none"}
_CAPABILITIES = {
    "declared": "declared in `capabilities`",
    "method_presence": "looked up by method name",
    "none": "none",
}
_ABSENCE = {
    "builtin": "the built-in reader is used",
    "raise": "raises",
    "return_none": "runs on the CPU",
    "ignore": "nothing changes",
}
_FAILURE = {
    "warn_skip": "skipped with a warning",
    "record": "skipped, reported by `pyramids plugins list`",
    "skip": "skipped silently",
}


class _Driver:
    """A driver class the raster, vector and sampling contracts accept."""

    name, long_name, api_version = "demo", "Demo", 1
    suffixes, schemes = (".demo",), ()
    capabilities, extra = frozenset({"read"}), None

    @classmethod
    def can_open(cls, source):
        """Claim nothing."""
        return False

    def read(self, source, **kwargs):
        """Read nothing."""


class _MeshDriver:
    """A mesh driver with instance methods, which only works once it is constructed."""

    name, long_name, api_version = "demo", "Demo", 1
    suffixes, extra = (".demo",), None
    capabilities = frozenset({"read_mesh"})

    def can_open(self, path):
        """Claim nothing."""
        return False

    def mesh_names(self, path):
        """Name no mesh."""
        return []

    def read(self, path, **kwargs):
        """Read nothing."""


class _GpuBackend:
    """A GPU backend on a machine without a GPU."""

    api_version = 1

    def is_available(self):
        """Report no usable GPU."""
        return False


_ComputeBackend = type(
    "_ComputeBackend",
    (),
    {
        **{
            name: lambda self, *a, **k: None
            for name in protocol_members(ComputeBackend)
        },
        "api_version": 2,
    },
)


def _too_new(plugin):
    """Return the plugin class declaring the next contract version."""
    return type("TooNew", (plugin,), {"api_version": plugin.api_version + 1})


def _too_old(plugin):
    """Return the plugin class declaring the previous contract version."""
    return type("TooOld", (plugin,), {"api_version": plugin.api_version - 1})


def _render(obj, *, backend, **kwargs):
    """Render nothing."""


def _add_demo_commands(sub):
    """Register one command."""
    sub.add_parser("demo")


# seam -> (a plugin its kit accepts, a plugin its kit must reject). `None` is built in the test.
_PLUGINS = {
    "raster_drivers": (_Driver, _too_new(_Driver)),
    "vector_drivers": (_Driver, _too_new(_Driver)),
    "sampling_drivers": (_Driver, _too_new(_Driver)),
    "mesh_drivers": (_MeshDriver, _too_new(_MeshDriver)),
    "compute_backend": (_ComputeBackend, _too_old(_ComputeBackend)),
    "plot_backends": (_render, "not callable"),
    "gpu_backend": (_GpuBackend, _too_old(_GpuBackend)),
    "gdal_plugin_path": ("seam_demo_companion", "no_such_companion_xyz"),
    "cli_commands": (_add_demo_commands, lambda sub: None),
}


def _kit(key):
    """Import the conformance kit a descriptor names."""
    module, _, attribute = PLUGIN_CONTRACTS[key].conformance_kit.rpartition(".")
    return getattr(importlib.import_module(module), attribute)


def _check(key):
    """Import the function of the same kit that returns the problems instead of raising them."""
    module, _, attribute = PLUGIN_CONTRACTS[key].conformance_kit.rpartition(".")
    name = attribute.replace("assert_", "check_").removesuffix("_conforms")
    return getattr(importlib.import_module(module), name)


def _raises(*args, **kwargs):
    """Fail the way a plugin with a missing runtime does."""
    raise OSError("no runtime")


def _variant(plugin, **members):
    """Return the plugin class with some members replaced."""
    return type("Variant", (plugin,), members)


_NEEDS_ARGUMENT = {"__init__": lambda self, required: None}

# (seam, a plugin its kit must reject, the start or a distinctive part of each problem, in order)
_PROBLEMS = [
    (
        "compute_backend",
        object(),
        ["does not implement ComputeBackend (missing: ", "declares api_version None"],
    ),
    (
        "compute_backend",
        _variant(_ComputeBackend, **_NEEDS_ARGUMENT),
        ["cannot be constructed with no arguments: TypeError"],
    ),
    (
        "gpu_backend",
        object(),
        [
            "does not implement GpuBackend (missing: api_version, is_available)",
            "declares api_version None; core needs >= 1",
        ],
    ),
    ("gpu_backend", _raises, ["cannot be constructed with no arguments: OSError"]),
    ("gpu_backend", _variant(_GpuBackend, api_version=True), ["api_version True"]),
    ("gpu_backend", _variant(_GpuBackend, api_version="1"), ["api_version '1'"]),
    (
        "gpu_backend",
        _variant(_GpuBackend, is_available=_raises),
        ["is_available() raised OSError('no runtime')"],
    ),
    ("gdal_plugin_path", 5, ["must be a string, got 5"]),
    ("gdal_plugin_path", "", ["module '' cannot be located"]),
    (
        "gdal_plugin_path",
        "seam_demo_companion:../elsewhere",
        ["subdirectory '../elsewhere' is not inside the package"],
    ),
    (
        "gdal_plugin_path",
        "seam_demo_companion:drivers",
        ["the package has no 'drivers' directory"],
    ),
    ("gdal_plugin_path", "json", ["the package has no 'gdalplugins' directory"]),
    ("cli_commands", "add", ["must load a callable, got 'add'"]),
    ("cli_commands", _raises, ["raised while registering: OSError('no runtime')"]),
    ("cli_commands", lambda sub: None, ["registered no command"]),
    (
        "sampling_drivers",
        _variant(_Driver, api_version=2, can_open=_raises),
        ["api_version 2", "can_open('') raised"],
    ),
    (
        "mesh_drivers",
        _variant(_MeshDriver, **_NEEDS_ARGUMENT),
        ["cannot be constructed with no arguments: TypeError"],
    ),
    (
        "mesh_drivers",
        _variant(_MeshDriver, api_version=2, can_open=_raises),
        ["api_version 2", "can_open('') raised"],
    ),
]


@pytest.fixture
def companion(tmp_path, monkeypatch):
    """Put a package that ships a `gdalplugins` directory on the path."""
    package = tmp_path / "seam_demo_companion"
    (package / "gdalplugins").mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))


class TestDescriptors:
    """The descriptors cover every seam and agree with the code that serves it."""

    def test_the_published_groups_keep_their_spelling(self):
        assert {c.group for c in PLUGIN_CONTRACTS.values()} == _PUBLISHED_GROUPS

    def test_every_module_that_reads_entry_points_serves_a_described_seam(self):
        """A tenth seam is caught whatever its constant is called."""
        found = set()
        for path in _SRC.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            if any(
                isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", None))
                == "entry_points"
                for node in ast.walk(tree)
            ):
                relative = path.relative_to(_SRC.parent).with_suffix("")
                found.add(".".join(relative.parts))
        assert found == {module for module, _, _ in _LIVE.values()}

    @pytest.mark.parametrize("key", _LIVE)
    def test_descriptor_matches_the_module(self, key):
        module_name, group, version = _LIVE[key]
        module = importlib.import_module(module_name)
        contract = PLUGIN_CONTRACTS[key]
        assert contract.group == getattr(module, group)
        assert contract.api_version == (getattr(module, version) if version else None)

    def test_only_the_gdal_path_seam_stays_out_of_registry_discovery(self):
        outside = [k for k, c in PLUGIN_CONTRACTS.items() if not c.registry_discovery]
        assert outside == ["gdal_plugin_path"]

    def test_the_registry_refuses_a_seam_that_is_not_a_driver(self):
        contract = PLUGIN_CONTRACTS["compute_backend"]
        with pytest.raises(ValueError, match="backend seam"):
            EntryPointRegistry(contract)

    @pytest.mark.parametrize("key", [key for key in _LIVE if key.endswith("_drivers")])
    def test_a_skipped_driver_is_blamed_on_its_own_hook(self, key):
        """Four hooks share the loader, so only the label says which kind of plugin is broken."""
        registry = EntryPointRegistry(PLUGIN_CONTRACTS[key])
        entry = EntryPoint("demo", "no_such_module_xyz:Demo", registry.contract.group)
        hook = key.removesuffix("_drivers").title()
        with pytest.warns(RuntimeWarning, match=f"^{hook} driver 'demo'"):
            assert registry.discover([entry]) == {}

    @pytest.mark.parametrize(
        "key, name, reader",
        [
            ("raster_drivers", "gdal", "GDAL reader"),
            ("vector_drivers", "ogr", "OGR reader"),
            ("mesh_drivers", "ugrid", "reader"),
        ],
    )
    def test_a_reserved_name_says_what_it_identifies(self, key, name, reader):
        registry = EntryPointRegistry(PLUGIN_CONTRACTS[key])
        problem = registry.validate(_variant(_PLUGINS[key][0], name=name))
        assert f"identify pyramids' built-in {reader} in listings" in problem

    def test_a_seam_without_a_version_cannot_be_asked_for_one(self):
        with pytest.raises(ValueError, match=r"pyramids\.cli_commands publishes no"):
            _ = PLUGIN_CONTRACTS["cli_commands"].required_api_version


@pytest.mark.parametrize("key", PLUGIN_CONTRACTS)
class TestConformanceKits:
    """Every seam ships a kit that accepts a good plugin and rejects a bad one."""

    def test_accepts_a_conforming_plugin(self, key, companion):
        _kit(key)(_PLUGINS[key][0])

    def test_rejects_a_broken_plugin(self, key, companion):
        kit = _kit(key)
        group = re.escape(PLUGIN_CONTRACTS[key].group)
        with pytest.raises(AssertionError, match=group):
            kit(_PLUGINS[key][1])


@pytest.mark.parametrize(
    "key, plugin, expected",
    _PROBLEMS,
    ids=[f"{key}-{problems[0]}" for key, _, problems in _PROBLEMS],
)
def test_a_kit_reports_each_problem_once(key, plugin, expected, companion):
    """A plugin author reads these messages instead of finding the plugin missing at run time."""
    found = _check(key)(plugin)
    assert len(found) == len(expected), found
    for message, part in zip(found, expected, strict=True):
        assert part in message
    kit = _kit(key)
    with pytest.raises(AssertionError) as raised:
        kit(plugin)
    assert all(f"\n- {message}" in str(raised.value) for message in found)


@pytest.mark.parametrize("key", PLUGIN_CONTRACTS)
def test_a_conforming_plugin_has_no_problems(key, companion):
    assert _check(key)(_PLUGINS[key][0]) == []


@pytest.mark.parametrize(
    "key, plugin",
    [
        ("compute_backend", _ComputeBackend()),
        ("compute_backend", lambda: _ComputeBackend()),
        ("gpu_backend", _GpuBackend()),
        ("gpu_backend", lambda: _GpuBackend()),
        ("mesh_drivers", _MeshDriver()),
    ],
    ids=[
        "compute-object",
        "compute-factory",
        "gpu-object",
        "gpu-factory",
        "mesh-object",
    ],
)
def test_a_kit_takes_every_form_an_entry_point_may_load(key, plugin):
    """Core uses an object as it is and calls a factory, so the kit must do the same."""
    assert _check(key)(plugin) == []


@pytest.mark.parametrize("key", ["compute_backend", "gpu_backend"])
def test_a_backend_may_declare_a_newer_version(key):
    """The `at_least` policy: the same plugin would be rejected as a driver."""
    _kit(key)(_too_new(_PLUGINS[key][0]))


class TestCatalogue:
    """Every seam is documented with its own rules and shown by `plugins list`."""

    @pytest.mark.parametrize("key", PLUGIN_CONTRACTS)
    def test_the_docs_row_states_the_recorded_rules(self, key):
        contract = PLUGIN_CONTRACTS[key]
        row = (
            f"| `{contract.group}` "
            f"| {_VERSION[contract.version_policy].format(contract.api_version)} "
            f"| {_CAPABILITIES[contract.capability_policy]} "
            f"| {_ABSENCE[contract.absence_policy]} "
            f"| {_FAILURE[contract.failure_policy]} "
            f"| `{contract.conformance_kit}` |"
        )
        assert row in _DOCS.read_text(encoding="utf-8").splitlines()

    def test_plugins_list_covers_every_seam(self, monkeypatch, capsys):
        monkeypatch.setattr(
            cli_plugins,
            "entry_points",
            lambda group: (EntryPoint("demo", "no_such_module_xyz:thing", group),),
        )
        assert main(["plugins", "list", "--json"]) == 0
        listed = {record["group"] for record in json.loads(capsys.readouterr().out)}
        assert listed == _PUBLISHED_GROUPS

    @pytest.mark.parametrize("module_name", [module for module, _, _ in _LIVE.values()])
    def test_no_seam_claims_to_mirror_another(self, module_name):
        """The seams differ on version, capability and failure rules, so none mirrors another."""
        source = Path(importlib.import_module(module_name).__file__)
        claim = re.search(
            r"\bmirrors\b[^.]*\b(seam|hook|groups?|pyramids)\b",
            source.read_text(encoding="utf-8"),
            flags=re.IGNORECASE,
        )
        assert claim is None, claim and claim.group(0)
