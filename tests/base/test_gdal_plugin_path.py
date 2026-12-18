"""Composition of ``GDAL_DRIVER_PATH`` from the bundled, discovered and companion directories.

Three independent pieces of code used to learn about a GDAL plugin directory and each simply
overwrote ``GDAL_DRIVER_PATH`` with its own. The last writer won, which made the outcome depend on
import order: `_bootstrap` forced the wheel's version-locked directory (the #465 fix), then
`Config.dynamic_env_variables` replaced it with a conda directory whenever ``CONDA_PREFIX`` was set.

`compose_driver_path` turns all of them into one ordered list and `Config.initialize_gdal` writes it
once. These tests pin the ordering contract, the companion entry-point scan, and the regression that
a discovered conda directory can no longer displace the bundled one.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pytest

from pyramids.base import _bootstrap, _gdal_plugins
from pyramids.base import config as config_module
from pyramids.base._gdal_plugins import (
    DEFAULT_PLUGIN_SUBDIR,
    ENTRY_POINT_GROUP,
    _entry_point_dir,
    _module_dir,
    clear_companion_plugin_dir_cache,
    companion_plugin_dirs,
    compose_driver_path,
)
from pyramids.base.config import Config

pytestmark = pytest.mark.core


class _DummyHandle:
    """Stand-in for the opaque handle `os.add_dll_directory` returns."""

    def close(self) -> None:
        """Match the real handle's only method; nothing to release in a test."""


class _FakeEntryPoint:
    """The two attributes the scan reads off an `importlib.metadata.EntryPoint`."""

    def __init__(self, name: str, value: str):
        self.name = name
        self.value = value


@pytest.fixture
def plugin_dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Three distinct, existing directories to stand in for the three kinds of input."""
    bundled = tmp_path / "bundled"
    discovered = tmp_path / "discovered"
    companion = tmp_path / "companion"
    for path in (bundled, discovered, companion):
        path.mkdir()
    return bundled, discovered, companion


class TestComposeOrdering:
    """The authoritative directory first, companions always last."""

    def test_bundled_precedes_discovered(self, plugin_dirs):
        """The wheel's ABI-locked dir outranks a conda dir — this is the #465 invariant."""
        bundled, discovered, _ = plugin_dirs

        composed = compose_driver_path(bundled=bundled, discovered=discovered)

        assert composed == os.pathsep.join([str(bundled), str(discovered)])

    def test_companions_come_last(self, plugin_dirs):
        """A companion may add a driver; it may never shadow the version-locked ones."""
        bundled, discovered, companion = plugin_dirs

        composed = compose_driver_path(
            bundled=bundled, discovered=discovered, companions=[companion]
        )

        assert composed.split(os.pathsep) == [
            str(bundled),
            str(discovered),
            str(companion),
        ]

    def test_discovered_leads_when_no_wheel_supplied_one(self, plugin_dirs):
        """On a conda/source install there is no bundled dir, so the active GDAL's own wins."""
        _, discovered, companion = plugin_dirs

        composed = compose_driver_path(
            bundled=None, discovered=discovered, companions=[companion]
        )

        assert composed.split(os.pathsep) == [str(discovered), str(companion)]


class TestComposeHygiene:
    """What goes in is filtered, so GDAL is never handed a path that is not there."""

    def test_nothing_to_point_at_yields_none(self):
        """`None` means "leave GDAL_DRIVER_PATH alone", which an empty string would not."""
        assert compose_driver_path(bundled=None) is None

    def test_a_missing_directory_is_dropped(self, plugin_dirs):
        """A discovered path that has since vanished must not reach GDAL."""
        bundled, _, _ = plugin_dirs

        composed = compose_driver_path(bundled=bundled, discovered=bundled / "gone")

        assert composed == str(bundled)

    def test_duplicates_collapse(self, plugin_dirs):
        """The same directory found twice is listed once."""
        bundled, _, _ = plugin_dirs

        composed = compose_driver_path(
            bundled=bundled, discovered=bundled, companions=[bundled]
        )

        assert composed == str(bundled)

    def test_a_file_is_not_a_plugin_directory(self, tmp_path: Path):
        """`is_dir()` is the filter, so a regular file never lands in the path."""
        regular = tmp_path / "not-a-dir"
        regular.write_text("", encoding="utf-8")

        assert compose_driver_path(bundled=regular) is None


class TestInheritedOutsideAWheel:
    """Off a platform wheel, the inherited value is the best pointer to the loaded GDAL.

    `set_env_conda` probes the Windows `Library/lib/gdalplugins` layout, so on conda Linux it
    finds nothing and there is no bundled directory either — the activation script's
    `GDAL_DRIVER_PATH` is then the only pointer to the netCDF/HDF5 plugins. It leads the
    discovered directory, which `_probe_posix_plugins` may have taken from a *different* GDAL
    build under `/usr/lib`. On a wheel it is refused outright instead (#465).
    """

    def test_it_is_kept_when_nothing_else_exists(self, plugin_dirs):
        """The conda-Linux case with no companion installed."""
        _, discovered, _ = plugin_dirs

        composed = compose_driver_path(
            bundled=None, discovered=None, inherited=str(discovered)
        )

        assert composed == str(discovered)

    def test_a_companion_does_not_displace_it(self, plugin_dirs):
        """The regression: a companion wheel must add to the path, not become it."""
        _, discovered, companion = plugin_dirs

        composed = compose_driver_path(
            bundled=None,
            discovered=None,
            companions=[companion],
            inherited=str(discovered),
        )

        assert composed.split(os.pathsep) == [str(discovered), str(companion)]

    def test_a_system_directory_does_not_displace_it(self, plugin_dirs):
        """The regression M2 names: a system GDAL must not evict the conda activation path.

        Test scenario:
            On conda Linux with a system GDAL installed, `_probe_posix_plugins` returns
            `/usr/lib/gdalplugins`, so `discovered` is non-None. The inherited value is still the
            only pointer to the conda environment's own `gdal_netCDF.so` / `gdal_HDF5.so`, and it
            belongs to the GDAL actually loaded, so it must survive *and* lead.
        """
        _, system, conda = plugin_dirs

        composed = compose_driver_path(
            bundled=None, discovered=system, inherited=str(conda)
        )

        assert composed.split(os.pathsep) == [str(conda), str(system)], (
            "the inherited conda path must lead the discovered system path, not be dropped"
        )

    def test_it_is_refused_alongside_a_wheel_s_own_plugins(self, plugin_dirs):
        """#465: a foreign path is never admitted next to a wheel's ABI-locked plugins.

        Test scenario:
            With a bundled directory present the inherited value is dropped entirely rather than
            appended, because the wheel's plugins are built against its own vendored libgdal and
            `ci/verify-wheel.py` asserts a foreign path cannot reach the final value.
        """
        bundled, system, conda = plugin_dirs

        composed = compose_driver_path(
            bundled=bundled, discovered=system, inherited=str(conda)
        )

        assert str(conda) not in composed.split(os.pathsep), (
            f"a foreign inherited path reached a wheel's driver path: {composed}"
        )
        assert composed.split(os.pathsep)[0] == str(bundled), (
            "the wheel's own plugin directory must still lead"
        )

    def test_a_bundled_directory_still_outranks_it(self, plugin_dirs):
        """#465 is unchanged: a foreign inherited path never wins over the wheel's own."""
        bundled, discovered, _ = plugin_dirs

        composed = compose_driver_path(
            bundled=bundled, discovered=None, inherited=str(discovered)
        )

        assert composed == str(bundled)

    def test_it_outranks_a_discovered_directory(self, plugin_dirs):
        """The inherited value leads, because discovery may name a different GDAL's plugins.

        Test scenario:
            `_probe_posix_plugins` reports `/usr/local/lib/gdalplugins` or `/usr/lib/gdalplugins`
            whenever a system GDAL is installed, which is not necessarily the GDAL this process
            loaded. The environment that activated the interpreter is the better authority, so
            its path comes first and the discovered one follows rather than replacing it.
        """
        _, discovered, inherited = plugin_dirs

        composed = compose_driver_path(
            bundled=None, discovered=discovered, inherited=str(inherited)
        )

        assert composed.split(os.pathsep) == [str(inherited), str(discovered)], (
            f"expected the inherited path to lead, got {composed}"
        )


class TestKeepEnvEscapeHatch:
    """`PYRAMIDS_KEEP_GDAL_ENV=1` restores "the inherited value wins"."""

    def test_inherited_value_leads(self, plugin_dirs):
        """With the hatch open the user's own path leads — and nothing else is discarded.

        Test scenario:
            The hatch re-ranks rather than removes. Excluding the bundled directory meant a
            wheel lost its own ABI-locked drivers whenever the hatch was open inside an
            activated conda env — the #465 symptom, reached through the documented escape
            hatch. The user asked for their value to win, not for the wheel's plugins to go.
        """
        bundled, discovered, _ = plugin_dirs

        composed = compose_driver_path(
            bundled=bundled,
            discovered=discovered,
            inherited=str(discovered),
            keep_env=True,
        )

        assert composed.split(os.pathsep) == [str(discovered), str(bundled)], (
            f"the hatch must rank the inherited path first, not drop the bundled one: {composed}"
        )

    def test_companions_are_still_appended(self, plugin_dirs):
        """The hatch is about precedence, not about dropping registered plugins."""
        bundled, discovered, companion = plugin_dirs

        composed = compose_driver_path(
            bundled=bundled,
            discovered=discovered,
            companions=[companion],
            inherited=str(discovered),
            keep_env=True,
        )

        assert composed.split(os.pathsep) == [
            str(discovered),
            str(bundled),
            str(companion),
        ], f"nothing may be lost while the hatch is open: {composed}"

    def test_a_multi_entry_inherited_value_is_preserved(self, plugin_dirs):
        """An inherited path list is split on os.pathsep, not treated as one path."""
        bundled, discovered, companion = plugin_dirs
        inherited = os.pathsep.join([str(discovered), str(companion)])

        composed = compose_driver_path(
            bundled=bundled, inherited=inherited, keep_env=True
        )

        assert composed.split(os.pathsep)[:2] == inherited.split(os.pathsep), (
            f"both inherited entries must survive, in order: {composed}"
        )
        assert str(bundled) in composed.split(os.pathsep), (
            "the bundled directory must still be reachable behind them"
        )

    def test_an_entry_that_does_not_exist_yet_is_kept(self, plugin_dirs):
        """The hatch must not narrow a partly-valid value (L3).

        Test scenario:
            `GDAL_DRIVER_PATH=goodDir;dirMadeLater` silently lost its second entry, because the
            inherited entries were run through the existence filter like everything else. The
            docs promise the hatch "re-ranks, it does not remove", and a directory created after
            import is a legitimate thing for a user to point at.
        """
        good, _, _ = plugin_dirs
        later = str(good / "made_later")

        composed = compose_driver_path(
            bundled=None, inherited=os.pathsep.join([str(good), later]), keep_env=True
        )

        assert composed.split(os.pathsep) == [str(good), later], (
            f"the hatch narrowed the user's own value: {composed}"
        )

    def test_an_empty_inherited_value_falls_back_to_the_normal_order(self, plugin_dirs):
        """The hatch cannot leave GDAL with nothing when there was nothing to keep."""
        bundled, _, _ = plugin_dirs

        composed = compose_driver_path(bundled=bundled, inherited=None, keep_env=True)

        assert composed == str(bundled)


class TestCompanionEntryPointScan:
    """Companion directories are discovered by metadata, never by importing the companion."""

    def test_the_group_name_is_the_published_contract(self):
        """Renaming it would silently stop finding every installed companion."""
        assert ENTRY_POINT_GROUP == "pyramids.gdal_plugin_path"
        assert DEFAULT_PLUGIN_SUBDIR == "gdalplugins"

    def test_a_module_value_resolves_to_its_default_subdir(self, monkeypatch, tmp_path):
        """`parquet = "pkg"` means `<pkg>/gdalplugins/`."""
        package = tmp_path / "fake_companion"
        (package / DEFAULT_PLUGIN_SUBDIR).mkdir(parents=True)
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: package)
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [_FakeEntryPoint("parquet", "fake_companion")],
        )

        assert companion_plugin_dirs(refresh=True) == (package / DEFAULT_PLUGIN_SUBDIR,)

    def test_an_explicit_subdir_is_honoured(self, monkeypatch, tmp_path):
        """`other = "pkg:native/plugins"` points at that relative directory."""
        package = tmp_path / "fake_companion"
        (package / "native" / "plugins").mkdir(parents=True)
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: package)
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [_FakeEntryPoint("other", "fake_companion:native/plugins")],
        )

        assert companion_plugin_dirs(refresh=True) == (package / "native" / "plugins",)

    @pytest.mark.parametrize(
        "subdir",
        [
            "../elsewhere",
            "/elsewhere",
            chr(92) + "elsewhere",
            "C:/elsewhere",
            "sub/../../elsewhere",
        ],
    )
    def test_a_registration_cannot_escape_its_package_by_any_spelling(
        self, monkeypatch, tmp_path, subdir
    ):
        """Every way of writing a path out of the package is refused.

        Test scenario:
            The previous guard used `Path.is_absolute()`, which on Windows reports False for a
            drive-less rooted path like `/elsewhere`. `base / "/elsewhere"` then discards the
            package directory and keeps only the drive, so a registration could aim GDAL at
            `C:/elsewhere` and have it `LoadLibrary` every DLL there. Each spelling below must
            resolve to nothing, including the ones containing no `..` at all.
        """
        package = tmp_path / "fake_companion"
        package.mkdir()
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: package)
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [_FakeEntryPoint("escape", f"fake_companion:{subdir}")],
        )

        assert companion_plugin_dirs(refresh=True) == (), (
            f"subdir {subdir!r} escaped the package instead of being refused"
        )

    def test_a_registration_cannot_escape_its_package(self, monkeypatch, tmp_path):
        """An absolute or `..` subdir is refused, so GDAL is never aimed off-package."""
        package = tmp_path / "fake_companion"
        package.mkdir()
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: package)
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [
                _FakeEntryPoint("up", "fake_companion:../elsewhere"),
                _FakeEntryPoint("abs", f"fake_companion:{tmp_path / 'elsewhere'}"),
            ],
        )

        assert companion_plugin_dirs(refresh=True) == ()

    def test_a_missing_directory_is_skipped(self, monkeypatch, tmp_path):
        """A companion that declares the group but ships no directory is simply ignored."""
        package = tmp_path / "fake_companion"
        package.mkdir()
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: package)
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [_FakeEntryPoint("parquet", "fake_companion")],
        )

        assert companion_plugin_dirs(refresh=True) == ()

    def test_an_uninstallable_module_is_skipped(self, monkeypatch):
        """`find_spec` returning nothing must not raise out of `import pyramids`."""
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [_FakeEntryPoint("ghost", "no_such_companion_xyz")],
        )

        assert companion_plugin_dirs(refresh=True) == ()

    def test_a_broken_dist_info_cannot_break_the_import(self, monkeypatch):
        """Metadata on disk is not under our control; a raising scan degrades to empty."""

        def boom(group):
            raise ValueError("corrupt dist-info")

        monkeypatch.setattr(_gdal_plugins, "entry_points", boom)

        assert companion_plugin_dirs(refresh=True) == ()

    def test_the_companion_package_is_never_imported(self, monkeypatch, tmp_path):
        """The scan resolves a real, importable package without importing it.

        This is the load-bearing contract of the whole group: discovery runs inside
        `import pyramids`, before GDAL registers drivers, so importing a companion here would
        drag that distribution's entire dependency tree into every `import pyramids`. The other
        scan tests stub `_module_dir`, so only this one proves the real resolution path is
        import-free.

        Test scenario:
            A genuine package is placed on `sys.path` with a `gdalplugins/` directory and
            registered under the group. The scan must find the directory, and the package must
            still be absent from `sys.modules` afterwards.
        """
        package = tmp_path / "pyramids_fake_companion_pkg"
        (package / DEFAULT_PLUGIN_SUBDIR).mkdir(parents=True)
        (package / "__init__.py").write_text(
            "raise AssertionError('imported!')", encoding="utf-8"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "pyramids_fake_companion_pkg", raising=False)
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [_FakeEntryPoint("fake", "pyramids_fake_companion_pkg")],
        )

        found = companion_plugin_dirs(refresh=True)

        assert found == (package / DEFAULT_PLUGIN_SUBDIR,), (
            f"the real resolution path must locate the directory, got {found}"
        )
        assert "pyramids_fake_companion_pkg" not in sys.modules, (
            "the companion package was imported; its __init__ would have raised, so discovery "
            "is no longer a pure metadata scan"
        )

    def test_a_resolution_error_costs_only_that_companion(self, monkeypatch, tmp_path):
        """One hostile registration must not take down `import pyramids`.

        Test scenario:
            Resolution reaches third-party code: a `sys.meta_path` finder can raise anything from
            `find_spec`, and `is_dir()` raises OSError on a dead mount. `_module_dir` catches only
            ImportError/ValueError, so the loop needs its own guard. The good companion alongside
            the bad one must still be found.
        """
        good = tmp_path / "good"
        (good / DEFAULT_PLUGIN_SUBDIR).mkdir(parents=True)

        def resolve(value):
            if value == "bad":
                raise RuntimeError("a meta_path finder exploded")
            return good / DEFAULT_PLUGIN_SUBDIR

        monkeypatch.setattr(_gdal_plugins, "_entry_point_dir", resolve)
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [
                _FakeEntryPoint("a_bad", "bad"),
                _FakeEntryPoint("b_good", "good"),
            ],
        )

        found = companion_plugin_dirs(refresh=True)

        assert found == (good / DEFAULT_PLUGIN_SUBDIR,), (
            f"a raising registration should be skipped, not fatal; got {found}"
        )

    def test_a_cleared_cache_mid_scan_never_yields_none(self, monkeypatch, tmp_path):
        """The scan returns a tuple even if the cache is dropped while it runs.

        Test scenario:
            `companion_plugin_dirs` used to assign the module global and then re-read it, so a
            `clear_companion_plugin_dir_cache()` landing between those statements returned None
            against the declared `tuple[Path, ...]`, and `compose_driver_path(companions=None)`
            then raised TypeError inside `import pyramids`. Clearing from within the scan
            reproduces that window deterministically.
        """

        def clear_then_return(group):
            clear_companion_plugin_dir_cache()
            return []

        monkeypatch.setattr(_gdal_plugins, "entry_points", clear_then_return)

        found = companion_plugin_dirs(refresh=True)

        assert found == (), f"expected an empty tuple, got {found!r}"
        assert compose_driver_path(bundled=None, companions=found) is None, (
            "the result must stay usable as `companions`"
        )

    def test_the_scan_is_cached_until_cleared(self, monkeypatch):
        """It runs at import time; re-reading the metadata on every call would be waste."""
        calls = []

        def counted(group):
            calls.append(group)
            return []

        monkeypatch.setattr(_gdal_plugins, "entry_points", counted)
        clear_companion_plugin_dir_cache()

        companion_plugin_dirs()
        companion_plugin_dirs()
        assert len(calls) == 1

        clear_companion_plugin_dir_cache()
        companion_plugin_dirs()
        assert len(calls) == 2


class TestConfigIsTheSingleWriter:
    """`Config.initialize_gdal` composes and writes; nothing downstream overwrites it."""

    def test_bundled_plugin_dir_reflects_the_packaged_data_dir(
        self, monkeypatch, tmp_path
    ):
        """`_bundled_plugin_dir()` returns `<pkg>/_data/gdalplugins` when it exists, else None.

        Driven off a temp package root, so the result is identical whether this run is a source
        checkout or a platform wheel. The original test asserted `is None` against the *ambient*
        package dir, which is correct for a dev checkout but false on a wheel (which vendors
        `_data/gdalplugins`) — that ambient dependency turned every ``test-wheels`` job red after
        #1586 while the dev suite stayed green.
        """
        monkeypatch.setattr(config_module, "root_path", [str(tmp_path)])
        assert Config._bundled_plugin_dir() is None
        plugins = tmp_path / "_data" / "gdalplugins"
        plugins.mkdir(parents=True)
        assert Config._bundled_plugin_dir() == plugins

    def test_an_empty_composition_clears_what_discovery_left_behind(
        self, monkeypatch, plugin_dirs
    ):
        """A path the composition rejected must not survive in the environment (S2).

        Test scenario:
            `_export_gdal_library_env` and `_probe_posix_plugins` assign GDAL_DRIVER_PATH as a
            side effect of discovery, one line before the composition runs. When nothing
            composes — no candidate directory exists — that intermediate value stayed, and GDAL
            read a path `compose_driver_path` had already thrown out. It is now cleared.
        """
        _, discovered, _ = plugin_dirs
        monkeypatch.setattr(Config, "_bundled_plugin_dir", staticmethod(lambda: None))
        monkeypatch.setattr(Config, "dynamic_env_variables", lambda self: None)
        monkeypatch.setattr(_gdal_plugins, "entry_points", lambda group: [])
        clear_companion_plugin_dir_cache()
        recorded: list[tuple] = []
        monkeypatch.setattr(
            config_module.gdal, "SetConfigOption", lambda *a: recorded.append(a)
        )
        monkeypatch.setattr(config_module.gdal, "AllRegister", lambda: None)
        monkeypatch.setenv("GDAL_DRIVER_PATH", str(discovered / "gone"))

        Config().initialize_gdal()

        assert "GDAL_DRIVER_PATH" not in os.environ, (
            f"a rejected path survived: {os.environ.get('GDAL_DRIVER_PATH')!r}"
        )
        # GDAL resolves the setting through CPLGetConfigOption, which consults config options
        # BEFORE the environment, so popping os.environ alone leaves a value written by an
        # earlier Config() in this process still in force.
        assert ("GDAL_DRIVER_PATH", None) in recorded, (
            f"GDAL's own config option was not cleared; calls were {recorded}"
        )

    def test_the_escape_hatch_keeps_even_an_unusable_value(
        self, monkeypatch, plugin_dirs
    ):
        """`PYRAMIDS_KEEP_GDAL_ENV=1` is exempt from the clearing above.

        Test scenario:
            The user asked for their value to stand. Clearing it because pyramids cannot make
            sense of it would defeat the one hatch that exists to overrule pyramids.
        """
        _, discovered, _ = plugin_dirs
        stale = str(discovered / "gone")
        monkeypatch.setattr(Config, "_bundled_plugin_dir", staticmethod(lambda: None))
        monkeypatch.setattr(Config, "dynamic_env_variables", lambda self: None)
        monkeypatch.setattr(_gdal_plugins, "entry_points", lambda group: [])
        clear_companion_plugin_dir_cache()
        monkeypatch.setattr(config_module.gdal, "SetConfigOption", lambda *a: None)
        monkeypatch.setattr(config_module.gdal, "AllRegister", lambda: None)
        monkeypatch.setenv("PYRAMIDS_KEEP_GDAL_ENV", "1")
        monkeypatch.setenv("GDAL_DRIVER_PATH", stale)

        Config().initialize_gdal()

        assert os.environ.get("GDAL_DRIVER_PATH") == stale, (
            "the escape hatch must leave the user's value alone"
        )

    def test_a_discovered_conda_dir_no_longer_displaces_the_bundled_one(
        self, monkeypatch, plugin_dirs
    ):
        """The regression: `set_env_conda` used to win simply because it ran last.

        GDAL's own calls are stubbed out — the point is which value `initialize_gdal`
        decides on, and a real `AllRegister()` against a temporary directory would
        leak a bogus driver path into the rest of the session through
        `gdal.SetConfigOption`, which `monkeypatch.setenv` cannot undo.
        """
        bundled, discovered, companion = plugin_dirs
        recorded: dict[str, str] = {}
        monkeypatch.setattr(
            Config, "_bundled_plugin_dir", staticmethod(lambda: bundled)
        )
        monkeypatch.setattr(Config, "dynamic_env_variables", lambda self: discovered)
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [_FakeEntryPoint("parquet", "companion")],
        )
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: companion.parent)
        monkeypatch.setattr(
            _gdal_plugins, "DEFAULT_PLUGIN_SUBDIR", companion.name, raising=True
        )
        clear_companion_plugin_dir_cache()
        monkeypatch.setattr(config_module.gdal, "SetConfigOption", recorded.__setitem__)
        monkeypatch.setattr(config_module.gdal, "AllRegister", lambda: None)
        monkeypatch.setenv("GDAL_DRIVER_PATH", str(discovered))

        Config().initialize_gdal()

        expected = os.pathsep.join([str(bundled), str(discovered), str(companion)])
        assert os.environ["GDAL_DRIVER_PATH"] == expected
        assert recorded["GDAL_DRIVER_PATH"] == expected


class TestRegistrationContainsAnUnloadablePlugin:
    """An unloadable companion plugin must not break `import pyramids` (#1810).

    `gdal.AllRegister()` dlopens every plugin on `GDAL_DRIVER_PATH`; a companion that cannot
    resolve its own dependencies (the macOS Parquet case in #1810) made it raise a RuntimeError
    straight out of `Config()` at import. `initialize_gdal` now contains that failure: it retries
    without companion plugins so core's own drivers still register, then re-admits only the
    companion directories that load, excluding — and naming — the ones that do not.

    The real `gdal.AllRegister` is faked (as the single-writer tests do, to keep a bogus driver
    path from leaking into the rest of the session); the fake raises exactly when the broken
    companion directory is on the path, which is the behaviour a real unloadable `.so` produces.
    """

    @staticmethod
    def _wire_companions(monkeypatch, tmp_path):
        """Create temp bundled/discovered dirs and a good + broken companion, and wire discovery.

        Returns the ``(bundled, discovered, good, bad)`` plugin directories. The good companion
        resolves before the bad one (entry points are scanned in name order), so the loop re-admits
        a loadable companion ahead of the one that fails.
        """
        bundled = tmp_path / "bundled"
        discovered = tmp_path / "discovered"
        good_pkg = tmp_path / "good_companion"
        bad_pkg = tmp_path / "bad_companion"
        bundled.mkdir()
        discovered.mkdir()
        good = good_pkg / DEFAULT_PLUGIN_SUBDIR
        bad = bad_pkg / DEFAULT_PLUGIN_SUBDIR
        good.mkdir(parents=True)
        bad.mkdir(parents=True)
        modules = {"goodpkg": good_pkg, "badpkg": bad_pkg}
        monkeypatch.delenv("PYRAMIDS_KEEP_GDAL_ENV", raising=False)
        monkeypatch.setattr(
            Config, "_bundled_plugin_dir", staticmethod(lambda: bundled)
        )
        monkeypatch.setattr(Config, "dynamic_env_variables", lambda self: discovered)
        monkeypatch.setattr(
            _gdal_plugins, "_module_dir", lambda name: modules.get(name)
        )
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [
                _FakeEntryPoint("a_good", "goodpkg"),
                _FakeEntryPoint("z_bad", "badpkg"),
            ],
        )
        clear_companion_plugin_dir_cache()
        return bundled, discovered, good, bad

    def test_import_survives_and_core_drivers_still_register(
        self, monkeypatch, caplog, tmp_path
    ):
        """A broken companion is excluded; bundled, discovered, and the good companion remain.

        Test scenario:
            Two companions are registered via the entry-point group — one loadable, one that
            `AllRegister` cannot dlopen. Without the fix the first `AllRegister` raises straight
            out of `Config()`. With it, `initialize_gdal` returns normally, core's own directories
            lead the final `GDAL_DRIVER_PATH`, the loadable companion survives, and the broken one
            is dropped and named in a WARNING.
        """
        bundled, discovered, good, bad = self._wire_companions(monkeypatch, tmp_path)

        def fake_all_register():
            path = os.environ.get("GDAL_DRIVER_PATH", "")
            if str(bad) in path.split(os.pathsep):
                raise RuntimeError(
                    f"Can't load requested DLL: {bad}{os.sep}ogr_Broken: dependency missing"
                )

        monkeypatch.setattr(config_module.gdal, "AllRegister", fake_all_register)
        monkeypatch.setattr(config_module.gdal, "SetConfigOption", lambda *a: None)
        monkeypatch.delenv("GDAL_DRIVER_PATH", raising=False)

        with caplog.at_level(logging.WARNING, logger="pyramids"):
            Config(manage_gdal_env=True)

        final = os.environ.get("GDAL_DRIVER_PATH", "").split(os.pathsep)
        assert str(bad) not in final, f"the unloadable companion survived: {final}"
        assert str(good) in final, f"a loadable companion was dropped: {final}"
        assert final[0] == str(bundled), f"the bundled dir must lead: {final}"
        assert str(discovered) in final, f"the discovered dir must remain: {final}"
        assert any(str(bad) in rec.getMessage() for rec in caplog.records), (
            "the rejected companion directory must be named in a warning"
        )

    def test_all_companions_bad_still_leaves_core_registered(
        self, monkeypatch, caplog, tmp_path
    ):
        """When every companion is unloadable, core's own directories still register.

        Test scenario:
            The sole companion fails to load. `initialize_gdal` must not raise; the final
            `GDAL_DRIVER_PATH` is exactly the bundled and discovered directories core owns, with
            the broken companion excluded.
        """
        bundled, discovered, _good, bad = self._wire_companions(monkeypatch, tmp_path)
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [_FakeEntryPoint("z_bad", "badpkg")],
        )
        clear_companion_plugin_dir_cache()

        def fake_all_register():
            path = os.environ.get("GDAL_DRIVER_PATH", "")
            if str(bad) in path.split(os.pathsep):
                raise RuntimeError(f"Can't load requested DLL: {bad}")

        monkeypatch.setattr(config_module.gdal, "AllRegister", fake_all_register)
        monkeypatch.setattr(config_module.gdal, "SetConfigOption", lambda *a: None)
        monkeypatch.delenv("GDAL_DRIVER_PATH", raising=False)

        with caplog.at_level(logging.WARNING, logger="pyramids"):
            Config(manage_gdal_env=True)

        final = os.environ.get("GDAL_DRIVER_PATH", "").split(os.pathsep)
        assert final == [str(bundled), str(discovered)], (
            f"core's own directories must survive with the companion gone: {final}"
        )

    def test_a_core_owned_failure_still_propagates(self, monkeypatch, tmp_path):
        """A failure that is not a companion's fault must not be swallowed (#1810 contract).

        Test scenario:
            The fake `AllRegister` raises whenever the bundled directory is on the path — i.e. the
            failure is in core's own plugins, not a companion. The retry with companions removed
            still contains the bundled directory, so registration raises again; `initialize_gdal`
            must let that propagate rather than mask a genuinely broken core install. This pins the
            branch that distinguishes the fix from "swallow every registration error"; it fails if
            the second `AllRegister()` is ever wrapped in a broad `except`.
        """
        bundled, _discovered, _good, _bad = self._wire_companions(monkeypatch, tmp_path)

        def fake_all_register():
            path = os.environ.get("GDAL_DRIVER_PATH", "")
            if str(bundled) in path.split(os.pathsep):
                raise RuntimeError(
                    f"Can't load requested DLL: {bundled}{os.sep}gdal_core_broken"
                )

        monkeypatch.setattr(config_module.gdal, "AllRegister", fake_all_register)
        monkeypatch.setattr(config_module.gdal, "SetConfigOption", lambda *a: None)
        monkeypatch.delenv("GDAL_DRIVER_PATH", raising=False)

        with pytest.raises(RuntimeError, match="gdal_core_broken"):
            Config(manage_gdal_env=True)

    def test_write_driver_path_sets_both_stores(self, monkeypatch):
        """A truthy path is written to both os.environ and GDAL's config option.

        Test scenario:
            GDAL resolves the setting through the config option before the environment, so a
            value must land in both or an earlier Config()'s value still wins. `_write_driver_path`
            with a real path sets both.
        """
        recorded: list[tuple] = []
        monkeypatch.setattr(
            config_module.gdal, "SetConfigOption", lambda *a: recorded.append(a)
        )
        monkeypatch.delenv("GDAL_DRIVER_PATH", raising=False)
        cfg = object.__new__(Config)

        cfg._write_driver_path(os.pathsep.join(["dirA", "dirB"]))

        assert os.environ["GDAL_DRIVER_PATH"] == os.pathsep.join(["dirA", "dirB"]), (
            "the environment variable was not written"
        )
        assert ("GDAL_DRIVER_PATH", os.pathsep.join(["dirA", "dirB"])) in recorded, (
            f"GDAL's own config option was not set; calls were {recorded}"
        )

    @pytest.mark.parametrize("empty", [None, ""])
    def test_write_driver_path_clears_both_stores(self, monkeypatch, empty):
        """A falsy path removes the variable from both stores GDAL consults.

        Args:
            empty: The falsy value standing for "nothing to point at" — ``None`` or ``""``.

        Test scenario:
            When the composition yields nothing, popping only `os.environ` would leave a value
            written by an earlier Config() in this process still in force via the config option, so
            `_write_driver_path` clears both.
        """
        recorded: list[tuple] = []
        monkeypatch.setattr(
            config_module.gdal, "SetConfigOption", lambda *a: recorded.append(a)
        )
        monkeypatch.setenv("GDAL_DRIVER_PATH", "stale")
        cfg = object.__new__(Config)

        cfg._write_driver_path(empty)

        assert "GDAL_DRIVER_PATH" not in os.environ, (
            f"a stale path survived in the environment: {os.environ.get('GDAL_DRIVER_PATH')!r}"
        )
        assert ("GDAL_DRIVER_PATH", None) in recorded, (
            f"GDAL's own config option was not cleared; calls were {recorded}"
        )


class TestModuleDir:
    """Locating a companion's directory without importing it.

    Every test in `TestCompanionEntryPointScan` monkeypatches this helper, so its real body is
    exercised only here. It is the one place a companion package name is turned into a path, and
    it must never raise out of `import pyramids` whatever the installed metadata looks like.
    """

    def test_a_package_resolves_to_its_own_directory(self):
        """A regular package is located through its submodule search locations.

        Test scenario:
            `json` is a package, so `submodule_search_locations` is populated and the directory
            holding its `__init__.py` is returned.
        """
        found = _module_dir("json")

        assert found is not None, "a stdlib package must be locatable"
        assert found.name == "json", (
            f"expected the 'json' package directory, got {found}"
        )
        assert (found / "__init__.py").is_file(), f"not a package directory: {found}"

    def test_a_single_file_module_falls_back_to_its_parent(self):
        """A module that is not a package has no search locations, only an origin.

        Test scenario:
            `ast` is a single `ast.py`, so `submodule_search_locations` is empty and the parent of
            `spec.origin` is used instead. This is the `elif spec.origin` branch.
        """
        found = _module_dir("ast")

        assert found is not None, "a stdlib module must be locatable"
        assert (found / "ast.py").is_file(), (
            f"expected the directory containing ast.py, got {found}"
        )

    def test_a_missing_module_is_not_located(self):
        """A name nothing provides yields None rather than raising.

        Test scenario:
            `find_spec` returns None for an unknown top-level name, so the helper reports nothing
            found and the companion is skipped.
        """
        assert _module_dir("no_such_companion_xyz") is None, (
            "an unknown module must not resolve"
        )

    def test_a_missing_parent_package_is_swallowed(self):
        """A dotted name whose parent does not exist raises inside `find_spec`.

        Test scenario:
            `find_spec("no_such_pkg_xyz.sub")` raises `ModuleNotFoundError` (an `ImportError`).
            That must be caught, because a broken registration cannot be allowed to break
            `import pyramids`.
        """
        assert _module_dir("no_such_pkg_xyz.sub") is None, (
            "a missing parent package must not raise"
        )

    def test_a_value_error_from_find_spec_is_swallowed(self):
        """`find_spec` raises ValueError for a module whose `__spec__` is None.

        Test scenario:
            The probe is forced to raise `ValueError`; the helper must report nothing found rather
            than propagate. Patched rather than provoked, because the real trigger depends on
            interpreter state a test should not rely on.
        """
        import pyramids.base._gdal_plugins as module

        def boom(name):
            raise ValueError("__spec__ is None")

        original = module.find_spec
        module.find_spec = boom
        try:
            found = _module_dir("anything")
        finally:
            module.find_spec = original

        assert found is None, "a ValueError from find_spec must be swallowed"

    def test_a_namespace_package_without_a_location_is_not_located(self, monkeypatch):
        """A spec carrying neither search locations nor an origin yields nothing.

        Test scenario:
            Namespace packages can present an empty `submodule_search_locations` and a null
            `origin`. Neither branch can produce a path, so the helper returns None instead of
            constructing `Path(None)`.
        """

        class _Spec:
            submodule_search_locations = []
            origin = None

        monkeypatch.setattr(_gdal_plugins, "find_spec", lambda name: _Spec())

        assert _module_dir("ghost") is None, "a location-less spec must not resolve"


class TestEntryPointDir:
    """Turning one entry-point value into a plugin directory.

    The scan covers the common shapes; these are the edges it cannot reach.
    """

    def test_a_value_naming_no_module_resolves_to_nothing(self):
        """A value that is only a subdir has no package to anchor it.

        Test scenario:
            `":gdalplugins"` leaves the module name empty, so there is nothing to resolve against
            and the registration is ignored.
        """
        assert _entry_point_dir(":gdalplugins") is None, (
            "an anchorless value must not resolve"
        )

    def test_surrounding_whitespace_is_tolerated(self, monkeypatch, tmp_path):
        """Entry-point values are hand-written in TOML and may carry stray spaces.

        Test scenario:
            `"  pkg  :  sub  "` resolves exactly as `"pkg:sub"` would.
        """
        package = tmp_path / "fake_companion"
        (package / "sub").mkdir(parents=True)
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: package)

        assert _entry_point_dir("  fake_companion  :  sub  ") == package / "sub", (
            "whitespace around the module name or subdir must be ignored"
        )

    def test_an_empty_subdir_falls_back_to_the_default(self, monkeypatch, tmp_path):
        """A trailing colon with nothing after it means "use the default".

        Test scenario:
            `"pkg:"` is treated as `"pkg"`, resolving to `<pkg>/gdalplugins/`.
        """
        package = tmp_path / "fake_companion"
        (package / DEFAULT_PLUGIN_SUBDIR).mkdir(parents=True)
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: package)

        assert _entry_point_dir("fake_companion:") == package / DEFAULT_PLUGIN_SUBDIR, (
            "an empty subdir must fall back to the default"
        )

    def test_an_unusable_subdir_is_refused_rather_than_raised(
        self, monkeypatch, tmp_path
    ):
        """A value the OS cannot express must not escape `import pyramids`.

        Test scenario:
            An embedded null byte makes the join itself raise ValueError. Discovery runs inside
            `import pyramids`, where anything that escapes makes the package unimportable, so
            the registration is dropped instead. Triggered with a real unusable value rather
            than by patching `pathlib`, which would perturb the whole process.
        """
        package = tmp_path / "fake_companion"
        package.mkdir()
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: package)

        def boom(*args, **kwargs):
            raise ValueError("embedded null byte")

        # Injected rather than provoked: 3.13+ tolerates the values that make 3.11/3.12 raise
        # here, so a literal bad path would pass this test for the wrong reason.
        monkeypatch.setattr(_gdal_plugins.os.path, "normpath", boom)

        assert _entry_point_dir("fake_companion:sub") is None, (
            "an unusable subdir must be swallowed, not propagated"
        )

    def test_a_symlinked_plugin_directory_is_accepted(self, monkeypatch, tmp_path):
        """Containment is lexical, so a symlinked plugin tree still registers.

        Test scenario:
            Distro and conda packaging routinely symlink a shared plugin tree into a package
            directory. Resolving the join followed the link out of the package and refused it
            silently, which looked to a companion author like "my plugin is ignored".
        """
        package = tmp_path / "fake_companion"
        package.mkdir()
        real = tmp_path / "shared_plugins"
        real.mkdir()
        link = package / DEFAULT_PLUGIN_SUBDIR
        try:
            link.symlink_to(real, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("this platform/user cannot create a directory symlink")
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: package)

        assert _entry_point_dir("fake_companion") == link, (
            "a symlinked plugin directory must be accepted, and emitted as the link"
        )

    def test_a_file_where_the_directory_should_be_is_refused(
        self, monkeypatch, tmp_path
    ):
        """The target must be a directory; GDAL cannot scan a regular file.

        Test scenario:
            The companion ships `gdalplugins` as a file, so the registration is ignored.
        """
        package = tmp_path / "fake_companion"
        package.mkdir()
        (package / DEFAULT_PLUGIN_SUBDIR).write_text("", encoding="utf-8")
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: package)

        assert _entry_point_dir("fake_companion") is None, (
            "a file is not a plugin directory"
        )


class TestDeduplicationIsPathAware:
    """One directory, however it is spelled, appears once.

    The round-1 fix that admits `inherited` alongside `discovered` made this reachable: before
    it, the inherited value was dropped whenever discovery found anything, so the two spellings
    of the same directory could never meet. String equality then let both through, and GDAL
    scanned and `LoadLibrary`'d the same plugin directory twice on every conda/pixi install.
    """

    def test_separator_spellings_collapse(self, tmp_path: Path):
        """A conda activation script exports forward slashes; `pathlib` builds back-slashes.

        Test scenario:
            Both name the same directory, and both routinely reach the composition on Windows.
        """
        forward = str(tmp_path).replace(os.sep, "/")

        composed = compose_driver_path(
            bundled=None, discovered=tmp_path, inherited=forward
        )

        assert len(composed.split(os.pathsep)) == 1, (
            f"the same directory survived twice: {composed}"
        )

    def test_a_trailing_separator_collapses(self, tmp_path: Path):
        """`<dir>` and `<dir>/` are the same directory."""
        composed = compose_driver_path(
            bundled=None, discovered=tmp_path, inherited=str(tmp_path) + os.sep
        )

        assert len(composed.split(os.pathsep)) == 1, (
            f"a trailing separator defeated de-duplication: {composed}"
        )

    def test_the_original_spelling_is_what_is_emitted(self, tmp_path: Path):
        """Normalisation decides equality only; GDAL still gets the path as given.

        Test scenario:
            Emitting the normalised form would rewrite a user's own value behind their back.
        """
        composed = compose_driver_path(bundled=None, discovered=tmp_path)

        assert composed == str(tmp_path), (
            f"the emitted path was rewritten: {composed!r} != {str(tmp_path)!r}"
        )


class TestNothingEscapesDuringImport:
    """Defensive branches for interpreters and filesystems other than this one.

    `compose_driver_path` and the scan run inside `import pyramids`, so anything that escapes
    makes the package unimportable. Several of these paths cannot be provoked on 3.13+, which
    tolerates values that make 3.11/3.12 raise, so the failure is injected: a test that relied
    on a literal bad path would pass here for the wrong reason while the branch stayed dead.
    """

    def test_an_unreadable_candidate_is_skipped(self, monkeypatch, tmp_path: Path):
        """`Path.is_dir()` raising must not propagate out of the composition.

        Test scenario:
            On 3.11/3.12 `is_dir()` re-raises any OSError outside
            {ENOENT, ENOTDIR, EBADF, ELOOP}, so a permission-denied or dead-mount entry on an
            inherited GDAL_DRIVER_PATH raised straight out of `import pyramids`.
        """
        good = tmp_path / "good"
        good.mkdir()
        real_is_dir = Path.is_dir

        def selective(self, *args, **kwargs):
            if self.name == "unreadable":
                raise PermissionError("the mount went away")
            return real_is_dir(self, *args, **kwargs)

        monkeypatch.setattr(_gdal_plugins.Path, "is_dir", selective)

        composed = compose_driver_path(
            bundled=None, discovered=good, companions=[tmp_path / "unreadable"]
        )

        assert composed == str(good), (
            f"an unreadable entry should be skipped, not fatal; got {composed!r}"
        )

    def test_an_empty_path_entry_is_ignored(self, tmp_path: Path):
        """A stray separator yields empty entries, which are not directories.

        Test scenario:
            `GDAL_DRIVER_PATH=";"` or a trailing separator splits into empty strings. Passing
            one to `Path` would make it the current directory, quietly putting the CWD on
            GDAL's plugin path.
        """
        composed = compose_driver_path(
            bundled=None, inherited=os.pathsep.join(["", str(tmp_path), ""])
        )

        assert composed == str(tmp_path), (
            f"empty entries must be dropped, not resolved to the CWD: {composed!r}"
        )

    def test_an_unresolvable_duplicate_key_falls_back(
        self, monkeypatch, tmp_path: Path
    ):
        """`realpath` raising must not stop the composition.

        Test scenario:
            De-duplication normalises through `realpath`, which touches the filesystem. If it
            raises, the raw spelling is used as the key instead and the path still reaches GDAL.
        """

        def boom(*args, **kwargs):
            raise OSError("realpath on a dead mount")

        monkeypatch.setattr(_gdal_plugins.os.path, "realpath", boom)

        composed = compose_driver_path(bundled=None, discovered=tmp_path)

        assert composed == str(tmp_path), (
            f"the path must survive a failing realpath; got {composed!r}"
        )


class TestCompanionDirsReachTheWindowsDllSearchPath:
    """A companion plugin's own directory must be on `%PATH%` when GDAL loads it (#1841).

    GDAL loads a plugin from `GDAL_DRIVER_PATH` with a plain `LoadLibrary`, which resolves the
    plugin's *dependent* DLLs through `%PATH%` and the standard search order -- not
    through `os.add_dll_directory`, whose directories are only consulted under
    `LOAD_LIBRARY_SEARCH_USER_DIRS`, a flag GDAL's loader does not pass (the reason
    `_register_windows_dll_dirs` prepends to `%PATH%` as well as taking a handle). Windows has no
    `$ORIGIN`/`@loader_path`, so a runtime DLL shipped *beside* the plugin is invisible unless its
    directory is on the path, and the load fails with error 126 naming the plugin rather than the
    dependency it could not find.

    Core composes companion directories onto `GDAL_DRIVER_PATH` and `AllRegister`s them without
    importing the companion distribution (#1810 containment), so the companion gets no import-time
    hook to configure this itself -- core is the only place that can.

    These run on every platform: the helper's `sys.platform` guard and `os.add_dll_directory` are
    both patched, so the `%PATH%` contract is asserted on Linux and macOS too rather than skipped
    where the behaviour cannot be observed natively.
    """

    @staticmethod
    def _fake_windows(monkeypatch) -> list[str]:
        """Make the helper take its Windows branch anywhere, and record the handles it requests.

        Returns the list each `os.add_dll_directory` call appends its argument to.
        """
        added: list[str] = []
        monkeypatch.setattr(_bootstrap, "_COMPANION_DLL_HANDLES", [])
        monkeypatch.setattr(_bootstrap, "_COMPANION_DLL_DIRS_REGISTERED", set())
        monkeypatch.setattr(_bootstrap.sys, "platform", "win32")
        monkeypatch.setattr(
            _bootstrap.os,
            "add_dll_directory",
            lambda path: added.append(path) or _DummyHandle(),
            raising=False,
        )
        return added

    def test_each_companion_dir_is_prepended_to_path(self, monkeypatch, tmp_path):
        """Every companion directory lands on `%PATH%`, which is what `LoadLibrary` reads.

        Test scenario:
            Two companion directories are handed to the helper. Without the fix neither reaches
            `%PATH%` and the plugin's sibling runtime DLLs cannot be resolved at load.
        """
        first = tmp_path / "first"
        second = tmp_path / "second"
        first.mkdir()
        second.mkdir()
        monkeypatch.setenv("PATH", "/existing")
        self._fake_windows(monkeypatch)

        _bootstrap.register_companion_dll_dirs((first, second))

        parts = os.environ["PATH"].split(os.pathsep)
        assert str(first) in parts, (
            f"{first} is not on %PATH%, so a runtime DLL shipped beside the plugin cannot be "
            f"resolved when AllRegister LoadLibrary's it (#1841)"
        )
        assert str(second) in parts
        assert "/existing" in parts, (
            "the inherited PATH must be preserved, not replaced"
        )

    def test_a_handle_is_taken_so_the_directory_outlives_the_call(
        self, monkeypatch, tmp_path
    ):
        """`add_dll_directory` is also called, matching `_register_windows_dll_dirs`.

        Test scenario:
            The handle is not what fixes a GDAL-loaded plugin -- `%PATH%` is -- but it is taken for
            the same reason core takes one for its own libs dir: a ctypes-style load of the same
            directory does honour it. Dropping the call silently narrows that.
        """
        companion = tmp_path / "companion"
        companion.mkdir()
        monkeypatch.setenv("PATH", "")
        added = self._fake_windows(monkeypatch)

        _bootstrap.register_companion_dll_dirs((companion,))

        assert added == [str(companion)]

    def test_a_repeat_registration_takes_no_second_handle(self, monkeypatch, tmp_path):
        """A directory already registered is skipped entirely on the next `Config()`.

        Test scenario:
            More than one `Config` per process is normal here -- the suite builds several and
            `config.py` says so outright -- so without a registry of what has already been
            registered the module-level handle list grows by `len(companion_dirs)` on every
            construction, and the process DLL search list collects duplicate entries. The
            `%PATH%` guard alone does not prevent that: it is checked after the handle is taken.
        """
        companion = tmp_path / "companion"
        companion.mkdir()
        monkeypatch.setenv("PATH", "")
        added = self._fake_windows(monkeypatch)

        _bootstrap.register_companion_dll_dirs((companion,))
        _bootstrap.register_companion_dll_dirs((companion,))

        assert added == [str(companion)], (
            f"expected one handle for a directory registered twice, got {len(added)}"
        )
        assert len(_bootstrap._COMPANION_DLL_HANDLES) == 1

    def test_a_dir_already_on_path_still_gets_its_handle(self, monkeypatch, tmp_path):
        """A conda activation having put the dir on `%PATH%` must not cost it its handle.

        Test scenario:
            This is why the registry is a separate check rather than folding the handle inside
            the `%PATH%` guard: the directory can already be on `%PATH%` for reasons that have
            nothing to do with this function, and it still needs registering once.
        """
        companion = tmp_path / "companion"
        companion.mkdir()
        monkeypatch.setenv("PATH", str(companion))
        added = self._fake_windows(monkeypatch)

        _bootstrap.register_companion_dll_dirs((companion,))

        assert added == [str(companion)]

    def test_a_directory_already_on_path_is_not_duplicated(self, monkeypatch, tmp_path):
        """Re-registering is idempotent, so repeated `Config()` cannot grow `%PATH%` without bound.

        Test scenario:
            The test suite and any host calling `Config(level=...)` after import construct more
            than one `Config`, so the helper runs repeatedly in one process.
        """
        companion = tmp_path / "companion"
        companion.mkdir()
        monkeypatch.setenv("PATH", str(companion))
        self._fake_windows(monkeypatch)

        _bootstrap.register_companion_dll_dirs((companion,))

        assert os.environ["PATH"].split(os.pathsep).count(str(companion)) == 1

    def test_it_no_ops_off_windows(self, monkeypatch, tmp_path):
        """Nothing is touched on Linux or macOS, where siblings resolve via rpath.

        Test scenario:
            The guard is what keeps this additive. Linux and macOS resolve a plugin's siblings
            through `$ORIGIN`/`@loader_path`, so prepending to `PATH` there would change an
            environment every subprocess inherits for no benefit.
        """
        companion = tmp_path / "companion"
        companion.mkdir()
        monkeypatch.setenv("PATH", "/existing")
        monkeypatch.setattr(_bootstrap.sys, "platform", "linux")

        _bootstrap.register_companion_dll_dirs((companion,))

        assert os.environ["PATH"] == "/existing"

    def test_no_companions_is_a_no_op(self, monkeypatch):
        """An install with no companion distribution leaves `%PATH%` exactly as it was."""
        monkeypatch.setenv("PATH", "/existing")
        self._fake_windows(monkeypatch)

        _bootstrap.register_companion_dll_dirs(())

        assert os.environ["PATH"] == "/existing"

    def test_config_registers_the_companion_dirs_it_is_about_to_load(
        self, monkeypatch, tmp_path
    ):
        """`Config()` wires the companion dirs through the helper before `AllRegister` runs them.

        Test scenario:
            The unit tests above pin the helper; this pins that the helper is actually reached from
            the registration path, which is the half a reader cannot verify from the helper alone.
            Asserting the call order matters: `AllRegister` is the earliest point at which GDAL
            can load a plugin, so registering after it risks being too late. (For a deferred
            plugin the full load lands later still, at first use; before `AllRegister` is correct
            for either kind.)
        """
        bundled = tmp_path / "bundled"
        bundled.mkdir()
        companion_pkg = tmp_path / "companion_pkg"
        companion = companion_pkg / DEFAULT_PLUGIN_SUBDIR
        companion.mkdir(parents=True)
        events: list[str] = []

        monkeypatch.delenv("PYRAMIDS_KEEP_GDAL_ENV", raising=False)
        monkeypatch.setattr(
            Config, "_bundled_plugin_dir", staticmethod(lambda: bundled)
        )
        monkeypatch.setattr(Config, "dynamic_env_variables", lambda self: None)
        monkeypatch.setattr(_gdal_plugins, "_module_dir", lambda name: companion_pkg)
        monkeypatch.setattr(
            _gdal_plugins,
            "entry_points",
            lambda group: [_FakeEntryPoint("companion", "companionpkg")],
        )
        clear_companion_plugin_dir_cache()
        monkeypatch.setattr(
            config_module,
            "register_companion_dll_dirs",
            lambda dirs: events.append(f"register:{[str(d) for d in dirs]}"),
        )
        monkeypatch.setattr(
            config_module.gdal, "AllRegister", lambda: events.append("AllRegister")
        )
        # Keep the composed path out of the rest of the session, the way every sibling
        # `Config`-constructing test in this file does: `SetConfigOption` is a real call into
        # GDAL that `monkeypatch` cannot undo, and `GDAL_DRIVER_PATH` is not covered by any
        # autouse fixture (`tests/conftest.py` isolates the companion cache and `GDAL_DATA`,
        # not this one). See the same reasoning spelled out at the top of this file.
        monkeypatch.setattr(config_module.gdal, "SetConfigOption", lambda *a: None)
        monkeypatch.delenv("GDAL_DRIVER_PATH", raising=False)

        Config()

        assert f"register:{[str(companion)]}" in events, (
            f"Config() did not put the companion dirs on the DLL search path; events={events}"
        )
        assert events.index(f"register:{[str(companion)]}") < events.index(
            "AllRegister"
        ), (
            f"the dirs must be registered BEFORE AllRegister, the earliest point GDAL can load "
            f"a plugin; events={events}"
        )
