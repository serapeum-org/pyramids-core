"""Unit tests for pyramids.base._bootstrap (vendored-osgeo activation).

Focus: the curl CA-bundle wiring added for issue #412. The bootstrap must
re-point GDAL / PROJ / libcurl at the cacert.pem vendored into the wheel,
without clobbering a user/system override (the setdefault contract).
"""

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
import types
from pathlib import Path, PurePosixPath

import pyramids
import pytest
from osgeo import gdal

from pyramids.base import _bootstrap
from pyramids.base._bootstrap import activate_vendored_osgeo, host_gdal_preloaded

pytestmark = pytest.mark.core

_CA_ENV_VARS = (
    "GDAL_HTTP_CAINFO",
    "PROJ_CURL_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "SSL_CERT_FILE",
)

# Env vars the driver-path / data-dir logic touches, plus the opt-out.
_GDAL_ENV_VARS = (
    "GDAL_DRIVER_PATH",
    "GDAL_DATA",
    "PROJ_DATA",
    "PROJ_LIB",
    "PYRAMIDS_KEEP_GDAL_ENV",
    "PYRAMIDS_MANAGE_GDAL_ENV",
)


@pytest.fixture
def vendored_pkg(tmp_path: Path):
    """Build a fake vendored-wheel package dir (ABI-matching _gdal ext).

    Yields the package dir. `with_ca` controls whether the cacert.pem is
    present so individual tests can toggle it.
    """

    def _build(with_ca: bool = False, with_plugins: bool = False) -> Path:
        osgeo = tmp_path / "_vendor" / "osgeo"
        osgeo.mkdir(parents=True)
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        (osgeo / f"_gdal{ext_suffix}").touch()
        if with_ca:
            ssl_dir = tmp_path / "_data" / "ssl"
            ssl_dir.mkdir(parents=True)
            (ssl_dir / "cacert.pem").write_text("# fake bundle\n", encoding="utf-8")
        if with_plugins:
            plugins = tmp_path / "_data" / "gdalplugins"
            plugins.mkdir(parents=True)
            (plugins / "gdal_netCDF.so").touch()
        return tmp_path

    return _build


@pytest.fixture(autouse=True)
def _isolate_env_and_syspath():
    """Snapshot the CA env vars + sys.path; restore after each test.

    activate_vendored_osgeo mutates os.environ (via setdefault) and
    inserts the vendor dir into sys.path — both are process-global, so
    restore them to keep tests order-independent.
    """
    tracked = _CA_ENV_VARS + _GDAL_ENV_VARS
    saved_env = {k: os.environ.get(k) for k in tracked}
    saved_path = list(sys.path)
    for k in tracked:
        os.environ.pop(k, None)
    yield
    for k, v in saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    sys.path[:] = saved_path


class TestCaBundle:
    """CA-bundle env wiring (#412)."""

    def test_sets_all_ca_vars_to_bundled_cert(self, vendored_pkg):
        """All CA env vars point at the vendored cacert.pem when present.

        Test scenario:
            A vendored package dir ships _data/ssl/cacert.pem; activation
            sets every CA env var to that file.
        """
        pkg = vendored_pkg(with_ca=True)
        expected = str(pkg / "_data" / "ssl" / "cacert.pem")

        assert activate_vendored_osgeo(pkg) is True
        for var in _CA_ENV_VARS:
            assert os.environ.get(var) == expected, f"{var} not pointed at bundle"

    def test_does_not_override_user_setting(self, vendored_pkg):
        """A pre-set CA var wins over the bundled cert (setdefault contract).

        Test scenario:
            CURL_CA_BUNDLE is already set; activation leaves it untouched
            while still setting the unset vars.
        """
        pkg = vendored_pkg(with_ca=True)
        os.environ["CURL_CA_BUNDLE"] = "/etc/ssl/certs/ca-certificates.crt"

        activate_vendored_osgeo(pkg)

        assert os.environ["CURL_CA_BUNDLE"] == "/etc/ssl/certs/ca-certificates.crt"
        assert os.environ["GDAL_HTTP_CAINFO"] == str(
            pkg / "_data" / "ssl" / "cacert.pem"
        )

    def test_no_ca_vars_when_cert_absent(self, vendored_pkg):
        """No CA var is set when the wheel ships no cacert.pem.

        Test scenario:
            A vendored package dir without _data/ssl/cacert.pem activates
            (the osgeo ext is present) but sets none of the CA env vars.
        """
        pkg = vendored_pkg(with_ca=False)

        assert activate_vendored_osgeo(pkg) is True
        for var in _CA_ENV_VARS:
            assert var not in os.environ, f"{var} should be unset without a bundle"


class TestDriverPath:
    """GDAL_DRIVER_PATH override for the bundled, version-locked plugins (#465)."""

    def test_sets_driver_path_when_unset(self, vendored_pkg):
        """GDAL_DRIVER_PATH points at the bundled plugin dir when unset.

        Test scenario:
            A vendored package dir ships _data/gdalplugins; activation
            with no inherited GDAL_DRIVER_PATH sets it to that dir.
        """
        pkg = vendored_pkg(with_plugins=True)
        expected = str(pkg / "_data" / "gdalplugins")

        assert activate_vendored_osgeo(pkg) is True
        assert os.environ["GDAL_DRIVER_PATH"] == expected

    def test_overrides_inherited_driver_path(self, vendored_pkg):
        """A conda-style inherited GDAL_DRIVER_PATH is FORCED to the bundle.

        Test scenario:
            GDAL_DRIVER_PATH is pre-set to a foreign dir (as an activated
            conda env exports it). Because the bundled plugins are
            ABI-locked to the bundled libgdal, activation overrides it
            rather than honoring the inherited value (#465).
        """
        pkg = vendored_pkg(with_plugins=True)
        os.environ["GDAL_DRIVER_PATH"] = "/opt/conda/envs/x/lib/gdalplugins"

        activate_vendored_osgeo(pkg)

        assert os.environ["GDAL_DRIVER_PATH"] == str(pkg / "_data" / "gdalplugins")

    def test_opt_out_keeps_inherited_driver_path(self, vendored_pkg):
        """PYRAMIDS_KEEP_GDAL_ENV=1 restores the old setdefault behavior.

        Test scenario:
            With the opt-out set, a pre-set GDAL_DRIVER_PATH is preserved.
        """
        pkg = vendored_pkg(with_plugins=True)
        os.environ["PYRAMIDS_KEEP_GDAL_ENV"] = "1"
        os.environ["GDAL_DRIVER_PATH"] = "/opt/conda/envs/x/lib/gdalplugins"

        activate_vendored_osgeo(pkg)

        assert os.environ["GDAL_DRIVER_PATH"] == "/opt/conda/envs/x/lib/gdalplugins"

    def test_data_dirs_still_respect_user_override(self, vendored_pkg):
        """GDAL_DATA / PROJ_DATA keep setdefault semantics (not forced).

        Test scenario:
            A pre-set GDAL_DATA is left untouched even though the driver
            path is forced — the data dirs are version-tolerant and the
            override contract for them is intentional.
        """
        pkg = vendored_pkg(with_plugins=True)
        (pkg / "_data" / "gdal_data").mkdir(parents=True)
        (pkg / "_data" / "proj_data").mkdir(parents=True)
        os.environ["GDAL_DATA"] = "/custom/gdal_data"

        activate_vendored_osgeo(pkg)

        assert os.environ["GDAL_DATA"] == "/custom/gdal_data"
        assert os.environ["PROJ_DATA"] == str(pkg / "_data" / "proj_data")
        assert os.environ["GDAL_DRIVER_PATH"] == str(pkg / "_data" / "gdalplugins")


class TestHostManaged:
    """Host-aware opt-out: pyramids leaves a host application's GDAL env alone (#1588)."""

    def test_host_gdal_preloaded_reflects_module_flag(self, monkeypatch):
        """host_gdal_preloaded() returns the import-time _HOST_GDAL_PRELOADED capture.

        Test scenario:
            Flipping the module-level flag flips what the accessor reports — the capture is
            the single source of truth for "a host imported osgeo first".
        """
        monkeypatch.setattr(_bootstrap, "_HOST_GDAL_PRELOADED", True)
        assert host_gdal_preloaded() is True, (
            "should report host-preloaded when flag is True"
        )
        monkeypatch.setattr(_bootstrap, "_HOST_GDAL_PRELOADED", False)
        assert host_gdal_preloaded() is False, (
            "should report not-preloaded when flag is False"
        )

    def test_activate_skips_when_env_opt_out(self, monkeypatch, vendored_pkg):
        """PYRAMIDS_MANAGE_GDAL_ENV=0 makes activation a no-op: driver path + sys.path untouched.

        Test scenario:
            A full vendored wheel is present, but the embedder opted out via the env var, so
            activation returns False and leaves the host's GDAL_DRIVER_PATH and sys.path as-is.
        """
        monkeypatch.setattr(_bootstrap, "_HOST_GDAL_PRELOADED", False)
        monkeypatch.setenv("PYRAMIDS_MANAGE_GDAL_ENV", "0")
        pkg = vendored_pkg(with_plugins=True)
        monkeypatch.setenv("GDAL_DRIVER_PATH", "/host/gdalplugins")
        before_path = list(sys.path)
        assert activate_vendored_osgeo(pkg) is False, (
            "activation must be skipped when host-managed"
        )
        assert os.environ["GDAL_DRIVER_PATH"] == "/host/gdalplugins", (
            "driver path must be untouched"
        )
        assert sys.path == before_path, (
            "vendor dir must not be inserted when host-managed"
        )

    def test_activate_skips_when_host_preloaded(self, monkeypatch, vendored_pkg):
        """Auto-detection: a host osgeo preloaded makes activation a no-op (no env writes).

        Test scenario:
            No env override is set, but osgeo was imported before pyramids. Activation is
            skipped, so neither GDAL_DRIVER_PATH nor the CA-bundle vars are written.
        """
        monkeypatch.delenv("PYRAMIDS_MANAGE_GDAL_ENV", raising=False)
        monkeypatch.setattr(_bootstrap, "_HOST_GDAL_PRELOADED", True)
        monkeypatch.setattr(_bootstrap, "_HOST_GDAL_ENV_PRESENT", True)
        pkg = vendored_pkg(with_plugins=True, with_ca=True)
        monkeypatch.setenv("GDAL_DRIVER_PATH", "/host/gdalplugins")
        assert activate_vendored_osgeo(pkg) is False, (
            "activation must be skipped when host-preloaded"
        )
        assert os.environ["GDAL_DRIVER_PATH"] == "/host/gdalplugins", (
            "driver path must be untouched"
        )
        for var in _CA_ENV_VARS:
            assert var not in os.environ, f"{var} must stay unset when host-managed"

    def test_managed_activates_when_no_host(self, monkeypatch, vendored_pkg):
        """No host and no opt-out: activation proceeds and forces the bundled driver path.

        Test scenario:
            The standalone path — nothing preloaded osgeo and no override — still activates
            the vendored tree exactly as before, confirming the gate does not regress it.
        """
        monkeypatch.delenv("PYRAMIDS_MANAGE_GDAL_ENV", raising=False)
        monkeypatch.setattr(_bootstrap, "_HOST_GDAL_PRELOADED", False)
        pkg = vendored_pkg(with_plugins=True)
        assert activate_vendored_osgeo(pkg) is True, (
            "standalone activation must still proceed"
        )
        assert os.environ["GDAL_DRIVER_PATH"] == str(pkg / "_data" / "gdalplugins")

    def test_suite_imports_pyramids_before_osgeo(self):
        """Guard: the suite must import pyramids before osgeo, or auto-detection flips it host-managed.

        The module-level capture is only `False` because the root `tests/conftest.py` imports
        pyramids (hence `_bootstrap`) before any `from osgeo import ...`. If a future reflow or a new
        top-level conftest/plugin imported osgeo first, `_HOST_GDAL_PRELOADED` would flip to True and
        the whole GDAL-dependent suite could silently run host-managed. This reads the real captured
        value (not a monkeypatched one) so that regression fails loudly here (#1588 review L4).
        """
        assert host_gdal_preloaded() is False, (
            "osgeo was imported before pyramids in the test session; keep the conftest ordering "
            "(import pyramids before `from osgeo import ...`)"
        )


class TestHostEnvCapture:
    """The import-time `_HOST_GDAL_ENV_PRESENT` capture probes only GDAL driver/data vars (#1588 L1-L3)."""

    @pytest.mark.parametrize(
        "env, expected",
        [
            ({}, False),
            ({"GDAL_DATA": "/x"}, True),
            ({"GDAL_DRIVER_PATH": "/x"}, True),
            ({"PROJ_LIB": "/x"}, False),
            ({"GDAL_DATA": ""}, True),
        ],
    )
    def test_capture_probes_gdal_driver_data_only(self, env, expected):
        """A fresh interpreter reads host-env presence from GDAL_DRIVER_PATH/GDAL_DATA only, not PROJ_*.

        Spawns a clean child with the three vars stripped then the parametrized ones set, imports
        `_bootstrap`, and prints the captured flag. Proves PROJ_LIB alone does not qualify (L3) and an
        explicit empty GDAL_DATA still does (L2, membership not truthiness).
        """
        stripped = {
            k: v
            for k, v in os.environ.items()
            if k not in ("GDAL_DRIVER_PATH", "GDAL_DATA", "PROJ_LIB")
        }
        stripped.update(env)
        code = "import pyramids.base._bootstrap as b; print(b._HOST_GDAL_ENV_PRESENT)"
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=stripped
        )
        got = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
        assert got == str(expected), (
            f"env={env}: expected {expected}, got {got!r}; stderr={out.stderr[-300:]}"
        )


class TestGlobalSymbolVisibility:
    """libgdal's symbols can be published on demand so GDAL-dlopened plugins bind (#1813)."""

    def test_importing_pyramids_does_not_promote_anything(self):
        """`import pyramids` must leave the dlopen scope and the vector stack alone.

        Test scenario:
            Promoting during import is what broke PROJ: anything loaded afterwards resolved
            `proj_*` against libgdal's libproj rather than pyproj's bundled one, so CRS lookups
            died with `no database context specified`, and the mitigation (pre-importing the
            vector stack from `base`) violated the layering guard in
            `test_base_does_not_import_feature.py`. Promotion is therefore opt-in: a fresh
            interpreter must import pyramids with the flags untouched, pyproj still able to build
            a CRS, and geopandas not dragged in by the bootstrap.
        """
        code = (
            "import sys\n"
            "before = getattr(sys, 'getdlopenflags', lambda: None)()\n"
            "import pyramids\n"
            "after = getattr(sys, 'getdlopenflags', lambda: None)()\n"
            "import pyproj\n"
            "print(before == after, pyproj.CRS.from_epsg(4326).to_epsg())\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert out.returncode == 0, (
            f"import pyramids failed: stderr={out.stderr[-400:]}"
        )
        got = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
        assert got == "True 4326", (
            "importing pyramids must not change the dlopen flags and must leave pyproj able to "
            f"resolve EPSG:4326; expected 'True 4326', got {got!r}; stderr={out.stderr[-300:]}"
        )

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"),
        reason="promotion is Linux-only: macOS host-resolves, Windows PE binds by DLL name",
    )
    def test_promoting_publishes_libgdal_to_the_global_scope(self):
        """On Linux the helper makes libgdal's symbols reachable through the global handle.

        Test scenario:
            This is the property a GDAL-dlopened plugin needs: before the call libgdal is
            `RTLD_LOCAL` and private to `osgeo._gdal`, so `ctypes.CDLL(None)` cannot see
            `GDALAllRegister`; after it the symbol resolves. `CDLL(None)` opens the main program
            with global scope, which is the same scope the plugin's relocations are resolved
            against.
        """
        code = (
            "import ctypes, pyramids\n"
            "from pyramids.base._bootstrap import promote_gdal_symbols\n"
            "before = hasattr(ctypes.CDLL(None), 'GDALAllRegister')\n"
            "ok = promote_gdal_symbols()\n"
            "after = hasattr(ctypes.CDLL(None), 'GDALAllRegister')\n"
            "print(before, ok, after)\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert out.returncode == 0, f"probe failed: stderr={out.stderr[-400:]}"
        got = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
        assert got == "False True True", (
            "libgdal must be private before the call and global after it; expected "
            f"'False True True', got {got!r}; stderr={out.stderr[-300:]}"
        )

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"),
        reason="promotion is Linux-only",
    )
    def test_promoting_leaves_pyproj_working(self):
        """Promotion after import does not re-bind modules that are already loaded.

        Test scenario:
            CPython always adds `RTLD_NOW` when loading an extension, so pyproj bound its own
            bundled libproj eagerly at import and a later promotion cannot retarget it. This is
            the whole reason the on-demand form needs no pre-binding, so it is pinned: import
            pyproj, promote, then resolve a CRS that previously returned
            `no database context specified`.
        """
        code = (
            "import pyproj, pyramids\n"
            "from pyramids.base._bootstrap import promote_gdal_symbols\n"
            "promote_gdal_symbols()\n"
            "print(pyproj.CRS.from_epsg(4326).to_epsg())\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert out.returncode == 0, f"probe failed: stderr={out.stderr[-400:]}"
        got = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
        assert got == "4326", (
            f"pyproj must still resolve EPSG:4326 after promotion; got {got!r}; "
            f"stderr={out.stderr[-300:]}"
        )

    def test_promotion_declines_off_linux_and_under_a_host(self, monkeypatch):
        """Both opt-outs decline without touching the process.

        Test scenario:
            macOS and Windows need no promotion, and a host-managed GDAL environment (#1588)
            must keep its process-global state -- `PYRAMIDS_MANAGE_GDAL_ENV=0` is therefore the
            documented way to switch the promotion off. Neither path may reach `ctypes`.
        """
        monkeypatch.setattr(
            _bootstrap, "_resident_libgdal_path", lambda: "/should/not/be/used"
        )
        monkeypatch.setattr(sys, "platform", "darwin")
        assert _bootstrap.promote_gdal_symbols() is False, "macOS must decline"
        monkeypatch.setattr(sys, "platform", "win32")
        assert _bootstrap.promote_gdal_symbols() is False, "Windows must decline"
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(_bootstrap, "gdal_env_is_host_managed", lambda: True)
        assert _bootstrap.promote_gdal_symbols() is False, (
            "a host-managed GDAL environment must decline"
        )

    def test_promotion_declines_when_no_libgdal_is_mapped(self, monkeypatch):
        """With nothing to promote the helper reports `False` rather than raising.

        Test scenario:
            `_resident_libgdal_path` returns `None` when no libgdal is mapped, which is the
            state before anything imports `osgeo`. The helper must treat that as "nothing to
            do".
        """
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(_bootstrap, "gdal_env_is_host_managed", lambda: False)
        monkeypatch.setattr(_bootstrap, "_resident_libgdal_path", lambda: None)
        assert _bootstrap.promote_gdal_symbols() is False, (
            "no resident libgdal means nothing to promote"
        )

    def test_the_resident_path_is_read_from_the_process_map(
        self, monkeypatch, tmp_path
    ):
        """The libgdal path comes from `/proc/self/maps`, matching any soname spelling.

        Test scenario:
            The soname is the one thing that cannot be relied on -- a repaired wheel carries a
            content-hashed `libgdal-<hash>.so.*` while conda ships `libgdal.so.<ver>`. The
            reader must pick either out of a maps file and ignore unrelated mappings. The
            linkage probe is switched off so the map really is what answers: on Linux it would
            otherwise resolve the live libgdal and the synthetic map would never be consulted.
        """
        maps = tmp_path / "maps"
        maps.write_text(
            "7f00-7f01 r--p 00000000 00:1b 1 /usr/lib/libc.so.6\n"
            "7f02-7f03 r-xp 00000000 00:1b 2 /opt/env/lib/libgdal-58beb45a.so.39.3.13.3\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(
            "builtins.open", lambda *a, **k: maps.open(encoding="utf-8")
        )
        monkeypatch.setattr(_bootstrap, "_linked_libgdal_path", lambda: None)
        assert (
            _bootstrap._resident_libgdal_path()
            == "/opt/env/lib/libgdal-58beb45a.so.39.3.13.3"
        ), "the hashed wheel soname must be found in the process map"

    def test_the_resident_path_prefers_cores_own_vendored_libgdal(
        self, tmp_path, monkeypatch
    ):
        """With two libgdals mapped, the reader must return core's own, not the first in the map.

        Test scenario:
            The production process maps more than one libgdal: core's vendored copy and the
            separate, older one `pyogrio` vendors into its own wheel (verified on PyPI as
            `libgdal-253d08a6.so.38.3.12.4` against core's `libgdal-58beb45a.so.39.3.13.3`).
            Importing the `pyramids.lazy_support` facade pulls pyogrio in, so by the time a
            plugin host promotes, both are resident. Promoting pyogrio's publishes a GDAL that
            does not export the symbols a plugin built against core's GDAL needs, and the plugin
            stays unloadable. The map order here puts pyogrio's first, which is what a
            first-match reader would wrongly select.
        """
        site = "/venv/lib/python3.12/site-packages"
        core_libs = f"{site}/pyramids_core.libs"
        core = f"{core_libs}/libgdal-58beb45a.so.39.3.13.3"
        other = f"{site}/pyogrio.libs/libgdal-253d08a6.so.38.3.12.4"
        maps = tmp_path / "maps"
        maps.write_text(
            "7f00-7f01 r--p 00000000 00:1b 1 /usr/lib/libc.so.6\n"
            f"7f02-7f03 r-xp 00000000 00:1b 2 {other}\n"
            f"7f04-7f05 r-xp 00000000 00:1b 3 {core}\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(
            "builtins.open", lambda *a, **k: maps.open(encoding="utf-8")
        )
        monkeypatch.setattr(
            _bootstrap, "_core_native_dirs", lambda: (PurePosixPath(core_libs),)
        )
        monkeypatch.setattr(_bootstrap, "_linked_libgdal_path", lambda: None)
        assert _bootstrap._resident_libgdal_path() == core, (
            "core's own vendored libgdal must win over an unrelated copy that maps earlier; "
            "promoting pyogrio's older GDAL leaves a core-built plugin with undefined symbols"
        )

    def test_the_resident_path_falls_back_to_first_match_without_a_core_copy(
        self, tmp_path, monkeypatch
    ):
        """Where core vendors nothing (conda), the single mapped libgdal is still returned.

        Test scenario:
            A conda-forge layout has no `pyramids_core.libs/`; core links the one shared
            `libgdal.so.<ver>` the environment provides, and that copy is the right one. The
            preference for core's own directory must therefore degrade to the previous
            first-match behaviour rather than returning `None` and silently disabling promotion.
        """
        maps = tmp_path / "maps"
        maps.write_text(
            "7f00-7f01 r--p 00000000 00:1b 1 /usr/lib/libc.so.6\n"
            "7f02-7f03 r-xp 00000000 00:1b 2 /opt/conda/lib/libgdal.so.39.3.13.3\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(
            "builtins.open", lambda *a, **k: maps.open(encoding="utf-8")
        )
        monkeypatch.setattr(
            _bootstrap, "_core_native_dirs", lambda: (PurePosixPath("/venv/absent"),)
        )
        monkeypatch.setattr(_bootstrap, "_linked_libgdal_path", lambda: None)
        assert (
            _bootstrap._resident_libgdal_path() == "/opt/conda/lib/libgdal.so.39.3.13.3"
        ), (
            "a conda layout vendors no core copy, so the one mapped libgdal must still be used"
        )

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"),
        reason="the process map and dladdr are Linux-only",
    )
    def test_the_selected_libgdal_is_the_one_core_itself_uses(self):
        """End to end: after the facade pulls pyogrio in, the pick still matches core's GDAL.

        Test scenario:
            This is the production shape of #1870 and the one the unit tests can only simulate.
            Importing `pyramids.lazy_support` loads `pyogrio`, which on a PyPI layout maps a
            second, older libgdal of its own. The selected library must still be the one
            `osgeo._gdal` is bound to, and the oracle is its own version string: a wrongly
            selected copy reports a different `RELEASE_NAME` (pyogrio ships 3.12.4 against
            core's 3.13.3), which is exactly the mismatch that leaves a core-built plugin with
            undefined symbols. On a conda layout only one libgdal is mapped and the assertion
            degenerates to confirming it is still found -- so this runs on every Linux leg.
        """
        code = (
            "import ctypes, pyramids, pyramids.lazy_support\n"
            "from osgeo import gdal\n"
            "from pyramids.base import _bootstrap\n"
            "def release(path):\n"
            "    lib = ctypes.CDLL(path)\n"
            "    lib.GDALVersionInfo.restype = ctypes.c_char_p\n"
            "    return lib.GDALVersionInfo(b'RELEASE_NAME').decode()\n"
            "mapped = _bootstrap._mapped_libgdal_paths()\n"
            "chosen = _bootstrap._resident_libgdal_path()\n"
            "releases = sorted({release(path) for path in mapped})\n"
            "print(len(mapped), gdal.VersionInfo('RELEASE_NAME') == release(chosen), "
            "len(releases), chosen)\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert out.returncode == 0, f"probe failed: stderr={out.stderr[-400:]}"
        mapped, matches, releases, chosen = (
            out.stdout.strip().splitlines()[-1].split(maxsplit=3)
        )
        assert int(mapped) >= 1, (
            f"the facade import must leave at least one libgdal mapped, saw {mapped}"
        )
        assert matches == "True", (
            f"the selected libgdal is not the GDAL core is bound to; {mapped} libgdal(s) mapped "
            f"reporting {releases} distinct release(s); selected {chosen}"
        )
        if int(releases) < 2:
            pytest.skip(
                f"only {releases} GDAL release among {mapped} mapped libgdal(s) -- this leg "
                "shares one build (conda), so the selection cannot be discriminated here"
            )

    def test_core_native_dirs_names_the_bundled_native_layouts(self):
        """The owned-directory set is exactly where core ships its own GDAL natives.

        Test scenario:
            Selection step 2 can only prefer core's copy if it knows where core keeps it, and the
            answer is the two directories `_register_windows_dll_dirs` already iterates:
            auditwheel and delvewheel put natives beside the package in
            `<site-packages>/pyramids_core.libs/`, and the older convention used
            `pyramids/.libs/`. `pyramids/_vendor/` is deliberately absent -- it carries the SWIG
            Python bindings, never libgdal, so listing it would only add a candidate that cannot
            match. The expected anchor is derived from the imported package rather than from
            `__file__`, so this still fails if the module moves relative to the package.
        """
        dirs = _bootstrap._core_native_dirs()
        names = [directory.name for directory in dirs]
        assert names == ["pyramids_core.libs", ".libs"], (
            f"expected the two bundled-native layouts, got {names}"
        )
        package = PurePosixPath(Path(pyramids.__path__[0]).resolve().as_posix())
        assert dirs == (package.parent / "pyramids_core.libs", package / ".libs"), (
            f"the candidates must be anchored on the pyramids package at {package}, got {dirs}"
        )

    def test_the_linkage_probe_declines_off_linux(self, monkeypatch):
        """`dladdr` is a POSIX interface, so the probe reports nothing on other platforms.

        Test scenario:
            macOS host-resolves through its two-level namespace and Windows binds by DLL name, so
            neither needs the promotion this feeds. The probe must decline rather than raise, and
            leave selection to the map-reading steps.
        """
        monkeypatch.setattr(sys, "platform", "darwin")
        assert _bootstrap._linked_libgdal_path() is None, (
            "the linkage probe must decline off Linux instead of raising"
        )

    def test_the_linkage_probe_declines_without_the_gdal_binding(self, monkeypatch):
        """With `osgeo._gdal` unimported there is no handle to interrogate.

        Test scenario:
            Promotion must never be what first drags GDAL into a process, so the probe reads
            `sys.modules` instead of importing. When the binding is absent there is nothing to ask
            and the answer is `None`, not an import.
        """
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.delitem(sys.modules, "osgeo._gdal", raising=False)
        assert _bootstrap._linked_libgdal_path() is None, (
            "an unimported binding must yield None rather than importing osgeo"
        )

    def test_the_linkage_probe_declines_when_the_loader_refuses(self, monkeypatch):
        """A binding the loader cannot open is swallowed, not propagated.

        Test scenario:
            `_resident_libgdal_path` has two further steps to fall back on, so a loader failure
            here must degrade quietly. The loader is replaced with one that records the path it
            was handed and then raises, which asserts the probe really did reach `CDLL` and
            swallowed *its* error -- on Windows `os.RTLD_NOLOAD` does not exist, so without
            supplying it the function would fail at the flag lookup instead and return `None` for
            the wrong reason.
        """
        asked: list[str] = []

        def _refuse(path, *args, **kwargs):
            asked.append(path)
            raise OSError("cannot open shared object file")

        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(os, "RTLD_NOLOAD", 0, raising=False)
        monkeypatch.setattr(_bootstrap.ctypes, "CDLL", _refuse)
        monkeypatch.setitem(
            sys.modules,
            "osgeo._gdal",
            types.SimpleNamespace(__file__="/nonexistent/_gdal.so"),
        )
        assert _bootstrap._linked_libgdal_path() is None, (
            "a loader error must be swallowed so the map-reading fallbacks still run"
        )
        assert asked == ["/nonexistent/_gdal.so"], (
            f"the probe must have asked the loader for the binding itself, got {asked}"
        )

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"),
        reason="dladdr is Linux-only",
    )
    def test_the_linkage_probe_names_the_live_libgdal(self):
        """On Linux the probe resolves the real libgdal behind the imported binding.

        Test scenario:
            This exercises the `dladdr` path in-process, which is safe precisely because it never
            passes `RTLD_GLOBAL` -- it opens with `RTLD_NOLOAD` and only reads an address, so it
            does not widen the process scope the way `promote_gdal_symbols` would. The answer must
            be an absolute path to a real file whose name identifies it as libgdal.
        """
        found = _bootstrap._linked_libgdal_path()
        assert found is not None, (
            "osgeo._gdal is imported by this module, so a path must resolve"
        )
        assert found.startswith("/"), f"the path must be absolute, got {found!r}"
        assert Path(found).is_file(), (
            f"the resolved library must exist on disk, got {found!r}"
        )
        assert PurePosixPath(found).name.startswith("libgdal"), (
            f"the object defining GDALAllRegister must be a libgdal, got {found!r}"
        )

    def test_mapped_paths_deduplicate_the_segments_of_one_library(
        self, monkeypatch, tmp_path
    ):
        """A library mapped as several segments is reported once.

        Test scenario:
            `/proc/self/maps` carries one line per segment, so a single libgdal normally appears
            three or four times over (`r--p`, `r-xp`, `rw-p`). Returning it repeatedly would make
            the "how many are mapped" question meaningless and could mask a second copy.
        """
        maps = tmp_path / "maps"
        maps.write_text(
            "7f00-7f01 r--p 00000000 00:1b 1 /opt/env/lib/libgdal.so.39.3.13.3\n"
            "7f01-7f02 r-xp 00001000 00:1b 1 /opt/env/lib/libgdal.so.39.3.13.3\n"
            "7f02-7f03 rw-p 00002000 00:1b 1 /opt/env/lib/libgdal.so.39.3.13.3\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(
            "builtins.open", lambda *a, **k: maps.open(encoding="utf-8")
        )
        assert _bootstrap._mapped_libgdal_paths() == [
            "/opt/env/lib/libgdal.so.39.3.13.3"
        ], "the segments of one library must collapse to a single entry"

    def test_mapped_paths_are_empty_without_a_process_map(self, monkeypatch):
        """Platforms with no `/proc/self/maps` yield an empty list, not an error.

        Test scenario:
            Windows and macOS have no process map. The reader must treat the `OSError` as "nothing
            is mapped" so `_resident_libgdal_path` returns `None` and promotion simply declines.
        """

        def _refuse(*args, **kwargs):
            raise OSError("no /proc on this platform")

        monkeypatch.setattr("builtins.open", _refuse)
        assert _bootstrap._mapped_libgdal_paths() == [], (
            "an unreadable process map must read as 'nothing mapped'"
        )

    def test_the_linkage_answer_short_circuits_the_process_map(self, monkeypatch):
        """When the loader answers, the map is never consulted.

        Test scenario:
            The linkage answer is authoritative in every layout, so the directory preference and
            the first-match fallback must not run at all. Both are replaced with explosives here:
            if either is reached the test fails loudly rather than silently returning the right
            answer for the wrong reason.
        """

        def _must_not_run():
            raise AssertionError("the map must not be read once linkage has answered")

        monkeypatch.setattr(
            _bootstrap, "_linked_libgdal_path", lambda: "/opt/core/libgdal.so.39.3.13.3"
        )
        monkeypatch.setattr(_bootstrap, "_mapped_libgdal_paths", _must_not_run)
        monkeypatch.setattr(_bootstrap, "_core_native_dirs", _must_not_run)
        assert (
            _bootstrap._resident_libgdal_path() == "/opt/core/libgdal.so.39.3.13.3"
        ), "the linkage answer must be returned verbatim"

    def test_the_resident_path_is_none_when_nothing_is_mapped(self, monkeypatch):
        """No libgdal anywhere means no answer, which is what makes promotion decline.

        Test scenario:
            Before anything imports `osgeo` there is nothing to promote. `promote_gdal_symbols`
            relies on this `None` to skip the `dlopen` entirely rather than guessing a soname.
        """
        monkeypatch.setattr(_bootstrap, "_linked_libgdal_path", lambda: None)
        monkeypatch.setattr(_bootstrap, "_mapped_libgdal_paths", list)
        assert _bootstrap._resident_libgdal_path() is None, (
            "an empty map must produce None so promotion declines"
        )

    def test_a_later_allregister_retries_plugins_that_had_not_loaded(self, tmp_path):
        """GDAL re-scans the driver path, so promoting then re-registering can rescue a plugin.

        Test scenario:
            `promote_gdal_symbols` is only useful if GDAL will try a plugin again after the
            attempt that failed for want of global symbols -- if the driver manager remembered
            the failure, promoting afterwards could never rescue it and the helper would be
            dead weight. A deliberately invalid plugin dropped into the directory between two
            `AllRegister()` calls must be attempted on the second, proving the path is re-scanned
            rather than cached. This pins the GDAL behaviour the helper's contract rests on; it
            is platform-independent, unlike the promotion itself.
        """
        errors: list[str] = []
        gdal.SetConfigOption("GDAL_DRIVER_PATH", str(tmp_path))
        try:
            gdal.AllRegister()
            (tmp_path / "ogr_Fake.dll").write_bytes(b"not a loadable plugin")
            (tmp_path / "ogr_Fake.so").write_bytes(b"not a loadable plugin")
            try:
                gdal.AllRegister()
            except RuntimeError as raised:
                # The suite runs with gdal.UseExceptions(), so a plugin GDAL tries and cannot
                # load surfaces as a raise rather than through an error handler. Either way the
                # message naming the file is the evidence that it was attempted.
                errors.append(str(raised))
        finally:
            gdal.SetConfigOption("GDAL_DRIVER_PATH", None)
            gdal.AllRegister()
        assert any("ogr_Fake" in message for message in errors), (
            "a second AllRegister must re-scan the driver path and attempt a plugin added since "
            "the first one; if it does not, promoting symbols afterwards can never rescue a "
            f"plugin that failed to load, got {errors}"
        )
