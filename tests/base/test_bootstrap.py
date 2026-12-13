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
from pathlib import Path

import pytest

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
    """libgdal's symbols must be globally resolvable so GDAL-dlopened plugins can bind (#1813)."""

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"),
        reason="the promotion is Linux-only: macOS host-resolves via its two-level namespace and "
        "Windows PE binds imports by DLL name",
    )
    def test_libgdal_symbols_are_globally_resolvable_after_importing_pyramids(self):
        """After `import pyramids`, libgdal's symbols are reachable through the global handle.

        Test scenario:
            ELF has no flat-namespace fallback and CPython loads `osgeo._gdal` with `RTLD_LOCAL`,
            so libgdal's symbols stay private to that extension unless pyramids promotes them.
            A GDAL driver plugin that drops its core-private libgdal `DT_NEEDED` is dlopened by
            libgdal itself and must resolve `GDALAllRegister` and friends from the global
            namespace; without the promotion it dies with `undefined symbol: _ZTI8OGRLayer`.
            `ctypes.CDLL(None)` opens the main program with global scope, so a successful
            `GDALAllRegister` lookup through it is exactly the condition such a plugin needs.
        """
        code = (
            "import ctypes, pyramids; "
            "print(hasattr(ctypes.CDLL(None), 'GDALAllRegister'))"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert out.returncode == 0, (
            f"importing pyramids failed: stderr={out.stderr[-400:]}"
        )
        got = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
        assert got == "True", (
            "libgdal's symbols are not in the global namespace after `import pyramids`, so a "
            "GDAL plugin that host-resolves its libgdal cannot bind them; expected True, got "
            f"{got!r}; stderr={out.stderr[-300:]}"
        )

    def test_the_import_helper_is_a_noop_once_osgeo_is_loaded(self):
        """The promotion is skipped when `osgeo` is already imported — flags cannot apply later.

        Test scenario:
            dlopen flags only affect loads that happen while they are set, so once `osgeo` is in
            `sys.modules` there is nothing to promote. The test process has already imported it,
            so the helper must report that it did nothing rather than re-importing or raising.
        """
        assert "osgeo" in sys.modules, "precondition: the test process imported osgeo"
        assert _bootstrap.import_osgeo_with_global_symbols() is False, (
            "must no-op when osgeo is already loaded"
        )

    def test_the_flag_window_restores_the_previous_dlopen_flags(self, monkeypatch):
        """The RTLD_GLOBAL window is scoped: flags are restored on exit, not left widened.

        Test scenario:
            Promotion widens a process-global setting, so it must be narrow. With the dlopen
            flag accessors faked (they do not exist on Windows), the window must OR RTLD_GLOBAL
            in while open and put the original value back afterwards.
        """
        recorded = []
        monkeypatch.setattr(sys, "getdlopenflags", lambda: 0b001, raising=False)
        monkeypatch.setattr(
            sys, "setdlopenflags", lambda flags: recorded.append(flags), raising=False
        )
        monkeypatch.setattr(os, "RTLD_GLOBAL", 0b100, raising=False)
        with _bootstrap._dlopen_with_global_symbols() as promoted:
            assert promoted is True, "the window must report that it promoted the flags"
            assert recorded == [0b101], (
                f"RTLD_GLOBAL must be OR-ed into the existing flags, got {recorded}"
            )
        assert recorded == [0b101, 0b001], (
            f"the original flags must be restored on exit, got {recorded}"
        )

    @pytest.mark.parametrize(
        "missing", ["sys.getdlopenflags", "sys.setdlopenflags", "os.RTLD_GLOBAL"]
    )
    def test_the_flag_window_is_inert_when_a_dlopen_accessor_is_missing(
        self, missing, monkeypatch
    ):
        """With any one dlopen-flag accessor absent the window yields False and touches nothing.

        Args:
            missing: Dotted name of the single accessor removed for this run.

        Test scenario:
            This is the Windows path: PE binds imports by DLL name, so there are no dlopen flags
            to widen. All three accessors are faked in first, then exactly one is removed, so each
            arm of the guard is exercised on its own. The window must still be usable as a context
            manager (the caller's import has to run regardless), report `False`, and never call
            `setdlopenflags` -- on Windows the call would raise.
        """
        recorded = []
        monkeypatch.setattr(sys, "getdlopenflags", lambda: 0b001, raising=False)
        monkeypatch.setattr(
            sys, "setdlopenflags", lambda flags: recorded.append(flags), raising=False
        )
        monkeypatch.setattr(os, "RTLD_GLOBAL", 0b100, raising=False)
        owner_name, attribute = missing.split(".")
        monkeypatch.delattr(
            sys if owner_name == "sys" else os, attribute, raising=False
        )
        with _bootstrap._dlopen_with_global_symbols() as promoted:
            assert promoted is False, (
                f"{missing} absent: the window must report that it did not promote"
            )
        assert recorded == [], (
            f"{missing} absent: the dlopen flags must not be touched, got {recorded}"
        )

    def test_the_helper_imports_osgeo_when_it_is_not_yet_loaded(self):
        """The promoting import actually runs when `osgeo` is absent from `sys.modules`.

        Test scenario:
            Every in-process test already has `osgeo` imported, so the branch that performs the
            import is only reachable in a fresh interpreter -- and `import pyramids` consumes the
            one promotion opportunity in its own `__init__`. `_bootstrap` imports nothing but the
            stdlib, so the subprocess loads it straight from its file, runs the vendor activation
            `pyramids/__init__.py` would have run (a no-op in a conda layout, required in a wheel
            layout), and only then calls the helper. On Linux the helper must report promotion
            and leave `osgeo` loaded; off Linux it must report none and import nothing, leaving
            the osgeo import to the normal `pyramids.base._configure` one.
        """
        code = (
            "import importlib.util, sys\n"
            "from pathlib import Path\n"
            "spec = importlib.util.spec_from_file_location('_bootstrap_probe', sys.argv[1])\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "mod.activate_vendored_osgeo(Path(sys.argv[2]))\n"
            "before = 'osgeo' in sys.modules\n"
            "flags_before = getattr(sys, 'getdlopenflags', lambda: None)()\n"
            "promoted = mod.import_osgeo_with_global_symbols()\n"
            "flags_after = getattr(sys, 'getdlopenflags', lambda: None)()\n"
            "print(before, promoted, 'osgeo' in sys.modules, flags_before == flags_after)\n"
        )
        bootstrap_file = Path(_bootstrap.__file__)
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                str(bootstrap_file),
                str(bootstrap_file.parent.parent),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert out.returncode == 0, (
            f"the standalone bootstrap probe failed: stderr={out.stderr[-400:]}"
        )
        on_linux = sys.platform.startswith("linux")
        expected = f"False {on_linux} {on_linux} True"
        got = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
        assert got == expected, (
            "on Linux the helper must perform the osgeo import and report promotion, off Linux "
            "neither, and in both cases the dlopen flags must come back unchanged -- a window "
            f"left open would widen every later C-extension import; expected {expected!r}, got "
            f"{got!r}; stderr={out.stderr[-300:]}"
        )

    def test_importing_pyramids_leaves_pyproj_able_to_build_a_crs(self):
        """`import pyramids` must not break pyproj's PROJ database context.

        Test scenario:
            pyproj installs as a PyPI manylinux wheel that bundles its own libproj and proj.db,
            while libgdal comes from conda-forge and links conda's libproj -- two PROJ instances
            in one process. Widening libgdal's symbols to the global scope before pyproj has
            bound its own copy makes pyproj's `proj_*` calls resolve against GDAL's libproj,
            which never had pyproj's database path set, so every CRS lookup dies with
            `proj_create: no database context specified`. A fresh interpreter must import
            pyramids and still build a CRS.
        """
        code = "import pyramids, pyproj; print(pyproj.CRS.from_epsg(4326).to_epsg())"
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert out.returncode == 0, (
            f"importing pyramids broke pyproj: stderr={out.stderr[-500:]}"
        )
        got = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
        assert got == "4326", (
            f"pyproj could not resolve EPSG:4326 after `import pyramids`; got {got!r}; "
            f"stderr={out.stderr[-400:]}"
        )

    def test_pre_binding_the_native_bundling_deps_is_safe_on_every_platform(self):
        """`_bind_bundled_native_consumers` stays callable and resolves its imports anywhere.

        Test scenario:
            The promotion is gated to Linux, so the pre-bind hook never runs in-process off Linux
            and its body is otherwise unreachable here. The hook is three plain imports of hard
            dependencies, so it is safe to call on any platform, and it must stay that way: a name
            that no longer resolves would break `import pyramids` on Linux with nothing off Linux
            able to catch it. Calling it directly must return None, raise nothing, and leave all
            three modules bound. The property that actually prevents the interposition is the
            ORDER -- each bound before osgeo -- which `test_native_bundling_deps_are_bound_before_osgeo`
            pins, and only Linux can execute that.
        """
        assert _bootstrap._bind_bundled_native_consumers() is None, (
            "the pre-bind hook exists only for its import side effects and returns nothing"
        )
        for module in ("pyproj", "shapely", "pyogrio"):
            assert module in sys.modules, (
                f"{module} must be bound once the pre-bind hook has run, so that it binds its own "
                f"vendored native rather than core's libgdal; it is absent from sys.modules"
            )

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"),
        reason="pre-binding only happens where the promotion does, which is Linux",
    )
    @pytest.mark.parametrize("module", ["pyproj", "shapely", "pyogrio"])
    def test_native_bundling_deps_are_bound_before_osgeo(self, module):
        """Every dependency vendoring a library in libgdal's closure loads before osgeo does.

        Test scenario:
            pyproj, shapely and pyogrio ship PyPI wheels carrying their own libproj, libgeos and
            libgdal respectively -- pyogrio's being a different GDAL minor than core's. Each must
            be imported BEFORE the RTLD_GLOBAL window opens around the osgeo import, or it
            resolves against core's libgdal instead of its own. Membership in `sys.modules` cannot
            show that (geopandas pulls pyogrio in regardless), so a fresh interpreter records the
            real import order through a meta-path finder and compares positions.
        """
        code = (
            "import sys\n"
            "order = []\n"
            "class Recorder:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        order.append(name)\n"
            "        return None\n"
            "sys.meta_path.insert(0, Recorder())\n"
            "import pyramids\n"
            "first = {}\n"
            "for i, n in enumerate(order):\n"
            "    first.setdefault(n, i)\n"
            "print(first.get('osgeo'), first.get('pyproj'), first.get('shapely'), first.get('pyogrio'))\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert out.returncode == 0, f"probe failed: stderr={out.stderr[-400:]}"
        fields = out.stdout.strip().splitlines()[-1].split()
        positions = dict(zip(("osgeo", "pyproj", "shapely", "pyogrio"), fields))
        assert positions["osgeo"] != "None", (
            f"the probe never saw osgeo imported; got {positions}"
        )
        assert positions[module] != "None", (
            f"{module} was never imported during `import pyramids`, so the pre-bind that keeps "
            f"it off core's libgdal is gone; got {positions}"
        )
        assert int(positions[module]) < int(positions["osgeo"]), (
            f"{module} must be imported before osgeo so it binds its own bundled native; "
            f"got positions {positions}"
        )

    def test_a_host_managed_env_opts_out_of_the_promotion(self, monkeypatch):
        """`gdal_env_is_host_managed()` vetoes the promotion before anything is imported.

        Test scenario:
            Widening libgdal's scope is a process-global GDAL change, which is what the
            host-managed contract (#1588) says pyramids must leave alone -- and it is therefore
            the documented opt-out (`PYRAMIDS_MANAGE_GDAL_ENV=0`) for a process that cannot
            afford core's libgdal interposing on another wheel's bundled natives. With osgeo
            absent and the platform qualifying, the host-managed veto alone must still decline.
        """
        monkeypatch.delitem(sys.modules, "osgeo", raising=False)
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(_bootstrap, "gdal_env_is_host_managed", lambda: True)
        assert _bootstrap.promotion_is_wanted() is False, (
            "a host-managed GDAL environment must veto the promotion"
        )
        monkeypatch.setattr(_bootstrap, "gdal_env_is_host_managed", lambda: False)
        assert _bootstrap.promotion_is_wanted() is True, (
            "with osgeo absent, Linux, and no host management, the promotion must be wanted"
        )

    @pytest.mark.parametrize(
        ("loaded", "host_managed", "platform", "expected"),
        [
            (True, False, "linux", False),
            (False, True, "linux", False),
            (False, False, "darwin", False),
            (False, False, "win32", False),
            (False, False, "linux", True),
        ],
    )
    def test_each_reason_to_decline_the_promotion(
        self, monkeypatch, loaded, host_managed, platform, expected
    ):
        """Each of the three decline reasons vetoes on its own, and only Linux proceeds.

        Test scenario:
            The decision has three independent inputs -- whether `osgeo` is already loaded,
            whether the GDAL environment is host-managed, and the platform. Any one of them is
            enough to decline, so each is varied alone against an otherwise-qualifying process.
        """
        if loaded:
            monkeypatch.setitem(sys.modules, "osgeo", sys.modules.get("osgeo"))
        else:
            monkeypatch.delitem(sys.modules, "osgeo", raising=False)
        monkeypatch.setattr(
            _bootstrap, "gdal_env_is_host_managed", lambda: host_managed
        )
        monkeypatch.setattr(sys, "platform", platform)
        assert _bootstrap.promotion_is_wanted() is expected, (
            f"loaded={loaded} host_managed={host_managed} platform={platform} "
            f"should give {expected}"
        )
