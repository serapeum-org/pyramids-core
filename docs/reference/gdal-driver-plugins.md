# GDAL driver plugins

GDAL can load some of its format drivers from compiled plugin files rather than having them linked into
`libgdal` itself. Which plugins load is decided by one environment variable, `GDAL_DRIVER_PATH`, and pyramids
owns the value of that variable: the bundled plugins in a platform wheel are ABI-locked to that wheel's exact
`libgdal`, so letting a foreign path win would make GDAL try to load plugins built against a different library.

This page documents what pyramids puts on that path, in what order, and how a separate distribution can add a
plugin directory of its own.

## What ends up on the path

Three kinds of directory, highest precedence first:

**1. Bundled** — `pyramids/_data/gdalplugins/`, inside a platform wheel. Present on the conda-extract (macOS,
win_amd64) and vcpkg (win_arm64) wheels. The from-source Linux wheels compile the same drivers *into* `libgdal`,
so no directory exists there.

**2. Discovered** — a conda `Library/lib/gdalplugins`, or `/usr/lib/gdalplugins`. This is a conda or system GDAL
install, i.e. the usual development setup.

**3. Companion** — a directory contributed by a distribution that registers the `pyramids.gdal_plugin_path`
entry point. Present only when such a package is installed.

Companion directories are always appended **last**. A companion can therefore *add* a driver GDAL did not have,
but can never shadow the version-locked drivers the active `libgdal` was built with. Non-existent directories and
duplicates are dropped, so GDAL is never handed a path that is not there.

`pyramids.base.config.Config.initialize_gdal` composes the list and writes it immediately before
`gdal.AllRegister()`. Earlier steps also set the variable — the wheel bootstrap, and the conda/system discovery
that runs one line before the composition — but this write happens after all of them, so it is the value GDAL
reads. When nothing composes, because not one candidate directory exists, the variable is cleared rather than
left holding a path the composition already rejected.

An inherited value is used when there is **no** bundled directory, where it is the best pointer to the GDAL that
is actually loaded, and it then leads the discovered directory. It is refused outright alongside a wheel's own
plugins, which are ABI-locked to that wheel's `libgdal`.

### Keeping your own value

Set `PYRAMIDS_KEEP_GDAL_ENV=1` and whatever `GDAL_DRIVER_PATH` the process inherited leads the path, with the
bundled, discovered and companion directories ranked behind it rather than discarded — the hatch re-ranks, it
does not remove, so a wheel keeps its own drivers. A value that points nowhere is also left alone under the
hatch. This is the escape hatch for a deliberately hand-built GDAL; it is off by default because an inherited
path is usually a conda environment's, which is not safe for a wheel's bundled `libgdal`.

### Leaving the host's GDAL alone

When pyramids is imported into a process that already owns GDAL — QGIS is the motivating case — set
`PYRAMIDS_MANAGE_GDAL_ENV=0` **before** importing pyramids. pyramids then does not touch `GDAL_DRIVER_PATH`,
`GDAL_DATA`, `PROJ_LIB` or `PATH` and does not activate its vendored GDAL tree: it binds to the host's GDAL as-is.
This env var is the **reliable** switch for an embedder — set it rather than relying on detection.

pyramids also *auto-detects* this case, but only as best effort: the host must have both imported `osgeo` before
pyramids **and** already set `GDAL_DRIVER_PATH` or `GDAL_DATA`. A host that configures neither (some Linux GDAL 3.x
setups resolve their data from the install prefix and set nothing) is not detected, so an embedder should always
set the env var rather than depend on auto-detection.

!!! warning "Host-only"
    `PYRAMIDS_MANAGE_GDAL_ENV=0` tells pyramids to use an `osgeo` the process already provides. Setting it in a
    *standalone* install with no other GDAL — e.g. a platform wheel on its own — makes `import pyramids` fail,
    because pyramids then neither activates its vendored `osgeo` nor finds a host one.

This is distinct from `PYRAMIDS_KEEP_GDAL_ENV` above: that re-ranks the composed driver path, this makes pyramids
hands-off entirely. `PYRAMIDS_MANAGE_GDAL_ENV=1` forces the opposite — always manage, even inside a host — and
`Config(manage_gdal_env=False)` is the programmatic equivalent for a single `Config`, though it governs only the
four env vars (not `gdal.UseExceptions()` or the YAML config options, which always apply).

### Global symbol visibility on Linux

A GDAL driver plugin is `dlopen`-ed **by** libgdal. On Linux, ELF has no flat-namespace fallback and CPython loads
`osgeo._gdal` with `RTLD_LOCAL`, so libgdal's symbols stay private to that extension: a plugin that does not
hard-link one specific libgdal cannot resolve `GDALAllRegister` and fails with
`undefined symbol: _ZTI8OGRLayer`. Hard-linking is exactly what such a plugin must avoid, because the soname
differs between layouts — an auditwheel-repaired wheel carries a content-hashed `libgdal-<hash>.so.*`, conda-forge
ships a plain `libgdal.so.<ver>`.

`pyramids.base._bootstrap.promote_gdal_symbols()` publishes **core's own** libgdal to the process-global scope so
those plugins can bind. It uses `dlopen(RTLD_NOLOAD | RTLD_GLOBAL)`, which promotes the library already mapped
into the process — it does not load a second GDAL. macOS needs no equivalent (it host-resolves through its
two-level namespace) and Windows PE binds imports by DLL name; on both, the call declines and does nothing.

Which copy it promotes matters as much as the promotion. A process running this stack **can** map more than one
libgdal: on a PyPI layout core's sits beside the separate, older one `pyogrio` vendors into its own wheel. (A
conda environment maps one, because everything links its shared build.) The library is therefore chosen
narrowest-first: the one the imported `osgeo._gdal` actually resolves `GDALAllRegister` from (asked of the loader
via `dladdr`), else a mapped libgdal under core's own `pyramids_core.libs/` or `.libs/`, else the first in
`/proc/self/maps`. The last step keeps a conda layout working, where core vendors nothing and the single shared
`libgdal.so.<ver>` is the right answer. Promoting a sibling package's copy instead would publish a GDAL that does
not export the symbols a core-built plugin needs, which is what [#1870][issue-1870] fixed.

[issue-1870]: https://github.com/serapeum-org/pyramids-core/issues/1870

!!! warning "It is opt-in, and the timing is the caller's"
    **`import pyramids` does not call this.** Widening the scope makes everything loaded *afterwards* resolve
    `GDAL*` / `proj_*` / `GEOS*` against libgdal's copies instead of its own bundled ones — and several PyPI
    wheels in this stack ship their own (`pyproj` a libproj plus `proj.db`, `shapely` a libgeos, `pyogrio` a whole
    second libgdal of a different GDAL minor). Promoting during import is not theoretical: it made PROJ lose its
    database context and cross-CRS transforms return `nan`.

    Called *later* it is safe for whatever is already imported, because CPython always adds `RTLD_NOW` when
    loading an extension — those modules bound their symbols eagerly and are never re-bound. So promote once the
    packages that matter are loaded, immediately before re-running `gdal.AllRegister()` to pick up a plugin that
    failed to load the first time. A plugin distribution is the intended caller, which keeps the cost on processes
    that actually installed it.

!!! tip "Import it from the facade, not from `base._bootstrap`"
    An out-of-tree plugin reaches core only through `pyramids.lazy_support`, the stable re-export boundary,
    which exposes the identical function object:

    ```python
    from pyramids.lazy_support import promote_gdal_symbols
    ```

    `pyramids.base._bootstrap` is private and may be reorganised; the facade is the stable contract. Gate the
    import with `hasattr` if you support core releases older than the one that added it — the re-export is an
    addition, so `LAZY_SUPPORT_API_VERSION` does not change.

`PYRAMIDS_MANAGE_GDAL_ENV=0` also switches the promotion off, alongside everything else in
[Leaving the host's GDAL alone](#leaving-the-hosts-gdal-alone) — widening the scope is a process-global GDAL
change, so a host-managed environment keeps it.

### Dependent DLL resolution on Windows

The same `dlopen`-by-libgdal problem has a different shape on Windows. GDAL loads the plugin with a plain
`LoadLibrary`, and Windows PE has no `$ORIGIN` / `@loader_path` — so the plugin's **dependent** DLLs are resolved
through the standard search order, which does not include the plugin's own directory. A runtime library shipped
*beside* the plugin (the Arrow DLLs next to `ogr_Parquet.dll`) is therefore invisible at load, and it fails with:

```console
ERROR 1: Can't load requested DLL: ...\site-packages\<dist>\gdalplugins\ogr_Parquet.dll
126: The specified module could not be found.
```

Error 126 names the **plugin**, not the dependency it could not find, which makes it read like a missing plugin
rather than a missing library.

`import pyramids` now puts each companion plugin directory on `%PATH%` before GDAL loads the plugin, so those
siblings resolve. Core has to do this: the discovery scan never imports your package (see
[Registering a plugin directory](#registering-a-plugin-directory)), so a companion gets no import-time hook of
its own on that path. It is prepended once per process, no-ops when there are no companions, no-ops off Windows,
and — like everything else here — no-ops under
[`PYRAMIDS_MANAGE_GDAL_ENV=0`](#leaving-the-hosts-gdal-alone).

!!! note "When the load actually happens"
    A plugin GDAL loads eagerly is resolved during `gdal.AllRegister()`. A **deferred** plugin (GDAL >= 3.9, and
    these wheels ship 3.13) is registered from its metadata first — `ogr.GetDriverByName(...)` returns a driver
    with the dependent DLLs still unresolvable — and is only fully loaded at its first real use, which is where
    the 126 then surfaces. Core registers the directory before `AllRegister` because that is the earliest point
    either kind of load can happen; if you are diagnosing a 126, note that for a deferred plugin it arrives at
    the first driver call, not at import.

!!! warning "Put the dependent DLLs in the plugin directory itself"
    Only the **plugin directory** — the one your entry point resolves to — goes on `%PATH%`. A delvewheel-style
    `<dist>.libs/` sibling does **not**, so dependent libraries placed there will still not be found. Ship them
    next to the `.dll` the entry point points at.

!!! note "`os.add_dll_directory` is not a substitute"
    A directory passed to `os.add_dll_directory` is only searched under the `LOAD_LIBRARY_SEARCH_USER_DIRS` flag,
    which GDAL's plugin loader does not pass — so it does nothing for a GDAL-loaded plugin. The `%PATH%` prepend
    is the half that works; core takes a handle as well, for ordinary ctypes-style loads of the same directory.
    Two further gotchas seen in practice: an import library built with `lib /def` and no `LIBRARY` statement
    records `gdal.dll`, but the wheels ship a content-hashed `gdal-<hash>.dll`; and Arrow's Windows DLLs import
    `MSVCP140_ATOMIC_WAIT.dll`, a VC++ redist component that is present on the CI runners but may not be on a
    user's machine.

## Registering a plugin directory

Declare the entry point in your distribution's `pyproject.toml`. The **value is a module name**, optionally
followed by `:<relative-subdir>`:

```toml
[project.entry-points."pyramids.gdal_plugin_path"]
parquet = "pyramids_parquet"            # -> <pyramids_parquet>/gdalplugins/
other   = "some_pkg:native/plugins"     # -> <some_pkg>/native/plugins/
```

Omitting the subdir means `gdalplugins/`. The subdir must stay inside the package — an absolute path, or one
containing `..`, is refused.

Discovery is a **pure metadata scan**. pyramids resolves the module with `importlib.util.find_spec` and never
imports your package, because the scan runs during `import pyramids`, before GDAL registers drivers; importing a
companion there would drag its whole dependency tree into every `import pyramids`. The result is cached for the
life of the process, and `GDAL_DRIVER_PATH` is composed once at import, so installing a companion into a running
interpreter has no effect — **restart it** to pick the plugin up.

### The ABI contract you are accepting

A GDAL plugin is **not** portable between GDAL builds:

- It must be compiled against the **exact** `libgdal` that will load it. GDAL's standalone driver builds enable
  `STRICT_VERSION_CHECK`, so a mismatched plugin is refused rather than crashing.
- pyramids' three wheel build models do not all ship the same GDAL (currently 3.13.3 for the conda-extract and
  from-source wheels, 3.12.4 for win_arm64), so a companion needs a build per platform.
- The wheel repair tools rename the vendored libraries with a per-build content hash — a published wheel contains
  `libgdal-<hash>.so.39`, not `libgdal.so.39`. A plugin built outside that wheel's own build job records the
  unmangled name and will fail to resolve it.

In short: a companion plugin wheel has to be produced by the same build that produced the core wheel it targets.
This is why no companion plugin wheel ships today, and it is the main open question in
[#457](https://github.com/serapeum-org/pyramids-core/issues/457).

## Parquet and Arrow: what works where

The OGR Parquet and Arrow drivers ship as such a plugin (conda-forge's `libgdal-arrow-parquet`), and the pyramids
wheels bundle **neither** — the Arrow C++ runtime they link adds roughly 10–12 MB to every wheel for a capability
only one code path needs. What that means in practice:

| Operation | Needs the OGR driver? | Works on a bare `pip install`? |
|---|---|---|
| `FeatureCollection.to_parquet(...)` | No — geopandas → pyarrow | Yes, with the `[parquet]` extra |
| `FeatureCollection.read_parquet(...)` | No — `geopandas.read_parquet` | Yes, with the `[parquet]` extra |
| `FeatureCollection.read_file("x.parquet")` | **Yes** — routed through OGR | **No** |
| `FeatureCollection.iter_features("x.parquet", ...)` | **Yes** | **No** |

So the pyarrow-backed pair works everywhere, and **both** OGR entry points need the driver — `read_file` as much
as `iter_features`, since `read_file` hands the path to pyogrio rather than special-casing the suffix. Use
`read_parquet()` to read a GeoParquet without a GDAL driver.

Either OGR call without the driver raises a `VectorDriverError` naming both remedies — installing
`libgdal-arrow-parquet` into a conda environment, or using `read_parquet()` instead. The same error appears when
the plugin *is* installed but cannot load its own dependencies, which is what conda-Windows'
`Can't load requested DLL: duckdb.dll 126` means: GDAL registers a deferred proxy for it, so the driver looks
present until it is first used.

`iter_features` is a generator, so the call itself returns normally and the error surfaces on the first item.
Wrap the iteration, not the call:

```python
>>> list(FeatureCollection.iter_features("reaches.parquet"))   # doctest: +SKIP
Traceback (most recent call last):
    ...
pyramids.base._errors.VectorDriverError: Streaming 'reaches.parquet' requires reading it through
GDAL/OGR. The active GDAL has no OGR "Parquet" driver.
  - conda-forge: conda install -c conda-forge libgdal-arrow-parquet
  - or point GDAL_DRIVER_PATH at a directory holding a matching plugin, or register it
    through the 'pyramids.gdal_plugin_path' entry point
For an in-memory read that needs no GDAL driver, use FeatureCollection.read_parquet() instead.
```

Whether the drivers should be vendored, and in what shape, is tracked in
[#457](https://github.com/serapeum-org/pyramids-core/issues/457).

## Further reading

- [Plot backends](plot-backends.md) — the same entry-point discovery pattern, for renderers.
- [Writing a vector driver](feature/writing-a-vector-driver.md) — the Python-level driver hook, which is a
  different seam: that one adds a *pyramids* reader, this one adds a *GDAL* one.
- [Installation](../installation.md) — the wheel matrix and what each platform bundles.
