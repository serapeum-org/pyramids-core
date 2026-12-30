"""Guards and install hints for optional dependencies."""

from __future__ import annotations

import sys

from pyramids.base._errors import OptionalPackageDoesNotExist

# xarray is an optional peer dependency, not a pyramids extra: there is no `[interop]` extra to name.
_XARRAY_HINT = (
    "xarray is required for {func}(). Install with one of:\n"
    "  - PyPI:        pip install xarray\n"
    "  - conda-forge: conda install -c conda-forge xarray"
)


_DEFAULT_CLEOPATRA_MSG = (
    "The current operation uses the cleopatra package. Install with one of:\n"
    "  - PyPI:        pip install 'pyramids-core[viz]'\n"
    "  - conda-forge: conda install -c conda-forge pyramids-viz\n"
    "  - or directly: https://github.com/serapeum-org/cleopatra"
)


def require_optional(module_name: str, message: str, *, return_module: bool = False):
    """Import an optional dependency, or raise the extra's install hint.

    One implementation behind every `import_<package>` guard in this module.
    Each of those had its own copy of the same `try: import X except
    ImportError: raise OptionalPackageDoesNotExist(message)` body; they are now
    one-line delegations to this helper, keeping their names so call sites (and
    the tests that monkeypatch them per module) are unaffected.

    The import goes through the builtin `__import__` rather than
    `importlib.import_module`, so it stays interceptable by call sites and tests
    that patch `builtins.__import__` — which several guard tests do to simulate
    a missing package.

    One nuance for dotted names: `import_basemap` previously spelled
    `from cleopatra import tiles`, which calls
    `__import__("cleopatra", ..., fromlist=("tiles",))`. Here it becomes
    `__import__("cleopatra.basemap.tiles")`, so the parent package resolves internally
    rather than through `builtins.__import__`. A patch keyed on
    `name == "cleopatra"` no longer intercepts it; key on the dotted name
    instead. No in-tree test depends on this.

    Args:
        module_name: Dotted module path to import, e.g. ``"zarr"`` or
            ``"cleopatra.basemap.tiles"``.
        message: The install hint raised when the import fails. Compose it with
            :func:`lazy_backend_hint` for the lazy backend.
        return_module: When `True` the imported module object is returned so the
            caller can use it without a bare inline import of its own. The
            guard-only callers leave it `False` and get `None`.

    Returns:
        The imported module when `return_module` is `True`, otherwise `None`.

    Raises:
        OptionalPackageDoesNotExist: When the module cannot be imported.

    Examples:
        - An installed dependency resolves, and the guard-only form returns
          nothing:
            ```python
            >>> from pyramids.base._optional_deps import require_optional
            >>> require_optional("numpy", "install the [x] extra") is None
            True

            ```
        - Ask for the module object back when the caller needs to use it. A
          dotted name resolves to the submodule itself, not its top-level
          package:
            ```python
            >>> from pyramids.base._optional_deps import require_optional
            >>> mod = require_optional(
            ...     "numpy.linalg", "install the [x] extra", return_module=True
            ... )
            >>> mod.__name__
            'numpy.linalg'

            ```
        - A missing package raises the supplied hint verbatim:
            ```python
            >>> from pyramids.base._optional_deps import require_optional
            >>> from pyramids.base._errors import OptionalPackageDoesNotExist
            >>> try:
            ...     require_optional("not_a_real_package", "install the [x] extra")
            ... except OptionalPackageDoesNotExist as exc:
            ...     print(exc)
            install the [x] extra

            ```
    """
    try:
        __import__(module_name)
    except ImportError as exc:
        raise OptionalPackageDoesNotExist(message) from exc
    module = None
    if return_module:
        # `__import__` returns the top-level package for a dotted name, so read the
        # requested module back out of sys.modules instead of using its return value.
        # A module that removed itself from sys.modules during import would give a
        # bare KeyError here; surface the branded error instead.
        try:
            module = sys.modules[module_name]
        except KeyError as exc:
            raise OptionalPackageDoesNotExist(message) from exc
    return module


def import_cleopatra(message: str):
    """Import cleopatra."""
    return require_optional("cleopatra", message)


def require_cleopatra(msg: str | None = None) -> None:
    """Single guard for the optional cleopatra dependency.

    Consolidates the scattered `import_cleopatra(<bespoke message>)`
    calls that used to live next to every plot / colour helper. The
    default error message points at the `[viz]` install extra; callers
    that want a domain-specific hint pass `msg` and override it. The
    helper returns `None` when cleopatra is importable and raises
    :class:`OptionalPackageDoesNotExist` otherwise — no side effects
    beyond the import check.

    Args:
        msg: Override for the default error message. `None` uses the
            shared default that points at the `[viz]`` install extra.

    Raises:
        OptionalPackageDoesNotExist: When cleopatra is not importable.

    Examples:
        - When cleopatra is installed the call returns silently and
          the rest of the plotting facade proceeds. The doctest
          monkeypatches the import to a stub so the example works
          even on environments without the ``[viz]`` extra:

            ```python
            >>> import sys, types
            >>> from pyramids.base._optional_deps import require_cleopatra
            >>> _saved = sys.modules.get("cleopatra")
            >>> sys.modules["cleopatra"] = types.ModuleType("cleopatra")  # pretend installed
            >>> require_cleopatra() is None
            True
            >>> if _saved is None:  # restore sys.modules so later doctests still see the real cleopatra
            ...     del sys.modules["cleopatra"]
            ... else:
            ...     sys.modules["cleopatra"] = _saved

            ```

        - When cleopatra is missing the helper raises
          :class:`OptionalPackageDoesNotExist`. The doctest hides the
          existing import then forces the failure path with a custom
          message and restores the cached module afterwards:

            ```python
            >>> import sys
            >>> from pyramids.base._optional_deps import require_cleopatra
            >>> from pyramids.base._errors import OptionalPackageDoesNotExist
            >>> saved = sys.modules.pop("cleopatra", None)
            >>> sys.modules["cleopatra"] = None  # block the import
            >>> try:
            ...     require_cleopatra("custom hint")
            ... except OptionalPackageDoesNotExist as exc:
            ...     print(str(exc))
            ... finally:
            ...     sys.modules.pop("cleopatra", None)
            ...     if saved is not None:
            ...         sys.modules["cleopatra"] = saved
            custom hint

            ```
    """
    effective = msg if msg is not None else _DEFAULT_CLEOPATRA_MSG
    import_cleopatra(effective)


def import_cleopatra_module(module_name: str, msg: str | None = None):
    """Import and return one module of the optional cleopatra package.

    cleopatra comes with the `[viz]` extra, so its classes cannot be imported at the top of a
    module. Call this where a class is needed, and read the class from the module it returns.

    Args:
        module_name: Dotted path of the module, e.g. `"cleopatra.styling.colors"`.
        msg: Override for the default error message, as in :func:`require_cleopatra`.

    Returns:
        The imported module.

    Raises:
        OptionalPackageDoesNotExist: The module cannot be imported: cleopatra is not installed, or
            does not have it.

    Examples:
        - Read a class from the module, and use it:
            ```python
            >>> from pyramids.base._optional_deps import import_cleopatra_module
            >>> colors = import_cleopatra_module("cleopatra.styling.colors")
            >>> [int(part) for part in colors.Colors(["#ff0000"]).to_rgb(normalized=False)[0]]
            [255, 0, 0]

            ```
        - A module that is not there raises the hint:
            ```python
            >>> from pyramids.base._errors import OptionalPackageDoesNotExist
            >>> from pyramids.base._optional_deps import import_cleopatra_module
            >>> try:
            ...     import_cleopatra_module("cleopatra.not_a_module", "install the [viz] extra")
            ... except OptionalPackageDoesNotExist as exc:
            ...     print(exc)
            install the [viz] extra

            ```

    See Also:
        require_cleopatra: Only checks that cleopatra is installed.
    """
    message = msg if msg is not None else _DEFAULT_CLEOPATRA_MSG
    return require_optional(module_name, message, return_module=True)


def lazy_backend_hint(lead: str) -> str:
    """Compose an install hint for the lazy backend, which ships as `pyramids-lazy`.

    `extra_hint` composes hints for *core's own* extras. The lazy backend is not one: it is a
    separate distribution discovered through the `pyramids.compute_backend` entry point, exactly
    like `pyramids-eo` or `pyramids-mesh`. So the remedy names the package, not an extra.

    No conda-forge line is offered on purpose. The backend is PyPI-only -- conda-forge's
    `pyramids-lazy` output is core's *old* lazy extra (the raw dask/zarr/kerchunk/h5py libraries
    with no backend in them), so naming it would send the user somewhere that cannot fix the error.

    Args:
        lead: The domain-specific lead sentence, ending in a period. Placed verbatim at the start.

    Returns:
        str: `lead`, then the single install command that resolves it.

    Examples:
        - The lead is preserved and the package is named:
            ```python
            >>> from pyramids.base._optional_deps import lazy_backend_hint
            >>> hint = lazy_backend_hint("Lazy reads need the compute backend.")
            >>> hint.splitlines()[0]
            'Lazy reads need the compute backend. Install it with:'
            >>> "pip install pyramids-lazy" in hint
            True

            ```
        - It never names a core extra, which cannot satisfy it:
            ```python
            >>> from pyramids.base._optional_deps import lazy_backend_hint
            >>> "pyramids-core[" in lazy_backend_hint("X needs Y.")
            False

            ```

    See Also:
        extra_hint: The two-line composer for one of core's own extras.
    """
    return f"{lead} Install it with:\n  - PyPI:        pip install pyramids-lazy"


def lazy_vector_extra_hint(lead: str) -> str:
    """Compose an install hint for the lazy-vector path, which ships in `pyramids-lazy[parquet]`.

    `extra_hint` composes hints for *core's* own extras, so it names
    `pyramids-core[<extra>]`. The lazy vector path (dask-geopandas) is not in any
    core extra -- it lives in the `pyramids-lazy` distribution's `[parquet]` extra --
    so pointing a user at `pyramids-core[parquet]` would not clear the error. This
    composer names the command that does, matching the wording the plugin's own
    guards use.

    Args:
        lead: The domain-specific lead sentence, ending in a period. Placed
            verbatim at the start.

    Returns:
        str: `lead`, then "Install with one of:", then the PyPI and conda-forge
            commands for the lazy-vector dependencies.

    Examples:
        - The lead is preserved and the plugin's extra is named:
            ```python
            >>> from pyramids.base._optional_deps import lazy_vector_extra_hint
            >>> hint = lazy_vector_extra_hint("LazyFC needs 'dask-geopandas'.")
            >>> hint.splitlines()[0]
            "LazyFC needs 'dask-geopandas'. Install with one of:"
            >>> "pip install 'pyramids-lazy[parquet]'" in hint
            True

            ```
        - It never names a core extra, which could not satisfy it:
            ```python
            >>> from pyramids.base._optional_deps import lazy_vector_extra_hint
            >>> "pyramids-core" in lazy_vector_extra_hint("X needs Y.")
            False

            ```
    """
    return (
        f"{lead} Install with one of:\n"
        "  - PyPI:        pip install 'pyramids-lazy[parquet]'\n"
        # pyramids-lazy is not on conda-forge yet, so name the two conda packages its [parquet]
        # extra pulls rather than a `conda install pyramids-lazy` that would not resolve.
        "  - conda-forge: conda install -c conda-forge dask-geopandas pyarrow"
    )


def ogr_plugin_hint(lead: str, driver: str, conda_package: str) -> str:
    """Compose a remedy for a missing GDAL **driver plugin** (not a Python package).

    The other `*_hint` composers all name a pip/conda install of a Python distribution. This one
    is for the different failure where the Python side is fine but the active libgdal carries no
    driver for the format -- `ogr.GetDriverByName(...)` returns `None`, or the plugin is present
    but cannot load its own native dependencies. No pip install of a core extra can fix that, so
    naming one would send the user somewhere that cannot clear the error.

    Two routes are offered instead: the conda-forge package that supplies the driver for a conda
    GDAL, and `GDAL_DRIVER_PATH` for a plugin directory the user already has. The pyramids wheels
    deliberately do not bundle every optional driver (see issue #457 for the Arrow/Parquet case
    and its measured cost), so for a pip install the conda route or a self-built plugin is the
    honest answer.

    Args:
        lead: The domain-specific lead sentence, ending in a period. Placed verbatim at the start.
        driver: The OGR driver's short name as GDAL spells it, e.g. `"Parquet"`.
        conda_package: The conda-forge package that supplies the driver, e.g.
            `"libgdal-arrow-parquet"`.

    Returns:
        str: `lead`, the driver that is missing, and the two routes that can supply it.

    Examples:
        - The lead is preserved and both routes are named:
            ```python
            >>> from pyramids.base._optional_deps import ogr_plugin_hint
            >>> hint = ogr_plugin_hint("Streaming a Parquet needs OGR.", "Parquet",
            ...                        "libgdal-arrow-parquet")
            >>> hint.splitlines()[0]
            'Streaming a Parquet needs OGR. The active GDAL has no OGR "Parquet" driver.'
            >>> "libgdal-arrow-parquet" in hint
            True
            >>> "GDAL_DRIVER_PATH" in hint
            True

            ```
        - It never names a core extra, which could not supply a native driver:
            ```python
            >>> from pyramids.base._optional_deps import ogr_plugin_hint
            >>> "pyramids-core[" in ogr_plugin_hint("X.", "Parquet", "libgdal-arrow-parquet")
            False

            ```
    """
    return (
        f'{lead} The active GDAL has no OGR "{driver}" driver.\n'
        f"  - conda-forge: conda install -c conda-forge {conda_package}\n"
        f"  - or point GDAL_DRIVER_PATH at a directory holding a matching plugin, or register it\n"
        f"    through the 'pyramids.gdal_plugin_path' entry point"
    )


def extra_hint(lead: str, extra: str) -> str:
    """Compose an install hint for one of the package's optional extras.

    Every optional-dependency guard raises the same two-line install block with
    only the extra's name changing, and each had written it out. The lead
    sentence stays the caller's, because that is the part that says which
    operation needed the dependency.

    Args:
        lead: The domain-specific lead sentence, ending in a period. Placed
            verbatim at the start.
        extra: The extra's name, e.g. `"lazy"`, `"stac"`, `"parquet"`.

    Returns:
        str: `lead`, then "Install with one of:", then the PyPI and
            conda-forge install commands for `extra`.

    Examples:
        - The lead is preserved and the extra names both commands:
            ```python
            >>> from pyramids.base._optional_deps import extra_hint
            >>> hint = extra_hint("GeoParquet needs the 'pyarrow' dependency.", "parquet")
            >>> hint.splitlines()[0]
            "GeoParquet needs the 'pyarrow' dependency. Install with one of:"
            >>> "pyramids-core[parquet]" in hint
            True

            ```
        - A different extra changes both commands:
            ```python
            >>> from pyramids.base._optional_deps import extra_hint
            >>> "pyramids-stac" in extra_hint("Needs pystac.", "stac")
            True

            ```

    See Also:
        lazy_backend_hint: The hint for the lazy backend, which is a plugin rather
            than one of core's extras, so it names `pyramids-lazy` instead.
    """
    return (
        f"{lead} Install with one of:\n"
        f"  - PyPI:        pip install 'pyramids-core[{extra}]'\n"
        f"  - conda-forge: conda install -c conda-forge pyramids-{extra}"
    )


def import_zarr(message: str):
    """Import and return the `zarr` module, or raise `message` as the install hint."""
    return require_optional("zarr", message, return_module=True)


def import_dask_geopandas(message: str):
    """Import and return the `dask_geopandas` module, or raise `message` as the install hint."""
    return require_optional("dask_geopandas", message, return_module=True)


def import_pyarrow(message: str):
    """Import and return the `pyarrow` module, or raise `message` as the install hint."""
    return require_optional("pyarrow", message, return_module=True)


def import_pystac_client(message: str):
    """Import and return the `pystac_client` module, or raise `message` as the install hint."""
    return require_optional("pystac_client", message, return_module=True)


def import_stac_asset(message: str):
    """Import and return the `stac_asset` module (the `[stac]` extra), or raise `message`."""
    return require_optional("stac_asset", message, return_module=True)


def import_dask(message: str):
    """Import and return the ``dask`` module, or raise the backend install hint.

    Returned so callers can use ``dask`` without a bare inline ``import`` of
    their own (dask is optional, so it cannot be a top-level import). Callers
    that only need the guard may ignore the return value.
    """
    return require_optional("dask", message, return_module=True)


def import_xarray(message: str):
    """Import and return :mod:`xarray`.

    Returned because both call sites need the live module -- one to build a
    `Dataset`, the other to type-check the argument it was handed.

    Args:
        message: The install hint raised when xarray is missing. Passed through
            untouched, so it keeps naming the operation that needed xarray.

    Returns:
        The imported `xarray` module.

    Raises:
        OptionalPackageDoesNotExist: xarray is not installed. The error carries
            `message` verbatim.

    Examples:
        - The module comes back ready to use:
            ```python
            >>> from pyramids.base._optional_deps import import_xarray
            >>> xr = import_xarray("to_xarray() needs xarray.")
            >>> xr.DataArray([1, 2, 3], dims="x").sizes["x"]
            3

            ```
        - Repeated guards resolve to the one cached module, so a value built by
          one call is recognised by another:
            ```python
            >>> from pyramids.base._optional_deps import import_xarray
            >>> import_xarray("first") is import_xarray("second")
            True

            ```

    See Also:
        require_optional: The one guard behind every `import_<package>` helper
            here; this is its xarray case.
    """
    return require_optional("xarray", message, return_module=True)


def import_h5py(message: str):
    """Import and return :mod:`h5py`.

    Unlike the guard-only helpers above, this returns the imported module because
    callers need the live ``h5py`` handle to walk an HDF5 container.

    Args:
        message: The install hint raised when h5py is missing (compose it with
            :func:`lazy_backend_hint`).

    Returns:
        The imported ``h5py`` module.

    Raises:
        OptionalPackageDoesNotExist: When h5py is not installed.
    """
    return require_optional("h5py", message, return_module=True)


def import_basemap(message: str):
    """Import and return the web-tile basemap backend, `cleopatra.basemap.tiles` (the `[tiles]` extra)."""
    return require_optional("cleopatra.basemap.tiles", message, return_module=True)
