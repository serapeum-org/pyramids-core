"""pyramids - GIS utility package"""

from __future__ import annotations

import warnings
from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _get_version
from pathlib import Path

# The vendor bootstrap MUST run before any `from osgeo import …`
# anywhere downstream. `pyramids.base._configure` does that import at
# module load (line below), and `_configure` would fail to import the
# SWIG ext unless `_vendor/` is on sys.path. Bootstrap mechanism +
# rationale live in `pyramids.base._bootstrap`.
from pyramids.base._bootstrap import activate_vendored_osgeo

activate_vendored_osgeo(Path(__path__[0]))

# These import `from osgeo import …` transitively, so they must run *after*
# activate_vendored_osgeo() puts `_vendor/` on sys.path — hence E402 is expected.
from pyramids.base._configure import (  # noqa: E402
    configure,
    configure_lazy_vector,
    gdal_config,
)
from pyramids.base._module_dir import lazy_dir  # noqa: E402
from pyramids.base.config import Config  # noqa: E402

try:
    __version__ = _get_version("pyramids-core")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"


def _warn_if_legacy_distribution() -> None:
    """Warn when the deprecated ``pyramids-gis`` alias distribution is installed.

    The distribution was renamed ``pyramids-gis`` -> ``pyramids-core``.
    ``pyramids-gis`` lives on as a thin alias that only depends on
    ``pyramids-core``, so its presence in the environment means the package was
    installed under the old name. ``FutureWarning`` (not ``DeprecationWarning``)
    is used deliberately: Python silences ``DeprecationWarning`` by default
    outside ``__main__``, so most end users would never see the notice.
    """
    legacy_installed = True
    try:
        _get_version("pyramids-gis")
    except PackageNotFoundError:
        legacy_installed = False
    if legacy_installed:
        warnings.warn(
            "The 'pyramids-gis' distribution is deprecated and will be discontinued; "
            "install 'pyramids-core' instead (the import name stays 'pyramids').",
            FutureWarning,
            stacklevel=2,
        )


_warn_if_legacy_distribution()

Config()

# Where each name lives that is imported on first use (PEP 562). These modules pull in the Dataset,
# FeatureCollection and IO stack, geopandas included, and a bare `import pyramids` stays light
# without them.
_RESOURCE = "pyramids._resource"
_LAZY_EXPORTS = {
    "MemoryFile": "pyramids._io",
    "ResourceKind": _RESOURCE,
    "read_resource": _RESOURCE,
    "register_dataset_accessor": "pyramids.dataset",
    "reshape_as_image": "pyramids.base._band_layout",
    "reshape_as_raster": "pyramids.base._band_layout",
    "sniff_kind": _RESOURCE,
}


def __getattr__(name: str):
    """Import a name of `_LAZY_EXPORTS` on first use, and keep it (PEP 562)."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_LAZY_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include the lazily-exported names in `dir(pyramids)`."""
    return lazy_dir(globals(), _LAZY_EXPORTS)


__all__ = [
    "configure",
    "configure_lazy_vector",
    "gdal_config",
    "read_resource",
    "register_dataset_accessor",
    "reshape_as_image",
    "reshape_as_raster",
    "MemoryFile",
    "sniff_kind",
    "ResourceKind",
    "__version__",
]
