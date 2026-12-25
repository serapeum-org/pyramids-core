"""Install hints for optional dependencies."""

from __future__ import annotations

# xarray is an optional peer dependency, not a pyramids extra: there is no `[interop]` extra to name.
_XARRAY_HINT = (
    "xarray is required for {func}(). Install with one of:\n"
    "  - PyPI:        pip install xarray\n"
    "  - conda-forge: conda install -c conda-forge xarray"
)
