"""Optional-dependency probes, skipif decorators, and marker mapping.

One source of truth for every `[project.optional-dependencies]` group.

Two consumers:

* Inline `@requires_<extra>` decorators — kept for test files that
  already guard individual methods with `pytest.mark.skipif(...)`.
* `pytest_collection_modifyitems` in :mod:`tests.conftest` — calls
  :func:`extras_skip_marks`, which reads :data:`EXTRA_MARKERS` and the
  test's real markers to auto-apply a skip when a test is tagged with
  `@pytest.mark.<extra>` but the extra is not installed. The hook does
  not touch :data:`EXTRA_MARKERS` itself; that indirection is the fix
  for #1803.

Marker names use underscores (valid Python identifiers required by
`pytest.mark.<name>`), while the PyPI extra names use hyphens. The
mapping below spells both out explicitly.
"""

from __future__ import annotations

import importlib.util

import pytest


def _has(*module_names: str) -> bool:
    """Return True iff every named top-level module is importable.

    Uses :func:`importlib.util.find_spec` so the probe never triggers a
    heavy import — cheap to run during collection. A dotted name whose
    parent package is missing raises :class:`ModuleNotFoundError`
    (rather than returning `None`), so the guard catches that and
    reports the module as absent.
    """
    found = True
    for name in module_names:
        try:
            spec = importlib.util.find_spec(name)
        except ModuleNotFoundError:
            spec = None
        if spec is None:
            found = False
            break
    return found


HAS_DASK = _has("dask")
HAS_DASK_ARRAY = _has("dask.array")
HAS_DASK_GEOPANDAS = _has("dask_geopandas")
HAS_ZARR = _has("zarr")
HAS_INTEROP = _has("xarray")
HAS_KERCHUNK = _has("kerchunk")
HAS_H5PY = _has("h5py")
HAS_PYARROW = _has("pyarrow")
HAS_CLEOPATRA = _has("cleopatra")
HAS_PYSTAC_CLIENT = _has("pystac_client")


# Per-extra installed? flag. Values are True when EVERY underlying
# module of that extra is importable — so `netcdf_lazy` requires
# kerchunk AND h5py AND the lazy stack. `pip install pyramids-lazy` brings all three: they are
# the backend plugin's own dependencies, not anything core declares.
#
# Why `netcdf_lazy` is kept distinct from `lazy` rather than collapsed into it: it gates on
# EXTRA modules on top of the base extra's headline dependency (kerchunk + h5py). Those arrive
# with pyramids-lazy, but an install can still carry the base stack without
# them. A test re-marked plain `lazy` would then FAIL to skip when kerchunk/h5py is the
# missing piece — so the finer-grained marker is retained to keep the skip precise. The
# matching `parquet_lazy` marker went to pyramids-lazy with the lazy vector tests.
_HAS_VIZ = HAS_CLEOPATRA
_HAS_LAZY = HAS_DASK_ARRAY and HAS_ZARR
_HAS_INTEROP = HAS_INTEROP
_HAS_NETCDF_LAZY = _HAS_LAZY and HAS_KERCHUNK and HAS_H5PY
_HAS_PARQUET = HAS_PYARROW
_HAS_STAC = HAS_PYSTAC_CLIENT


requires_plot = pytest.mark.skipif(
    not _HAS_VIZ, reason="pyramids-core[viz] not installed"
)
requires_lazy = pytest.mark.skipif(not _HAS_LAZY, reason="pyramids-lazy not installed")
requires_interop = pytest.mark.skipif(
    not _HAS_INTEROP, reason="the optional interop dependency is not installed"
)
requires_netcdf_lazy = pytest.mark.skipif(
    not _HAS_NETCDF_LAZY, reason="kerchunk + h5py (pyramids-lazy) not installed"
)
requires_parquet = pytest.mark.skipif(
    not _HAS_PARQUET, reason="pyramids-core[parquet] not installed"
)
requires_stac = pytest.mark.skipif(
    not _HAS_STAC, reason="pyramids-core[stac] not installed"
)


# Precise dask.array-only gate for tests that exercise the array backend
# without needing zarr (e.g. the ArrayLike protocol tests). Distinct from
# `requires_lazy`, which also requires zarr.
requires_dask_array = pytest.mark.skipif(
    not HAS_DASK_ARRAY, reason="dask.array not installed"
)
# Precise zarr-only gate, the mirror of the dask one above: `to_zarr`/`from_zarr` call
# `require_optional("zarr", ...)` and never touch dask, so `requires_lazy` would over-gate them
# and skip in a zarr-present/dask-absent env such as the `dev` pixi environment.
requires_zarr = pytest.mark.skipif(
    not HAS_ZARR, reason="the optional zarr dependency is not installed"
)
# dask.dataframe (dask-expr) imports pyarrow, which ships in the `parquet` extra, not `lazy`;
# gate on both so `to_dask_dataframe` tests skip in a lazy-only env rather than erroring on import.
requires_dask_dataframe = pytest.mark.skipif(
    not (HAS_DASK_ARRAY and HAS_PYARROW),
    reason="dask.dataframe needs dask + pyarrow (pyramids-core[parquet])",
)


# Marker-name → skipif-decorator mapping consumed by the collection hook
# in `tests/conftest.py`. A test annotated with `@pytest.mark.<name>`
# auto-gains the matching skip when its extra is not installed.
EXTRA_MARKERS: dict[str, pytest.MarkDecorator] = {
    # `plot` is the canonical gate for the [viz] extra; no separate
    # `viz` marker is registered to avoid duplicate surface.
    "plot": requires_plot,
    "lazy": requires_lazy,
    "interop": requires_interop,
    # `zarr` is back: #1798 removed it because the four Zarr-store fixtures in
    # netcdf/selection/test_labeled.py stopped needing it, but the ugrid CLI's `to-zarr` /
    # `from-zarr` tests do -- they call `require_optional("zarr", ...)` before xarray and never
    # touch dask, so `lazy` over-gates them and `interop` alone does not gate them at all.
    "zarr": requires_zarr,
    # `netcdf_lazy` is no longer here: every netcdf_lazy test moved to the pyramids-lazy repo with
    # the decouple, so core has none to auto-skip or run in CI. The marker stays registered (and
    # `requires_netcdf_lazy` defined) for the branded-absent contract tests, but it is not an active
    # extras category core executes.
    "parquet": requires_parquet,
    "stac": requires_stac,
}


def extras_skip_marks(item) -> list[pytest.MarkDecorator]:
    """Return the ``requires_<extra>`` marks an item has earned, read from its real markers.

    The gate must come from a marker the test actually carries. ``item.keywords`` cannot be used
    for this: it is a chain-map that also holds the item's own name, every ancestor node's name
    (so a test inherits a gate from living in a directory called ``interop``) and every parametrize
    id (so a ``[lazy]`` case is gated by the word in its id). Both were measured and filed as
    #1803. ``get_closest_marker`` walks the real marker chain — module ``pytestmark``, class and
    function decorators — and nothing else.

    Args:
        item: The collected pytest item to inspect.

    Returns:
        The skip marks to apply, one per extras marker the item genuinely carries. Empty when it
        carries none.

    Examples:
        - An item carrying no extras marker earns no gate, even with the name in its keywords:
            ```python
            >>> class _Item:
            ...     keywords = {"interop": True}
            ...     def get_closest_marker(self, name):
            ...         return None
            >>> extras_skip_marks(_Item())
            []

            ```
        - An item that really carries the marker earns exactly that extra's gate:
            ```python
            >>> class _Marked:
            ...     keywords = {}
            ...     def get_closest_marker(self, name):
            ...         return object() if name == "interop" else None
            >>> [mark is requires_interop for mark in extras_skip_marks(_Marked())]
            [True]

            ```
    """
    return [
        skip_marker
        for marker_name, skip_marker in EXTRA_MARKERS.items()
        if item.get_closest_marker(marker_name) is not None
    ]
