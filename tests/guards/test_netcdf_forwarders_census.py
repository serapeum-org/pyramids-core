"""Which classes repeat an engine's operations as methods of their own (#2033).

`Dataset` reaches an operation through its engine only, except `plot` and `animate`. `NetCDFBase`,
its subclass, also offers others directly. That is a supported part of its API and not a leftover
to remove, so it is recorded here by name. A forwarder added or removed on either class fails, and
so does a page that states another number.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from pathlib import Path

import pytest

from pyramids.dataset import Dataset
from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core

PAGE = Path(__file__).parents[2] / "docs" / "reference" / "netcdf" / "public-api.md"

#: The `NetCDFBase` methods whose whole body is one call to an engine: `engine` -> the methods.
FORWARDERS: dict[str, set[str]] = {
    "variables": {
        "get",
        "items",
        "keys",
        "values",
    },
    "selection": {
        "anomaly",
        "argmax",
        "argmin",
        "assign_coords",
        "bfill",
        "broadcast_equals",
        "broadcast_like",
        "coarsen",
        "convert_calendar",
        "crop",
        "cumprod",
        "cumsum",
        "cumulative",
        "cumulative_integrate",
        "curvefit",
        "diff",
        "differentiate",
        "drop_dims",
        "drop_duplicates",
        "drop_isel",
        "drop_sel",
        "dropna",
        "expand_dims",
        "ffill",
        "groupby_bins",
        "harmonic",
        "head",
        "idxmax",
        "idxmin",
        "integrate",
        "interp",
        "interp_calendar",
        "interp_like",
        "interpolate_na",
        "isel",
        "mann_kendall",
        "pad",
        "polyfit",
        "rank",
        "reduce",
        "rename_dims",
        "reset_coords",
        "rolling",
        "rolling_exp",
        "sel",
        "set_coords",
        "shift",
        "sortby",
        "squeeze",
        "tail",
        "thin",
        "transpose",
        "update",
        "weighted",
    },
    "interop": {
        "to_dask_dataframe",
        "to_dataframe",
        "to_xarray",
    },
    "analysis": {
        "combine",
    },
    "glyph": {
        "animate",
        "plot",
    },
    "io": {
        "read_array",
        "to_file",
    },
}

#: The same for `Dataset`. `plot` is required by the `SpatialObject` protocol.
DATASET_FORWARDERS: dict[str, set[str]] = {"glyph": {"animate", "plot"}}


def _forwarded_to(method: ast.FunctionDef) -> str | None:
    """The accessor a method hands its whole job to, or `None` when it does anything itself."""
    body = method.body[1:] if ast.get_docstring(method) else method.body
    call = getattr(body[0], "value", None) if len(body) == 1 else None
    accessor = None
    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
        holder = call.func.value
        if (
            isinstance(holder, ast.Attribute)
            and isinstance(holder.value, ast.Name)
            and holder.value.id == "self"
        ):
            accessor = holder.attr
    return accessor


def _forwarders(cls: type) -> dict[str, set[str]]:
    """The public forwarding methods `cls` declares in its own body, by accessor."""
    declared = ast.parse(textwrap.dedent(inspect.getsource(cls))).body[0]
    found: dict[str, set[str]] = {}
    for node in declared.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            accessor = _forwarded_to(node)
            if accessor is not None and not isinstance(
                vars(cls).get(node.name), property
            ):
                found.setdefault(accessor, set()).add(node.name)
    return found


def test_the_netcdf_forwarders_are_the_recorded_ones():
    """Adding or removing one is a decision about the public API, so it shows up here."""
    assert _forwarders(NetCDFBase) == FORWARDERS


def test_dataset_has_only_the_plotting_two():
    """Its other operations are reached through `ds.<engine>` only."""
    assert _forwarders(Dataset) == DATASET_FORWARDERS


def test_the_page_states_the_same_numbers():
    """The page's sentence gives the total and the share of each engine."""
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    sentence = re.search(r"(\d+) only forward: (.*?)\.", text)
    assert sentence is not None
    shares = re.findall(r"(\d+) to `(\w+)`", sentence[2])
    assert int(sentence[1]) == sum(map(len, FORWARDERS.values()))
    assert {engine: int(count) for count, engine in shares} == {
        engine: len(names) for engine, names in FORWARDERS.items()
    }
