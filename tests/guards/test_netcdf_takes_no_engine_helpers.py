"""What `netcdf/` takes from the raster engines: the classes it extends, and nothing else (#2134).

A helper that both sides use lives below both, in `base/`, `feature/` or `dataset/`. While it was
private to a raster engine, a change made there for rasters changed variables and meshes too.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from functools import cache
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

SOURCE = Path(__file__).resolve().parents[2] / "src" / "pyramids"
ENGINES = "pyramids.dataset.engines"
#: The engines that the NetCDF classes extend. A whole store has a version of each of its own.
EXTENDED = {
    "_Engine",
    "_IO",
    "_Analysis",
    "_Glyph",
    "_Bands",
    "_Cell",
    "_COG",
    "_Georef",
    "_Spatial",
    "_Terrain",
    "_Vector",
}


def _taken_from_the_engines(source: str) -> set[str]:
    """The names that a module imports from the raster engines, or a module of theirs.

    Args:
        source: The text of the module.

    Returns:
        set[str]: The names, as they are called there.
    """
    taken: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(ENGINES):
            taken |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module == "pyramids.dataset":
            taken |= {alias.name for alias in node.names if alias.name == "engines"}
        elif isinstance(node, ast.Import):
            taken |= {
                alias.name for alias in node.names if alias.name.startswith(ENGINES)
            }
    return taken


def _taken_below(folder: Path) -> set[str]:
    """The names taken by all modules below a folder."""
    names: set[str] = set()
    for path in folder.rglob("*.py"):
        names |= _taken_from_the_engines(path.read_text(encoding="utf-8"))
    return names


@cache
def _functions() -> dict[str, list[str]]:
    """Where each function of the package is defined, by its name."""
    found: dict[str, list[str]] = defaultdict(list)
    for path in SOURCE.rglob("*.py"):
        for line in re.findall(
            r"^ *def (\w+)\(", path.read_text(encoding="utf-8"), re.MULTILINE
        ):
            found[line].append(path.relative_to(SOURCE).as_posix())
    return found


def test_netcdf_takes_only_the_classes_that_it_extends():
    """Move a helper that is wanted here to `base/`, `feature/` or `dataset/`."""
    assert _taken_below(SOURCE / "netcdf") == EXTENDED


def test_a_mesh_takes_nothing():
    """A mesh is no raster, and extends no raster engine."""
    assert _taken_below(SOURCE / "netcdf" / "ugrid") == set()


@pytest.mark.parametrize(
    "statement, taken",
    [
        ("from pyramids.dataset.engines.io import _IO, _helper", {"_IO", "_helper"}),
        ("from pyramids.dataset.engines import _Vector", {"_Vector"}),
        ("from pyramids.dataset import engines", {"engines"}),
        ("import pyramids.dataset.engines.io as io", {f"{ENGINES}.io"}),
        ("def f():\n    from pyramids.dataset.engines.io import _late", {"_late"}),
        ("from pyramids.netcdf.engines.interop import _anything", set()),
        ("from pyramids.dataset import Dataset", set()),
    ],
)
def test_every_way_to_import_is_seen(statement, taken):
    """The check finds each spelling, and leaves the engines of `netcdf/` alone."""
    assert _taken_from_the_engines(statement) == taken


@pytest.mark.parametrize(
    "helper",
    [
        "_integrate_paths",
        "_paths_to_geometry",
        "_time_bracket",
        "_split_lon_bbox",
        "_require_antimeridian_seam",
        "_crop_seam_halves",
        "_stitch_lon_halves",
        "resolve_read_window",
    ],
)
def test_a_shared_helper_is_defined_once(helper):
    """It was moved, and not copied."""
    defined = _functions()[helper]
    assert len(defined) == 1, defined
    assert "engines/" not in defined[0], defined
