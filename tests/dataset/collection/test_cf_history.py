"""CF `history` provenance stamped onto a written cube (#1706).

A chain of mutating collection ops (`align`, `apply`, …) accumulates a
newest-last, timestamped step log, and `to_netcdf` stamps it onto the file's
root `history` attribute. These run in the extras-free ``core`` suite: the
chain is eager and the write goes through pyramids' own GDAL multidimensional
writer, so no lazy backend is involved.
"""

from __future__ import annotations

import re

import pytest
from osgeo import gdal

from pyramids.dataset.collection import DatasetCollection
from tests.dataset.collection._helpers import make_int16_collection

pytestmark = pytest.mark.core

#: Every data-transforming cube op expected to record a provenance line. `align` / `apply`
#: carry inline decorators; the rest are wrapped by the module-level loop in collection.py.
STAMPED_OPS = [
    "align",
    "anomaly",
    "apply",
    "bfill",
    "crop",
    "cumprod",
    "cumsum",
    "cumulative_integrate",
    "diff",
    "differentiate",
    "dropna",
    "ffill",
    "interp",
    "interp_like",
    "interpolate_na",
    "pad",
    "rank",
    "rolling",
    "rolling_exp",
    "shift",
    "to_crs",
]


def _root_history(path: str) -> str | None:
    """Return the root `history` attribute of a written netCDF, or None if absent."""
    rg = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    for attr in rg.GetAttributes():
        if attr.GetName() == "history":
            return attr.ReadAsString()
    return None


class TestCubeHistoryProvenance:
    """`history` is written for a mutated cube and absent for a pristine one."""

    def test_fresh_collection_has_empty_history_and_writes_no_key(self, tmp_path):
        """A freshly read, unmodified cube has `cf_history == ""` and no `history` key.

        Args:
            tmp_path: pytest temp directory.
        """
        col, _ = make_int16_collection(tmp_path)
        assert col.cf_history == "", "a pristine cube carries no history"
        out = str(tmp_path / "pristine.nc")
        col.to_netcdf(out)
        assert _root_history(out) is None, "a pristine cube must write no history key"

    def test_op_chain_writes_one_newest_last_line_per_step(self, tmp_path):
        """`align().apply().to_netcdf()` writes exactly two lines, align then apply.

        Args:
            tmp_path: pytest temp directory.

        Test scenario:
            Each mutating op appends one timestamped line carrying the op name; the
            cube writer stamps the chain onto the root `history`, newest last.
        """
        col, _ = make_int16_collection(tmp_path)
        chained = col.align(col._base).apply(lambda v: v)
        out = str(tmp_path / "chained.nc")
        chained.to_netcdf(out)

        history = _root_history(out)
        assert history is not None, "a mutated cube must carry a history attribute"
        lines = history.splitlines()
        assert len(lines) == 2, f"expected two history lines, got {lines}"
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z: align\(", lines[0]), (
            lines[0]
        )
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z: apply\(", lines[1]), (
            lines[1]
        )

    def test_the_chain_is_carried_onto_the_new_collection_each_op_returns(
        self, tmp_path
    ):
        """Each op returns a new collection whose `cf_history` extends its parent's.

        Args:
            tmp_path: pytest temp directory.
        """
        col, _ = make_int16_collection(tmp_path)
        aligned = col.align(col._base)
        applied = aligned.apply(lambda v: v)
        assert col.cf_history == "", "the source collection is not mutated"
        assert len(aligned.cf_history.splitlines()) == 1, aligned.cf_history
        assert len(applied.cf_history.splitlines()) == 2, applied.cf_history


class TestEveryTransformingOpIsStamped:
    """Every data-transforming cube op is wired to record a provenance line (#1706)."""

    @pytest.mark.parametrize("op", STAMPED_OPS)
    def test_op_is_history_stamped(self, op):
        """`DatasetCollection.<op>` is wrapped by the history-stamping decorator.

        Args:
            op: The transforming method name.

        Test scenario:
            The decorator uses `functools.wraps`, so a stamped method exposes
            `__wrapped__`; a structural op (`rename_dims`) does not.
        """
        method = getattr(DatasetCollection, op)
        assert hasattr(method, "__wrapped__"), f"{op} must be history-stamped"

    def test_an_excluded_op_is_not_stamped(self):
        """`reduce_time` is deliberately left unstamped (it returns bare Datasets)."""
        assert not hasattr(DatasetCollection.reduce_time, "__wrapped__"), (
            "reduce_time returns a list of rasters, which carry no CF history"
        )
