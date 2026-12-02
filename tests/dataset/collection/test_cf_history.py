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

from tests.dataset.collection._helpers import make_int16_collection

pytestmark = pytest.mark.core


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
