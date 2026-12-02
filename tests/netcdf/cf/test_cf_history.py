"""CF `history` provenance on single-`Dataset` NetCDF write / round-trip (#1706).

The chain is seeded from an input file's own root `history` on read, extended by
mutating operations, and stamped back on write — so lineage round-trips. A value
set by hand through `set_global_attribute("history", ...)` overrides the chain
rather than being duplicated by it. These run in the extras-free ``core`` suite.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from pyramids.netcdf import GeoReference, NetCDF

pytestmark = pytest.mark.core

GEO = GeoReference(top_left_corner=(0.0, 0.0), cell_size=0.05, epsg=4326)
EXTERNAL = "2020-01-01T00:00:00Z: external step"


def _make_nc():
    """A small writable in-memory NetCDF container (float32, 4x5, EPSG:4326)."""
    arr = np.arange(20, dtype="float32").reshape(4, 5)
    return NetCDF.from_array(arr=arr, geo_ref=GEO, variable_name="temp")


def _written_history(tmp_path, nc, name="out.nc") -> str | None:
    """Write ``nc`` to a netCDF under ``tmp_path`` and read back its root `history`."""
    path = str(tmp_path / name)
    nc.to_file(path)
    return dict(
        NetCDF.read_file(path, open_as_multi_dimensional=True).global_attributes
    ).get("history")


class TestNetcdfHistoryProvenance:
    """Seed-from-file, append-on-op, and manual override for the NetCDF write seam."""

    def test_pristine_netcdf_writes_no_history_key(self, tmp_path):
        """A cube with no history and no ops writes no `history` attribute.

        Args:
            tmp_path: pytest temp directory.
        """
        assert _written_history(tmp_path, _make_nc()) is None, "no history expected"

    def test_existing_history_is_preserved_on_write_back(self, tmp_path):
        """Reading a file with a root `history` and writing it back keeps that line.

        Args:
            tmp_path: pytest temp directory.
        """
        seeded = _make_nc()
        seeded.set_global_attribute("history", EXTERNAL)
        src = str(tmp_path / "src.nc")
        seeded.to_file(src)

        nc = NetCDF.read_file(src, open_as_multi_dimensional=True)
        assert _written_history(tmp_path, nc, "back.nc").splitlines() == [EXTERNAL], (
            "an unmodified round-trip must preserve the single existing line"
        )

    def test_op_line_is_appended_below_the_seeded_history(self, tmp_path):
        """A mutating op after a seeded read writes its line below the existing one.

        Args:
            tmp_path: pytest temp directory.

        Test scenario:
            The file's `history` seeds the chain as line 1; a stamped op lands as a
            new, timestamped line below it.
        """
        seeded = _make_nc()
        seeded.set_global_attribute("history", EXTERNAL)
        src = str(tmp_path / "src.nc")
        seeded.to_file(src)

        nc = NetCDF.read_file(src, open_as_multi_dimensional=True)
        nc._stamp_history("reduce(dim='time')")
        lines = _written_history(tmp_path, nc, "appended.nc").splitlines()
        assert lines[0] == EXTERNAL, f"seed must stay line 1, got {lines}"
        assert re.match(
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z: reduce\(dim='time'\)$", lines[-1]
        ), lines[-1]

    def test_set_global_attribute_history_sets_and_takes_precedence(self, tmp_path):
        """A hand-set `history` is set immediately and written verbatim, not duplicated.

        Args:
            tmp_path: pytest temp directory.

        Test scenario:
            `set_global_attribute("history", "x")` updates `global_attributes` now,
            and overrides the auto-stamped chain on write even when an op has also
            stamped a line — the file carries exactly the hand-set value.
        """
        nc = _make_nc()
        nc._stamp_history("auto(step)")
        nc.set_global_attribute("history", "hand set value")
        assert nc.global_attributes["history"] == "hand set value", (
            "set_global_attribute must update the attribute immediately"
        )
        assert _written_history(tmp_path, nc) == "hand set value", (
            "a hand-set history overrides the chain and is not duplicated by it"
        )


class TestStreamingPathSeam:
    """The streaming `to_crs(path=)` / `resample(path=)` seam and CF history (#1706 H1)."""

    def test_streaming_path_write_preserves_source_history(self, tmp_path):
        """`to_crs(..., path=)` on a seeded read must not drop the file's `history`.

        Args:
            tmp_path: pytest temp directory.

        Test scenario:
            This seam (`_stream_root_attrs`) writes before the op's line is stamped
            on the returned object; it must still preserve the source `history`
            verbatim rather than writing a file with none (the H1 regression).
        """
        seeded = _make_nc()
        seeded.set_global_attribute("history", EXTERNAL)
        src = str(tmp_path / "src.nc")
        seeded.to_file(src)

        rd = NetCDF.read_file(src, open_as_multi_dimensional=True)
        out = str(tmp_path / "reproj.nc")
        rd.to_crs(3857, path=out)
        written = dict(
            NetCDF.read_file(out, open_as_multi_dimensional=True).global_attributes
        ).get("history")
        assert written is not None and EXTERNAL in written, (
            f"streaming write must preserve the source history, got {written!r}"
        )

    def test_streaming_path_write_emits_a_manual_override(self, tmp_path):
        """A hand-set `history` is written on the streaming seam too, not dropped.

        Args:
            tmp_path: pytest temp directory.
        """
        nc = _make_nc()
        nc.set_global_attribute("history", "hand set value")
        out = str(tmp_path / "reproj.nc")
        nc.to_crs(3857, path=out)
        written = dict(
            NetCDF.read_file(out, open_as_multi_dimensional=True).global_attributes
        ).get("history")
        assert written == "hand set value", (
            f"streaming write must emit the override, got {written!r}"
        )


class TestEveryNetcdfTransformIsStamped:
    """Every NetCDF-level data-transforming op records a provenance line (#1706)."""

    NETCDF_OPS = [
        "crop",
        "to_crs",
        "resample",
        "reduce",
        "coarsen",
        "rolling",
        "rolling_exp",
        "diff",
        "cumsum",
        "cumprod",
        "shift",
        "rank",
        "interpolate_na",
        "interp",
        "anomaly",
        "pad",
        "bfill",
        "ffill",
        "dropna",
    ]

    @pytest.mark.parametrize("op", NETCDF_OPS)
    def test_netcdf_transform_is_history_stamped(self, op):
        """`NetCDF.<op>` is wrapped by the history-stamping decorator.

        Args:
            op: The transforming method name defined on NetCDF.
        """
        assert hasattr(getattr(NetCDF, op), "__wrapped__"), f"{op} must be stamped"

    @pytest.mark.parametrize("op", ["clip", "fillna", "round", "astype", "apply"])
    def test_inherited_cellwise_raster_op_is_not_stamped(self, op):
        """A cell-wise op inherited from `Dataset` stays unstamped — raster history is out of scope.

        Args:
            op: The inherited raster cell-wise method name.
        """
        assert not hasattr(getattr(NetCDF, op), "__wrapped__"), (
            f"{op} is a raster cell-wise op inherited from Dataset; out of scope for #1706"
        )
