"""A root container must forward `to_crs`'s warp keywords, not silently drop them."""

from __future__ import annotations

from pathlib import Path

import pytest

from pyramids.dataset.engines.spatial import _Spatial
from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core

_DATA = Path(__file__).parents[2] / "data" / "netcdf"
_NC = _DATA / "cf__7v__1d3-2d3-3d1__y-asc.nc"


class TestTheContainerForwardsTheWarpKeywords:
    """`cell_size`, `bbox` and `multithread` reach the engine on a container as on a variable.

    Test scenario:
        0.90.0 added the three to `NetCDFBase.to_crs` because the removed `warped_view` was the
        only member pairing them with the NetCDF labelling (#1645). The container branch fans out
        through `_apply_to_all_variables` with a hand-built kwargs dict, so a keyword added to the
        signature does not reach the per-variable calls unless it is added there too.

        Asserted on what the engine receives rather than on the result's `cell_size`: a
        container's own raster is a placeholder for its variables' grid, so `result.cell_size`
        reads 1.0 whether or not the keyword was honoured, and an assertion on it would pass for
        the wrong reason.
    """

    @staticmethod
    def _received(monkeypatch, **kwargs) -> list[tuple]:
        """Return the (cell_size, bbox, multithread) each engine call saw."""
        seen: list[tuple] = []
        original = _Spatial.to_crs

        def spy(self, *args, **call_kwargs):
            seen.append(
                (
                    call_kwargs.get("cell_size"),
                    call_kwargs.get("bbox"),
                    call_kwargs.get("multithread"),
                )
            )
            return original(self, *args, **call_kwargs)

        monkeypatch.setattr(_Spatial, "to_crs", spy)
        NetCDFBase.read_file(str(_NC)).to_crs(3857, **kwargs)
        return seen

    def test_a_container_forwards_cell_size_and_multithread(self, monkeypatch):
        """The keywords arrive at the engine instead of being dropped by the fan-out."""
        container = NetCDFBase.read_file(str(_NC))
        assert container._is_root_container, "fixture must be a root container"

        seen = self._received(monkeypatch, cell_size=500000.0, multithread=True)

        assert seen, "the container path never reached _Spatial.to_crs"
        assert all(c == pytest.approx(500000.0) for c, _, _ in seen), (
            f"cell_size was dropped by the container fan-out: {seen}"
        )
        assert all(m is True for _, _, m in seen), f"multithread was dropped: {seen}"

    def test_a_container_forwards_bbox(self, monkeypatch):
        """`bbox` reaches the engine too -- it shares the fan-out dict with the other two."""
        box = (-20.0, -10.0, 20.0, 10.0)

        seen = self._received(monkeypatch, bbox=box)

        assert seen, "the container path never reached _Spatial.to_crs"
        assert all(b == box for _, b, _ in seen), f"bbox was dropped: {seen}"

    def test_the_defaults_are_still_the_defaults(self, monkeypatch):
        """Passing none of the three forwards the engine's own defaults, not stray values."""
        seen = self._received(monkeypatch)

        assert seen == [(None, None, False)] * len(seen), (
            f"unpassed keywords must arrive as their defaults, got {seen}"
        )

    def test_a_container_bbox_reaches_the_warp_end_to_end(self):
        """Passing `bbox` changes the reprojected container's extent, not just the engine call.

        Test scenario:
            The boundary assertions above prove the keyword is forwarded; this one proves it is
            honoured. `bbox` is observable where `cell_size` is not -- a container's reprojected
            `total_bounds` does reflect the requested box, while its `cell_size` stays at the
            placeholder 1.0 either way, which is why the two keywords are asserted at different
            altitudes.

            Compared against the unboxed warp rather than against the box itself: the container
            fans out per variable, so the result is the union over them and need not equal the
            requested rectangle exactly. What must hold is that the box changed the answer.
        """
        plain = NetCDFBase.read_file(str(_NC)).to_crs(3857).total_bounds
        box = (-2.0e6, -1.0e6, 2.0e6, 1.0e6)

        boxed = NetCDFBase.read_file(str(_NC)).to_crs(3857, bbox=box).total_bounds

        assert list(boxed) != list(plain), (
            f"bbox did not reach the warp: boxed extent {list(boxed)} equals the unboxed "
            f"{list(plain)}"
        )
        assert boxed[0] == pytest.approx(box[0]), (
            f"the west edge should come from the requested box {box[0]}, got {boxed[0]}"
        )
        assert boxed[3] == pytest.approx(box[3]), (
            f"the north edge should come from the requested box {box[3]}, got {boxed[3]}"
        )
