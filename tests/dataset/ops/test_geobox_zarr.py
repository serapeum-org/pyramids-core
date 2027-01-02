"""Unit tests for :mod:`pyramids.dataset.ops._geobox_zarr` (pixel-centre maths).

The real-zarr GeoZarr tests (write_geobox / read_geobox / detect_data_var / finalize_zarr_metadata)
moved to the pyramids-lazy plugin — they need the zarr stack. The backend-free pixel-centre
coordinate maths stays here, and the way `finalize_zarr_metadata` reaches zarr.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.dataset.ops import _geobox_zarr
from pyramids.dataset.ops._geobox_zarr import pixel_centre_coords

pytestmark = pytest.mark.core

_GT = (0.0, 1.0, 0.0, 4.0, 0.0, -1.0)


class TestPixelCentreCoords:
    """Tests for pixel_centre_coords."""

    def test_centre_offsets(self):
        """Coordinates are at pixel centres, not edges.

        Test scenario:
            For origin (0, 4), dx=1, dy=-1, a 4×5 grid: x starts at 0.5 and steps
            by 1; y starts at 3.5 and steps by -1 (north-up).
        """
        x, y = pixel_centre_coords(_GT, rows=4, cols=5)
        np.testing.assert_allclose(x, [0.5, 1.5, 2.5, 3.5, 4.5], err_msg=f"x={x}")
        np.testing.assert_allclose(y, [3.5, 2.5, 1.5, 0.5], err_msg=f"y={y}")

    def test_lengths_match_rows_cols(self):
        """x has length cols and y has length rows.

        Test scenario:
            A 3-row, 7-col request yields len(x)==7 and len(y)==3.
        """
        x, y = pixel_centre_coords(_GT, rows=3, cols=7)
        assert (len(x), len(y)) == (7, 3), f"lengths wrong: x={len(x)}, y={len(y)}"

    def test_single_row_and_col(self):
        """A 1×1 grid yields one centre coordinate on each axis.

        Test scenario:
            rows=1, cols=1 returns x=[0.5] and y=[3.5] for the sample transform.
        """
        x, y = pixel_centre_coords(_GT, rows=1, cols=1)
        np.testing.assert_allclose(x, [0.5], err_msg=f"x={x}")
        np.testing.assert_allclose(y, [3.5], err_msg=f"y={y}")


class TestFinalizeZarrMetadata:
    """`finalize_zarr_metadata` gets zarr from the extras helper."""

    _GEOBOX = {
        "root_attrs": {"a": 1},
        "data_attrs": {"b": 2},
        "epsg": 4326,
        "geotransform": _GT,
        "crs_wkt": "",
        "rows": 4,
        "cols": 5,
        "dims": ("y", "x"),
    }

    def test_the_attributes_are_set_and_consolidated(self, monkeypatch):
        """The attributes go to the root and to the data, and the store is consolidated.

        Test scenario:
            A stand-in for zarr hands out a group of plain dictionaries, so this runs
            without the package.
        """
        root = type("Root", (dict,), {"attrs": {}})(data=SimpleNamespace(attrs={}))
        consolidated = []
        zarr = SimpleNamespace(
            open_group=lambda store, mode: root,
            consolidate_metadata=consolidated.append,
        )
        monkeypatch.setattr(_geobox_zarr, "import_zarr", lambda message: zarr)
        monkeypatch.setattr(_geobox_zarr, "write_geobox", lambda *_a, **_k: None)

        _geobox_zarr.finalize_zarr_metadata("the store", **self._GEOBOX)

        assert (root.attrs, root["data"].attrs) == ({"a": 1}, {"b": 2})
        assert consolidated == ["the store"]

    @pytest.mark.core_only  # reaches the zarr gate on purpose
    def test_without_zarr_the_install_hint_is_raised(self, monkeypatch):
        """A missing zarr names the package to install, where it was a `ModuleNotFoundError`."""
        monkeypatch.setitem(sys.modules, "zarr", None)
        with pytest.raises(
            OptionalPackageDoesNotExist, match="pip install pyramids-lazy"
        ):
            _geobox_zarr.finalize_zarr_metadata("the store", **self._GEOBOX)


def test_rows_that_are_not_equally_far_apart_end_where_they_end():
    """The first step put the last of these rows at 17 degrees (#2172)."""
    group = {"x": np.array([0.0, 10.0]), "y": np.array([50.0, 39.0, 29.0, 20.0])}
    expected = (-5.0, 10.0, 0.0, 55.0, 0.0, -10.0)
    assert _geobox_zarr._transform_from_xy(group) == expected
