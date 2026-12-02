"""Tests for the opt-in streaming path of ``Analysis.apply`` (``elementwise=True``).

The tiled path must be byte-identical to the default whole-array pass for a per-pixel
``func``, including across 256-px tile seams, for both a plain band and a band carrying a
no-data value, and it must honour band selection and the ``inplace`` flag.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset

pytestmark = pytest.mark.core


@pytest.mark.filterwarnings("ignore:.*elementwise=.*:DeprecationWarning")
class TestApplyElementwise:
    """The ``elementwise=True`` tiled path matches the default whole-array apply.

    ``elementwise=`` is deprecated (removal 0.90.0); these keep its behavioural coverage
    under a warning filter until it goes.
    """

    @pytest.mark.parametrize(
        "func",
        [np.abs, lambda v: v * 2 + 1, np.sqrt],
        ids=["abs", "affine", "sqrt"],
    )
    def test_matches_whole_array_across_tile_boundaries(self, func):
        """A raster larger than one 256-px tile transforms identically streamed and whole.

        Args:
            func: A per-pixel callable applied to the domain values.

        Test scenario:
            ``apply(elementwise=True)`` on a 300x300 raster equals ``apply()`` cell for cell.
        """
        arr = (np.random.default_rng(0).random((300, 300)) * 50).astype("float64")
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 15.0), cell_size=0.05, epsg=4326
            ),
        )
        streamed = ds.analysis.apply(func, elementwise=True).io.read_array()
        whole = ds.analysis.apply(func, elementwise=False).io.read_array()
        np.testing.assert_array_equal(
            streamed, whole, err_msg="Streamed apply must match the whole-array apply"
        )

    def test_preserves_no_data_cells(self):
        """No-data cells stay no-data and only domain cells are transformed.

        Test scenario:
            A raster with scattered no-data in different tiles keeps those cells and doubles
            the rest, matching the whole-array pass.
        """
        arr = np.ones((300, 300), dtype="float64") * 3.0
        arr[10, 10] = -9999.0
        arr[290, 295] = -9999.0
        ds = Dataset.from_array(
            arr,
            no_data_value=-9999.0,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 15.0), cell_size=0.05, epsg=4326
            ),
        )
        streamed = ds.analysis.apply(lambda v: v * 2, elementwise=True).io.read_array()
        whole = ds.analysis.apply(lambda v: v * 2, elementwise=False).io.read_array()
        np.testing.assert_array_equal(
            streamed, whole, err_msg="No-data layout and domain map must match"
        )
        assert streamed[10, 10] == -9999.0, "No-data cell must be preserved"

    def test_band_selection(self):
        """A non-default band is streamed and returned as a single-band result.

        Test scenario:
            ``apply(elementwise=True, band=1)`` on a 2-band raster transforms band 1 and the
            result matches the whole-array apply on the same band.
        """
        arr = np.stack(
            [
                np.zeros((300, 300), dtype="float64"),
                (np.random.default_rng(1).random((300, 300)) * 10).astype("float64"),
            ]
        )
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 15.0), cell_size=0.05, epsg=4326
            ),
        )
        streamed = ds.analysis.apply(np.abs, band=1, elementwise=True).io.read_array()
        whole = ds.analysis.apply(np.abs, band=1, elementwise=False).io.read_array()
        assert streamed.shape == (300, 300), (
            f"Expected single band, got {streamed.shape}"
        )
        np.testing.assert_array_equal(
            streamed, whole, err_msg="Band-1 streamed apply must match whole-array"
        )

    def test_inplace_streaming(self):
        """``elementwise=True`` with ``inplace=True`` updates the source in place.

        Test scenario:
            The call returns ``self`` and the source array is the doubled result.
        """
        arr = (np.random.default_rng(2).random((300, 300)) * 4).astype("float64")
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 15.0), cell_size=0.05, epsg=4326
            ),
        )
        result = ds.analysis.apply(lambda v: v * 2, inplace=True, elementwise=True)
        assert result is ds, "inplace streaming apply should return self"
        np.testing.assert_array_equal(
            ds.io.read_array(),
            arr * 2,
            err_msg="In-place streamed result must be doubled",
        )

    def test_all_nodata_tile_with_vectorize_fallback_func(self):
        """A fully-no-data tile does not crash the np.vectorize fallback path.

        Test scenario:
            A raster whose last 256-px tile is entirely no-data, transformed with a scalar
            conditional func (which forces the np.vectorize fallback on array input), streams
            without raising and matches the whole-array pass.
        """
        arr = (np.random.default_rng(3).random((300, 300)) * 10).astype("float64")
        arr[256:300, 256:300] = -9999.0
        ds = Dataset.from_array(
            arr,
            no_data_value=-9999.0,
            geo_ref=GeoReference(
                top_left_corner=(0.0, 15.0), cell_size=0.05, epsg=4326
            ),
        )
        func = lambda v: 1.0 if v > 5 else 0.0  # noqa: E731 - forces vectorize fallback
        streamed = ds.analysis.apply(func, elementwise=True).io.read_array()
        whole = ds.analysis.apply(func, elementwise=False).io.read_array()
        np.testing.assert_array_equal(
            streamed,
            whole,
            err_msg="empty-domain tile must not crash and must match the whole-array pass",
        )
        assert streamed[270, 270] == -9999.0, "no-data cell in the empty tile preserved"


class TestApplyMultiBand:
    """``apply`` with the default ``band=None`` transforms every band (#1690).

    The default flipped from ``band=0`` (single band) to ``band=None`` (all bands); an
    explicit ``int`` band still yields a single-band result.
    """

    @staticmethod
    def _two_band(no_data_value=None):
        """A 2x2, two-band raster: band 0 all 2.0, band 1 all 5.0 unless overridden."""
        arr = np.stack(
            [
                np.full((2, 2), 2.0, dtype="float64"),
                np.full((2, 2), 5.0, dtype="float64"),
            ]
        )
        return Dataset.from_array(
            arr,
            no_data_value=no_data_value,
            geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
        )

    def test_default_transforms_every_band(self):
        """``apply(func)`` with no band returns a result with the source's band count."""
        ds = self._two_band()
        result = ds.analysis.apply(lambda v: v * 2)
        out = result.io.read_array()
        assert result.band_count == 2, f"expected 2 bands, got {result.band_count}"
        assert out.shape == (2, 2, 2), f"expected (2, 2, 2), got {out.shape}"
        np.testing.assert_array_equal(out[0], np.full((2, 2), 4.0))
        np.testing.assert_array_equal(out[1], np.full((2, 2), 10.0))

    def test_explicit_int_band_returns_single_band(self):
        """An explicit ``int`` band still returns a single-band result."""
        ds = self._two_band()
        result = ds.analysis.apply(lambda v: v * 2, band=0)
        out = result.io.read_array()
        assert result.band_count == 1, f"expected single band, got {result.band_count}"
        np.testing.assert_array_equal(out, np.full((2, 2), 4.0))

    def test_all_bands_preserve_their_gaps(self):
        """Each band keeps its own no-data cells while its domain is transformed."""
        arr = np.stack(
            [
                np.array([[1.0, -9999.0], [3.0, 4.0]]),
                np.array([[5.0, 6.0], [-9999.0, 8.0]]),
            ]
        )
        ds = Dataset.from_array(
            arr,
            no_data_value=-9999.0,
            geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
        )
        out = ds.analysis.apply(lambda v: v * 2).io.read_array()
        assert out[0, 0, 1] == -9999.0, "band 0 gap must be preserved"
        assert out[1, 1, 0] == -9999.0, "band 1 gap must be preserved"
        assert out[0, 0, 0] == 2.0, "band 0 domain must double"
        assert out[1, 0, 0] == 10.0, "band 1 domain must double"

    def test_all_bands_preserve_unset_nodata(self):
        """A band with no declared sentinel keeps ``None`` — not a fabricated ``NaN`` (#1690 M1).

        The single-band path passes a scalar ``None`` to ``_build_dataset`` (which then skips
        setting a sentinel); the multi-band path must preserve the same per-band ``None`` rather
        than run ``SetNoDataValue(None)`` and recover a ``NaN``.
        """
        arr = np.stack(
            [
                np.array([[1, 2], [3, 4]], dtype="int16"),
                np.array([[5, 6], [7, 8]], dtype="int16"),
            ]
        )
        ds = Dataset.from_array(
            arr,
            no_data_value=None,
            geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
        )
        assert ds.no_data_value == (None, None), (
            f"precondition: source should have no sentinels, got {ds.no_data_value}"
        )
        result = ds.analysis.apply(lambda v: v * 2)
        assert result.no_data_value == (None, None), (
            "unset per-band sentinels must be preserved, not fabricated as NaN; "
            f"got {result.no_data_value}"
        )

    def test_all_bands_widen_int_source_to_float(self):
        """A float-valued func on an int multi-band raster widens every band to float64.

        Exercises ``_apply_all_bands``' common-dtype selection: each band probes a float
        result, and the assembled destination is written at that widened dtype.
        """
        arr = np.stack(
            [
                np.array([[1, 2], [3, 4]], dtype="int16"),
                np.array([[5, 6], [7, 8]], dtype="int16"),
            ]
        )
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
        )
        result = ds.analysis.apply(lambda v: v / 2)
        assert result.dtype == ["float64", "float64"], (
            f"both bands should widen to float64, got {result.dtype}"
        )
        out = result.io.read_array()
        np.testing.assert_array_equal(out[0], np.array([[0.5, 1.0], [1.5, 2.0]]))
        np.testing.assert_array_equal(out[1], np.array([[2.5, 3.0], [3.5, 4.0]]))

    def test_multiband_inplace_updates_source(self):
        """``apply(inplace=True)`` with the default band mutates every band of the source."""
        ds = self._two_band()
        ds.analysis.apply(lambda v: v * 2, inplace=True)
        out = ds.io.read_array()
        assert ds.band_count == 2, f"source should keep 2 bands, got {ds.band_count}"
        np.testing.assert_array_equal(out[0], np.full((2, 2), 4.0))
        np.testing.assert_array_equal(out[1], np.full((2, 2), 10.0))

    @pytest.mark.filterwarnings("ignore:.*elementwise=.*:DeprecationWarning")
    def test_multiband_elementwise_matches_whole_array(self):
        """``elementwise=True`` with the default band streams every band, matching whole-array."""
        ds = self._two_band()
        streamed = ds.analysis.apply(lambda v: v * 2, elementwise=True).io.read_array()
        whole = ds.analysis.apply(lambda v: v * 2).io.read_array()
        assert streamed.shape == (2, 2, 2), f"expected (2, 2, 2), got {streamed.shape}"
        np.testing.assert_array_equal(streamed, whole)

    def test_single_band_default_matches_band_zero(self):
        """On a single-band raster ``band=None`` equals the old ``band=0`` default (2-D result)."""
        arr = np.full((3, 3), 7.0, dtype="float64")
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0.0, 3.0), cell_size=1.0, epsg=4326),
        )
        default = ds.analysis.apply(lambda v: v + 1).io.read_array()
        explicit = ds.analysis.apply(lambda v: v + 1, band=0).io.read_array()
        assert default.shape == (3, 3), f"single band stays 2-D, got {default.shape}"
        np.testing.assert_array_equal(default, explicit)


class TestApplyElementwiseDeprecation:
    """``elementwise=`` is deprecated in favour of ``map_blocks`` (#1690)."""

    def test_elementwise_true_warns_and_points_at_map_blocks(self):
        """Passing ``elementwise=True`` emits a DeprecationWarning naming ``map_blocks``."""
        arr = np.full((4, 4), 3.0, dtype="float64")
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
        )
        with pytest.warns(DeprecationWarning, match="map_blocks"):
            ds.analysis.apply(lambda v: v * 2, elementwise=True)

    def test_default_apply_does_not_warn(self):
        """The whole-array default (no ``elementwise=``) fires no DeprecationWarning."""
        arr = np.full((4, 4), 3.0, dtype="float64")
        ds = Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            ds.analysis.apply(lambda v: v * 2)
