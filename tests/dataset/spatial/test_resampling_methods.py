"""Tests for the expanded resampling-method registry and its resolver.

Covers `pyramids.base._resampling.INTERPOLATION_METHODS` (the full GDAL ``GRA_*``
warp set with rasterio-style snake_case names) and
`pyramids.base._resampling.resolve_resampling` (case/whitespace-insensitive name ->
constant resolution), plus the wiring through `Dataset.resample` and
`Dataset.to_crs`.
"""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal, osr

from pyramids.base._resampling import (
    INTERPOLATION_METHODS,
    resolve_resampling,
)
from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.dataset.engines.cog import _RESAMPLING_ALG
from pyramids.dataset.merge import merge_rasters

pytestmark = pytest.mark.core

EXPECTED_BASE_METHODS = [
    "nearest neighbor",
    "nearest",
    "bilinear",
    "cubic",
    "cubic_spline",
    "lanczos",
    "average",
    "mode",
    "max",
    "min",
    "med",
    "q1",
    "q3",
]


def _checkerboard_dataset(size: int = 8) -> Dataset:
    """Build a small checkerboard raster (values 0/100) for method-sensitivity tests.

    Args:
        size: Number of rows/cols of the square raster.

    Returns:
        Dataset: A single-band float32 EPSG:4326 dataset with a 0/100 checkerboard.
    """
    arr = np.indices((size, size)).sum(axis=0) % 2 * 100.0
    return Dataset.from_array(
        arr.astype("float32"),
        geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
    )


class TestInterpolationMethodsRegistry:
    """Tests for the INTERPOLATION_METHODS mapping content."""

    @pytest.mark.parametrize("name", EXPECTED_BASE_METHODS)
    def test_base_methods_present(self, name):
        """Every always-available GDAL warp algorithm is registered.

        Args:
            name: A method name that must exist on any supported GDAL.

        Test scenario:
            The registry contains the full base ``GRA_*`` set with
            rasterio-style snake_case names plus the historical
            ``"nearest neighbor"`` alias.
        """
        assert name in INTERPOLATION_METHODS, f"{name!r} missing from registry"

    def test_legacy_alias_maps_to_nearest(self):
        """``"nearest neighbor"`` and ``"nearest"`` resolve to the same constant.

        Test scenario:
            The historical pyramids name stays as an alias so existing
            callers keep working unchanged.
        """
        assert (
            INTERPOLATION_METHODS["nearest neighbor"]
            == INTERPOLATION_METHODS["nearest"]
            == gdal.GRA_NearestNeighbour
        ), "legacy alias must equal the snake_case name"

    def test_version_guarded_methods_match_gdal(self):
        """``sum``/``rms`` are present exactly when the GDAL build has them.

        Test scenario:
            The registry never references a missing constant (import-safe on
            older GDAL) and never silently drops one that exists.
        """
        assert ("sum" in INTERPOLATION_METHODS) == hasattr(gdal, "GRA_Sum"), (
            "'sum' registration must track gdal.GRA_Sum availability"
        )
        assert ("rms" in INTERPOLATION_METHODS) == hasattr(gdal, "GRA_RMS"), (
            "'rms' registration must track gdal.GRA_RMS availability"
        )


class TestResolveResampling:
    """Tests for the resolve_resampling name resolver."""

    def test_case_and_whitespace_insensitive(self):
        """Names are normalised before lookup.

        Test scenario:
            ``" Lanczos "`` resolves despite case and padding.
        """
        assert resolve_resampling(" Lanczos ") == gdal.GRA_Lanczos, (
            "resolver must normalise case/whitespace"
        )

    def test_unknown_method_raises_with_valid_names(self):
        """An unsupported name raises ValueError listing valid names.

        Test scenario:
            ``"sinc"`` is not a GDAL warp algorithm; the error message must
            name at least one valid method so it is self-documenting.
        """
        with pytest.raises(ValueError, match="does not exist") as exc:
            resolve_resampling("sinc")
        assert "bilinear" in str(exc.value), (
            f"error should list valid methods, got: {exc.value}"
        )

    def test_version_gated_method_names_the_gdal_requirement(self, monkeypatch):
        """A version-gated method missing on the build names the GDAL version (N4).

        Test scenario:
            Simulate an older GDAL without ``GRA_Sum`` by removing ``"sum"`` from
            the registry; resolving it must mention the GDAL version requirement,
            not the generic "does not exist" listing.
        """
        monkeypatch.delitem(INTERPOLATION_METHODS, "sum", raising=False)
        with pytest.raises(ValueError, match="requires GDAL >= 3.1") as exc:
            resolve_resampling("sum")
        assert "GRA_Sum" in str(exc.value), (
            f"message should name the constant: {exc.value}"
        )

    @pytest.mark.parametrize("bad_method", [3, None, b"bilinear"])
    def test_non_string_raises_type_error(self, bad_method):
        """A non-string method raises TypeError.

        Args:
            bad_method: Non-string value a caller might pass by mistake.

        Test scenario:
            An int (e.g. a raw GDAL constant), None, and a bytes name are
            all rejected explicitly.
        """
        with pytest.raises(TypeError, match="must be a string"):
            resolve_resampling(bad_method)


class TestResampleAllMethods:
    """End-to-end: every registered method works through Dataset.resample."""

    @pytest.mark.parametrize("method", sorted(INTERPOLATION_METHODS))
    def test_resample_runs_and_shapes(self, method):
        """Each method resamples an 8x8 raster to 2x cell size without error.

        Args:
            method: Registry method name under test.

        Test scenario:
            Doubling the cell size halves rows/cols for every algorithm; no
            method raises and the output grid is the expected 4x4.
        """
        src = _checkerboard_dataset(8)
        dst = src.spatial.resample(2.0, method=method)
        assert (dst.rows, dst.columns) == (
            4,
            4,
        ), f"{method}: expected 4x4 output, got {(dst.rows, dst.columns)}"

    def test_average_differs_from_nearest_on_checkerboard(self):
        """``average`` aggregates 0/100 cells; ``nearest`` picks one of them.

        Test scenario:
            Downsampling a checkerboard 2x: averaging mixes the two values
            (every output cell is 50), while nearest keeps 0 or 100 — proving
            the method string actually reaches GDAL.
        """
        src = _checkerboard_dataset(8)
        avg = src.spatial.resample(2.0, method="average").io.read_array()
        near = src.spatial.resample(2.0, method="nearest").io.read_array()
        assert np.allclose(avg, 50.0), (
            f"average of 0/100 checkerboard must be 50, got {avg}"
        )
        assert set(np.unique(near)) <= {
            0.0,
            100.0,
        }, f"nearest must keep original values, got {np.unique(near)}"

    def test_to_crs_accepts_new_method(self):
        """``to_crs`` accepts an expanded method name (``average``).

        Test scenario:
            Reprojecting EPSG:4326 -> EPSG:3857 with ``method="average"``
            succeeds, proving the resolver is wired into the warp path.
        """
        src = _checkerboard_dataset(8)
        dst = src.spatial.to_crs(3857, method="average")
        assert dst.epsg == 3857, f"expected EPSG:3857 output, got {dst.epsg}"

    @pytest.mark.parametrize(
        ("method", "vrt_alg"),
        [
            ("nearest", "NearestNeighbour"),
            ("average", "Average"),
            ("bilinear", "Bilinear"),
        ],
    )
    def test_to_crs_default_path_applies_method(self, method, vrt_alg):
        """The default (non-aligned) warp branch honours ``method``.

        Args:
            method: Registry method name passed to ``to_crs``.
            vrt_alg: GDAL's serialized algorithm name expected in the VRT.

        Test scenario:
            ``to_crs`` without ``maintain_alignment`` builds a warped VRT; its
            serialized warp options must carry the requested algorithm rather
            than GDAL's nearest default — guarding against the method being
            validated but silently dropped before :func:`gdal.Warp`.
        """
        src = _checkerboard_dataset(8)
        warped = src.spatial.to_crs(3857, method=method)
        xml = warped.raster.GetMetadata("xml:VRT")
        xml = xml[0] if isinstance(xml, (list, tuple)) else str(xml)
        assert f"<ResampleAlg>{vrt_alg}</ResampleAlg>" in xml, (
            f"warped VRT must record {vrt_alg!r}; warp options were: "
            f"{[line.strip() for line in xml.splitlines() if 'ResampleAlg' in line]}"
        )


class TestMergeRastersNewMethods:
    """merge_rasters accepts the expanded resampling names on reprojection."""

    def test_reprojecting_merge_with_average(self, tmp_path):
        """A cross-CRS merge with ``resampling="average"`` succeeds.

        Test scenario:
            Two overlapping EPSG:4326 tiles merged onto EPSG:3857 with the
            newly-registered ``average`` algorithm produce a readable output —
            proving the resolver feeds gdal.Warp inside merge_rasters.
        """
        a = Dataset.from_array(
            np.full((4, 4), 10.0, dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
        )
        b = Dataset.from_array(
            np.full((4, 4), 20.0, dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(2, 4), cell_size=1.0, epsg=4326),
        )
        pa, pb = str(tmp_path / "a.tif"), str(tmp_path / "b.tif")
        a.io.to_file(pa)
        b.io.to_file(pb)
        out = tmp_path / "merged.tif"
        merge_rasters([pa, pb], out, dst_crs=3857, resampling="average")
        merged = Dataset.read_file(str(out))
        assert merged.epsg == 3857, f"expected EPSG:3857 output, got {merged.epsg}"
        assert merged.io.read_array().size > 0, "merged raster should contain data"


class TestCogEngineResamplingNames:
    """COG-engine decimated reads honour the aligned/normalised method names."""

    @pytest.fixture
    def ramp(self) -> Dataset:
        """A 64x64 float32 ramp dataset on EPSG:4326.

        Returns:
            Dataset: In-memory single-band dataset, value == row*64 + col.
        """
        arr = np.arange(64 * 64, dtype="float32").reshape(64, 64)
        return Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0, 64), cell_size=1.0, epsg=4326),
        )

    def test_preview_is_case_insensitive(self, ramp):
        """``preview(resampling=" Average ")`` normalises and succeeds.

        Test scenario:
            The COG engine lowercases/strips the resampling name before the
            registry lookup, mirroring resolve_resampling's behaviour.
        """
        thumb = ramp.cog.preview(max_size=16, resampling=" Average ")
        assert max(thumb.shape) == 16, f"expected 16px long edge, got {thumb.shape}"

    def test_preview_accepts_cubic_spline_alias(self, ramp):
        """``cubic_spline`` (snake_case) works alongside legacy ``cubicspline``.

        Test scenario:
            Both spellings resolve to GRIORA_CubicSpline; the decimated read
            returns identical arrays for the two names.
        """
        legacy = ramp.cog.preview(max_size=16, resampling="cubicspline")
        snake = ramp.cog.preview(max_size=16, resampling="cubic_spline")
        np.testing.assert_array_equal(
            legacy, snake, err_msg="alias must select the same GRIORA algorithm"
        )

    def test_read_part_rejects_unknown_resampling(self, ramp):
        """``read_part`` still rejects unknown names after normalisation.

        Test scenario:
            ``"Sinc"`` is lowercased to ``"sinc"`` which is not registered;
            the error lists the valid choices.
        """
        bbox = tuple(ramp.total_bounds)
        with pytest.raises(ValueError, match="unknown resampling") as exc:
            ramp.cog.read_part(bbox, bbox_crs=4326, resampling="Sinc")
        assert "bilinear" in str(exc.value), (
            f"error should list valid methods, got: {exc.value}"
        )

    def test_read_part_rejects_non_string_resampling(self, ramp):
        """``read_part`` raises TypeError for a non-string resampling.

        Test scenario:
            Passing a raw GDAL constant (int) must produce a clear TypeError,
            not an AttributeError from the normalisation.
        """
        bbox = tuple(ramp.total_bounds)
        with pytest.raises(TypeError, match="must be a string"):
            ramp.cog.read_part(bbox, bbox_crs=4326, resampling=1)

    def test_preview_rejects_non_string_resampling(self, ramp):
        """``preview`` raises TypeError for a non-string resampling.

        Test scenario:
            Same guard as read_part on the thumbnail path.
        """
        with pytest.raises(TypeError, match="must be a string"):
            ramp.cog.preview(max_size=16, resampling=2)

    def test_griora_guards_match_gdal(self):
        """``gauss``/``rms`` registration tracks the GDAL build's GRIORA set.

        Test scenario:
            The guarded entries are present exactly when the constant exists,
            so imports never break on an older GDAL.
        """
        assert ("gauss" in _RESAMPLING_ALG) == hasattr(gdal, "GRIORA_Gauss"), (
            "'gauss' registration must track gdal.GRIORA_Gauss availability"
        )
        assert ("rms" in _RESAMPLING_ALG) == hasattr(gdal, "GRIORA_RMS"), (
            "'rms' registration must track gdal.GRIORA_RMS availability"
        )


class TestResampleOnASkewedGrid:
    """Tests that resampling keeps the shear terms and clamps the output size."""

    @staticmethod
    def _sheared(size: int = 10) -> Dataset:
        """A square raster whose geotransform carries equal shear on both axes."""
        src = gdal.GetDriverByName("MEM").Create("", size, size, 1, gdal.GDT_Float32)
        src.SetGeoTransform((0.0, 1.0, 0.3, 10.0, 0.3, -1.0))
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(3857)
        src.SetProjection(srs.ExportToWkt())
        src.GetRasterBand(1).WriteArray(
            np.arange(size * size, dtype="float32").reshape(size, size)
        )
        return Dataset(src)

    def test_resampling_keeps_the_footprint_of_a_sheared_raster(self):
        """A coarsened sheared raster still covers the extent it started from.

        Test scenario:
            Issue #1957. `resample` rescaled the geotransform by hand and scaled only
            `gt[1]` and `gt[5]`, leaving the shear terms `gt[2]` and `gt[4]` at their
            source values. The output cells were placed wrong and the bounding-box area
            fell from 169.00 to 132.25 -- 21.7% of the footprint lost, silently.
            `GeoTransform.scaled` scales all four terms, which is what GDAL's
            `GDALOverviewDataset` does.
        """
        source = self._sheared()
        # `bounds` is a GeoDataFrame; `total_bounds` is the (minx, miny, maxx, maxy) tuple.
        source_bounds = tuple(source.bounds.total_bounds)
        out = source.spatial.resample(2.0)
        assert out.geotransform[2] == pytest.approx(0.6), (
            f"the row-rotation term must scale with the factor; got {out.geotransform[2]}"
        )
        assert out.geotransform[4] == pytest.approx(0.6), (
            f"the column-rotation term must scale too; got {out.geotransform[4]}"
        )
        assert tuple(out.bounds.total_bounds) == pytest.approx(
            source_bounds, abs=1e-9
        ), (
            f"the resampled footprint must match the source {source_bounds}, "
            f"got {tuple(out.bounds.total_bounds)}"
        )

    def test_a_factor_coarser_than_the_extent_yields_one_pixel(self):
        """A resample step larger than the raster returns 1x1 instead of raising.

        Test scenario:
            Issue #1957's second defect. The size was open-coded without `grid_size`'s
            floor of one pixel, so a factor coarser than the extent produced a zero-length
            axis and GDAL raised `RuntimeError: Invalid block dimension : 0 * 1`.
        """
        out = self._sheared(size=8).spatial.resample(17.0)
        assert (out.rows, out.columns) == (1, 1), (
            f"a sub-pixel extent must clamp to 1x1, got {out.rows}x{out.columns}"
        )


class TestResampleWithoutCRS:
    """A new cell size moves nothing to another CRS, so a raster needs none (#2141)."""

    NORTH_UP = (0.0, 1.0, 0.0, 4.0, 0.0, -1.0)
    SOUTH_UP = (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    SHEARED = (0.0, 1.0, 0.2, 4.0, 0.1, -1.0)

    @staticmethod
    def _raster(geo, epsg):
        """Two bands of four by four cells, which differ from each other."""
        values = np.arange(32.0).reshape(2, 4, 4)
        return Dataset.from_array(values, geo_ref=GeoReference(geo=geo, epsg=epsg))

    def test_it_gives_the_cells_and_no_crs(self):
        """The cells are doubled in size, and the result does not claim a CRS."""
        result = self._raster(self.NORTH_UP, None).spatial.resample(2.0)
        assert result.io.read_array(band=0).tolist() == [[5.0, 7.0], [13.0, 15.0]]
        assert result.geotransform == (0.0, 2.0, 0.0, 4.0, 0.0, -2.0)
        assert result.crs == ""
        assert result.epsg is None

    @pytest.mark.parametrize("geo", [NORTH_UP, SOUTH_UP, SHEARED])
    @pytest.mark.parametrize("cell_size", [2.0, 0.5, (2.0, 1.0)])
    @pytest.mark.parametrize("method", ["nearest", "bilinear", "average"])
    def test_a_crs_changes_nothing_but_the_label(self, geo, cell_size, method):
        """The same raster in metres has the same cells in the same places."""
        bare, metres = (
            self._raster(geo, epsg).spatial.resample(cell_size, method)
            for epsg in (None, 3857)
        )
        np.testing.assert_array_equal(bare.io.read_array(), metres.io.read_array())
        assert bare.geotransform == metres.geotransform
