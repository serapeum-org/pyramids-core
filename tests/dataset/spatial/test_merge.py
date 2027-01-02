"""Tests for :func:`pyramids.dataset.merge.merge_rasters` ``method=`` (PB-7) and
``dst_crs=`` cross-CRS auto-reproject (PY-M).

Covers the overlap-resolution rule added to ``merge_rasters``: the z-order
``first`` / ``last`` paths and the ``min`` / ``max`` / ``sum`` reduction paths
(via ``_merge_reduce``), no-coverage fill, the ``n`` source-nodata knob,
multi-band reduction, and the guard / error branches. The ``dst_crs=`` suite
covers the reproject-before-composite behaviour and its ``_prepare_sources`` /
``_as_srs`` helpers. Source rasters are written to ``tmp_path``.
"""

from __future__ import annotations

import inspect
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

import pyramids.dataset.merge as merge_mod
from pyramids.base._domain import INHERIT_NO_DATA
from pyramids.base._dtypes import numpy_to_gdal_dtype
from pyramids.base.crs import reproject_coordinates, sr_from_epsg
from pyramids.base.georeference import GeoReference
from pyramids.base.remote import CloudConfig
from pyramids.dataset import Dataset, DatasetCollection, GeoTransform
from pyramids.dataset.merge import (
    _as_srs,
    _cloud_config,
    _explicit_fill,
    _merge_reduce,
    _mosaic_value_range,
    _NoData,
    _prepare_sources,
    _requested_no_data,
    _source_bounds,
    _source_nodata,
    _sources_tile_their_union,
    _storable_marker,
    _unused_marker,
    merge_rasters,
    stack_bands,
)
from tests._helpers import traced_peak, write_raster

pytestmark = pytest.mark.core


class _FakeSigner:
    """Minimal signer stand-in exposing the ``sign_href`` and ``gdal_env`` hooks.

    Mirrors the two read-time hooks of :class:`pyramids.stac.signers.Signer`
    without pulling in the optional STAC dependency. ``sign_href`` records every
    href it is handed (in ``seen``) and returns it with ``suffix`` appended, so
    tests can assert the signer was applied to each source; the default empty
    suffix keeps local paths openable.

    Args:
        env: The GDAL config mapping the signer advertises.
        suffix: String appended to every href by ``sign_href`` (default ``""``
            → identity rewrite).
    """

    def __init__(self, env, *, suffix=""):
        self._env = dict(env)
        self.suffix = suffix
        self.seen: list[str] = []

    def sign_href(self, href):
        """Record ``href`` and return it with the configured suffix appended."""
        self.seen.append(href)
        return f"{href}{self.suffix}"

    def gdal_env(self):
        """Return the GDAL config mapping (fed into ``CloudConfig.extra``)."""
        return dict(self._env)


@pytest.fixture(scope="function")
def overlapping_pair(tmp_path):
    """Two 4x4 rasters overlapping in a 2-column strip on a shared 6x4 grid.

    Raster A (value 10) sits at columns 0..3; raster B (value 20) at columns
    2..5. Their union is 6 wide × 4 tall, with columns 2..3 overlapping.

    Returns:
        tuple[str, str]: (path_a, path_b).
    """
    a = np.full((4, 4), 10.0, dtype="float32")
    b = np.full((4, 4), 20.0, dtype="float32")
    pa = write_raster(tmp_path / "a.tif", a, (0, 4))
    pb = write_raster(tmp_path / "b.tif", b, (2, 4))
    return pa, pb


class TestMergeMethod:
    """Tests for the ``method=`` overlap rule of ``merge_rasters``."""

    @pytest.mark.parametrize(
        "method, expected_overlap",
        [("last", 20.0), ("first", 10.0), ("min", 10.0), ("max", 20.0), ("sum", 30.0)],
    )
    def test_overlap_resolution(
        self, overlapping_pair, tmp_path, method, expected_overlap
    ):
        """Each method resolves the overlap strip to the expected value.

        Args:
            method: The merge method under test.
            expected_overlap: The value the overlapping columns should hold.

        Test scenario:
            Columns 2..3 are covered by both A(10) and B(20); the non-overlap
            columns keep their single source's value for every method.
        """
        pa, pb = overlapping_pair
        out = tmp_path / f"out_{method}.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0, method=method)
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr.shape == (4, 6), f"Expected union shape (4, 6), got {arr.shape}"
        assert arr[0, 2] == expected_overlap and arr[0, 3] == expected_overlap, (
            f"{method} overlap should be {expected_overlap}, got {arr[0, 2]} / {arr[0, 3]}"
        )
        assert arr[0, 0] == pytest.approx(10.0), f"A-only column changed: {arr[0, 0]}"
        assert arr[0, 5] == pytest.approx(20.0), f"B-only column changed: {arr[0, 5]}"

    @pytest.mark.parametrize(
        "method, covered_a, covered_b",
        [("min", 10.0, 20.0), ("max", 10.0, 20.0), ("sum", 10.0, 20.0)],
    )
    def test_integer_sources_reduce_to_their_own_values(
        self, disjoint_pair, tmp_path, method, covered_a, covered_b
    ):
        """A reduction over integer tiles keeps their values instead of collapsing.

        Args:
            method: Each reduction rule.
            covered_a: What raster A's columns should still hold.
            covered_b: What raster B's columns should still hold.

        Test scenario:
            Two disjoint Int32 tiles. Each source used to be warped onto the strip
            in its own data type, where the NaN marking the area it does not cover
            cannot be stored and GDAL rounded it to 0. Those zeros then won every
            `fmin` and were added by every `sum`, so the whole mosaic came back as
            zeros -- data and gaps alike, whatever `no_data_value` said.
        """
        pa, pb = disjoint_pair
        out = tmp_path / f"int_{method}.tif"
        merge_rasters([pa, pb], out, method=method)
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 0] == pytest.approx(covered_a), (
            f"{method}: raster A's own column reduced to {arr[0, 0]}"
        )
        assert arr[0, 11] == pytest.approx(covered_b), (
            f"{method}: raster B's own column reduced to {arr[0, 11]}"
        )
        assert arr[0, 5] == pytest.approx(-9999.0), (
            f"{method}: the uncovered column should hold the inherited marker, "
            f"got {arr[0, 5]}"
        )

    @pytest.mark.parametrize("method", ["min", "max", "sum", "count", "mean"])
    def test_reduction_byte_identical_across_strip_sizes(
        self, tmp_path, monkeypatch, method
    ):
        """Striping the reduction (and its latitude prune) matches a single-pass merge.

        Test scenario:
            Two vertically-offset sources overlap in a middle row band. Merging with a
            1-row strip — forcing many strips and skipping each source over the strips
            it does not cover — must produce a byte-identical raster to the default
            single-pass merge.
        """
        top = write_raster(
            tmp_path / "top.tif", np.full((4, 4), 10.0, dtype="float32"), (0, 6)
        )
        bottom = write_raster(
            tmp_path / "bottom.tif", np.full((4, 4), 20.0, dtype="float32"), (0, 4)
        )
        single = tmp_path / f"single_{method}.tif"
        merge_rasters([top, bottom], single, no_data_value=-9999.0, method=method)
        monkeypatch.setattr(merge_mod, "_MERGE_STRIP_ROWS", 1)
        stripped = tmp_path / f"stripped_{method}.tif"
        merge_rasters([top, bottom], stripped, no_data_value=-9999.0, method=method)
        assert np.array_equal(
            Dataset.read_file(str(single)).io.read_array(),
            Dataset.read_file(str(stripped)).io.read_array(),
        ), f"{method}: 1-row-strip result differs from the single-pass merge"

    @pytest.mark.parametrize("method", ["min", "max", "sum", "count", "mean"])
    def test_multiband_reduction_byte_identical_across_strip_sizes(
        self, tmp_path, monkeypatch, method
    ):
        """A multi-band striped reduction matches the single-pass merge on every band.

        Test scenario:
            Two vertically-offset 2-band sources; merging with a 1-row strip must equal
            the single-pass merge across both bands, exercising the per-band strip write
            (`reduced[band_index]` at the strip's row offset).
        """
        top = write_raster(
            tmp_path / "top.tif",
            np.stack(
                [np.full((4, 4), 10.0, "float32"), np.full((4, 4), 11.0, "float32")]
            ),
            (0, 6),
        )
        bottom = write_raster(
            tmp_path / "bottom.tif",
            np.stack(
                [np.full((4, 4), 20.0, "float32"), np.full((4, 4), 21.0, "float32")]
            ),
            (0, 4),
        )
        single = tmp_path / f"single_{method}.tif"
        merge_rasters([top, bottom], single, no_data_value=-9999.0, method=method)
        monkeypatch.setattr(merge_mod, "_MERGE_STRIP_ROWS", 1)
        stripped = tmp_path / f"stripped_{method}.tif"
        merge_rasters([top, bottom], stripped, no_data_value=-9999.0, method=method)
        single_arr = Dataset.read_file(str(single)).io.read_array()
        stripped_arr = Dataset.read_file(str(stripped)).io.read_array()
        assert single_arr.shape[0] == 2, f"expected 2 bands, got {single_arr.shape}"
        assert np.array_equal(single_arr, stripped_arr), (
            f"{method}: multi-band striped merge diverged from the single-pass merge"
        )

    @pytest.mark.parametrize("method", ["max", "mean"])
    def test_reduction_peak_memory_is_bounded_by_the_strip(
        self, tmp_path, monkeypatch, method
    ):
        """Every reduction peaks far below a whole-union pass, proving the strip reduction.

        Args:
            method: A presence-only reduction and the one carrying a second
                (count) accumulator, so the extra array stays strip-sized too.

        Test scenario:
            Merge two overlapping 8000x250 sources with 128-row strips and assert the traced
            Python peak stays well below the whole-union float64 byte size (~16 MB). A strip
            reduction holds a few 128-row strips; reading both sources whole and reducing the
            full union cube would peak at least the union size. The bound is the deterministic
            union byte size, not a second measured whole-union peak, so the verdict does not
            depend on the GDAL build's one-time read buffer landing in one measurement (see
            #1049; #1047 fixed the same flake for the reduce test).
        """
        rows, cols = 8000, 250
        pa = write_raster(
            tmp_path / "a.tif", np.ones((rows, cols), dtype="float32"), (0, rows)
        )
        pb = write_raster(
            tmp_path / "b.tif", np.full((rows, cols), 2.0, dtype="float32"), (0, rows)
        )

        # Warm the build's one-time GDAL read buffer with a small windowed read of each
        # source OUTSIDE the traced region so it is already live during the measurement; the
        # absolute ceiling below is the load-bearing backstop (see #1047 / #1049).
        Dataset.read_file(str(pa)).io.read_array(window=[0, 0, cols, 128])
        Dataset.read_file(str(pb)).io.read_array(window=[0, 0, cols, 128])

        # Stripped merge.
        monkeypatch.setattr(merge_mod, "_MERGE_STRIP_ROWS", 128)
        with traced_peak() as sp:
            merge_rasters(
                [pa, pb],
                tmp_path / f"big_{method}.tif",
                no_data_value=-1.0,
                method=method,
            )
        stripped_peak = sp[0]

        # A strip reduction must peak below a whole-union float64 pass
        # (rows * cols * float64 = ~16 MB); reading both sources whole would peak >= that.
        #
        # The strip reduction's own Python allocations are ~1 MB (a few 128-row strips plus the
        # accumulator). The bound is the whole-union size, not half of it: on some GDAL builds the
        # one-time read buffer of roughly a single source (~8 MB) lands inside the traced region
        # despite the warming reads above (the same class of flake as #1047 / #1049, seen on
        # macOS / py312). A tighter half-union bound tips over on that ~8 MB buffer even though the
        # merge is still streaming, while a genuinely non-streaming pass that materialises the whole
        # union still peaks at >= union_bytes.
        union_bytes = rows * cols * np.dtype("float64").itemsize
        assert stripped_peak < union_bytes, (
            f"merge peaked at {stripped_peak / 1e6:.1f} MB, not below the "
            f"{union_bytes / 1e6:.0f} MB whole-union materialisation"
        )

    def test_default_method_is_last(self, overlapping_pair, tmp_path):
        """Omitting method defaults to last-wins (backward compatible).

        Test scenario:
            No method argument yields the same overlap as method='last'.
        """
        pa, pb = overlapping_pair
        out = tmp_path / "default.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0)
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 2] == pytest.approx(20.0), (
            f"Default should be last-wins (20), got {arr[0, 2]}"
        )

    def test_reduce_fills_uncovered_with_nodata(self, tmp_path):
        """Reduction methods write nodata where no source covers a pixel.

        Test scenario:
            A occupies the top-left 2x2, B the bottom-right 2x2 of a 4x4 union;
            the off-diagonal quadrants are covered by neither and become nodata
            even for 'sum' (which would otherwise yield 0).
        """
        a = np.full((2, 2), 5.0, dtype="float32")
        b = np.full((2, 2), 7.0, dtype="float32")
        pa = write_raster(tmp_path / "tl.tif", a, (0, 4))
        pb = write_raster(tmp_path / "br.tif", b, (2, 2))
        out = tmp_path / "gappy.tif"
        merge_rasters([pa, pb], out, no_data_value=-1.0, method="sum")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 0] == pytest.approx(5.0), (
            f"Top-left should be A=5, got {arr[0, 0]}"
        )
        assert arr[3, 3] == pytest.approx(7.0), (
            f"Bottom-right should be B=7, got {arr[3, 3]}"
        )
        assert arr[0, 3] == -1.0, (
            f"Uncovered top-right should be nodata -1, got {arr[0, 3]}"
        )
        assert arr[3, 0] == -1.0, (
            f"Uncovered bottom-left should be nodata -1, got {arr[3, 0]}"
        )

    def test_reduce_multiband(self, tmp_path):
        """Reduction operates per band on multi-band sources.

        Test scenario:
            Two 2-band rasters fully overlapping: max picks the larger value in
            each band independently.
        """
        a = np.stack([np.full((3, 3), 1.0), np.full((3, 3), 8.0)]).astype("float32")
        b = np.stack([np.full((3, 3), 4.0), np.full((3, 3), 2.0)]).astype("float32")
        pa = write_raster(tmp_path / "ma.tif", a, (0, 3))
        pb = write_raster(tmp_path / "mb.tif", b, (0, 3))
        out = tmp_path / "mmax.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0, method="max")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 1, 1] == pytest.approx(4.0), (
            f"Band 0 max should be 4, got {arr[0, 1, 1]}"
        )
        assert arr[1, 1, 1] == pytest.approx(8.0), (
            f"Band 1 max should be 8, got {arr[1, 1, 1]}"
        )

    def test_n_ignores_source_value_in_reduction(self, tmp_path):
        """The n knob makes a source pixel value count as no-data in reduction.

        Test scenario:
            A is all 10; B is all 20 but with n=20 ignored, so min over the
            overlap is 10 (B's 20 is excluded), not 10-vs-20.
        """
        a = np.full((4, 4), 10.0, dtype="float32")
        b = np.full((4, 4), 20.0, dtype="float32")
        pa = write_raster(tmp_path / "na.tif", a, (0, 4), nodata=-9999.0)
        pb = write_raster(tmp_path / "nb.tif", b, (2, 4), nodata=-9999.0)
        out = tmp_path / "n_min.tif"
        merge_rasters([pa, pb], out, no_data_value=-1.0, n=20, method="min")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 2] == pytest.approx(10.0), (
            f"Overlap min ignoring 20 should be 10, got {arr[0, 2]}"
        )
        assert arr[0, 5] == -1.0, (
            f"B-only column was all-ignored -> nodata, got {arr[0, 5]}"
        )

    def test_invalid_method_raises(self, overlapping_pair, tmp_path):
        """An unknown method raises ValueError naming every supported one.

        Test scenario:
            'average' is not a supported merge method, and the message lists the
            ones that are -- including the 'count' / 'mean' reductions, so a caller
            who guessed the wrong synonym is pointed at the right name.
        """
        pa, pb = overlapping_pair
        with pytest.raises(ValueError, match="method must be one of") as excinfo:
            merge_rasters([pa, pb], tmp_path / "x.tif", method="average")
        message = str(excinfo.value)
        assert "'count'" in message, (
            f"the supported methods must list 'count': {message}"
        )
        assert "'mean'" in message, f"the supported methods must list 'mean': {message}"

    def test_failed_vrt_zorder_raises(self, overlapping_pair, tmp_path, monkeypatch):
        """A None from BuildVRT on the z-order path raises RuntimeError.

        Test scenario:
            Monkeypatching gdal.BuildVRT to return None triggers the defensive
            guard in the last/first path.
        """
        pa, pb = overlapping_pair
        monkeypatch.setattr(merge_mod.gdal, "BuildVRT", lambda *a, **k: None)
        with pytest.raises(
            RuntimeError, match="building the source mosaic returned no raster"
        ):
            merge_rasters([pa, pb], tmp_path / "x.tif", method="last")

    def test_failed_vrt_reduce_raises(self, overlapping_pair, tmp_path, monkeypatch):
        """A None from BuildVRT on the reduce path raises RuntimeError.

        Test scenario:
            Monkeypatching gdal.BuildVRT to return None triggers the defensive
            guard inside _merge_reduce.
        """
        pa, pb = overlapping_pair
        monkeypatch.setattr(merge_mod.gdal, "BuildVRT", lambda *a, **k: None)
        with pytest.raises(RuntimeError) as excinfo:
            merge_rasters([pa, pb], tmp_path / "x.tif", method="sum")
        message = str(excinfo.value)
        assert "building the union mosaic returned no raster" in message, (
            f"the guard did not say which GDAL step produced nothing: {message}"
        )
        assert Path(pa).name in message, f"sources are not named: {message}"
        assert "Swig Object" not in message, f"a SWIG proxy leaked: {message}"


@pytest.fixture(scope="function")
def gappy_pair(tmp_path):
    """Two 2x2 rasters on opposite corners of a 4x4 union, leaving two quadrants bare.

    Raster A (value 5) occupies the top-left 2x2 and raster B (value 7) the
    bottom-right 2x2, so the top-right and bottom-left quadrants are covered by
    no source at all.

    Returns:
        tuple[str, str]: (path_a, path_b).
    """
    a = np.full((2, 2), 5.0, dtype="float32")
    b = np.full((2, 2), 7.0, dtype="float32")
    pa = write_raster(tmp_path / "corner_tl.tif", a, (0, 4))
    pb = write_raster(tmp_path / "corner_br.tif", b, (2, 2))
    return pa, pb


@pytest.fixture(scope="function")
def holed_trio(tmp_path):
    """Three 3x3 rasters sharing one grid, the third holding no-data in column 0.

    Every cell is overlapped by all three sources, but column 0 receives a valid
    value from only two of them -- which is what separates "divide by the valid
    count" from "divide by the overlap count".

    Returns:
        tuple[str, str, str]: (path_a, path_b, path_c).
    """
    a = np.full((3, 3), 10.0, dtype="float32")
    b = np.full((3, 3), 20.0, dtype="float32")
    c = np.full((3, 3), 30.0, dtype="float32")
    c[:, 0] = -9999.0
    pa = write_raster(tmp_path / "trio_a.tif", a, (0, 3))
    pb = write_raster(tmp_path / "trio_b.tif", b, (0, 3))
    pc = write_raster(tmp_path / "trio_c.tif", c, (0, 3))
    return pa, pb, pc


class TestMergeCountAndMean:
    """``count`` tallies the valid contributions and ``mean`` divides by that tally."""

    def test_count_reports_how_many_sources_cover_each_cell(
        self, overlapping_pair, tmp_path
    ):
        """The overlap strip counts 2 and the single-cover columns count 1.

        Test scenario:
            A covers columns 0..3 and B columns 2..5 of a 6-wide union, so columns
            2..3 are covered twice and every other column once.
        """
        pa, pb = overlapping_pair
        out = tmp_path / "count.tif"
        merge_rasters([pa, pb], out, method="count")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr.shape == (4, 6), f"Expected union shape (4, 6), got {arr.shape}"
        assert arr[0, 2] == pytest.approx(2.0), (
            f"overlap column 2 should count 2 sources, got {arr[0, 2]}"
        )
        assert arr[0, 3] == pytest.approx(2.0), (
            f"overlap column 3 should count 2 sources, got {arr[0, 3]}"
        )
        for column in (0, 1, 4, 5):
            assert arr[0, column] == pytest.approx(1.0), (
                f"single-cover column {column} should count 1, got {arr[0, column]}"
            )

    def test_mean_averages_the_overlapping_values(self, overlapping_pair, tmp_path):
        """The overlap holds the mean of the two sources and the rest their own value.

        Test scenario:
            A is all 10 and B all 20; the two columns they share must read 15, and
            the columns only one of them covers must be untouched by the division.
        """
        pa, pb = overlapping_pair
        out = tmp_path / "mean.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0, method="mean")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 2] == pytest.approx(15.0), (
            f"overlap column 2 should hold mean(10, 20) = 15, got {arr[0, 2]}"
        )
        assert arr[0, 3] == pytest.approx(15.0), (
            f"overlap column 3 should hold mean(10, 20) = 15, got {arr[0, 3]}"
        )
        assert arr[0, 0] == pytest.approx(10.0), (
            f"A-only column should stay 10, got {arr[0, 0]}"
        )
        assert arr[0, 5] == pytest.approx(20.0), (
            f"B-only column should stay 20, got {arr[0, 5]}"
        )

    def test_mean_divides_by_the_valid_count_not_the_overlap(
        self, holed_trio, tmp_path
    ):
        """A cell covered by three sources averages only the values they actually hold.

        Test scenario:
            Three fully-overlapping sources of 10 / 20 / 30, the third declaring
            no-data down column 0. That column must average the two real values
            (15), not divide their sum by the three sources overlapping it (10).
        """
        pa, pb, pc = holed_trio
        out = tmp_path / "trio_mean.tif"
        merge_rasters([pa, pb, pc], out, no_data_value=-1.0, method="mean")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 0] == pytest.approx(15.0), (
            "the holed column must average the 2 valid values (15), not divide by "
            f"the 3 overlapping sources (10), got {arr[0, 0]}"
        )
        assert arr[0, 1] == pytest.approx(20.0), (
            f"a fully-valid cell should average 10/20/30 to 20, got {arr[0, 1]}"
        )

    def test_count_skips_a_source_s_own_no_data_hole(self, holed_trio, tmp_path):
        """A no-data cell inside a source's footprint is not a contribution.

        Test scenario:
            The same three fully-overlapping sources: column 0 counts 2 because the
            third source declares no-data there, while the rest count 3.
        """
        pa, pb, pc = holed_trio
        out = tmp_path / "trio_count.tif"
        merge_rasters([pa, pb, pc], out, method="count")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 0] == pytest.approx(2.0), (
            f"the holed column should count 2 contributions, got {arr[0, 0]}"
        )
        assert arr[0, 1] == pytest.approx(3.0), (
            f"a fully-valid cell should count 3 contributions, got {arr[0, 1]}"
        )

    def test_count_writes_zero_where_nothing_is_covered(self, gappy_pair, tmp_path):
        """Uncovered cells hold the real tally 0, not the no-data fill.

        Test scenario:
            Two corner tiles leave two quadrants bare. "No source contributed here"
            is exactly a count of 0, and no covered cell can hold it, so the gaps
            stay distinguishable without borrowing a marker -- which for a count
            would report -9999 contributions.
        """
        pa, pb = gappy_pair
        out = tmp_path / "gappy_count.tif"
        merge_rasters([pa, pb], out, method="count")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 0] == pytest.approx(1.0), (
            f"the covered top-left should count 1, got {arr[0, 0]}"
        )
        assert arr[3, 3] == pytest.approx(1.0), (
            f"the covered bottom-right should count 1, got {arr[3, 3]}"
        )
        assert arr[0, 3] == pytest.approx(0.0), (
            f"the uncovered top-right should count 0, got {arr[0, 3]}"
        )
        assert arr[3, 0] == pytest.approx(0.0), (
            f"the uncovered bottom-left should count 0, got {arr[3, 0]}"
        )

    def test_count_declares_no_marker_whatever_the_sources_declared(self, tmp_path):
        """A count mosaic carries no no-data marker, so no tally can be masked.

        Test scenario:
            Two corner tiles declaring ``0`` as their own no-data -- the standard
            marker of Sentinel-2, Landsat Collection 2 and most integer EO products
            -- leave two of four quadrants bare. Inheriting that ``0`` onto the
            count mosaic would mask every uncovered cell's honest tally of ``0``,
            so the output must declare nothing at all and read with no cell masked.
        """
        a = np.full((2, 2), 5.0, dtype="float32")
        b = np.full((2, 2), 7.0, dtype="float32")
        pa = write_raster(tmp_path / "eo_tl.tif", a, (0, 4), nodata=0.0)
        pb = write_raster(tmp_path / "eo_br.tif", b, (2, 2), nodata=0.0)
        out = tmp_path / "eo_count.tif"
        merge_rasters([pa, pb], out, method="count")
        handle = gdal.Open(str(out))
        marker = handle.GetRasterBand(1).GetNoDataValue()
        handle = None
        assert marker is None, (
            "a count mosaic must declare no marker, since every cell holds a real "
            f"tally that a marker could mask; it declared {marker}"
        )
        mosaic = Dataset.read_file(str(out))
        masked = mosaic.io.read_array(masked=True)
        masked = masked[0] if masked.ndim == 3 else masked
        assert int(masked.size - masked.count()) == 0, (
            "no cell of a count mosaic may read as masked; the uncovered quadrants' "
            "tally of 0 was taken for the inherited no-data value"
        )

    def test_count_warns_when_it_drops_an_explicit_marker(self, gappy_pair, tmp_path):
        """An explicitly passed marker is refused on a count mosaic, out loud.

        Test scenario:
            ``no_data_value=-1`` is a legal request on every other reduction, but a
            count mosaic declares nothing, so the request is dropped -- and dropping
            a caller's explicit argument silently is what the warning prevents.
        """
        pa, pb = gappy_pair
        out = tmp_path / "explicit_count.tif"
        with pytest.warns(UserWarning, match="count"):
            merge_rasters([pa, pb], out, no_data_value=-1.0, method="count")
        handle = gdal.Open(str(out))
        marker = handle.GetRasterBand(1).GetNoDataValue()
        handle = None
        assert marker is None, (
            f"the dropped marker must not reach the output band, got {marker}"
        )

    def test_mean_fills_uncovered_cells_with_the_marker(self, gappy_pair, tmp_path):
        """There being no mean of nothing, uncovered cells take the no-data fill.

        Test scenario:
            The same two corner tiles: the bare quadrants must read -1, the way they
            do for min / max / sum, rather than a 0 from dividing by an empty count.
        """
        pa, pb = gappy_pair
        out = tmp_path / "gappy_mean.tif"
        merge_rasters([pa, pb], out, no_data_value=-1.0, method="mean")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 0] == pytest.approx(5.0), (
            f"the covered top-left should stay 5, got {arr[0, 0]}"
        )
        assert arr[0, 3] == pytest.approx(-1.0), (
            f"the uncovered top-right should hold the marker -1, got {arr[0, 3]}"
        )
        assert arr[3, 0] == pytest.approx(-1.0), (
            f"the uncovered bottom-left should hold the marker -1, got {arr[3, 0]}"
        )

    def test_count_and_mean_reduce_each_band_independently(self, tmp_path):
        """A multi-band merge tallies and averages per band, not across bands.

        Test scenario:
            Two 2-band sources sharing a grid, the second declaring no-data in band
            0 only. Band 0 then counts 1 and keeps the first source's value, while
            band 1 counts 2 and averages both.
        """
        a = np.stack(
            [np.full((3, 3), 10.0, "float32"), np.full((3, 3), 40.0, "float32")]
        )
        b = np.stack(
            [np.full((3, 3), -9999.0, "float32"), np.full((3, 3), 60.0, "float32")]
        )
        pa = write_raster(tmp_path / "band_a.tif", a, (0, 3))
        pb = write_raster(tmp_path / "band_b.tif", b, (0, 3))
        counted = tmp_path / "band_count.tif"
        averaged = tmp_path / "band_mean.tif"
        merge_rasters([pa, pb], counted, method="count")
        merge_rasters([pa, pb], averaged, no_data_value=-1.0, method="mean")
        tally = Dataset.read_file(str(counted)).io.read_array()
        mean = Dataset.read_file(str(averaged)).io.read_array()
        assert tally[0, 1, 1] == pytest.approx(1.0), (
            f"band 0 is valid in one source only, got a count of {tally[0, 1, 1]}"
        )
        assert tally[1, 1, 1] == pytest.approx(2.0), (
            f"band 1 is valid in both sources, got a count of {tally[1, 1, 1]}"
        )
        assert mean[0, 1, 1] == pytest.approx(10.0), (
            f"band 0 should keep its one valid value, got {mean[0, 1, 1]}"
        )
        assert mean[1, 1, 1] == pytest.approx(50.0), (
            f"band 1 should average 40 and 60 to 50, got {mean[1, 1, 1]}"
        )

    @pytest.mark.parametrize(
        "method, expected",
        [
            ("last", [10.0, 10.0, 20.0, 20.0, 20.0, 20.0]),
            ("first", [10.0, 10.0, 10.0, 10.0, 20.0, 20.0]),
            ("min", [10.0, 10.0, 10.0, 10.0, 20.0, 20.0]),
            ("max", [10.0, 10.0, 20.0, 20.0, 20.0, 20.0]),
            ("sum", [10.0, 10.0, 30.0, 30.0, 20.0, 20.0]),
        ],
    )
    def test_the_existing_methods_are_unchanged(
        self, overlapping_pair, tmp_path, method, expected
    ):
        """first/last/min/max/sum still produce exactly the rasters they always did.

        Args:
            method: Each method that predates the count/mean reductions.
            expected: The full row every row of the output must equal.

        Test scenario:
            The whole 4x6 union is compared against the recorded answer, not just
            the overlap strip, so a count accumulator folded into the wrong method
            -- or an identity table entry overwritten -- shows up here.
        """
        pa, pb = overlapping_pair
        out = tmp_path / f"regression_{method}.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0, method=method)
        arr = Dataset.read_file(str(out)).io.read_array()
        assert np.array_equal(arr, np.tile(np.asarray(expected), (4, 1))), (
            f"{method} no longer matches its recorded output:\n{arr}"
        )

    @pytest.mark.parametrize("method", ["min", "max", "sum"])
    def test_the_existing_methods_still_fill_their_gaps(
        self, gappy_pair, tmp_path, method
    ):
        """min/max/sum keep writing the marker where no source covers a cell.

        Args:
            method: Each reduction that predates the count/mean pair.

        Test scenario:
            The count reduction is the only one whose uncovered cells hold a real
            0; the older three must still read -1 there, 'sum' included.
        """
        pa, pb = gappy_pair
        out = tmp_path / f"gap_{method}.tif"
        merge_rasters([pa, pb], out, no_data_value=-1.0, method=method)
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 3] == pytest.approx(-1.0), (
            f"{method}: uncovered top-right should hold -1, got {arr[0, 3]}"
        )
        assert arr[3, 0] == pytest.approx(-1.0), (
            f"{method}: uncovered bottom-left should hold -1, got {arr[3, 0]}"
        )

    def test_median_is_refused_rather_than_approximated(
        self, overlapping_pair, tmp_path
    ):
        """method='median' raises NotImplementedError naming the memory it would cost.

        Test scenario:
            A median needs every overlapping value of a cell at once, which the
            one-accumulator strip reduction cannot hold, so it is refused by name
            -- distinctly from an unknown method, which raises ValueError -- and
            the message points at the methods that do exist.
        """
        pa, pb = overlapping_pair
        with pytest.raises(NotImplementedError) as excinfo:
            merge_rasters([pa, pb], tmp_path / "median.tif", method="median")
        message = str(excinfo.value)
        assert "median" in message, f"the method is not named: {message}"
        assert "O(n_sources x strip)" in message, (
            f"the reason it is deferred is not given: {message}"
        )
        assert "mean" in message, f"no supported alternative is offered: {message}"
        assert "median" not in merge_mod._MERGE_METHODS, (
            "median is advertised as supported while raising NotImplementedError"
        )


@pytest.fixture(scope="function")
def disjoint_pair(tmp_path):
    """Two 4x4 int32 rasters with a 4-column gap between them.

    Raster A (value 10) covers columns 0..3 and raster B (value 20) covers
    columns 8..11 of the 12-wide union grid, leaving columns 4..7 with no
    source coverage.

    Returns:
        tuple[str, str]: (path_a, path_b).
    """
    a = np.full((4, 4), 10, dtype="int32")
    b = np.full((4, 4), 20, dtype="int32")
    pa = write_raster(tmp_path / "left.tif", a, (0, 4))
    pb = write_raster(tmp_path / "right.tif", b, (8, 4))
    return pa, pb


class TestMergeRastersInheritsNoData:
    """The default no-data is inherited from the sources, never invented (#1086)."""

    @staticmethod
    def _tiles(tmp_path, no_data, dtype="float32"):
        """Write two adjacent tiles whose 0.0 cells are real data."""
        west = np.array([[0.0, 0.0], [3.0, 7.0]], dtype=dtype)
        east = np.array([[0.0, 12.0], [9.0, 21.0]], dtype=dtype)
        paths = []
        for name, arr, x0 in (("w.tif", west, 0.0), ("e.tif", east, 2.0)):
            ds = Dataset.from_array(
                arr,
                geo_ref=GeoReference(
                    top_left_corner=(x0, 2.0), cell_size=1.0, epsg=4326
                ),
            )
            ds.io.to_file(tmp_path / name)
            handle = gdal.Open(str(tmp_path / name), gdal.GA_Update)
            band = handle.GetRasterBand(1)
            if no_data is None:
                band.DeleteNoDataValue()
            else:
                band.SetNoDataValue(no_data)
            handle.FlushCache()
            handle = None
            paths.append(tmp_path / name)
        return paths

    @staticmethod
    def _gapped_tiles(tmp_path, dtype="float32", no_data=None):
        """Write two tiles with a 2-column gap between them.

        The union grid is 6 wide and holds 1..8; columns 2..3 are covered by no
        source, which is what makes the mosaic's marker observable at all.

        Args:
            tmp_path: Directory to write the tiles into.
            dtype: The tiles' data type.
            no_data: What each tile declares, or `None` to declare nothing.
        """
        paths = []
        for name, values, x0 in (
            ("gw.tif", [[1, 2], [3, 4]], 0.0),
            ("ge.tif", [[5, 6], [7, 8]], 4.0),
        ):
            ds = Dataset.from_array(
                np.array(values, dtype=dtype),
                geo_ref=GeoReference(
                    top_left_corner=(x0, 2.0), cell_size=1.0, epsg=4326
                ),
            )
            ds.io.to_file(tmp_path / name)
            handle = gdal.Open(str(tmp_path / name), gdal.GA_Update)
            band = handle.GetRasterBand(1)
            if no_data is None:
                band.DeleteNoDataValue()
            else:
                band.SetNoDataValue(no_data)
            handle.FlushCache()
            handle = None
            paths.append(tmp_path / name)
        return paths

    @staticmethod
    def _masked_count(path):
        """Return how many cells of the mosaic read as masked."""
        ds = Dataset.read_file(str(path))
        masked = ds.io.read_array(masked=True)
        masked = masked[0] if masked.ndim == 3 else masked
        return int(masked.size - masked.count()), ds

    @staticmethod
    def _raw_marker(path):
        """Return the marker GDAL reports for band 1, without pyramids in between."""
        handle = gdal.Open(str(path))
        raw = handle.GetRasterBand(1).GetNoDataValue()
        handle = None
        return raw

    def test_agreeing_sources_are_inherited_and_real_zero_survives(self, tmp_path):
        """The declared -9999 is inherited, so genuine 0 m cells stay readable.

        Test scenario:
            The exact case from #1086: two elevation tiles declaring -9999 whose
            0.0 cells are sea-level land. The old default stamped 0, masking all
            three of them and making stats() report a minimum of 3.0.
        """
        out = tmp_path / "m.tif"
        merge_rasters(self._tiles(tmp_path, -9999.0), out)
        masked, ds = self._masked_count(out)
        assert ds.no_data_value[0] == pytest.approx(-9999.0), (
            f"the sources' -9999 should be inherited, got {ds.no_data_value[0]}"
        )
        assert masked == 0, f"no real cell should be masked, {masked} were"
        assert float(
            ds.analysis.stats(approx_ok=False)["min"].iloc[0]
        ) == pytest.approx(0.0), "stats() must report the true minimum of 0.0, not 3.0"

    def test_sources_declaring_none_still_leave_real_zeros_readable(self, tmp_path):
        """No source declaring one must not cost the caller their real 0 cells.

        Test scenario:
            The Copernicus-DEM shape from #1086, whose tiles declare no no-data.
            The mosaic marks its uncovered pixels -- NaN here, since these tiles
            are float and NaN is what such a pixel would hold -- but the three
            genuine 0.0 cells are not among them.
        """
        out = tmp_path / "m.tif"
        merge_rasters(self._tiles(tmp_path, None), out)
        masked, ds = self._masked_count(out)
        raw = self._raw_marker(out)
        assert raw is not None, "a float mosaic should declare a marker"
        assert np.isnan(raw), f"it should be the NaN its gaps hold, got {raw}"
        assert masked == 0, f"no real cell should be masked, {masked} were"
        assert float(
            ds.analysis.stats(approx_ok=False)["min"].iloc[0]
        ) == pytest.approx(0.0), "stats() must still report the true minimum of 0.0"

    def test_a_contiguous_integer_mosaic_is_left_unmarked_never_nan(self, tmp_path):
        """Tiles that leave no gap need no marker, and must not be given a NaN one.

        Test scenario:
            UInt16 tiles declaring no no-data and sharing an edge. There is no
            uncovered pixel for a marker to mark, so none is chosen -- and in
            particular not the NaN `init` puts in the VRT, which an integer band
            cannot store and which used to be the value that made gap pixels read
            as a real 0. The gapped case, where a marker *is* needed, is
            `test_a_gapped_mosaic_declares_what_its_gaps_hold`.
        """
        out = tmp_path / "m.tif"
        merge_rasters(self._tiles(tmp_path, None, dtype="uint16"), out)
        raw = self._raw_marker(out)
        masked, ds = self._masked_count(out)
        assert raw is None, f"a gapless mosaic needs no marker, got {raw}"
        assert masked == 0, f"no real cell should be masked, {masked} were"
        assert float(
            ds.analysis.stats(approx_ok=False)["min"].iloc[0]
        ) == pytest.approx(0.0), "the genuine 0 cells must still be readable"

    def test_a_gapless_mosaic_is_not_surveyed(self, tmp_path, monkeypatch):
        """Choosing a marker reads every source, so it is not done when unnecessary.

        Test scenario:
            Contiguous UInt16 tiles declaring nothing. Proving a sentinel unused
            means an exact `ComputeRasterMinMax` over every source and, when no
            candidate clears that, reading the whole mosaic into memory -- billed
            per byte for a `/vsicurl/` or Requester-Pays source. With no gap to
            mark there is nothing to prove, and the survey must not run at all.
        """
        surveys = []
        monkeypatch.setattr(
            merge_mod,
            "_mosaic_value_range",
            lambda mosaic: surveys.append("range") or None,
        )
        monkeypatch.setattr(
            merge_mod,
            "_unused_marker",
            lambda *args, **kwargs: surveys.append("marker") or None,
        )
        merge_rasters(self._tiles(tmp_path, None, dtype="uint16"), tmp_path / "m.tif")
        assert surveys == [], f"a gapless mosaic was surveyed anyway: {surveys}"

    def test_the_survey_is_clipped_to_the_requested_window(self, tmp_path, monkeypatch):
        """A window is a promise to read less, and the marker survey has to keep it.

        Test scenario:
            `bbox` restricts what is written, and choosing a marker reads every
            source to prove the value unused. Surveying the whole union would
            pull the bytes the window exists to avoid -- billed, for a remote
            source -- to answer about a raster that is never written.
        """
        surveyed = []
        real = merge_mod._mosaic_value_range
        monkeypatch.setattr(
            merge_mod,
            "_mosaic_value_range",
            lambda mosaic: (
                surveyed.append((mosaic.RasterXSize, mosaic.RasterYSize))
                or real(mosaic)
            ),
        )
        merge_rasters(
            self._gapped_tiles(tmp_path, "uint16"),
            tmp_path / "windowed.tif",
            bbox=[0.0, 0.0, 1.0, 1.0],
        )
        assert surveyed == [(1, 1)], (
            f"the survey should cover the window, not the union: {surveyed}"
        )

    def test_stack_bands_declares_nothing_where_a_mosaic_settles_on_a_marker(
        self, tmp_path
    ):
        """The two share the inheritance rule and part ways after it, deliberately.

        Test scenario:
            A stack covers one grid, so it has no uncovered pixel and nothing for
            a marker to mark; a gapped mosaic does have them. Two docstrings in
            this branch disagreed about which rule they share, so the difference
            is pinned on both sides.
        """
        same_grid = []
        for name, values in (
            ("s0.tif", [[1, 2], [3, 4]]),
            ("s1.tif", [[5, 6], [7, 8]]),
        ):
            Dataset.from_array(
                np.array(values, dtype="uint16"),
                geo_ref=GeoReference(
                    top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326
                ),
            ).io.to_file(tmp_path / name)
            handle = gdal.Open(str(tmp_path / name), gdal.GA_Update)
            handle.GetRasterBand(1).DeleteNoDataValue()
            handle.FlushCache()
            handle = None
            same_grid.append(str(tmp_path / name))
        stacked = stack_bands(same_grid, path=tmp_path / "stacked.tif")
        gapped = tmp_path / "gapped.tif"
        merge_rasters(self._gapped_tiles(tmp_path, "uint16"), gapped)

        assert all(value is None for value in stacked.no_data_value), (
            f"a stack has no uncovered pixel to mark, got {stacked.no_data_value}"
        )
        assert self._raw_marker(gapped) == pytest.approx(65535), (
            "a gapped mosaic settles on a marker"
        )

    def test_a_numeric_init_the_data_uses_is_refused(self, tmp_path):
        """`init` is a preference, not an instruction, or it re-creates #1086.

        Test scenario:
            Gapped tiles holding a genuine 0.0, merged with `init=0`. Taken on
            trust that becomes the mosaic's marker and every real zero disappears
            from masked reads and from `stats()` -- the exact defect this branch
            closes, reached through a different argument. It is offered to the
            sentinel search as the preferred candidate instead, so the data vetoes
            it and the caller is told.
        """
        tiles = self._gapped_tiles(tmp_path, "float32")
        handle = gdal.Open(str(tiles[0]), gdal.GA_Update)
        handle.GetRasterBand(1).WriteArray(
            np.array([[0.0, 2.0], [3.0, 4.0]], "float32")
        )
        handle.FlushCache()
        handle = None

        out = tmp_path / "init_zero.tif"
        with pytest.warns(UserWarning, match="cannot mark the mosaic"):
            merge_rasters(tiles, out, init=0)
        masked, ds = self._masked_count(out)
        marker = self._raw_marker(out)
        values = np.asarray(ds.io.read_array(), dtype="float64")
        values = values[0] if values.ndim == 3 else values
        assert marker == pytest.approx(-9999.0), (
            f"a value the data does not use should be chosen, got {marker}"
        )
        assert masked == 4, f"only the four gap cells should be masked, {masked} were"
        assert values[0][0] == pytest.approx(0.0), (
            "the genuine 0.0 cell must survive as data"
        )

    def test_a_numeric_init_the_data_does_not_use_is_honoured(self, tmp_path):
        """A preference the data leaves free is still the caller's to make.

        Test scenario:
            The same gapped tiles with `init=77`, a value they do not hold. It is
            tried first and taken, so refusing one is about collision only.
        """
        out = tmp_path / "init_free.tif"
        merge_rasters(self._gapped_tiles(tmp_path, "float32"), out, init=77)
        masked, _ds = self._masked_count(out)
        assert self._raw_marker(out) == pytest.approx(77.0), (
            "an init the data does not use should be honoured"
        )
        assert masked == 4, f"the four gap cells should be masked, {masked} were"

    @pytest.mark.parametrize("dtype", ["int32", "float32"])
    def test_an_explicit_marker_fills_the_gaps_it_marks(self, tmp_path, dtype):
        """A marker the caller names has to reach the pixels it exists to mark.

        Args:
            dtype: A signed integer and a floating output, both of which can hold
                the marker.

        Test scenario:
            Gapped tiles merged with `no_data_value=-1`. The gaps used to be
            filled from `init` -- `0` on an integer band, `NaN` on a float one --
            while the band declared `-1`, so `read_array(masked=True)` masked
            nothing. The reduction methods already filled with the marker, so this
            is also what makes the two write paths agree.
        """
        out = tmp_path / f"explicit_{dtype}.tif"
        merge_rasters(self._gapped_tiles(tmp_path, dtype), out, no_data_value=-1)
        masked, _ds = self._masked_count(out)
        assert self._raw_marker(out) == pytest.approx(-1.0), "the marker was not kept"
        assert masked == 4, f"the four gap cells should be masked, {masked} were"

    def test_an_explicit_init_still_wins_over_an_explicit_marker(self, tmp_path):
        """Naming both means the caller decides what the gaps hold.

        Test scenario:
            `no_data_value=-1, init=0` asks for gaps of `0` under a declared `-1`.
            That masks nothing, but it is what was asked for, and overruling it
            would make `init` unusable.
        """
        out = tmp_path / "both.tif"
        merge_rasters(
            self._gapped_tiles(tmp_path, "int32"), out, no_data_value=-1, init=0
        )
        ds = Dataset.read_file(str(out))
        values = np.asarray(ds.io.read_array(), dtype="float64")
        values = values[0] if values.ndim == 3 else values
        assert self._raw_marker(out) == pytest.approx(-1.0), "the marker was not kept"
        assert values[0][2] == pytest.approx(0.0), (
            f"the caller's init should fill the gap, got {values[0][2]}"
        )

    def test_an_explicit_marker_the_band_cannot_store_warns(self, tmp_path):
        """A marker GDAL will drop should not be dropped silently.

        Test scenario:
            `no_data_value=-1` on a UInt16 mosaic. GDAL answers "Nodata value was
            not set to output band" and writes no marker at all, which is the
            defect this branch exists to close -- so pyramids says so first.
        """
        out = tmp_path / "unstorable.tif"
        tiles = self._gapped_tiles(tmp_path, "uint16")
        with pytest.warns(UserWarning, match="cannot be stored in a uint16 band"):
            merge_rasters(tiles, out, no_data_value=-1)
        assert self._raw_marker(out) is None, (
            "GDAL should have dropped it -- the warning is the whole point"
        )

    @pytest.mark.parametrize(
        "dtype, expected",
        [("float32", float("nan")), ("uint16", 65535.0), ("int16", -9999.0)],
    )
    @pytest.mark.parametrize("method", ["last", "first", "min", "max", "sum"])
    def test_a_gapped_mosaic_declares_what_its_gaps_hold(
        self, tmp_path, dtype, expected, method
    ):
        """Uncovered pixels are marked, so they never read back as measurements.

        Args:
            dtype: The source tiles' data type.
            expected: The marker a z-order mosaic of that dtype should declare.
            method: Each overlap-resolution rule merge_rasters offers.

        Test scenario:
            Two tiles holding 1..8 with a two-column gap between them. Left
            undeclared, an integer mosaic writes those gap pixels as a literal 0
            -- indistinguishable from data, and enough to drag stats() from a
            true mean of 4.5 down to 1.5. The reduction methods write Float64, so
            their marker is NaN whatever the sources' dtype.
        """
        out = tmp_path / f"gap_{dtype}_{method}.tif"
        merge_rasters(self._gapped_tiles(tmp_path, dtype), out, method=method)
        masked, ds = self._masked_count(out)
        raw = self._raw_marker(out)
        wanted = float("nan") if method in ("min", "max", "sum") else expected
        assert raw is not None, "a mosaic with gaps must declare a marker"
        if np.isnan(wanted):
            assert np.isnan(raw), f"expected a NaN marker, got {raw}"
        else:
            assert raw == pytest.approx(wanted), f"expected {wanted}, got {raw}"
        assert masked == 4, f"the four gap cells should be masked, {masked} were"
        stats = ds.analysis.stats(approx_ok=False)
        assert float(stats["min"].iloc[0]) == pytest.approx(1.0), (
            f"gap pixels leaked into stats(): min {stats['min'].iloc[0]}"
        )
        assert float(stats["mean"].iloc[0]) == pytest.approx(4.5), (
            f"gap pixels leaked into stats(): mean {stats['mean'].iloc[0]}"
        )

    @pytest.mark.parametrize("method", ["last", "min"])
    def test_an_explicit_none_asks_for_no_marker_on_either_path(self, tmp_path, method):
        """``no_data_value=None`` means "no marker", and means it on both paths.

        Args:
            method: One z-order and one reduction rule, which reach the two
                different write paths.

        Test scenario:
            Inheriting nothing chooses a marker; asking for none explicitly is a
            different request, and the two write paths used to answer it
            differently -- ``(None,)`` for z-order against ``(nan,)`` for the
            reduction.
        """
        out = tmp_path / f"none_{method}.tif"
        merge_rasters(
            self._gapped_tiles(tmp_path, "float32"),
            out,
            no_data_value=None,
            method=method,
        )
        assert self._raw_marker(out) is None, (
            f"method={method} stamped a marker the caller declined"
        )

    def test_data_using_every_spare_value_warns_instead_of_masking_it(self, tmp_path):
        """A mosaic with no free sentinel is written bare, and says so.

        Test scenario:
            A uint8 tile holding all 256 values leaves nothing that could mark a
            gap without also masking real data. Choosing one anyway would be the
            #1086 defect over again, so the marker is dropped and the caller is
            told.
        """
        saturated = np.arange(256, dtype="uint8").reshape(16, 16)
        Dataset.from_array(
            saturated,
            geo_ref=GeoReference(top_left_corner=(0.0, 16.0), cell_size=1.0, epsg=4326),
        ).io.to_file(tmp_path / "full.tif")
        Dataset.from_array(
            np.ones((2, 2), dtype="uint8"),
            geo_ref=GeoReference(top_left_corner=(40.0, 2.0), cell_size=1.0, epsg=4326),
        ).io.to_file(tmp_path / "far.tif")
        for name in ("full.tif", "far.tif"):
            handle = gdal.Open(str(tmp_path / name), gdal.GA_Update)
            handle.GetRasterBand(1).DeleteNoDataValue()
            handle.FlushCache()
            handle = None
        out = tmp_path / "saturated.tif"
        tiles = [tmp_path / "full.tif", tmp_path / "far.tif"]
        with pytest.warns(UserWarning, match="use every value that data type"):
            merge_rasters(tiles, out)
        assert self._raw_marker(out) is None, (
            "no value was free, so none should have been stamped"
        )

    def test_the_gaps_hold_the_marker_the_sources_declared(self, tmp_path):
        """An inherited marker has to reach the pixels it exists to cover.

        Test scenario:
            Two float tiles declaring -9999 with a gap between them. The mosaic
            declared -9999 while its gaps still held the NaN `init` puts in the
            VRT, so the marker matched nothing and `read_array(masked=True)`
            masked nothing.
        """
        out = tmp_path / "declared_gap.tif"
        merge_rasters(self._gapped_tiles(tmp_path, "float32", -9999.0), out)
        masked, ds = self._masked_count(out)
        assert self._raw_marker(out) == pytest.approx(-9999.0), (
            "the sources' own value should still be inherited"
        )
        assert masked == 4, f"the four gap cells should be masked, {masked} were"
        assert float(
            ds.analysis.stats(approx_ok=False)["mean"].iloc[0]
        ) == pytest.approx(4.5), "the gaps leaked into stats()"

    def test_an_unstorable_inherited_marker_is_replaced_and_warns(self, tmp_path):
        """A NaN inherited onto an integer band is refused by GDAL, so it is not used.

        Test scenario:
            `Dataset.no_data_value` reports NaN for an integer raster that was
            asked for one, so integer sources really can declare it. Handed
            straight to `gdal.Translate` it produced "Nodata value was not set to
            output band" and a mosaic marking nothing -- the same undeclared gaps
            #1086's fix set out to close, reached through the inherited path.
        """
        out = tmp_path / "nan_on_int.tif"
        tiles = self._gapped_tiles(tmp_path, "uint16", float("nan"))
        with pytest.warns(UserWarning, match="cannot store"):
            merge_rasters(tiles, out)
        masked, _ds = self._masked_count(out)
        marker = self._raw_marker(out)
        assert marker == pytest.approx(65535), (
            f"a storable marker should replace the NaN, got {marker}"
        )
        assert masked == 4, f"the four gap cells should be masked, {masked} were"

    def test_a_declared_no_data_cell_stays_no_data(self, tmp_path):
        """A source cell that IS no-data is not leaked into the mosaic as data.

        Test scenario:
            The other half of #1086: the sources' declared value used to be
            ignored on the way in too, so a -9999 hole arrived as a real -9999.
        """
        paths = self._tiles(tmp_path, -9999.0)
        holed = np.array([[-9999.0, 5.0], [3.0, 7.0]], dtype="float32")
        ds = Dataset.from_array(
            holed,
            geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
        )
        ds.io.to_file(paths[0])
        handle = gdal.Open(str(paths[0]), gdal.GA_Update)
        handle.GetRasterBand(1).SetNoDataValue(-9999.0)
        handle.FlushCache()
        handle = None

        out = tmp_path / "m.tif"
        merge_rasters(paths, out)
        masked, mosaic = self._masked_count(out)
        values = np.asarray(mosaic.io.read_array(), dtype="float64")
        values = values[0] if values.ndim == 3 else values
        # The masked count alone does not discriminate: the old `0` default
        # masked the one real 0.0 cell and produced the same total.
        assert mosaic.no_data_value[0] == pytest.approx(-9999.0), (
            f"the sources' marker should be inherited, got {mosaic.no_data_value[0]}"
        )
        assert masked == 1, f"the declared no-data cell should stay masked, {masked}"
        assert float(np.nanmin(values[values != -9999.0])) == pytest.approx(0.0), (
            "the real 0.0 cell must remain readable data"
        )

    def test_only_band_ones_marker_is_inherited(self, tmp_path):
        """One marker is stamped on every band, and band 1 decides which.

        Test scenario:
            Two-band VRT sources whose band 1 declares nothing and whose band 2
            declares -9999. Nothing is inherited, so the mosaic falls back to a
            chosen marker and band 2's value is dropped. The sources are VRTs
            because GeoTIFF cannot express the case at all -- its
            `TIFFTAG_GDAL_NODATA` holds one value for the whole dataset, and GDAL
            says so ("This value will be used for all bands on re-opening") --
            which is also why the output side of this cannot be fixed by reading
            more bands. Pinned so a future per-band implementation has something
            to flip.
        """
        paths = []
        for name, base, x0 in (("mw", 1.0, 0.0), ("me", 5.0, 2.0)):
            Dataset.from_array(
                np.stack(
                    [
                        np.full((2, 2), base, dtype="float32"),
                        np.full((2, 2), base + 10.0, dtype="float32"),
                    ]
                ),
                geo_ref=GeoReference(
                    top_left_corner=(x0, 2.0), cell_size=1.0, epsg=4326
                ),
            ).io.to_file(tmp_path / f"{name}.tif")
            source = gdal.Open(str(tmp_path / f"{name}.tif"))
            vrt = gdal.GetDriverByName("VRT").CreateCopy(
                str(tmp_path / f"{name}.vrt"), source
            )
            vrt.GetRasterBand(1).DeleteNoDataValue()
            vrt.GetRasterBand(2).SetNoDataValue(-9999.0)
            vrt.FlushCache()
            vrt = None
            source = None
            paths.append(tmp_path / f"{name}.vrt")

        handle = gdal.Open(str(paths[0]))
        declared = [
            handle.GetRasterBand(index + 1).GetNoDataValue() for index in range(2)
        ]
        handle = None
        assert declared == [None, -9999.0], (
            f"the source must actually declare per-band markers, got {declared}"
        )

        out = tmp_path / "multiband.tif"
        merge_rasters(paths, out)
        handle = gdal.Open(str(out))
        markers = [
            handle.GetRasterBand(index + 1).GetNoDataValue()
            for index in range(handle.RasterCount)
        ]
        handle = None
        assert len(markers) == 2, f"expected a two-band mosaic, got {len(markers)}"
        assert all(value is not None for value in markers), (
            f"both bands should carry a marker: {markers}"
        )
        assert all(np.isnan(value) for value in markers), (
            f"band 1 declares nothing, so both bands take the fallback: {markers}"
        )

    def test_disagreeing_sources_warn_and_take_the_first(self, tmp_path):
        """A disagreement is surfaced rather than silently resolved."""
        west, east = self._tiles(tmp_path, -9999.0)
        handle = gdal.Open(str(east), gdal.GA_Update)
        handle.GetRasterBand(1).SetNoDataValue(-32768.0)
        handle.FlushCache()
        handle = None
        out = tmp_path / "m.tif"
        with pytest.warns(UserWarning, match="disagree on no-data value"):
            merge_rasters([west, east], out)
        ds = Dataset.read_file(str(out))
        assert ds.no_data_value[0] == pytest.approx(-9999.0), (
            "the first source's value should win"
        )

    @pytest.mark.parametrize("method", ["last", "min"])
    def test_every_source_s_own_hole_is_skipped_not_just_the_winner_s(
        self, tmp_path, method
    ):
        """A hole is a hole in whichever source declared it.

        Args:
            method: One z-order and one reduction rule, so both write paths
                answer alike.

        Test scenario:
            Tile A declares -9999 and tile B declares -32768, and each has a
            hole. The z-order path passed `srcNodata="nan"` to `gdal.BuildVRT`,
            which *replaces* every source's own declaration -- so both holes
            composited as real measurements and only the winner's value was
            masked afterwards by the inherited marker. B's -32768 hole came out
            as a readable -32768.
        """
        west = np.array([[1.0, -9999.0], [3.0, 4.0]], dtype="float32")
        east = np.array([[5.0, -32768.0], [7.0, 8.0]], dtype="float32")
        paths = []
        for name, arr, x0, marker in (
            ("dw.tif", west, 0.0, -9999.0),
            ("de.tif", east, 2.0, -32768.0),
        ):
            Dataset.from_array(
                arr,
                geo_ref=GeoReference(
                    top_left_corner=(x0, 2.0), cell_size=1.0, epsg=4326
                ),
            ).io.to_file(tmp_path / name)
            handle = gdal.Open(str(tmp_path / name), gdal.GA_Update)
            handle.GetRasterBand(1).SetNoDataValue(marker)
            handle.FlushCache()
            handle = None
            paths.append(tmp_path / name)

        out = tmp_path / f"holes_{method}.tif"
        with pytest.warns(UserWarning, match="disagree on no-data value"):
            merge_rasters(paths, out, method=method)
        masked, ds = self._masked_count(out)
        values = np.asarray(ds.io.read_array(), dtype="float64")
        values = values[0] if values.ndim == 3 else values
        assert masked == 2, (
            f"both sources' holes should be masked, {masked} were: {values.tolist()}"
        )
        assert -32768.0 not in values, (
            f"the second source's hole leaked as data: {values.tolist()}"
        )

    def test_an_explicit_value_still_overrides(self, tmp_path):
        """Passing a value keeps working, masking whatever holds it."""
        out = tmp_path / "m.tif"
        merge_rasters(self._tiles(tmp_path, -9999.0), out, no_data_value=0)
        masked, ds = self._masked_count(out)
        assert ds.no_data_value[0] == pytest.approx(0.0), "explicit 0 must be honoured"
        assert masked == 3, f"an explicit 0 masks the three real zeros, got {masked}"

    @pytest.mark.parametrize("method", ["last", "first", "min", "max", "sum"])
    def test_every_method_inherits(self, tmp_path, method):
        """Inheritance is not specific to the default z-order path.

        Args:
            method: Each overlap-resolution rule merge_rasters offers.
        """
        out = tmp_path / f"m_{method}.tif"
        merge_rasters(self._tiles(tmp_path, -9999.0), out, method=method)
        masked, ds = self._masked_count(out)
        assert ds.no_data_value[0] == pytest.approx(-9999.0), (
            f"method={method} did not inherit, got {ds.no_data_value[0]}"
        )
        assert masked == 0, f"method={method} masked {masked} real cells"

    def test_passing_the_sentinel_explicitly_matches_the_default(self, tmp_path):
        """``no_data_value=INHERIT_NO_DATA`` is the default spelled out.

        Test scenario:
            The sentinel is what tells "nothing was passed" apart from an
            explicit ``None``, so passing it has to inherit the sources' marker
            rather than decline one the way ``None`` does.
        """
        out = tmp_path / "sentinel.tif"
        merge_rasters(
            self._tiles(tmp_path, -9999.0), out, no_data_value=INHERIT_NO_DATA
        )
        assert self._raw_marker(out) == pytest.approx(-9999.0), (
            f"the sentinel should inherit, got {self._raw_marker(out)}"
        )

    def test_the_default_reads_as_inherit_in_the_signature(self):
        """The rendered default says what it does, for the generated API docs.

        Test scenario:
            A bare ``object()`` sentinel reaches the docs as
            ``no_data_value=<object object at 0x...>`` -- a line that says
            nothing and changes on every build.
        """
        rendered = str(inspect.signature(merge_rasters).parameters["no_data_value"])
        assert rendered.endswith("= inherit"), (
            f"the default should render as 'inherit', got {rendered!r}"
        )


def _mem_mosaic(bands, no_data=None):
    """Build an in-memory Float32 dataset holding `bands`, for the marker helpers.

    Args:
        bands: One 2-D array-like per band, all of the same shape.
        no_data: The marker every band declares, or `None` to declare none.

    Returns:
        gdal.Dataset: The in-memory dataset.
    """
    first = np.asarray(bands[0], dtype="float32")
    handle = gdal.GetDriverByName("MEM").Create(
        "", first.shape[1], first.shape[0], len(bands), gdal.GDT_Float32
    )
    for index, values in enumerate(bands):
        band = handle.GetRasterBand(index + 1)
        if no_data is not None:
            band.SetNoDataValue(float(no_data))
        band.WriteArray(np.asarray(values, dtype="float32"))
    return handle


@pytest.fixture
def unmarked_tiles(tmp_path):
    """Two adjacent float32 tiles declaring no no-data, opened for the marker helpers.

    The union grid is 6 wide and holds 1..8, with a two-column gap between the
    tiles -- the shape `_storable_marker` exists to mark.

    Returns:
        tuple[list, list[str]]: The open GDAL handles and their paths.
    """
    paths = []
    for name, values, x0 in (
        ("uw.tif", [[1, 2], [3, 4]], 0.0),
        ("ue.tif", [[5, 6], [7, 8]], 4.0),
    ):
        Dataset.from_array(
            np.array(values, dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(x0, 2.0), cell_size=1.0, epsg=4326),
        ).io.to_file(tmp_path / name)
        handle = gdal.Open(str(tmp_path / name), gdal.GA_Update)
        handle.GetRasterBand(1).DeleteNoDataValue()
        handle.FlushCache()
        handle = None
        paths.append(str(tmp_path / name))
    return [gdal.Open(path) for path in paths], paths


class TestSourceNodata:
    """Tests for ``_source_nodata``, which reads ``n=`` as an override or as none."""

    @pytest.mark.parametrize("value", ["nan", "NaN", float("nan"), np.float32("nan")])
    def test_a_nan_spelling_means_no_override(self, value):
        """Every spelling of NaN leaves each source with its own declared marker.

        Args:
            value: A way of spelling the default ``n="nan"``.

        Test scenario:
            A blanket ``srcNodata`` *replaces* what each source declares, so the
            default has to mean "no override" rather than "ignore NaN cells" --
            otherwise a mosaic of tiles declaring -9999 and -32768 composites
            both of their holes as real measurements.
        """
        resolved = _source_nodata(value)
        assert resolved is None, (
            f"{value!r} should mean 'no override', got {resolved!r}"
        )

    @pytest.mark.parametrize(
        "value, expected", [(-9999, -9999.0), ("-32768", -32768.0), (0, 0.0)]
    )
    def test_an_explicit_value_becomes_a_float_override(self, value, expected):
        """Anything else is an override, coerced to the float GDAL wants.

        Args:
            value: The caller's ``n=``, as a number or its string spelling.
            expected: The float the compositor should be handed.
        """
        resolved = _source_nodata(value)
        assert resolved == pytest.approx(expected), (
            f"{value!r} should override with {expected}, got {resolved!r}"
        )


class TestMosaicValueRange:
    """Tests for ``_mosaic_value_range``, the survey a sentinel is chosen against."""

    def test_the_range_spans_every_band(self):
        """The answer covers all bands, so a sentinel free in band 1 is not enough.

        Test scenario:
            Band 1 holds 1..4 and band 2 holds -5..10; only a value outside
            -5..10 is genuinely unused by the mosaic.
        """
        mosaic = _mem_mosaic([[[1.0, 2.0], [3.0, 4.0]], [[10.0, -5.0], [6.0, 7.0]]])
        assert _mosaic_value_range(mosaic) == (-5.0, 10.0), (
            f"the range must span both bands, got {_mosaic_value_range(mosaic)}"
        )

    def test_a_band_with_no_valid_cells_is_skipped(self):
        """A band that is entirely no-data constrains nothing rather than failing.

        Test scenario:
            GDAL raises instead of answering when a band holds no valid pixel to
            measure; the remaining band still has to decide the range.
        """
        mosaic = _mem_mosaic(
            [np.full((2, 2), -9999.0), [[1.0, 2.0], [3.0, 4.0]]], no_data=-9999.0
        )
        assert _mosaic_value_range(mosaic) == (1.0, 4.0), (
            f"the empty band should be skipped, got {_mosaic_value_range(mosaic)}"
        )

    def test_a_mosaic_with_no_valid_cells_has_no_range(self):
        """An all-no-data mosaic rules out no sentinel at all.

        Test scenario:
            Every band raises, so there is no minimum or maximum to test a
            candidate against and the caller has to fall back.
        """
        mosaic = _mem_mosaic([np.full((2, 2), -9999.0)], no_data=-9999.0)
        assert _mosaic_value_range(mosaic) is None, (
            f"an unmeasurable mosaic has no range, got {_mosaic_value_range(mosaic)}"
        )

    def test_a_read_failure_is_not_mistaken_for_an_empty_band(self):
        """Only "no valid pixels" means empty; anything else is a failed read.

        Test scenario:
            A truncated remote object or an expired credential raises from the
            same call as an all-no-data band. Swallowing those chose a marker
            from whatever bands happened to answer -- or from none at all.
        """

        class _Failing:
            """A band whose statistics call fails for a reason that is not emptiness."""

            def ComputeRasterMinMax(self, approx_ok):  # noqa: N802
                """Fail the way a truncated read does."""
                raise RuntimeError("IReadBlock failed at X offset 0, Y offset 0")

        class _Mosaic:
            """A one-band mosaic whose band cannot be measured."""

            RasterCount = 1

            def GetRasterBand(self, index):  # noqa: N802
                """Return the failing band."""
                return _Failing()

        mosaic = _Mosaic()
        with pytest.raises(RuntimeError, match="IReadBlock"):
            _mosaic_value_range(mosaic)


class TestUnusedMarker:
    """Tests for ``_unused_marker``, which picks a sentinel the data does not use."""

    def test_a_candidate_outside_the_data_is_chosen(self):
        """The range test alone clears the package default in the ordinary case.

        Test scenario:
            The mosaic holds 1..4, so -9999 cannot occur in it and is cleared
            without the mosaic ever being read into an array.
        """
        mosaic = _mem_mosaic([[[1.0, 2.0], [3.0, 4.0]]])
        chosen = _unused_marker(mosaic, np.dtype("float32"))
        assert chosen == pytest.approx(-9999.0), (
            f"a candidate outside 1..4 should be taken, got {chosen!r}"
        )

    def test_an_unmeasurable_mosaic_takes_the_first_candidate(self):
        """With no range to test against, the preferred candidate is taken as-is.

        Test scenario:
            An all-no-data mosaic gives no bounds, and a uint8 band prefers its
            own maximum over 0 -- the value a future write or fill would take.
        """
        mosaic = _mem_mosaic([np.full((2, 2), -9999.0)], no_data=-9999.0)
        chosen = _unused_marker(mosaic, np.dtype("uint8"))
        assert chosen == 255, f"uint8 should reach for 255 first, got {chosen!r}"

    def test_a_dtype_with_no_storable_candidate_yields_none(self):
        """A dtype that can hold no sentinel gets none, rather than an index error.

        Test scenario:
            ``bool`` offers neither the package default nor integer extremes, so
            the candidate list is empty. GDAL has no boolean band, so this pins
            the guard rather than a mosaic a caller could build.
        """
        mosaic = _mem_mosaic([np.full((2, 2), -9999.0)], no_data=-9999.0)
        chosen = _unused_marker(mosaic, np.dtype(bool))
        assert chosen is None, f"no candidate fits a bool band, got {chosen!r}"

    def test_the_full_read_fallback_finds_a_value_the_range_test_cannot(self):
        """When every candidate lies inside the data's range the mosaic is read.

        Test scenario:
            A uint8 band's candidates are its own 255 and 0, so data spanning
            0..255 clears neither by range alone and the cheap test gives up. The
            full read then has to find the one interior value the data leaves
            free -- 200 here -- rather than answering "nothing is free".
        """
        values = np.arange(256, dtype="float32").reshape(16, 16)
        values[values == 200.0] = 199.0
        mosaic = _mem_mosaic([values])
        chosen = _unused_marker(mosaic, np.dtype("uint8"))
        assert chosen == 200, (
            f"the free interior value should be found by the read, got {chosen!r}"
        )

    def test_data_using_every_value_leaves_no_marker(self):
        """A saturated band yields nothing, rather than a value that masks real data.

        Test scenario:
            The same read as above over uint8 data holding all 256 values. There
            is no honest answer, and inventing one is #1086 again, so the caller
            is handed `None` to report.
        """
        mosaic = _mem_mosaic([np.arange(256, dtype="float32").reshape(16, 16)])
        chosen = _unused_marker(mosaic, np.dtype("uint8"))
        assert chosen is None, f"no uint8 value is free, got {chosen!r}"


class TestStorableMarker:
    """Tests for ``_storable_marker``, which settles what an inheriting mosaic declares."""

    def test_a_nan_init_expresses_no_preference(self, unmarked_tiles):
        """The default `init` leaves the choice to the search, on a band that has no NaN.

        Test scenario:
            These tiles are float, so question 2 would normally answer `NaN`
            outright; asking the helper with an integer dtype forces the search,
            which must then pick the package default rather than treating the
            string `"nan"` as a preference.
        """
        ordered, paths = unmarked_tiles
        marker = _storable_marker(ordered, paths, "nan", None)
        assert marker is not None, "a float mosaic should settle on a marker"
        assert np.isnan(marker), f"it should be NaN, got {marker!r}"

    @pytest.mark.parametrize("init", [None, "none", "not-a-number"])
    def test_an_init_that_names_no_number_is_refused(self, tmp_path, init):
        """`init` is validated where `no_data_value` and `n` are, not by GDAL later.

        Args:
            init: An uncovered-pixel value `float()` refuses.

        Test scenario:
            `init` becomes `VRTNodata` whenever no settled marker replaces it, and
            GDAL answers an unparsable one by failing the whole mosaic ("Invalid
            -vrtnodata value"). Whether it gets that far depends on the output's
            data type and on whether the sources leave a gap, so the same argument
            worked or died depending on the data.
        """
        west = Dataset.from_array(
            np.array([[1, 2], [3, 4]], dtype="int32"),
            geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
        )
        west.io.to_file(tmp_path / "iw.tif")
        east = Dataset.from_array(
            np.array([[5, 6], [7, 8]], dtype="int32"),
            geo_ref=GeoReference(top_left_corner=(2.0, 2.0), cell_size=1.0, epsg=4326),
        )
        east.io.to_file(tmp_path / "ie.tif")
        with pytest.raises(ValueError, match="is not a number"):
            merge_rasters(
                [tmp_path / "iw.tif", tmp_path / "ie.tif"],
                tmp_path / "bad_init.tif",
                init=init,
            )


class TestExplicitFill:
    """Tests for ``_explicit_fill``, the gap fill behind an explicitly named marker."""

    @pytest.mark.parametrize(
        "marker, init, expected",
        [("nodata", "nan", "nodata"), (None, "nan", "None"), ("nodata", 0, None)],
        ids=[
            "value-error-default-init",
            "type-error-default-init",
            "caller-named-init",
        ],
    )
    def test_a_marker_that_is_not_a_number_is_passed_on_unjudged(
        self, marker, init, expected
    ):
        """A marker ``float()`` refuses is neither warned about nor swallowed here.

        Args:
            marker: A ``no_data_value`` that raises from ``float()`` -- a string
                naming no number (``ValueError``) or `None` (``TypeError``).
            init: The caller's uncovered-pixel value, defaulted or named.
            expected: The ``VRTNodata`` the compositor should be handed.

        Test scenario:
            ``merge_rasters`` rejects such a value in ``_requested_no_data``
            before this is reached, so the guard exists for direct callers: it
            cannot judge storability without a number, and must hand the value on
            for ``gdal.Translate`` to report rather than warning about a data type
            it never compared against. A caller who named ``init`` still keeps it.
        """
        ordered = [_mem_mosaic([[[1.0, 2.0], [3.0, 4.0]]])]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fill = _explicit_fill(ordered, init, marker)
        assert fill == expected, (
            f"marker={marker!r} with init={init!r} should fill with {expected!r}, "
            f"got {fill!r}"
        )


class TestRequestedNoData:
    """Tests for ``_requested_no_data``, the gate on what a caller may pass."""

    @pytest.mark.parametrize("spelling", ["inherit", "Inherit", " inherit "])
    def test_the_word_the_default_renders_as_means_the_default(self, spelling):
        """`no_data_value="inherit"` is the default spelled out, not a typo.

        Args:
            spelling: A way of writing the word the signature displays.

        Test scenario:
            The default renders as `no_data_value=inherit` in `help()` and in the
            generated docs, which invites passing the string. Handed to GDAL it
            produced a silently unmarked mosaic.
        """
        assert _requested_no_data(spelling) is INHERIT_NO_DATA, (
            f"{spelling!r} should resolve to the sentinel"
        )

    @pytest.mark.parametrize("value", ["nodata", "", "none "])
    def test_a_string_that_names_no_number_is_refused(self, value):
        """A value GDAL would drop is refused, rather than dropped.

        Args:
            value: A string that is neither the sentinel's word nor a number.

        Test scenario:
            `gdal.Translate` answers an unparsable `-a_nodata` with "Nodata value
            was not set to output band" and writes no marker -- the defect this
            module exists to close, arriving through a typo.
        """
        with pytest.raises(ValueError, match="is not a number"):
            _requested_no_data(value)

    @pytest.mark.parametrize("value", [0, -9999, -1.5, "0", None])
    def test_a_number_or_none_passes_through_unchanged(self, value):
        """Everything the output can actually carry is left alone.

        Args:
            value: A marker, or `None` for no marker at all.
        """
        assert _requested_no_data(value) == value or (
            value is None and _requested_no_data(value) is None
        ), f"{value!r} should pass through unchanged"


class TestSourcesTileTheirUnion:
    """Tests for ``_sources_tile_their_union``, which decides whether to survey."""

    @pytest.mark.parametrize(
        "bounds, tiled",
        [
            ([(0.0, 0.0, 2.0, 2.0), (2.0, 0.0, 4.0, 2.0)], True),
            ([(0.0, 0.0, 2.0, 2.0), (3.0, 0.0, 5.0, 2.0)], False),
            ([(0.0, 0.0, 2.0, 2.0), (0.0, 2.0, 2.0, 4.0)], True),
            ([(0.0, 0.0, 4.0, 4.0), (1.0, 1.0, 3.0, 3.0)], True),
            ([(0.0, 0.0, 2.0, 2.0), (2.0, 2.0, 4.0, 4.0)], False),
            ([], False),
        ],
    )
    def test_footprints_answer_without_reading_a_pixel(self, bounds, tiled):
        """Coverage is decided from the rectangles alone.

        Args:
            bounds: The sources' extents.
            tiled: Whether they leave no gap between them.

        Test scenario:
            Includes the diagonal pair, whose bounding box is covered only in two
            of its four quadrants -- the case a bounding-box comparison gets
            wrong.
        """
        assert _sources_tile_their_union(bounds) is tiled, (
            f"{bounds} should answer {tiled}"
        )

    def test_too_many_sources_answer_cautiously(self, monkeypatch):
        """Past the cut-off the cheap answer is 'assume a gap', never 'assume none'.

        Test scenario:
            The cut grid is quadratic in the number of sources, so it stops being
            cheap; answering `False` costs a survey, while answering `True` would
            skip one that was needed.
        """
        monkeypatch.setattr(merge_mod, "_MAX_TILED_SOURCES", 1)
        bounds = [(0.0, 0.0, 2.0, 2.0), (2.0, 0.0, 4.0, 2.0)]
        assert _sources_tile_their_union(bounds) is False, (
            "past the cut-off the answer must be the cautious one"
        )


class TestMergeRastersInputContracts:
    """Input/output contracts of ``merge_rasters`` beyond the overlap rule."""

    def test_unopenable_source_is_named_end_to_end(self, tmp_path):
        """A real failed open through ``merge_rasters`` names the source.

        Test scenario:
            No mocking -- real GDAL under ``gdal.UseExceptions()`` raises for a
            missing source, and the wrapper must name it and its ``1/2``
            position. This pins the catch type: if GDAL ever raised something
            other than ``RuntimeError`` the wrapper would stop catching it and
            this test would fail, which the monkeypatched tests cannot detect
            (#1107).
        """
        good = write_raster(
            tmp_path / "good.tif", np.ones((4, 4), dtype="float32"), (0, 4)
        )
        missing = str(tmp_path / "absent_tile.tif")
        with pytest.raises(RuntimeError) as excinfo:
            merge_rasters([missing, str(good)], tmp_path / "out.tif")
        message = str(excinfo.value)
        assert "absent_tile.tif" in message, f"source not named: {message}"
        assert "1/2" in message, f"source position not reported: {message}"

    def test_zorder_init_fills_uncovered_pixels(self, disjoint_pair, tmp_path):
        """``init`` fills pixels no source covers on the z-order path.

        Test scenario:
            Two disjoint tiles leave columns 4..7 uncovered; with
            ``init=-1.0`` / ``no_data_value=-1.0`` those pixels read -1 and
            the output advertises -1 as its nodata marker.
        """
        pa, pb = disjoint_pair
        out = tmp_path / "gap.tif"
        merge_rasters([pa, pb], out, no_data_value=-1.0, init=-1.0, method="last")
        ds = Dataset.read_file(str(out))
        arr = ds.io.read_array()
        assert arr.shape == (4, 12), f"Expected union shape (4, 12), got {arr.shape}"
        assert arr[0, 5] == pytest.approx(-1), (
            f"Uncovered pixel should hold init=-1, got {arr[0, 5]}"
        )
        assert ds.no_data_value[0] == pytest.approx(-1.0), (
            f"Output nodata should be -1.0, got {ds.no_data_value[0]}"
        )

    def test_zorder_preserves_source_dtype(self, disjoint_pair, tmp_path):
        """The z-order path keeps the sources' integer dtype.

        Test scenario:
            int32 sources merged with method='last' produce an int32 output
            (BuildVRT + Translate copy the band type through).
        """
        pa, pb = disjoint_pair
        out = tmp_path / "dtype_zorder.tif"
        merge_rasters([pa, pb], out, no_data_value=-1.0, init=-1.0, method="last")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr.dtype == np.int32, f"z-order should preserve int32, got {arr.dtype}"

    def test_reduce_promotes_to_float64(self, disjoint_pair, tmp_path):
        """The reduction path writes Float64 regardless of the source dtype.

        Test scenario:
            int32 sources merged with method='max' produce a float64 output —
            the documented dtype contract of the NaN-aware reducer.
        """
        pa, pb = disjoint_pair
        out = tmp_path / "dtype_reduce.tif"
        merge_rasters([pa, pb], out, no_data_value=-1.0, method="max")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr.dtype == np.float64, f"reduce should write float64, got {arr.dtype}"

    def test_n_ignores_source_value_in_zorder(self, overlapping_pair, tmp_path):
        """``n`` marks a source value as nodata on the z-order path too.

        Test scenario:
            With n=20 every pixel of raster B (all 20s) is treated as source
            nodata: the overlap strip falls back to A's 10 and B-only columns
            become the init fill.
        """
        pa, pb = overlapping_pair
        out = tmp_path / "n_zorder.tif"
        merge_rasters([pa, pb], out, no_data_value=-1.0, init=-1.0, n=20, method="last")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 2] == pytest.approx(10.0), (
            f"Overlap should fall back to A=10, got {arr[0, 2]}"
        )
        assert arr[0, 5] == pytest.approx(-1.0), (
            f"B-only column should be init=-1, got {arr[0, 5]}"
        )
        assert arr[0, 0] == pytest.approx(10.0), f"A-only column changed: {arr[0, 0]}"

    def test_path_object_inputs(self, disjoint_pair, tmp_path):
        """``src`` entries and ``dst`` may be ``pathlib.Path`` objects.

        Test scenario:
            The signature accepts str | Path; passing Path for every argument
            produces the same mosaic as the str form.
        """
        pa, pb = disjoint_pair
        out = tmp_path / "path_objects.tif"
        merge_rasters([Path(pa), Path(pb)], Path(out), no_data_value=-1.0, init=-1.0)
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr.shape == (4, 12), f"Expected union shape (4, 12), got {arr.shape}"
        assert arr[0, 0] == pytest.approx(10) and arr[0, 11] == pytest.approx(20), (
            f"Tile values lost: left={arr[0, 0]}, right={arr[0, 11]}"
        )


class TestDatasetCollectionMergeMethod:
    """Tests that DatasetCollection.merge threads method through."""

    def test_collection_merge_method(self, overlapping_pair, tmp_path):
        """DatasetCollection.merge forwards method= to merge_rasters.

        Test scenario:
            A file-backed collection of the two overlapping rasters merged with
            method='sum' yields 30 in the overlap.
        """
        pa, pb = overlapping_pair
        collection = DatasetCollection.from_files([pa, pb])
        out = tmp_path / "coll_sum.tif"
        collection.merge(out, no_data_value=-9999.0, method="sum")
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 2] == pytest.approx(30.0), (
            f"Collection sum overlap should be 30, got {arr[0, 2]}"
        )


@pytest.fixture(scope="function")
def shared_crs_pair(tmp_path):
    """Two 4x4 EPSG:4326 rasters overlapping in a 2-column strip (a shared CRS).

    Returns:
        tuple[str, str]: (path_a value 10, path_b value 20).
    """
    a = np.full((4, 4), 10.0, dtype="float32")
    b = np.full((4, 4), 20.0, dtype="float32")
    pa = write_raster(tmp_path / "sa.tif", a, (0, 4), epsg=4326)
    pb = write_raster(tmp_path / "sb.tif", b, (2, 4), epsg=4326)
    return pa, pb


@pytest.fixture
def disagree_pair(tmp_path):
    """Two overlapping rasters in *different* CRSs (EPSG:4326 and EPSG:3857).

    The first is written natively in 4326; the second is the same footprint
    reprojected to 3857 on disk, so the pair genuinely disagrees on CRS.

    Returns:
        tuple[str, str]: (path_4326, path_3857).
    """
    a = np.full((4, 4), 10.0, dtype="float32")
    b = np.full((4, 4), 20.0, dtype="float32")
    pa = write_raster(tmp_path / "da_4326.tif", a, (0, 4), epsg=4326)
    pb_4326 = write_raster(tmp_path / "db_4326.tif", b, (2, 4), epsg=4326)
    pb = str(tmp_path / "db_3857.tif")
    Dataset.read_file(pb_4326).spatial.to_crs(3857).io.to_file(pb)
    return pa, pb


class TestMergeRastersDstCrs:
    """Tests for the ``dst_crs=`` cross-CRS auto-reproject of ``merge_rasters`` (PY-M)."""

    def test_dst_crs_epsg_int_reprojects(self, shared_crs_pair, tmp_path):
        """An EPSG int ``dst_crs`` reprojects sources and stamps the target CRS.

        Test scenario:
            Two EPSG:4326 tiles merged with ``dst_crs=3857`` produce a mosaic
            whose CRS is EPSG:3857.
        """
        pa, pb = shared_crs_pair
        out = tmp_path / "int_crs.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0, dst_crs=3857)
        result = Dataset.read_file(str(out))
        assert result.epsg == 3857, f"Expected output EPSG 3857, got {result.epsg}"

    def test_dst_crs_string_reprojects(self, shared_crs_pair, tmp_path):
        """A CRS string ``dst_crs`` is parsed and applied like the int form.

        Test scenario:
            ``dst_crs="EPSG:3857"`` yields the same EPSG:3857 mosaic as the int
            ``3857``.
        """
        pa, pb = shared_crs_pair
        out = tmp_path / "str_crs.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0, dst_crs="EPSG:3857")
        result = Dataset.read_file(str(out))
        assert result.epsg == 3857, f"Expected output EPSG 3857, got {result.epsg}"

    def test_default_shared_crs_no_reproject(self, shared_crs_pair, tmp_path):
        """``dst_crs=None`` with a shared CRS keeps the previous behaviour.

        Test scenario:
            Omitting ``dst_crs`` leaves both EPSG:4326 tiles untouched: the
            output stays in EPSG:4326 and the last-wins overlap is 20.
        """
        pa, pb = shared_crs_pair
        out = tmp_path / "default_crs.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0)
        result = Dataset.read_file(str(out))
        arr = result.io.read_array()
        assert result.epsg == 4326, f"Expected output EPSG 4326, got {result.epsg}"
        assert arr[0, 2] == pytest.approx(20.0), (
            f"Last-wins overlap should be 20, got {arr[0, 2]}"
        )

    def test_disagree_reprojects_onto_first_source_crs(self, disagree_pair, tmp_path):
        """Mismatched CRSs with ``dst_crs=None`` reproject onto the first source.

        Test scenario:
            A 4326 source and a 3857 source merged without ``dst_crs`` are
            composited in the first source's CRS, EPSG:4326.
        """
        pa, pb = disagree_pair
        out = tmp_path / "disagree.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0)
        result = Dataset.read_file(str(out))
        assert result.epsg == 4326, (
            f"Disagreeing sources should mosaic in the first source CRS 4326, got {result.epsg}"
        )

    @pytest.mark.parametrize("method", ["last", "first", "min", "max", "sum"])
    def test_dst_crs_with_each_method(self, shared_crs_pair, tmp_path, method):
        """Reproject composes with every overlap-resolution method.

        Args:
            method: The merge method combined with the reproject.

        Test scenario:
            ``dst_crs=3857`` plus each method produces a readable EPSG:3857
            mosaic (the z-order and reduce paths both honour the reproject).
        """
        pa, pb = shared_crs_pair
        out = tmp_path / f"crs_{method}.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0, method=method, dst_crs=3857)
        result = Dataset.read_file(str(out))
        assert result.epsg == 3857, f"{method}: expected EPSG 3857, got {result.epsg}"
        assert result.io.read_array().size > 0, f"{method}: mosaic is empty"

    def test_invalid_dst_crs_string_raises(self, shared_crs_pair, tmp_path):
        """An unparseable ``dst_crs`` string raises ValueError.

        Test scenario:
            ``dst_crs="not-a-crs"`` cannot be parsed and raises ValueError before
            any compositing happens.
        """
        pa, pb = shared_crs_pair
        with pytest.raises(ValueError, match="Could not parse dst_crs"):
            merge_rasters([pa, pb], tmp_path / "bad.tif", dst_crs="not-a-crs")

    def test_invalid_resampling_raises(self, shared_crs_pair, tmp_path):
        """An unsupported ``resampling`` value raises ValueError.

        Test scenario:
            ``resampling="sinc"`` is not in INTERPOLATION_METHODS and is rejected
            before any compositing.
        """
        pa, pb = shared_crs_pair
        with pytest.raises(ValueError, match="does not exist"):
            merge_rasters(
                [pa, pb], tmp_path / "bad.tif", dst_crs=3857, resampling="sinc"
            )

    @pytest.mark.parametrize("resampling", ["nearest neighbor", "bilinear", "cubic"])
    def test_resampling_methods_reproject(self, shared_crs_pair, tmp_path, resampling):
        """Each supported resampling method reprojects to ``dst_crs`` successfully.

        Args:
            resampling: The resampling method under test.

        Test scenario:
            A reproject to EPSG:3857 with each method produces a 3857 mosaic.
        """
        pa, pb = shared_crs_pair
        out = tmp_path / f"r_{resampling.split()[0]}.tif"
        merge_rasters(
            [pa, pb], out, dst_crs=3857, resampling=resampling, no_data_value=-9999.0
        )
        assert Dataset.read_file(str(out)).epsg == 3857, (
            f"{resampling} did not reproject"
        )

    def test_warp_failure_raises(self, shared_crs_pair, tmp_path, monkeypatch):
        """A None from gdal.Warp during reproject raises RuntimeError.

        Test scenario:
            With ``dst_crs=3857`` forcing a reproject, monkeypatching gdal.Warp
            to return None trips the defensive guard in ``_prepare_sources``.
        """
        pa, pb = shared_crs_pair
        monkeypatch.setattr(merge_mod.gdal, "Warp", lambda *a, **k: None)
        with pytest.raises(
            RuntimeError, match="reprojecting to the target CRS returned no raster"
        ):
            merge_rasters([pa, pb], tmp_path / "x.tif", dst_crs=3857)

    def test_raising_warp_names_the_source(
        self, shared_crs_pair, tmp_path, monkeypatch
    ):
        """A raising ``gdal.Warp`` names the source it could not reproject.

        Test scenario:
            Under ``gdal.UseExceptions()`` Warp raises rather than returning
            None, so the reproject half of ``_prepare_sources`` must name the
            source too -- the ``Raises:`` contract covers the whole function,
            not just the open (#1107).
        """
        pa, pb = shared_crs_pair

        def _raise(*_args, **_kwargs):
            raise RuntimeError("Too many points failed to transform")

        monkeypatch.setattr(merge_mod.gdal, "Warp", _raise)
        with pytest.raises(RuntimeError) as excinfo:
            merge_rasters([pa, pb], tmp_path / "x.tif", dst_crs=3857)
        message = str(excinfo.value)
        assert "reprojecting to the target CRS failed for source" in message, (
            f"unexpected message: {message}"
        )
        assert "failed to transform" in message, f"GDAL message not kept: {message}"

    def test_open_failure_raises(self, shared_crs_pair, tmp_path, monkeypatch):
        """A None from gdal.Open while reading source CRS raises RuntimeError.

        Test scenario:
            Monkeypatching gdal.Open to return None trips the guard in the
            CRS-probe loop of ``_prepare_sources``.
        """
        pa, pb = shared_crs_pair
        monkeypatch.setattr(merge_mod.gdal, "Open", lambda *a, **k: None)
        with pytest.raises(RuntimeError) as excinfo:
            merge_rasters([pa, pb], tmp_path / "x.tif")
        message = str(excinfo.value)
        assert "GDAL returned no dataset" in message, (
            f"the CRS probe did not report the failed open as such: {message}"
        )
        assert Path(pa).name in message, f"the failing source is not named: {message}"
        assert "1/2" in message, f"the source position is missing: {message}"


class TestSourceBounds:
    """Tests for the ``_source_bounds`` extent helper used by the strip reduction."""

    def test_from_path(self, tmp_path):
        """A path resolves to its ``(west, south, east, north)`` extent.

        Test scenario:
            A 4x4 raster at top-left ``(0, 4)`` with unit cells spans x/y ``[0, 4]``.
        """
        path = write_raster(
            tmp_path / "s.tif", np.ones((4, 4), dtype="float32"), (0, 4)
        )
        assert _source_bounds(str(path)) == (0.0, 0.0, 4.0, 4.0), "wrong path bounds"

    def test_from_open_dataset(self, tmp_path):
        """An already-open ``gdal.Dataset`` is used directly, not reopened.

        Test scenario:
            Passing an open handle returns the same extent as passing its path.
        """
        path = write_raster(
            tmp_path / "s.tif", np.ones((4, 4), dtype="float32"), (0, 4)
        )
        assert _source_bounds(gdal.Open(str(path))) == (0.0, 0.0, 4.0, 4.0), (
            "wrong open-dataset bounds"
        )

    def test_unopenable_source_raises(self):
        """A source that cannot be opened raises a clear ``RuntimeError``.

        Test scenario:
            A non-existent path cannot be opened, so the extent lookup fails loudly
            rather than returning a bogus extent.
        """
        with pytest.raises(RuntimeError, match="could not open merge source"):
            _source_bounds("/no/such/raster/does-not-exist.tif")

    def test_raising_open_names_the_source(self, monkeypatch):
        """A raising ``gdal.Open`` still reports which source could not be opened.

        Test scenario:
            Under ``gdal.UseExceptions()`` (pyramids' default) ``gdal.Open``
            raises instead of returning None, so the ``is None`` guard never
            runs. For a remote source GDAL's message is a bare HTTP status that
            names nothing, so ``_source_bounds`` must add the source itself and
            chain GDAL's original message (#1107).
        """
        remote = "/vsicurl/https://example.invalid/tile_B04_0042.tif"

        def _raise(*_args, **_kwargs):
            raise RuntimeError("HTTP response code: 403")

        monkeypatch.setattr(merge_mod.gdal, "Open", _raise)
        with pytest.raises(RuntimeError) as excinfo:
            _source_bounds(remote)
        message = str(excinfo.value)
        assert "tile_B04_0042.tif" in message, f"source not named: {message}"
        assert "403" in message, f"GDAL's own message not preserved: {message}"
        cause = excinfo.value.__cause__
        assert cause is not None, "GDAL's own error should be chained as __cause__"
        assert "403" in str(cause), f"the chained cause lost GDAL's text: {cause!r}"

    def test_open_returning_none_raises(self, monkeypatch):
        """A ``None`` from ``gdal.Open`` is classified, not returned to the caller.

        Test scenario:
            A caller running with ``gdal.DontUseExceptions()`` gets ``None`` from a
            failed open rather than an exception. ``open_network_dataset`` brands
            that shape too, so ``_source_bounds`` never has to guard for it -- this
            pins that classification as seen from ``_source_bounds`` (#1107).
        """
        monkeypatch.setattr(merge_mod.gdal, "Open", lambda *a, **k: None)
        with pytest.raises(
            RuntimeError, match="GDAL returned no dataset for merge source"
        ):
            _source_bounds("/no/such/raster/does-not-exist.tif")


class TestPrepareSources:
    """Tests for the ``_prepare_sources`` reproject helper."""

    @pytest.mark.parametrize(
        "failing_index, expected_position", [(0, "1/2"), (1, "2/2")]
    )
    def test_raising_open_names_the_source_and_its_position(
        self, shared_crs_pair, monkeypatch, failing_index, expected_position
    ):
        """A raising ``gdal.Open`` names the failing source and how far the open got.

        Args:
            failing_index: Position of the unopenable remote source in ``src_paths``.
            expected_position: The ``n/total`` marker the message must carry.

        Test scenario:
            One of two sources is a remote tile whose open raises a bare
            ``HTTP response code: 403`` -- GDAL names no source for a
            ``/vsicurl/`` path. ``_prepare_sources`` must report the URL, its
            position in ``src_paths``, and chain GDAL's message (#1107). Both
            positions are exercised so the reported index tracks the real one.
        """
        pa, _pb = shared_crs_pair
        remote = "/vsicurl/https://example.invalid/tile_B04_0042.tif"
        paths = [pa, pa]
        paths[failing_index] = remote
        real_open = merge_mod.gdal.Open

        def _raise_for_remote(path, *args, **kwargs):
            if str(path) == remote:
                raise RuntimeError("HTTP response code: 403")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(merge_mod.gdal, "Open", _raise_for_remote)
        with pytest.raises(RuntimeError) as excinfo:
            _prepare_sources(paths, None)
        message = str(excinfo.value)
        assert "tile_B04_0042.tif" in message, f"source not named: {message}"
        assert expected_position in message, f"wrong position marker: {message}"
        assert "403" in message, f"GDAL's own message not preserved: {message}"
        cause = excinfo.value.__cause__
        assert cause is not None, "GDAL's own error should be chained as __cause__"
        assert "403" in str(cause), f"the chained cause lost GDAL's text: {cause!r}"

    def test_unopenable_signed_source_does_not_leak_its_credential(
        self, shared_crs_pair, monkeypatch
    ):
        """The failure message keeps the URL but blanks the signed credential.

        Test scenario:
            ``merge_rasters`` signs every source before ``_prepare_sources`` sees
            it, so ``src_paths`` can hold a live SAS/presigned URL. A failed open
            must report the source -- that is the point of #1107 -- with the
            secret replaced by ``<redacted>``, never the token itself.
        """
        pa, _pb = shared_crs_pair
        signed = (
            "/vsicurl/https://acct.blob.core.windows.net/c/tile.tif?sig=SECRETTOKEN"
        )
        real_open = merge_mod.gdal.Open

        def _raise_for_signed(path, *args, **kwargs):
            if str(path) == signed:
                raise RuntimeError("HTTP response code: 403")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(merge_mod.gdal, "Open", _raise_for_signed)
        with pytest.raises(RuntimeError) as excinfo:
            _prepare_sources([pa, signed], None)
        message = str(excinfo.value)
        assert "SECRETTOKEN" not in message, f"credential leaked: {message}"
        assert "<redacted>" in message, f"credential not redacted: {message}"
        assert "tile.tif" in message, f"source should still be named: {message}"

    def test_shared_crs_reuses_open_handles_no_reproject(self, shared_crs_pair):
        """A shared CRS with no ``dst_crs`` reuses the open handles (no reproject).

        Test scenario:
            When sources agree and ``dst_crs`` is None, no reproject happens.
            Each source is opened once and that same handle is returned as the
            compositor input (and held in keepalive) — so no path is opened
            twice. The handles are plain opens, not warped VRTs.
        """
        pa, pb = shared_crs_pair
        sources, keepalive = _prepare_sources([pa, pb], None)
        assert len(sources) == 2, f"Expected two sources, got {len(sources)}"
        assert all(isinstance(s, gdal.Dataset) for s in sources), (
            f"Cheap path should reuse open datasets, got {[type(s) for s in sources]}"
        )
        assert sources is keepalive, (
            "sources and keepalive should be the same held handles"
        )

    def test_dst_crs_materialises_all_as_datasets(self, shared_crs_pair):
        """An explicit ``dst_crs`` materialises every source as a dataset.

        Test scenario:
            With ``dst_crs`` set, BuildVRT cannot mix paths and datasets, so all
            sources are returned as gdal.Dataset objects and held in keepalive.
        """
        pa, pb = shared_crs_pair
        sources, keepalive = _prepare_sources([pa, pb], 3857)
        assert all(isinstance(s, gdal.Dataset) for s in sources), (
            f"All sources should be gdal.Dataset, got {[type(s) for s in sources]}"
        )
        assert len(keepalive) == len(sources), (
            f"Keepalive should hold every dataset, got {len(keepalive)} vs {len(sources)}"
        )

    def test_disagree_no_dst_crs_materialises_all(self, disagree_pair):
        """Disagreeing CRSs with no ``dst_crs`` still materialise all as datasets.

        Test scenario:
            The matching first source is opened and the mismatched one warped, so
            the returned list is homogeneous gdal.Dataset objects.
        """
        pa, pb = disagree_pair
        sources, keepalive = _prepare_sources([pa, pb], None)
        assert all(isinstance(s, gdal.Dataset) for s in sources), (
            f"Disagree path should yield datasets, got {[type(s) for s in sources]}"
        )
        assert len(keepalive) == 2, (
            f"Both datasets should be held, got {len(keepalive)}"
        )

    def test_crs_less_source_raises(self, shared_crs_pair, tmp_path):
        """A source with no CRS raises a clear ValueError.

        Test scenario:
            A bare GeoTIFF written without a projection is rejected (rather than
            silently mis-aligning the mosaic) when merged with a CRS-bearing one.
        """
        pa, _ = shared_crs_pair
        nocrs = str(tmp_path / "nocrs.tif")
        ds = gdal.GetDriverByName("GTiff").Create(nocrs, 4, 4, 1, gdal.GDT_Float32)
        ds.GetRasterBand(1).WriteArray(np.zeros((4, 4), dtype="float32"))
        ds.FlushCache()
        ds = None
        with pytest.raises(ValueError, match="has no CRS"):
            _prepare_sources([pa, nocrs], None)


class TestAsSrs:
    """Tests for the ``_as_srs`` CRS-parsing helper."""

    def test_epsg_int(self):
        """An EPSG int builds a spatial reference with that authority code.

        Test scenario:
            ``_as_srs(4326)`` returns an SRS whose authority code is 4326.
        """
        srs = _as_srs(4326)
        assert srs.GetAuthorityCode(None) == "4326", (
            f"Expected authority code 4326, got {srs.GetAuthorityCode(None)}"
        )

    def test_crs_string(self):
        """A ``"EPSG:nnnn"`` string parses to the matching spatial reference.

        Test scenario:
            ``_as_srs("EPSG:3857")`` returns an SRS with authority code 3857.
        """
        srs = _as_srs("EPSG:3857")
        assert srs.GetAuthorityCode(None) == "3857", (
            f"Expected authority code 3857, got {srs.GetAuthorityCode(None)}"
        )

    def test_invalid_string_raises(self):
        """An unparseable CRS string raises ValueError.

        Test scenario:
            ``_as_srs("not-a-crs")`` cannot be parsed and raises ValueError.
        """
        with pytest.raises(ValueError, match="Could not parse dst_crs"):
            _as_srs("not-a-crs")

    def test_invalid_epsg_int_raises(self):
        """An invalid EPSG code raises ValueError.

        Test scenario:
            ``_as_srs(999999)`` is not a real EPSG code and raises ValueError.
        """
        with pytest.raises(ValueError, match="Could not parse dst_crs"):
            _as_srs(999999)


@pytest.fixture
def same_grid_bands(tmp_path):
    """Two single-band 4x4 EPSG:4326 rasters sharing one grid (for stacking).

    Returns:
        tuple[str, str]: (band_a value 1, band_b value 2) on identical grids.
    """
    a = np.full((4, 4), 1.0, dtype="float32")
    b = np.full((4, 4), 2.0, dtype="float32")
    pa = write_raster(tmp_path / "band_a.tif", a, (0, 4))
    pb = write_raster(tmp_path / "band_b.tif", b, (0, 4))
    return pa, pb


class TestCloudConfigHelper:
    """Tests for the ``_cloud_config`` signer-to-context helper (PY-N)."""

    def test_none_returns_nullcontext(self):
        """A ``None`` signer yields a no-op nullcontext.

        Test scenario:
            ``_cloud_config(None)`` installs no GDAL config, so callers see the
            previous behaviour unchanged.
        """
        ctx = _cloud_config(None)
        assert isinstance(ctx, nullcontext), f"Expected nullcontext, got {type(ctx)}"

    def test_signer_returns_seeded_cloudconfig(self):
        """A signer yields a CloudConfig carrying its ``gdal_env()`` mapping.

        Test scenario:
            ``_cloud_config(signer)`` returns a CloudConfig whose GDAL config
            equals the signer's advertised environment.
        """
        signer = _FakeSigner({"AWS_REGION": "us-west-2"})
        ctx = _cloud_config(signer)
        assert isinstance(ctx, CloudConfig), f"Expected CloudConfig, got {type(ctx)}"
        assert ctx.as_gdal_config() == {"AWS_REGION": "us-west-2"}, (
            f"CloudConfig should carry the signer env, got {ctx.as_gdal_config()}"
        )


class TestMergeRastersSigner:
    """Tests for the ``signer=`` cloud-config kwarg of ``merge_rasters`` (PY-N)."""

    def test_signer_none_unchanged(self, shared_crs_pair, tmp_path):
        """``signer=None`` leaves the merge result unchanged.

        Test scenario:
            Omitting ``signer`` produces the same last-wins overlap (20) as the
            signer-free baseline.
        """
        pa, pb = shared_crs_pair
        out = tmp_path / "no_signer.tif"
        merge_rasters([pa, pb], out, no_data_value=-9999.0, signer=None)
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 2] == pytest.approx(20.0), (
            f"signer=None overlap should be 20, got {arr[0, 2]}"
        )

    def test_signer_produces_correct_output(self, shared_crs_pair, tmp_path):
        """A signer does not change the merge result for local inputs.

        Test scenario:
            Passing a signer (harmless local-read config) still yields the
            last-wins overlap of 20 — the config only affects cloud access.
        """
        pa, pb = shared_crs_pair
        out = tmp_path / "signed.tif"
        merge_rasters(
            [pa, pb],
            out,
            no_data_value=-9999.0,
            signer=_FakeSigner({"GDAL_HTTP_TIMEOUT": "30"}),
        )
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr[0, 2] == pytest.approx(20.0), (
            f"Signed merge overlap should be 20, got {arr[0, 2]}"
        )

    def test_signer_config_active_during_merge(
        self, shared_crs_pair, tmp_path, monkeypatch
    ):
        """The signer's GDAL config is live while the mosaic is composited.

        Test scenario:
            A spy on gdal.BuildVRT reads the signer's sentinel config option at
            call time; it must see the value, proving CloudConfig was entered.
        """
        seen = {}
        real_build_vrt = merge_mod.gdal.BuildVRT

        def spy(*args, **kwargs):
            seen["value"] = gdal.GetConfigOption("PYRAMIDS_TEST_KEY")
            return real_build_vrt(*args, **kwargs)

        monkeypatch.setattr(merge_mod.gdal, "BuildVRT", spy)
        pa, pb = shared_crs_pair
        merge_rasters(
            [pa, pb],
            tmp_path / "active.tif",
            no_data_value=-9999.0,
            signer=_FakeSigner({"PYRAMIDS_TEST_KEY": "on"}),
        )
        assert seen["value"] == "on", (
            f"Signer config should be active during BuildVRT, got {seen.get('value')!r}"
        )

    def test_no_signer_config_absent_during_merge(
        self, shared_crs_pair, tmp_path, monkeypatch
    ):
        """Without a signer no extra config is installed for the merge.

        Test scenario:
            With ``signer=None`` the sentinel config option is unset (None) when
            gdal.BuildVRT runs — the nullcontext path installs nothing.
        """
        seen = {}
        real_build_vrt = merge_mod.gdal.BuildVRT

        def spy(*args, **kwargs):
            seen["value"] = gdal.GetConfigOption("PYRAMIDS_TEST_KEY")
            return real_build_vrt(*args, **kwargs)

        monkeypatch.setattr(merge_mod.gdal, "BuildVRT", spy)
        pa, pb = shared_crs_pair
        merge_rasters([pa, pb], tmp_path / "plain.tif", no_data_value=-9999.0)
        assert seen["value"] is None, (
            f"No signer should leave the sentinel unset, got {seen.get('value')!r}"
        )

    @pytest.mark.parametrize("method", ["last", "first", "min", "max", "sum"])
    def test_signer_with_each_method(self, shared_crs_pair, tmp_path, method):
        """Signer composes with every overlap-resolution method.

        Args:
            method: The merge method combined with the signer.

        Test scenario:
            Passing a signer with each method still yields a readable mosaic of
            the union shape (4, 6).
        """
        pa, pb = shared_crs_pair
        out = tmp_path / f"signer_{method}.tif"
        merge_rasters(
            [pa, pb], out, no_data_value=-9999.0, method=method, signer=_FakeSigner({})
        )
        arr = Dataset.read_file(str(out)).io.read_array()
        assert arr.shape == (
            4,
            6,
        ), f"{method}: expected union shape (4, 6), got {arr.shape}"

    def test_signer_with_dst_crs(self, shared_crs_pair, tmp_path):
        """Signer composes with ``dst_crs`` reprojection.

        Test scenario:
            ``signer`` plus ``dst_crs=3857`` reprojects and stamps EPSG:3857
            while the signer config is applied.
        """
        pa, pb = shared_crs_pair
        out = tmp_path / "signer_crs.tif"
        merge_rasters(
            [pa, pb], out, no_data_value=-9999.0, dst_crs=3857, signer=_FakeSigner({})
        )
        result = Dataset.read_file(str(out))
        assert result.epsg == 3857, f"Expected EPSG 3857, got {result.epsg}"

    def test_signer_sign_href_applied_to_each_source(self, shared_crs_pair, tmp_path):
        """H2: ``signer.sign_href`` is called once per source before compositing.

        Test scenario:
            An identity-rewrite signer records each href it signs; after the
            merge its ``seen`` list must equal the two source paths, proving the
            ``sign_href`` hook fires for every source (not only ``gdal_env``).
        """
        pa, pb = shared_crs_pair
        signer = _FakeSigner({})
        merge_rasters(
            [pa, pb], tmp_path / "signed_each.tif", no_data_value=-9999.0, signer=signer
        )
        assert signer.seen == [
            pa,
            pb,
        ], f"sign_href should see each source once, got {signer.seen}"

    def test_signed_href_reaches_mosaic(self, shared_crs_pair, tmp_path, monkeypatch):
        """H2: the *signed* href (not the raw path) is what reaches the mosaic.

        Test scenario:
            A signer that appends ``?sig=tok`` is used; ``_prepare_sources`` is
            stubbed to capture the paths it receives and abort. The captured
            paths must carry the suffix, proving signing happens before the
            GDAL mosaic step — the exact gap H2 fixes (a SAS signer whose
            credential rides the URL would otherwise be dropped).
        """
        captured: dict[str, list[str]] = {}

        class _Stop(Exception):
            pass

        def fake_prepare(src_paths, *args):
            captured["paths"] = list(src_paths)
            raise _Stop()

        monkeypatch.setattr("pyramids.dataset.merge._prepare_sources", fake_prepare)
        pa, pb = shared_crs_pair
        signer = _FakeSigner({}, suffix="?sig=tok")
        with pytest.raises(_Stop):
            merge_rasters(
                [pa, pb], tmp_path / "x.tif", no_data_value=-9999.0, signer=signer
            )
        assert captured["paths"] == [
            f"{pa}?sig=tok",
            f"{pb}?sig=tok",
        ], f"signed hrefs should reach the mosaic step, got {captured['paths']}"

    def test_url_only_signer_empty_gdal_env(self, shared_crs_pair, tmp_path):
        """H2: a URL-signing signer with an empty ``gdal_env()`` still authenticates.

        Test scenario:
            A signer whose ``gdal_env()`` is ``{}`` (credential rides the href)
            must still have its ``sign_href`` applied to every source — this is
            the case that silently read unauthenticated before H2.
        """
        pa, pb = shared_crs_pair
        signer = _FakeSigner({})
        assert signer.gdal_env() == {}, "precondition: URL-only signer has no env"
        merge_rasters(
            [pa, pb], tmp_path / "url_only.tif", no_data_value=-9999.0, signer=signer
        )
        assert signer.seen == [
            pa,
            pb,
        ], f"URL-only signer's sign_href must still fire per source, got {signer.seen}"


class TestStackBandsSigner:
    """Tests for the ``signer=`` cloud-config kwarg of ``stack_bands`` (PY-N)."""

    def test_signer_none_band_count(self, same_grid_bands):
        """``signer=None`` stacks the inputs into one band per file.

        Test scenario:
            Two single-band rasters stack into a 2-band dataset with no signer.
        """
        pa, pb = same_grid_bands
        result = stack_bands([pa, pb], signer=None)
        assert result.band_count == 2, f"Expected 2 bands, got {result.band_count}"

    def test_signer_band_count(self, same_grid_bands):
        """A signer does not change the stacked band count.

        Test scenario:
            Passing a signer still yields one band per input file.
        """
        pa, pb = same_grid_bands
        result = stack_bands([pa, pb], signer=_FakeSigner({"GDAL_HTTP_TIMEOUT": "30"}))
        assert result.band_count == 2, f"Expected 2 bands, got {result.band_count}"

    def test_signer_config_active_during_stack(self, same_grid_bands, monkeypatch):
        """The signer's GDAL config is live while the bands are stacked.

        Test scenario:
            A spy on Dataset.from_band_files reads the sentinel config option at
            call time and must see it, proving CloudConfig was entered.
        """
        seen = {}
        real_from_band_files = merge_mod.Dataset.from_band_files

        def spy(*args, **kwargs):
            seen["value"] = gdal.GetConfigOption("PYRAMIDS_TEST_KEY")
            return real_from_band_files(*args, **kwargs)

        monkeypatch.setattr(merge_mod.Dataset, "from_band_files", spy)
        pa, pb = same_grid_bands
        stack_bands([pa, pb], signer=_FakeSigner({"PYRAMIDS_TEST_KEY": "on"}))
        assert seen["value"] == "on", (
            f"Signer config should be active during stacking, got {seen.get('value')!r}"
        )

    def test_signer_sign_href_applied_to_each_file(self, same_grid_bands):
        """H2: ``signer.sign_href`` fires once per input file before stacking.

        Test scenario:
            An identity-rewrite signer records each href; after the stack its
            ``seen`` list must equal the two input paths, proving ``stack_bands``
            applies the ``sign_href`` hook too (not only ``gdal_env``).
        """
        pa, pb = same_grid_bands
        signer = _FakeSigner({})
        result = stack_bands([pa, pb], signer=signer)
        assert result.band_count == 2, f"Expected 2 bands, got {result.band_count}"
        assert signer.seen == [
            pa,
            pb,
        ], f"sign_href should see each input once, got {signer.seen}"


@pytest.fixture
def uint16_mixed_res_bands(tmp_path):
    """A 10 m and a 20 m uint16 band on the same origin/CRS (nodata 0).

    Mirrors the Sentinel-2 case from issue #362: same unsigned dtype, mismatched
    resolution, so stacking requires align=True.

    Returns:
        tuple[str, str]: (path_10m, path_20m).
    """
    a = Dataset.from_array(
        np.arange(16, dtype="uint16").reshape(4, 4),
        no_data_value=0,
        geo_ref=GeoReference(top_left_corner=(0.0, 40.0), cell_size=10.0, epsg=32630),
    )
    b = Dataset.from_array(
        (np.arange(4, dtype="uint16") + 1).reshape(2, 2),
        no_data_value=0,
        geo_ref=GeoReference(top_left_corner=(0.0, 40.0), cell_size=20.0, epsg=32630),
    )
    pa, pb = str(tmp_path / "b10.tif"), str(tmp_path / "b20.tif")
    a.io.to_file(pa)
    b.io.to_file(pb)
    return pa, pb


class TestStackBandsUint16Align:
    """#362: align=True must not overflow on unsigned-dtype bands."""

    def test_stack_bands_uint16_align(self, uint16_mixed_res_bands):
        """stack_bands(align=True) stacks mixed-resolution uint16 bands.

        Test scenario:
            A 10 m + 20 m uint16 pair (nodata 0) stacks into one 2-band uint16
            dataset without the OverflowError from the -9999 template default.
        """
        pa, pb = uint16_mixed_res_bands
        result = stack_bands([pa, pb], align=True, no_data_value=0)
        assert result.band_count == 2, f"expected 2 bands, got {result.band_count}"
        assert result.dtype[0] == "uint16", f"expected uint16, got {result.dtype}"
        assert result.no_data_value[0] == 0, (
            f"nodata should be 0, got {result.no_data_value[0]}"
        )

    def test_from_band_files_uint16_align(self, uint16_mixed_res_bands):
        """from_band_files(align=True) (the underlying API) also succeeds.

        Test scenario:
            The same uint16 mixed-resolution stack via Dataset.from_band_files.
        """
        pa, pb = uint16_mixed_res_bands
        result = Dataset.from_band_files([pa, pb], align=True, no_data_value=0)
        assert result.band_count == 2, f"expected 2 bands, got {result.band_count}"
        assert result.dtype[0] == "uint16", f"expected uint16, got {result.dtype}"

    def test_uint16_align_grid_matches_first(self, uint16_mixed_res_bands):
        """The stacked grid matches the first (10 m) band, not the coarse one.

        Test scenario:
            align resamples the 20 m band onto the 4x4 10 m grid.
        """
        pa, pb = uint16_mixed_res_bands
        result = Dataset.from_band_files([pa, pb], align=True, no_data_value=0)
        assert (result.rows, result.columns) == (
            4,
            4,
        ), f"grid: {(result.rows, result.columns)}"

    def test_uint16_align_inherited_nodata(self, uint16_mixed_res_bands):
        """align=True works when nodata is inherited (not passed) from uint16 sources.

        Test scenario:
            Omitting no_data_value inherits 0 from the sources; the template must
            still not default to -9999 and overflow.
        """
        pa, pb = uint16_mixed_res_bands
        result = Dataset.from_band_files([pa, pb], align=True)
        assert result.band_count == 2, f"expected 2 bands, got {result.band_count}"
        assert result.no_data_value[0] == 0, (
            f"inherited nodata should be 0, got {result.no_data_value[0]}"
        )


class TestMergeNoneGuards:
    """gdal.Translate / gdal.Warp returning None raises a clear RuntimeError (ARC-22)."""

    def test_translate_none_raises(self, overlapping_pair, tmp_path, monkeypatch):
        """A None from the mosaic gdal.Translate raises RuntimeError, not AttributeError."""
        pa, pb = overlapping_pair
        monkeypatch.setattr(gdal, "Translate", lambda *a, **k: None)
        out = str(tmp_path / "o.tif")
        with pytest.raises(RuntimeError, match="writing the mosaic produced no output"):
            merge_rasters([pa, pb], out, no_data_value=-1.0, method="last")

    def test_reduce_warp_none_raises(self, overlapping_pair, tmp_path, monkeypatch):
        """A None from the per-source gdal.Warp raises RuntimeError in _merge_reduce."""
        pa, pb = overlapping_pair
        monkeypatch.setattr(gdal, "Warp", lambda *a, **k: None)
        out = str(tmp_path / "o.tif")
        no_data = _NoData(-1.0, -1.0, np.dtype("float64"), None)
        with pytest.raises(RuntimeError) as excinfo:
            _merge_reduce([pa, pb], out, "min", no_data)
        message = str(excinfo.value)
        assert "warping onto the union grid returned no raster" in message, (
            f"the guard did not say which GDAL step produced nothing: {message}"
        )
        assert Path(pa).name in message, f"the failing source is not named: {message}"

    def test_reduce_path_names_the_failing_source(
        self, overlapping_pair, tmp_path, monkeypatch
    ):
        """The reduce methods name the source, like the z-order methods do.

        Test scenario:
            ``merge_rasters`` hands ``_merge_reduce`` open ``gdal.Dataset``
            handles, whose repr is a SWIG proxy address. Before the labels were
            threaded through, a failure on ``method="min"`` reported that proxy
            instead of the file -- #1107's own complaint surviving on half the
            public ``method`` surface. The message must name the file and carry
            its ``1/2`` position, and must not leak a proxy repr.
        """

        def _raise(*_args, **_kwargs):
            raise RuntimeError("Too many points failed to transform")

        pa, pb = overlapping_pair
        monkeypatch.setattr(merge_mod.gdal, "Warp", _raise)
        with pytest.raises(RuntimeError) as excinfo:
            merge_rasters([pa, pb], tmp_path / "o.tif", method="min")
        message = str(excinfo.value)
        assert Path(pa).name in message, f"the failing source is not named: {message}"
        assert "1/2" in message, f"the source position is missing: {message}"
        assert "Swig Object" not in message, f"a SWIG proxy leaked: {message}"


class TestMergeRastersBbox:
    """Tests for the ``bbox=`` / ``bbox_crs=`` window on ``merge_rasters`` (issue #1064).

    The fixture pair spans a 6x4 union grid on EPSG:4326 at 1.0-degree cells with
    its top-left at ``(0, 4)``, so a native window is easy to state in pixels: the
    bbox ``(1, 1, 4, 3)`` selects columns 1..4 and rows 1..3, i.e. 3x2.
    """

    WINDOW = (1.0, 1.0, 4.0, 3.0)

    @staticmethod
    def _grid(path):
        """Return ``(x_size, y_size, geotransform)`` of a written raster."""
        ds = gdal.Open(str(path))
        return ds.RasterXSize, ds.RasterYSize, ds.GetGeoTransform()

    @pytest.mark.parametrize("method", ["last", "first", "min", "max", "sum"])
    def test_bbox_restricts_the_output_grid(self, overlapping_pair, tmp_path, method):
        """Every method writes only the windowed sub-grid.

        Args:
            overlapping_pair: Two 4x4 rasters on a shared 6x4 union grid.
            tmp_path: pytest temp directory.
            method: The overlap-resolution rule under test.

        Test scenario:
            Both code paths are covered - z-order via ``projWin`` and the reduction
            path via the clipped union grid - and both must yield the 3x2 window
            rather than the full 6x4 mosaic.
        """
        out = tmp_path / f"win_{method}.tif"
        merge_rasters(list(overlapping_pair), out, method=method, bbox=self.WINDOW)
        x_size, y_size, _ = self._grid(out)
        assert (x_size, y_size) == (3, 2), (
            f"{method}: expected the 3x2 window, got {x_size}x{y_size}"
        )

    @pytest.mark.parametrize("method", ["last", "min"])
    def test_bbox_output_matches_the_same_slice_of_the_full_merge(
        self, overlapping_pair, tmp_path, method
    ):
        """The window holds the same pixels the full merge puts there.

        Args:
            overlapping_pair: Two 4x4 rasters on a shared 6x4 union grid.
            tmp_path: pytest temp directory.
            method: One z-order and one reduction method.

        Test scenario:
            Restricting the read must not shift or resample anything - a shape-only
            assertion would pass even if the window were taken from the wrong place.
        """
        full = tmp_path / f"full_{method}.tif"
        windowed = tmp_path / f"win_{method}.tif"
        merge_rasters(list(overlapping_pair), full, method=method)
        merge_rasters(list(overlapping_pair), windowed, method=method, bbox=self.WINDOW)

        full_arr = gdal.Open(str(full)).ReadAsArray()
        win_arr = gdal.Open(str(windowed)).ReadAsArray()
        assert np.allclose(win_arr, full_arr[1:3, 1:4], equal_nan=True), (
            f"{method}: window {win_arr.tolist()} != full slice "
            f"{full_arr[1:3, 1:4].tolist()}"
        )

    @pytest.mark.parametrize("method", ["last", "max"])
    def test_windowed_grid_stays_aligned_to_the_full_grid(
        self, overlapping_pair, tmp_path, method
    ):
        """The window's origin lands on a full-merge pixel edge, at the same scale.

        Args:
            overlapping_pair: Two 4x4 rasters on a shared 6x4 union grid.
            tmp_path: pytest temp directory.
            method: One z-order and one reduction method.

        Test scenario:
            A window that shifted the origin off-grid or changed the cell size would
            silently resample; the snap is what keeps a windowed merge a strict
            sub-grid of the unwindowed one.
        """
        full = tmp_path / f"a_{method}.tif"
        windowed = tmp_path / f"b_{method}.tif"
        merge_rasters(list(overlapping_pair), full, method=method)
        merge_rasters(list(overlapping_pair), windowed, method=method, bbox=self.WINDOW)

        _, _, full_gt = self._grid(full)
        _, _, win_gt = self._grid(windowed)
        assert win_gt[1] == full_gt[1], f"{method}: x cell size changed"
        assert win_gt[5] == full_gt[5], f"{method}: y cell size changed"
        col = (win_gt[0] - full_gt[0]) / full_gt[1]
        row = (win_gt[3] - full_gt[3]) / full_gt[5]
        assert col == pytest.approx(round(col)), f"{method}: x origin off-grid ({col})"
        assert row == pytest.approx(round(row)), f"{method}: y origin off-grid ({row})"

    @pytest.mark.parametrize("method", ["last", "max"])
    def test_bbox_in_another_crs_selects_the_same_area(
        self, overlapping_pair, tmp_path, method
    ):
        """``bbox_crs=`` lets the bbox stay in the caller's own CRS.

        Args:
            overlapping_pair: Two 4x4 rasters on a shared EPSG:4326 union grid.
            tmp_path: pytest temp directory.
            method: One z-order and one reduction method.

        Test scenario:
            The same window is given in EPSG:3857 and must select the same area. A
            reprojected rectangle is a curved quadrilateral, so its envelope can be
            a pixel wider than the native one - the assertion allows that but not a
            full-extent result.
        """
        xs, ys = reproject_coordinates(
            [self.WINDOW[0], self.WINDOW[2]],
            [self.WINDOW[1], self.WINDOW[3]],
            from_crs=4326,
            to_crs=3857,
            precision=None,
        )
        bbox_3857 = (xs[0], ys[0], xs[1], ys[1])
        out = tmp_path / f"m_{method}.tif"
        merge_rasters(
            list(overlapping_pair), out, method=method, bbox=bbox_3857, bbox_crs=3857
        )
        x_size, y_size, _ = self._grid(out)
        assert 3 <= x_size <= 4, f"{method}: expected ~3 cols, got {x_size}"
        assert 2 <= y_size <= 3, f"{method}: expected ~2 rows, got {y_size}"

    @pytest.mark.parametrize("method", ["last", "first", "min", "max", "sum"])
    def test_disjoint_bbox_raises_for_every_method(
        self, overlapping_pair, tmp_path, method
    ):
        """A window that misses the mosaic fails loudly on every path.

        Args:
            overlapping_pair: Two 4x4 rasters on a shared 6x4 union grid.
            tmp_path: pytest temp directory.
            method: The overlap-resolution rule under test.

        Test scenario:
            GDAL does not treat a disjoint ``projWin`` as an error - it writes a 1x1
            no-data raster at the window's origin, which reads back as a successful
            merge of nothing. Both paths must reject it instead.
        """
        with pytest.raises(ValueError, match="does not overlap"):
            merge_rasters(
                list(overlapping_pair),
                tmp_path / f"x_{method}.tif",
                method=method,
                bbox=(100.0, 100.0, 101.0, 101.0),
            )

    @pytest.mark.parametrize("method", ["last", "sum"])
    def test_no_bbox_is_unchanged(self, overlapping_pair, tmp_path, method):
        """Omitting ``bbox`` merges the full extent, as before.

        Args:
            overlapping_pair: Two 4x4 rasters on a shared 6x4 union grid.
            tmp_path: pytest temp directory.
            method: One z-order and one reduction method.

        Test scenario:
            The window is opt-in; the default path must not change.
        """
        out = tmp_path / f"f_{method}.tif"
        merge_rasters(list(overlapping_pair), out, method=method)
        x_size, y_size, _ = self._grid(out)
        assert (x_size, y_size) == (6, 4), (
            f"{method}: default merge should stay 6x4, got {x_size}x{y_size}"
        )


class TestRestrictGrid:
    """Unit tests for the grid-clipping helper behind the reduction path."""

    GEOTRANSFORM = (0.0, 1.0, 0.0, 4.0, 0.0, -1.0)

    def test_snaps_outward_onto_the_grid(self):
        """A window inside a pixel grows to cover whole pixels.

        Test scenario:
            Rounding inward would silently drop a partially-covered edge pixel the
            caller asked for, so the clip floors the near edges and ceils the far
            ones.
        """
        gt, x_size, y_size = merge_mod._restrict_grid(
            self.GEOTRANSFORM, 6, 4, "", (1.4, 1.4, 3.6, 2.6), None
        )
        assert (x_size, y_size) == (3, 2), f"expected 3x2, got {x_size}x{y_size}"
        assert gt[0] == 1.0, f"x origin not snapped: {gt[0]}"
        assert gt[3] == 3.0, f"y origin not snapped: {gt[3]}"

    def test_clamps_to_the_grid_extent(self):
        """A window larger than the mosaic clips to the mosaic.

        Test scenario:
            Asking for more than exists must not produce a grid larger than the
            union, which would read outside every source.
        """
        _, x_size, y_size = merge_mod._restrict_grid(
            self.GEOTRANSFORM, 6, 4, "", (-50.0, -50.0, 50.0, 50.0), None
        )
        assert (x_size, y_size) == (6, 4), f"expected 6x4, got {x_size}x{y_size}"

    def test_disjoint_window_raises(self):
        """A non-overlapping window raises rather than returning an empty grid.

        Test scenario:
            A zero-sized grid would be written as a valid-looking empty raster.
        """
        with pytest.raises(ValueError, match="does not overlap"):
            merge_mod._restrict_grid(
                self.GEOTRANSFORM, 6, 4, "", (100.0, 100.0, 101.0, 101.0), None
            )


class TestBboxInProjection:
    """Unit tests for the bbox reprojection helper."""

    def test_passthrough_when_no_bbox_crs_given(self):
        """With ``bbox_crs=None`` the bbox is already in the target CRS.

        Test scenario:
            No reprojection should occur, and no CRS is needed to decide that.
        """
        result = merge_mod._bbox_in_projection((1.0, 2.0, 3.0, 4.0), None, "")
        assert result == (1.0, 2.0, 3.0, 4.0), f"passthrough changed the bbox: {result}"

    def test_unprojectable_bbox_raises(self):
        """A bbox outside the target CRS's domain raises instead of yielding inf.

        Test scenario:
            An orthographic projection can only represent the hemisphere it faces;
            the antipodal side reprojects to non-finite coordinates. Left unchecked
            those would flow into the grid arithmetic and produce a nonsense window
            rather than an error.
        """
        ortho = "+proj=ortho +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +no_defs"
        with pytest.raises(ValueError, match="does not project"):
            merge_mod._bbox_in_projection((175.0, -5.0, 179.0, 5.0), 4326, ortho)


class TestBboxValidation:
    """`bbox` is validated once, up front, for both merge paths."""

    @pytest.mark.parametrize(
        ("bad", "exc", "why"),
        [
            ("1234", TypeError, "a 4-character string is not four coordinates"),
            (b"1234", TypeError, "bytes are not four coordinates"),
            (12.0, TypeError, "a scalar is not a sequence"),
            ((1.0, 2.0, 3.0), ValueError, "three values is not a bbox"),
            ((1.0, 2.0, 3.0, 4.0, 5.0), ValueError, "five values is not a bbox"),
            ((1.0, "south", 3.0, 4.0), TypeError, "a non-numeric element"),
            ((1.0, None, 3.0, 4.0), TypeError, "None is not a coordinate"),
            ((1.0, float("nan"), 3.0, 4.0), ValueError, "NaN is not a coordinate"),
            ((1.0, 2.0, float("inf"), 4.0), ValueError, "inf is not a coordinate"),
            ((4.0, 1.0, 1.0, 3.0), ValueError, "west > east is inverted"),
            ((1.0, 3.0, 4.0, 1.0), ValueError, "south > north is inverted"),
            ((1.0, 1.0, 1.0, 3.0), ValueError, "zero width selects nothing"),
            ((1.0, 1.0, 4.0, 1.0), ValueError, "zero height selects nothing"),
        ],
    )
    def test_rejects_malformed_bbox(self, bad, exc, why):
        """A malformed bbox is refused with a typed error rather than opaque fallout.

        Args:
            bad: The malformed bbox.
            exc: The exception type expected.
            why: What makes it malformed.

        Test scenario:
            Unvalidated, `"1234"` unpacked into four coordinates and silently became
            a window, and a NaN surfaced from deep in the grid arithmetic as
            "cannot convert float NaN to integer".
        """
        with pytest.raises(exc):
            merge_mod._validated_bbox(bad)

    @pytest.mark.parametrize(
        "accepted",
        [
            np.array([1.0, 1.0, 4.0, 3.0]),
            [1.0, 1.0, 4.0, 3.0],
            (1, 1, 4, 3),
        ],
        ids=["ndarray", "list", "ints"],
    )
    def test_accepts_any_iterable_of_four_numbers(self, accepted):
        """A bbox need not be a `Sequence` to be accepted.

        Args:
            accepted: A well-formed bbox in a container that should be allowed.

        Test scenario:
            `np.ndarray` does not register as a `collections.abc.Sequence`, so an
            isinstance check on that ABC rejected `GeoDataFrame.total_bounds` — the
            most natural way a caller in this codebase produces a bbox.
        """
        assert merge_mod._validated_bbox(accepted) == (1.0, 1.0, 4.0, 3.0), (
            f"{type(accepted).__name__} should be accepted as a bbox"
        )

    @pytest.mark.parametrize("method", ["last", "max"])
    def test_malformed_bbox_rejected_on_both_paths(
        self, overlapping_pair, tmp_path, method
    ):
        """Both merge paths reject the same malformed bbox the same way.

        Args:
            overlapping_pair: Two 4x4 rasters on a shared 6x4 union grid.
            tmp_path: pytest temp directory.
            method: One z-order and one reduction method.

        Test scenario:
            An inverted bbox used to be rejected on one path and silently normalised
            by GDAL on the other.
        """
        with pytest.raises(ValueError):
            merge_rasters(
                list(overlapping_pair),
                tmp_path / f"bad_{method}.tif",
                method=method,
                bbox=(4.0, 1.0, 1.0, 3.0),
            )


class TestBboxPathAgreement:
    """The z-order and reduction paths must select the identical window."""

    @staticmethod
    def _grid(path):
        """Return ``(x_size, y_size, origin_x, origin_y)`` of a written raster."""
        ds = gdal.Open(str(path))
        gt = ds.GetGeoTransform()
        return ds.RasterXSize, ds.RasterYSize, round(gt[0], 6), round(gt[3], 6)

    @pytest.mark.parametrize(
        ("label", "kwargs"),
        [
            ("native", {"bbox": (1.0, 1.0, 4.0, 3.0)}),
            ("reprojected", {"bbox": (1.0, 1.0, 4.0, 3.0), "bbox_crs": 4326}),
            (
                "dst_crs_reprojected",
                {"dst_crs": 3857, "bbox": (1.0, 1.0, 4.0, 3.0), "bbox_crs": 4326},
            ),
        ],
    )
    def test_paths_return_the_same_grid(
        self, overlapping_pair, tmp_path, label, kwargs
    ):
        """`last` and `max` produce the same output grid for the same window.

        Args:
            overlapping_pair: Two 4x4 rasters on a shared 6x4 union grid.
            tmp_path: pytest temp directory.
            label: Names the window form under test.
            kwargs: The window arguments passed to both methods.

        Test scenario:
            The two paths once reprojected the window independently and rounded to
            opposite sides of a pixel edge, returning different rasters for identical
            arguments (3x3 at x=111364.8 against 4x3 at x=0.0 under `dst_crs=3857`).
            This is the regression guard for that.
        """
        z_order = tmp_path / f"z_{label}.tif"
        reduce_ = tmp_path / f"r_{label}.tif"
        merge_rasters(list(overlapping_pair), z_order, method="last", **kwargs)
        merge_rasters(list(overlapping_pair), reduce_, method="max", **kwargs)
        assert self._grid(z_order) == self._grid(reduce_), (
            f"{label}: z-order {self._grid(z_order)} != reduce {self._grid(reduce_)}"
        )
        # Matching geometry is not enough: two paths can agree on the grid and still
        # disagree on which source won a pixel. Comparing content is meaningful for
        # this fixture because the later raster also holds the larger value (B=20
        # over A=10), so `last` and `max` must resolve the overlap identically.
        z_values = gdal.Open(str(z_order)).ReadAsArray()
        r_values = gdal.Open(str(reduce_)).ReadAsArray()
        assert np.array_equal(z_values, r_values, equal_nan=True), (
            f"{label}: the two paths agree on the grid but not on its content\n"
            f"z-order:\n{z_values}\nreduce:\n{r_values}"
        )


class TestBboxReprojectionCurvature:
    """The reprojected window must cover the whole requested area, not a chord."""

    def test_envelope_covers_a_curved_edge(self):
        """The envelope of a strongly curved reprojection is not the corner envelope.

        Test scenario:
            EPSG:3035 (Lambert azimuthal) into lon/lat bows each edge outward, so the
            extreme latitude lies in an edge's interior. A four-corner envelope fell
            0.035 deg (~4 km) short of the true north edge. Densely sampling the edges
            gives the bound the implementation must at least reach.
        """
        bbox = (3000000.0, 3000000.0, 4500000.0, 4000000.0)
        computed = merge_mod._bbox_in_projection(bbox, 3035, "EPSG:4326")

        samples_x, samples_y = [], []
        for step in np.linspace(0.0, 1.0, 200):
            samples_x += [bbox[0] + step * (bbox[2] - bbox[0])] * 2 + [bbox[0], bbox[2]]
            samples_y += [bbox[1], bbox[3]] + [bbox[1] + step * (bbox[3] - bbox[1])] * 2
        lons, lats = reproject_coordinates(
            samples_x, samples_y, from_crs=3035, to_crs=4326, precision=None
        )
        corner_north = max(
            reproject_coordinates(
                [bbox[0], bbox[2], bbox[0], bbox[2]],
                [bbox[1], bbox[3], bbox[3], bbox[1]],
                from_crs=3035,
                to_crs=4326,
                precision=None,
            )[1]
        )
        assert max(lats) - corner_north > 0.01, (
            "precondition: this CRS pair must actually curve, otherwise the test "
            "cannot distinguish a corner envelope from a densified one"
        )
        assert computed[3] > corner_north, (
            f"north edge {computed[3]} is only the corner bound {corner_north}; the "
            "envelope is not densified"
        )
        assert computed[3] == pytest.approx(max(lats), abs=0.005), (
            f"north edge {computed[3]} does not reach the densified bound {max(lats)}"
        )


class TestBboxGridGeometry:
    """`_restrict_grid` on grids that are not the north-up, axis-aligned default."""

    def test_south_up_grid_is_not_rejected(self):
        """A positive pixel height still resolves a window — a helper invariant only.

        Test scenario:
            Ordering the row offsets by value, rather than assuming north-up, is what
            stops a south-up grid raising a spurious "does not overlap".

            This pins `_restrict_grid` on its own terms. A merge does not get here with
            such a grid: a south-up source is turned north-up first, so the union grid is
            north-up too. The ordering keeps the helper correct in isolation.
        """
        gt, x_size, y_size = merge_mod._restrict_grid(
            (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), 6, 4, "", (1.0, 1.0, 4.0, 3.0), None
        )
        assert (x_size, y_size) == (3, 2), f"expected 3x2, got {x_size}x{y_size}"
        assert gt[3] == 1.0, f"south-up origin should be the low edge, got {gt[3]}"

    @pytest.mark.parametrize(
        "geotransform",
        [
            (0.0, 1.0, 0.5, 4.0, 0.0, -1.0),
            (0.0, 1.0, 0.0, 4.0, 0.2, -1.0),
        ],
        ids=["row_skew", "col_skew"],
    )
    def test_a_sheared_grid_is_clipped_to_the_cells_that_cover_the_box(
        self, geotransform
    ):
        """The clip keeps the shear, starts on a cell corner and holds the box's corners.

        Args:
            geotransform: A grid carrying a non-zero skew term.
        """
        clipped, width, height = merge_mod._restrict_grid(
            geotransform, 6, 4, "", (2.5, 1.5, 4.0, 2.5), None
        )
        grid = GeoTransform(*clipped)
        assert (grid.row_rotation, grid.column_rotation) == (
            geotransform[2],
            geotransform[4],
        )
        start = np.ravel(GeoTransform(*geotransform).invert(clipped[0], clipped[3]))
        np.testing.assert_allclose(start, np.round(start), atol=1e-9)
        cols, rows = grid.invert([2.5, 4.0, 2.5, 4.0], [1.5, 1.5, 2.5, 2.5])
        assert 0 <= cols.min() < 1
        assert width - 1 < cols.max() <= width
        assert 0 <= rows.min() < 1
        assert height - 1 < rows.max() <= height

    def test_zero_pixel_size_is_refused(self):
        """A degenerate geotransform is refused rather than dividing by zero.

        Test scenario:
            A zero pixel size would raise ZeroDivisionError from inside the offset
            arithmetic.
        """
        with pytest.raises(ValueError, match="zero pixel size"):
            merge_mod._restrict_grid(
                (0.0, 0.0, 0.0, 4.0, 0.0, -1.0), 6, 4, "", (1.0, 1.0, 4.0, 3.0), None
            )

    def test_degenerately_thin_window_is_diagnosed_as_thin(self):
        """A sub-tolerance window inside the mosaic is not called disjoint.

        Test scenario:
            The tolerance is applied inward at both edges, so a box starting on a
            pixel boundary and spanning less than it snaps to zero width while
            sitting squarely inside the mosaic. Reporting "does not overlap" sent
            the caller to inspect their extents instead of their box width.
        """
        with pytest.raises(ValueError, match="selects no whole pixel"):
            merge_mod._restrict_grid(
                (0.0, 1.0, 0.0, 4.0, 0.0, -1.0),
                6,
                4,
                "",
                (1.0, 1.0, 1.0000001, 3.0),
                None,
            )

    def test_disjoint_window_is_still_diagnosed_as_disjoint(self):
        """A box that genuinely misses the mosaic keeps the overlap message.

        Test scenario:
            The thin-window check runs first, so it must not swallow the disjoint
            case it was split out from.
        """
        with pytest.raises(ValueError, match="does not overlap"):
            merge_mod._restrict_grid(
                (0.0, 1.0, 0.0, 4.0, 0.0, -1.0),
                6,
                4,
                "",
                (100.0, 100.0, 104.0, 103.0),
                None,
            )

    def test_edge_on_a_pixel_boundary_adds_no_extra_pixel(self):
        """A window landing exactly on grid lines yields exactly that many pixels.

        Test scenario:
            Float noise puts an edge a few ulps past a boundary; snapping outward on
            that noise costs a spurious row or column and shifts the origin, which is
            how the two merge paths came to disagree.
        """
        nudged = (1.0 + 1e-12, 1.0 - 1e-12, 4.0 - 1e-12, 3.0 + 1e-12)
        _, x_size, y_size = merge_mod._restrict_grid(
            (0.0, 1.0, 0.0, 4.0, 0.0, -1.0), 6, 4, "", nudged, None
        )
        assert (x_size, y_size) == (3, 2), (
            f"a boundary-aligned window should be 3x2, got {x_size}x{y_size}"
        )


class TestCollectionMergeBbox:
    """`DatasetCollection.merge` forwards the window to `merge_rasters`."""

    @pytest.fixture
    def two_day_collection(self, tmp_path):
        """A file-backed collection of two 4x4 tiles on a shared 6x4 union grid."""
        for index, left in enumerate((0, 2)):
            write_raster(
                tmp_path / f"2024-01-0{index + 1}.tif",
                np.full((4, 4), 10.0 + index, dtype="float32"),
                (left, 4),
            )
        return DatasetCollection.from_files(
            str(tmp_path), glob="*.tif", date_format="%Y-%m-%d"
        )

    def test_merge_without_bbox_is_the_full_union(self, two_day_collection, tmp_path):
        """The default still merges the whole union grid.

        Args:
            two_day_collection: Collection of two overlapping tiles.
            tmp_path: pytest temp directory.

        Test scenario:
            The window is opt-in; adding the parameter must not change the default.
        """
        out = tmp_path / "full.tif"
        two_day_collection.merge(out)
        ds = gdal.Open(str(out))
        assert (ds.RasterXSize, ds.RasterYSize) == (6, 4), (
            f"expected the full 6x4 union, got {ds.RasterXSize}x{ds.RasterYSize}"
        )

    def test_merge_with_bbox_restricts_the_output(self, two_day_collection, tmp_path):
        """A bbox reaches `merge_rasters` and restricts the merge.

        Args:
            two_day_collection: Collection of two overlapping tiles.
            tmp_path: pytest temp directory.

        Test scenario:
            Without this the motivating STAC workflow could not use the window at
            all — the collection is how those mosaics are actually built.
        """
        out = tmp_path / "win.tif"
        two_day_collection.merge(out, bbox=(1.0, 1.0, 4.0, 3.0))
        ds = gdal.Open(str(out))
        assert (ds.RasterXSize, ds.RasterYSize) == (3, 2), (
            f"expected the 3x2 window, got {ds.RasterXSize}x{ds.RasterYSize}"
        )

    def test_merge_bbox_crs_is_forwarded(self, two_day_collection, tmp_path):
        """`bbox_crs` reaches `merge_rasters` rather than being dropped.

        Args:
            two_day_collection: Collection of two overlapping tiles.
            tmp_path: pytest temp directory.

        Test scenario:
            A silently-ignored `bbox_crs` would read the window as if it were in the
            mosaic's CRS, selecting the wrong area instead of failing.
        """
        xs, ys = reproject_coordinates(
            [1.0, 4.0], [1.0, 3.0], from_crs=4326, to_crs=3857, precision=None
        )
        out = tmp_path / "win_crs.tif"
        two_day_collection.merge(out, bbox=(xs[0], ys[0], xs[1], ys[1]), bbox_crs=3857)
        ds = gdal.Open(str(out))
        assert 3 <= ds.RasterXSize <= 4, f"expected ~3 cols, got {ds.RasterXSize}"
        assert 2 <= ds.RasterYSize <= 3, f"expected ~2 rows, got {ds.RasterYSize}"

    def test_merge_rejects_a_malformed_bbox(self, two_day_collection, tmp_path):
        """Validation is not bypassed by going through the collection.

        Args:
            two_day_collection: Collection of two overlapping tiles.
            tmp_path: pytest temp directory.

        Test scenario:
            The collection forwards the window unchanged, so `merge_rasters`' checks
            must still apply.
        """
        with pytest.raises(ValueError):
            two_day_collection.merge(tmp_path / "bad.tif", bbox=(4.0, 1.0, 1.0, 3.0))


class TestBboxAntimeridian:
    """A window that wraps the antimeridian must be refused, not inverted."""

    ANTIMERIDIAN_BBOX = (700000.0, 100000.0, 950000.0, 300000.0)
    UTM_60N = 32660
    # A constant rather than a helper call: inside a `pytest.raises` block a second
    # invocation could itself be the one that raises, which is what the assertion is
    # meant to pin down.
    LONLAT = "EPSG:4326"

    def test_wrapped_envelope_is_refused(self):
        """A reprojection that wraps past 180 deg raises instead of inverting.

        Test scenario:
            `pyproj.transform_bounds` signals an antimeridian crossing by returning
            west > east rather than by widening the envelope. This UTM 60N window is
            about 2.25 deg wide and reprojects to (178.797, ..., -178.955); read at
            face value that is a box spanning the long way round.
        """
        with pytest.raises(ValueError, match="crosses the antimeridian"):
            merge_mod._bbox_in_projection(
                self.ANTIMERIDIAN_BBOX, self.UTM_60N, self.LONLAT
            )

    def test_wrapped_window_does_not_become_its_complement(self):
        """The wrapped window never resolves to the rest of the world.

        Test scenario:
            `_restrict_grid` sorts the two column offsets, so before this was caught
            the ~2.25 deg request resolved to 35776 columns of a global 0.01 deg grid
            — a 357.76 deg window, the complement of the one asked for. That is both
            the wrong area and a near-global read from a call made to bound one.
        """
        global_grid = (-180.0, 0.01, 0.0, 90.0, 0.0, -0.01)
        with pytest.raises(ValueError, match="crosses the antimeridian"):
            merge_mod._restrict_grid(
                global_grid,
                36000,
                18000,
                self.LONLAT,
                self.ANTIMERIDIAN_BBOX,
                self.UTM_60N,
            )

    def test_an_ordinary_reprojected_window_still_passes(self):
        """The guard rejects only wrapped envelopes, not every reprojection.

        Test scenario:
            A guard keyed on west > east would break every ordinary cross-CRS window
            if reprojection could produce that ordering for other reasons; this
            pins that it does not.
        """
        west, south, east, north = merge_mod._bbox_in_projection(
            (500000.0, 100000.0, 600000.0, 300000.0), 32633, self.LONLAT
        )
        assert west < east, f"west {west} should stay below east {east}"
        assert south < north, f"south {south} should stay below north {north}"


class TestBboxReprojectionFailure:
    """A CRS the transformer cannot build is reported against the bbox."""

    @pytest.mark.parametrize(
        "bad_crs",
        ["not-a-crs", 999999],
        ids=["garbage_string", "unknown_epsg"],
    )
    def test_unusable_bbox_crs_raises_a_clear_error(self, bad_crs):
        """An unusable `bbox_crs` raises rather than escaping as a pyproj error.

        Args:
            bad_crs: A CRS pyproj cannot resolve.

        Test scenario:
            The handler around the transform exists so the caller learns which bbox
            and which CRS failed. Left uncaught they would get a bare pyproj CRSError
            naming neither.
        """
        with pytest.raises(ValueError, match="could not be reprojected"):
            merge_mod._bbox_in_projection((1.0, 1.0, 4.0, 3.0), bad_crs, "EPSG:4326")


class TestBboxLongitudeConvention:
    """A lon/lat window is read in the mosaic's own longitude convention."""

    SIGNED_GRID = (-180.0, 1.0, 0.0, 90.0, 0.0, -1.0)
    WRAPPED_GRID = (0.0, 1.0, 0.0, 90.0, 0.0, -1.0)

    def test_signed_window_on_a_wrapped_mosaic(self):
        """A -180..180 window resolves against a 0..360 mosaic.

        Test scenario:
            Global grids from climate NetCDFBase commonly run 0..360 while callers write
            signed bboxes. Untranslated, the two overlap only partially and the clamp
            returned that sliver as a success — the eastern part of the requested
            area, with no error.
        """
        clipped, x_size, y_size = merge_mod._restrict_grid(
            self.WRAPPED_GRID, 360, 180, "EPSG:4326", (-10.0, -5.0, -2.0, 5.0), None
        )
        assert (x_size, y_size) == (8, 10), f"expected 8x10, got {x_size}x{y_size}"
        assert clipped[0] == 350.0, f"expected origin 350.0, got {clipped[0]}"

    def test_wrapped_window_on_a_signed_mosaic(self):
        """A 0..360 window resolves against a -180..180 mosaic.

        Test scenario:
            The translation has to work in both directions, not just the one the
            climate-grid case motivates.
        """
        clipped, x_size, y_size = merge_mod._restrict_grid(
            self.SIGNED_GRID, 360, 180, "EPSG:4326", (350.0, -5.0, 358.0, 5.0), None
        )
        assert (x_size, y_size) == (8, 10), f"expected 8x10, got {x_size}x{y_size}"
        assert clipped[0] == -10.0, f"expected origin -10.0, got {clipped[0]}"

    def test_window_across_the_seam_is_refused(self):
        """A window spanning the mosaic's longitude seam raises.

        Test scenario:
            A signed window over the prime meridian becomes 350..10 in 0..360 — west
            past east. Sorting those edges would resolve it into the complement, the
            same trap the antimeridian guard exists for.
        """
        with pytest.raises(ValueError, match="crosses the seam"):
            merge_mod._restrict_grid(
                self.WRAPPED_GRID, 360, 180, "EPSG:4326", (-10.0, -5.0, 10.0, 5.0), None
            )

    def test_projected_mosaic_is_untouched(self):
        """Longitude rewriting never applies to a projected CRS.

        Test scenario:
            Easting values can legitimately be negative or exceed 180; treating them
            as longitudes would corrupt every projected window.
        """
        _, x_size, y_size = merge_mod._restrict_grid(
            (0.0, 1.0, 0.0, 4.0, 0.0, -1.0),
            6,
            4,
            "EPSG:3857",
            (1.0, 1.0, 4.0, 3.0),
            None,
        )
        assert (x_size, y_size) == (3, 2), f"expected 3x2, got {x_size}x{y_size}"


class TestReduceWindowPrunesSources:
    """The reduction path skips sources the window does not touch."""

    def test_narrow_window_does_not_warp_every_source(self, tmp_path, monkeypatch):
        """A narrow window warps only the sources it overlaps.

        Args:
            tmp_path: pytest temp directory.
            monkeypatch: Used to count `gdal.Warp` calls.

        Test scenario:
            A strip spans the windowed grid's width, but the per-source prune tested
            latitude only. On a wide east-west mosaic every source shares the same
            latitude band, so all of them were warped per strip however narrow the
            window — the exact cost the window exists to avoid.
        """
        paths = []
        for index in range(6):
            path = tmp_path / f"tile{index}.tif"
            write_raster(
                path, np.full((4, 4), float(index), dtype="float32"), (index * 4, 4)
            )
            paths.append(str(path))

        calls = []
        real_warp = gdal.Warp

        def counting_warp(*args, **kwargs):
            calls.append(kwargs.get("outputBounds"))
            return real_warp(*args, **kwargs)

        monkeypatch.setattr(merge_mod.gdal, "Warp", counting_warp)
        merge_rasters(
            paths, tmp_path / "win.tif", method="max", bbox=(1.0, 1.0, 3.0, 3.0)
        )
        assert len(calls) == 1, (
            f"a window inside one tile should warp one source, got {len(calls)} warps"
        )

    def test_pruning_does_not_drop_needed_sources(self, tmp_path):
        """A window spanning several tiles still reduces all of them.

        Args:
            tmp_path: pytest temp directory.

        Test scenario:
            An east/west prune that is too eager would silently drop contributing
            sources, leaving no-data where real values belong.
        """
        for index in range(3):
            write_raster(
                tmp_path / f"t{index}.tif",
                np.full((4, 4), float(index + 1), dtype="float32"),
                (index * 4, 4),
            )
        out = tmp_path / "spanning.tif"
        merge_rasters(
            sorted(str(p) for p in tmp_path.glob("t*.tif")),
            out,
            method="max",
            bbox=(0.0, 0.0, 12.0, 4.0),
        )
        values = Dataset.read_file(str(out)).io.read_array()
        assert np.nanmax(values) == 3.0, (
            f"the easternmost tile must still contribute, got max {np.nanmax(values)}"
        )


_ROTATED = (500000.0, 8.0, 6.0, 5400000.0, 6.0, -8.0)
_UPRIGHT = (500000.0, 10.0, 0.0, 5400000.0, 0.0, -10.0)


class TestRotatedSources:
    """`merge_rasters` on rasters whose rows and columns are not along the map axes (#2009)."""

    CELLS = np.arange(1, 601, dtype="float32").reshape(20, 30)

    @staticmethod
    def _tile(folder, name, grid, cells, col, row, no_data=-9999.0):
        """Write `cells` as the block of `grid` starting at `(col, row)`."""
        path = str(folder / name)
        kind = numpy_to_gdal_dtype(cells)
        raster = gdal.GetDriverByName("GTiff").Create(
            path, cells.shape[1], cells.shape[0], 1, kind
        )
        raster.SetGeoTransform(tuple(GeoTransform(*grid).translated(col, row)))
        raster.SetProjection(sr_from_epsg(32633).ExportToWkt())
        raster.GetRasterBand(1).WriteArray(cells)
        if no_data is not None:
            raster.GetRasterBand(1).SetNoDataValue(no_data)
        raster.FlushCache()
        return path

    def _halves(self, folder, grid=_ROTATED):
        """The left 18 and right 18 columns of `CELLS`, overlapping in 6."""
        return [
            self._tile(folder, "left.tif", grid, self.CELLS[:, :18], 0, 0),
            self._tile(folder, "right.tif", grid, self.CELLS[:, 12:], 12, 0),
        ]

    @pytest.mark.parametrize("method", ["first", "last", "min", "max", "mean"])
    def test_tiles_of_one_rotated_grid_are_put_back_together(self, tmp_path, method):
        """The mosaic is the raster the tiles were cut from, on its own rotated grid."""
        out = str(tmp_path / "out.tif")
        merge_rasters(self._halves(tmp_path), out, method=method)
        merged = Dataset.read_file(out)
        np.testing.assert_array_equal(merged.io.read_array(), self.CELLS)
        assert tuple(merged.geotransform) == pytest.approx(_ROTATED)
        assert merged.epsg == 32633

    @pytest.mark.parametrize("method, both", [("sum", 2), ("count", 1)])
    def test_the_overlap_is_reduced(self, tmp_path, method, both):
        """Six shared columns are added up, or counted, cell for cell."""
        out = str(tmp_path / "out.tif")
        merge_rasters(self._halves(tmp_path), out, method=method)
        shared = np.zeros((20, 30), dtype=bool)
        shared[:, 12:18] = True
        expected = self.CELLS if method == "sum" else np.ones((20, 30))
        expected = np.where(shared, 2 * expected, expected)
        np.testing.assert_array_equal(Dataset.read_file(out).io.read_array(), expected)

    @pytest.mark.parametrize("method", ["last", "max"])
    def test_a_bbox_selects_the_cells_that_cover_it(self, tmp_path, method):
        """The window is a block of the same grid, holding every corner of the box."""
        out = str(tmp_path / "out.tif")
        box = (500100.0, 5400010.0, 500160.0, 5400050.0)
        merge_rasters(self._halves(tmp_path), out, method=method, bbox=box)
        merged = Dataset.read_file(out)
        grid = GeoTransform(*_ROTATED)
        start = np.ravel(grid.invert(merged.geotransform[0], merged.geotransform[3]))
        col, row = (int(round(v)) for v in start)
        np.testing.assert_allclose(start, [col, row], atol=1e-6)
        np.testing.assert_array_equal(
            merged.io.read_array(),
            self.CELLS[row : row + merged.rows, col : col + merged.columns],
        )
        cols, rows = merged.transform.invert(
            [box[0], box[2], box[0], box[2]], [box[1], box[1], box[3], box[3]]
        )
        assert cols.min() >= 0
        assert cols.max() <= merged.columns
        assert rows.min() >= 0
        assert rows.max() <= merged.rows

    def test_a_bbox_that_misses_quotes_the_callers_box(self, tmp_path):
        """The error names map coordinates, not cells of the rotated grid."""
        halves, box = self._halves(tmp_path), (0.0, 0.0, 10.0, 10.0)
        with pytest.raises(ValueError, match=r"\(0\.0, 0\.0, 10\.0, 10\.0\) does not"):
            merge_rasters(halves, str(tmp_path / "out.tif"), bbox=box)

    @pytest.mark.parametrize("method", ["last", "max"])
    def test_a_rotated_source_is_not_dropped_beside_an_upright_one(
        self, tmp_path, method
    ):
        """It is straightened onto the upright source's grid, whose own cells do not move."""
        upright = self._tile(tmp_path, "u.tif", _UPRIGHT, self.CELLS, 0, 0)
        turned = np.full((20, 20), 1000.0, dtype="float32")
        rotated = self._tile(tmp_path, "r.tif", _ROTATED, turned, 60, 0)
        out = str(tmp_path / "out.tif")
        merge_rasters([upright, rotated], out, method=method)
        merged = Dataset.read_file(out)
        assert merged.transform.is_axis_aligned
        assert merged.transform.pixel_width == 10.0
        cells = merged.io.read_array()
        cols, rows = merged.transform.invert(500000.0, 5400000.0)
        col, row = int(round(cols[0])), int(round(rows[0]))
        np.testing.assert_array_equal(cells[row : row + 20, col : col + 30], self.CELLS)
        assert (cells == 1000.0).sum() == pytest.approx(400, rel=0.05)

    @pytest.mark.parametrize("kind", ["float32", "int16"])
    @pytest.mark.parametrize("method", ["last", "sum"])
    def test_the_corners_of_a_straightened_source_are_gaps(
        self, tmp_path, kind, method
    ):
        """With no no-data value declared, they do not overwrite the raster below with zeros."""
        below = np.full((60, 60), 5, dtype=kind)
        turned = np.full((20, 20), 7, dtype=kind)
        upright = self._tile(tmp_path, "u.tif", _UPRIGHT, below, 0, 0, no_data=None)
        rotated = self._tile(tmp_path, "r.tif", _ROTATED, turned, 10, 30, no_data=None)
        out = str(tmp_path / "out.tif")
        merge_rasters([upright, rotated], out, method=method)
        merged = Dataset.read_file(out)
        cells = merged.io.read_array(masked=True).compressed()
        both = {"last": {5.0, 7.0}, "sum": {5.0, 7.0, 12.0}}[method]
        assert set(np.unique(cells).tolist()) <= both
        assert (cells != 7).sum() > 0

    def test_a_byte_raster_that_uses_every_value_is_accepted(self, tmp_path):
        """Its corners are masked, so it needs no spare value, and they overwrite nothing."""
        full = np.arange(256, dtype="uint8").reshape(16, 16)
        below = np.full((40, 40), 9, dtype="uint8")
        sources = [
            self._tile(tmp_path, "u.tif", _UPRIGHT, below, 0, 0, no_data=None),
            self._tile(tmp_path, "r.tif", _ROTATED, full, 5, 25, no_data=None),
        ]
        out = str(tmp_path / "out.tif")
        with pytest.warns(UserWarning, match="use every value"):
            merge_rasters(sources, out)
        cells = Dataset.read_file(out).io.read_array(
            bbox=(500000.0, 5399600.0, 500400.0, 5400000.0)
        )
        assert (cells == 0).sum() <= 2
        assert np.unique(cells).size > 100

    def test_the_no_data_override_marks_the_corners_too(self, tmp_path):
        """`n=` replaces what a source declares, so the corners have to carry it."""
        below = np.full((60, 60), 5.0, dtype="float32")
        turned = np.full((20, 20), 7.0, dtype="float32")
        sources = [
            self._tile(tmp_path, "u.tif", _UPRIGHT, below, 0, 0),
            self._tile(tmp_path, "r.tif", _ROTATED, turned, 10, 30, no_data=-1.0),
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out, n=-2.0)
        values = Dataset.read_file(out).io.read_array(masked=True).compressed()
        assert set(np.unique(values).tolist()) == {5.0, 7.0}

    def test_a_rotated_source_in_another_crs_is_reprojected(self, tmp_path):
        """Reprojecting straightens it as well, with its corners marked."""
        turned = np.full((20, 20), 7.0, dtype="float32")
        rotated = self._tile(tmp_path, "r.tif", _ROTATED, turned, 0, 0, no_data=None)
        out = str(tmp_path / "out.tif")
        merge_rasters([rotated], out, dst_crs=3857)
        merged = Dataset.read_file(out)
        assert merged.epsg == 3857
        assert set(np.unique(merged.io.read_array(masked=True).compressed())) == {7.0}

    @pytest.mark.parametrize("noisy", [0, 1])
    def test_rounding_noise_is_not_a_rotation(self, tmp_path, noisy):
        """A turn of 1e-16, common after a warp, needs no straightening and no spare value."""
        full = np.arange(512, dtype="uint16").reshape(16, 32).astype("uint8")
        grids = [_UPRIGHT, _UPRIGHT]
        grids[noisy] = (500000.0, 10.0, 1e-16, 5400000.0, -1e-16, -10.0)
        sources = [
            self._tile(tmp_path, "a.tif", grids[0], full[:, :18], 0, 0, no_data=None),
            self._tile(tmp_path, "b.tif", grids[1], full[:, 12:], 12, 0, no_data=None),
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out)
        merged = Dataset.read_file(out)
        np.testing.assert_array_equal(merged.io.read_array(), full)
        assert tuple(merged.geotransform) == pytest.approx(_UPRIGHT)

    def test_a_straightened_source_takes_no_more_cells_than_it_covers(self, tmp_path):
        """Turned by 90 degrees on a 0.1 m grid, it gains no empty row or column."""
        upright = (500000.3, 0.1, 0.0, 5400000.7, 0.0, -0.1)
        block = np.full((4, 4), 5.0, dtype="float32")
        below = self._tile(tmp_path, "u.tif", upright, block, 0, 0)
        for col in range(1, 40):
            x, y = GeoTransform(*upright).translated(3 * col + 4, col)[0::3]
            turned = (x, 0.0, -0.1, y, -0.1, 0.0)
            rotated = self._tile(tmp_path, "r.tif", turned, block + 2, 0, 0)
            out = str(tmp_path / "out.tif")
            merge_rasters([below, rotated], out)
            merged = Dataset.read_file(out)
            assert (merged.rows, merged.columns) == (col + 4, 3 * col + 4), col
            merged.close()


class TestReprojectedCorners:
    """The corners a reprojected source leaves empty are gaps, not zeros (#2054)."""

    BOX = (761000, 5361000, 799000, 5399000)

    @staticmethod
    def _tile(folder, name, epsg, west, cells, no_data=None):
        """Write `cells` as a raster of 1 km cells; `(bands, rows, cols)` or `(rows, cols)`."""
        cells = np.atleast_3d(cells.T).T
        path = str(folder / name)
        raster = gdal.GetDriverByName("GTiff").Create(
            path, *cells.shape[::-1], numpy_to_gdal_dtype(cells)
        )
        raster.SetProjection(sr_from_epsg(epsg).ExportToWkt())
        raster.SetGeoTransform((west, 1000, 0, 5400000, 0, -1000))
        for index, band in enumerate(cells):
            raster.GetRasterBand(index + 1).WriteArray(band)
            if no_data is not None:
                raster.GetRasterBand(index + 1).SetNoDataValue(no_data)
        raster.FlushCache()
        return path

    def _zones(self, folder, kind, over=None):
        """A tile of `5` in UTM zone 32, and one of `7` in zone 33 that overlaps it."""
        over = np.full((40, 40), 7, dtype=kind) if over is None else over
        return [
            self._tile(
                folder, "a.tif", 32632, 760000, np.full((40, 40), 5, dtype=kind)
            ),
            self._tile(folder, "b.tif", 32633, 330000, over),
        ]

    @pytest.mark.parametrize("kind", ["float32", "int16", "uint8"])
    @pytest.mark.parametrize(
        "method, expected",
        [
            ("last", {5, 7}),
            ("first", {5}),
            ("min", {5}),
            ("max", {5, 7}),
            ("sum", {5, 12}),
            ("mean", {5, 6}),
            ("count", {1, 2}),
        ],
    )
    def test_only_values_from_the_sources_are_merged(
        self, tmp_path, kind, method, expected
    ):
        """Inside the first tile every cell comes from it, the second, or both."""
        out = str(tmp_path / "out.tif")
        merge_rasters(self._zones(tmp_path, kind), out, method=method)
        cells = Dataset.read_file(out).io.read_array(bbox=self.BOX)
        assert set(np.unique(cells).tolist()) == expected

    def test_a_byte_raster_that_uses_every_value_is_merged_too(self, tmp_path):
        """No spare value is needed: its one real zero is all the zeros there are."""
        over = np.resize(np.arange(1, 256, dtype="uint8"), (40, 40))
        over[20, 20] = 0
        sources = self._zones(tmp_path, "uint8", over)
        out = str(tmp_path / "out.tif")
        with pytest.warns(UserWarning, match="use every value"):
            merge_rasters(sources, out)
        cells = Dataset.read_file(out).io.read_array(bbox=self.BOX)
        assert (cells == 0).sum() <= 4

    @pytest.mark.parametrize("kind", ["float32", "int16", "uint8"])
    def test_a_single_source_declares_its_corners(self, tmp_path, kind):
        """Its box has no gap beside it, but the corners are gaps and are declared."""
        source = self._tile(
            tmp_path, "a.tif", 32632, 760000, np.full((40, 40), 5, dtype=kind)
        )
        out = str(tmp_path / "out.tif")
        merge_rasters([source], out, dst_crs=32633)
        merged = Dataset.read_file(out)
        cells = merged.io.read_array(masked=True)
        assert set(np.unique(cells.compressed()).tolist()) == {5}
        assert cells.mask.sum() > 0

    def test_every_band_is_masked(self, tmp_path):
        """A three-band source keeps its three bands, each without false zeros."""
        shape = (3, 40, 40)
        offsets = np.array([0, 10, 20], dtype="int16").reshape(3, 1, 1)
        sources = [
            self._tile(
                tmp_path, "a.tif", 32632, 760000, np.full(shape, 5, "int16") + offsets
            ),
            self._tile(
                tmp_path, "b.tif", 32633, 330000, np.full(shape, 7, "int16") + offsets
            ),
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out)
        cells = Dataset.read_file(out).io.read_array(bbox=self.BOX)
        assert [set(np.unique(band).tolist()) for band in cells] == [
            {5, 7},
            {15, 17},
            {25, 27},
        ]

    @pytest.mark.parametrize("n", [-2, np.inf, -np.inf])
    @pytest.mark.parametrize(
        "method, expected",
        [
            ("first", {5}),
            ("last", {5, 7}),
            ("min", {5}),
            ("max", {5, 7}),
            ("count", {1, 2}),
        ],
    )
    def test_the_no_data_override_covers_the_corners(
        self, tmp_path, n, method, expected
    ):
        """`n=` marks them for the merge, and is not declared on the mosaic (#2133)."""
        over = np.full((40, 40), 7, "float32")
        over[15:25, 15:25] = n
        out = str(tmp_path / "out.tif")
        merge_rasters(self._zones(tmp_path, "float32", over), out, method=method, n=n)
        merged = Dataset.read_file(out)
        assert set(np.unique(merged.io.read_array(bbox=self.BOX)).tolist()) == expected
        assert merged.no_data_value[0] != n

    @pytest.mark.parametrize("method", ["last", "max"])
    def test_the_override_is_not_resampled_into_its_neighbours(self, tmp_path, method):
        """`n` in one band only is left out when the cells around it are interpolated."""
        cells = np.stack([np.full((40, 40), value, "float32") for value in (5, 50)])
        cells[0, 15:25, 15:25] = 99
        source = self._tile(tmp_path, "a.tif", 32632, 760000, cells)
        out = str(tmp_path / "out.tif")
        merge_rasters(
            [source], out, method=method, n=99, dst_crs=32633, resampling="bilinear"
        )
        merged = Dataset.read_file(out).io.read_array(masked=True)
        assert np.unique(merged[0].compressed()).tolist() == pytest.approx([5])
        assert np.unique(merged[1].compressed()).tolist() == pytest.approx([50])

    @pytest.mark.filterwarnings("ignore:the sources declare:UserWarning")
    def test_a_declared_infinity_is_skipped_after_reprojecting(self, tmp_path):
        """It marks holes in a tile that is not reprojected, so it does in one that is."""
        over = np.full((40, 40), 7, "float32")
        over[15:25, 15:25] = np.inf
        sources = [
            self._tile(
                tmp_path, "a.tif", 32632, 760000, np.full((40, 40), 5, "float32")
            ),
            self._tile(tmp_path, "b.tif", 32633, 330000, over, np.inf),
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out)
        cells = Dataset.read_file(out).io.read_array(bbox=self.BOX)
        assert set(np.unique(cells).tolist()) == {5, 7}

    def test_no_mask_is_left_on_the_mosaic(self, tmp_path):
        """The mask is a means to merge, not something the output carries."""
        out = tmp_path / "out.tif"
        merge_rasters(self._zones(tmp_path, "int16"), str(out))
        written = gdal.Open(str(out))
        assert not written.GetRasterBand(1).GetMaskFlags() & gdal.GMF_PER_DATASET
        assert not list(tmp_path.glob("out.tif.*"))

    @pytest.mark.parametrize("method", ["first", "last"])
    def test_band_names_and_metadata_are_kept(self, tmp_path, method):
        """The mosaic is still read by band name after a source was reprojected."""
        sources = [
            self._tile(tmp_path, name, epsg, west, np.full((2, 40, 40), value, "int16"))
            for name, epsg, west, value in (
                ("a.tif", 32632, 760000, 5),
                ("b.tif", 32633, 330000, 7),
            )
        ]
        for source in sources:
            raster = gdal.Open(source, gdal.GA_Update)
            for index, name in enumerate(("B04", "B08")):
                band = raster.GetRasterBand(index + 1)
                band.SetDescription(name)
                band.SetMetadataItem("wavelength", str(600 + 200 * index))
            band = raster = None
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out, method=method, dst_crs=32634)
        assert Dataset.read_file(out).band_names == ["B04", "B08"]
        written = gdal.Open(out)
        assert [
            written.GetRasterBand(band).GetMetadataItem("wavelength") for band in (1, 2)
        ] == ["600", "800"]

    @pytest.mark.filterwarnings("ignore::UserWarning")
    @pytest.mark.parametrize(
        "kind, declared, override",
        [
            ("uint8", float("nan"), "nan"),
            ("int16", float("nan"), "nan"),
            ("uint8", -9999, "nan"),
            ("uint8", None, -9999),
            ("int16", None, 99999),
        ],
    )
    @pytest.mark.parametrize("method, expected", [("last", {5, 7}), ("min", {5})])
    def test_a_value_the_band_cannot_store_marks_nothing(
        self, tmp_path, kind, declared, override, method, expected
    ):
        """No cell can hold it, corners included, so they are masked instead."""
        sources = [
            self._tile(
                tmp_path, name, epsg, west, np.full((40, 40), value, kind), declared
            )
            for name, epsg, west, value in (
                ("a.tif", 32632, 760000, 5),
                ("b.tif", 32633, 330000, 7),
            )
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out, method=method, n=override)
        cells = Dataset.read_file(out).io.read_array(bbox=self.BOX)
        assert set(np.unique(cells).tolist()) == expected

    def test_a_full_box_is_not_searched_for_a_marker(self, tmp_path, recwarn):
        """EPSG:4326 to EPSG:3857 needs no tilt, so no corner is empty and none is declared."""
        path = str(tmp_path / "full.tif")
        raster = gdal.GetDriverByName("GTiff").Create(path, 64, 64, 1, gdal.GDT_Byte)
        raster.SetProjection(sr_from_epsg(4326).ExportToWkt())
        raster.SetGeoTransform((10, 0.01, 0, 1, 0, -0.01))
        raster.GetRasterBand(1).WriteArray(
            np.resize(np.arange(256, dtype="uint8"), (64, 64))
        )
        raster = None
        out = str(tmp_path / "out.tif")
        merge_rasters([path], out, dst_crs=3857)
        assert Dataset.read_file(out).no_data_value == (None,)
        assert not [w for w in recwarn if "use every value" in str(w.message)]

    def test_an_alpha_band_already_marks_the_corners(self, tmp_path):
        """A grey and alpha raster is merged on its own alpha, and keeps two bands."""
        sources = []
        for name, epsg, west, value in (
            ("a.tif", 32632, 760000, 5),
            ("b.tif", 32633, 330000, 7),
        ):
            cells = np.stack([np.full((40, 40), v, "uint8") for v in (value, 255)])
            sources.append(self._tile(tmp_path, name, epsg, west, cells))
            raster = gdal.Open(sources[-1], gdal.GA_Update)
            raster.GetRasterBand(2).SetColorInterpretation(gdal.GCI_AlphaBand)
            raster = None
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out)
        grey, alpha = Dataset.read_file(out).io.read_array(bbox=self.BOX)
        assert set(np.unique(grey).tolist()) == {5, 7}
        assert set(np.unique(alpha).tolist()) == {255}

    def test_a_hole_in_every_colour_stays_transparent(self, tmp_path):
        """The alpha band is 0 where both colours hold `n`, and 255 where only one does."""
        cells = np.stack([np.full((40, 40), v, "uint8") for v in (5, 50, 255)])
        cells[0, 10:30, 10:30] = 99
        cells[1, 10:30, 10:20] = 99
        source = self._tile(tmp_path, "a.tif", 32632, 760000, cells)
        raster = gdal.Open(source, gdal.GA_Update)
        raster.GetRasterBand(3).SetColorInterpretation(gdal.GCI_AlphaBand)
        raster = None
        out = str(tmp_path / "out.tif")
        merge_rasters([source], out, n=99, dst_crs=32633)
        pixels = Dataset.read_file(out).io.read_array().reshape(3, -1).T
        assert set(map(tuple, pixels.tolist())) == {
            (5, 50, 255),
            (254, 50, 255),
            (254, 254, 0),
        }

    def test_the_override_replaces_what_a_reprojected_source_declares(self, tmp_path):
        """With `n=-2` a declared `-9999` is data to the merge, and still what is declared."""
        holes = np.full((40, 40), 7, dtype="float32")
        holes[15:25, 15:25] = -9999
        sources = [
            self._tile(
                tmp_path, "a.tif", 32632, 760000, np.full((40, 40), 5, "float32"), -9999
            ),
            self._tile(tmp_path, "b.tif", 32633, 330000, holes, -9999),
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out, n=-2)
        merged = Dataset.read_file(out)
        assert merged.no_data_value == (-9999,)
        cells = merged.io.read_array(bbox=self.BOX)
        assert set(np.unique(cells).tolist()) == {-9999, 5, 7}

    @pytest.mark.parametrize(
        "kind, n", [("uint16", 0), ("int16", -2), ("uint8", 200), ("float32", np.inf)]
    )
    @pytest.mark.parametrize("method", ["first", "last"])
    @pytest.mark.parametrize("rotated", [False, True], ids=["reprojected", "rotated"])
    def test_corners_holding_the_override_are_declared(
        self, tmp_path, kind, n, method, rotated
    ):
        """No box leaves a gap here, and the corners that hold `n` still are one."""
        sources = [
            self._tile(tmp_path, "a.tif", 32632, 760000, np.full((40, 40), 7, kind))
        ]
        options = {"dst_crs": 32633}
        if rotated:
            raster = gdal.Open(sources[0], gdal.GA_Update)
            raster.SetGeoTransform((760000, 800, 600, 5400000, 600, -800))
            raster = None
            inner = np.full((10, 10), 5, kind)
            sources.append(self._tile(tmp_path, "b.tif", 32632, 780000, inner))
            options = {}
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out, method=method, n=n, **options)
        cells = Dataset.read_file(out).io.read_array(masked=True)
        assert cells.mask.any()
        assert set(np.unique(cells.compressed()).tolist()) <= {5, 7}

    def test_statistics_of_the_source_are_not_kept(self, tmp_path):
        """They describe the raster before it was resampled, and `stats` would return them."""
        ramp = np.arange(1600, dtype="int16").reshape(40, 40)
        source = self._tile(tmp_path, "a.tif", 32632, 760000, ramp)
        dataset = Dataset.read_file(source)
        dataset.analysis.stats()
        dataset.close()
        out = str(tmp_path / "out.tif")
        merge_rasters([source], out, dst_crs=32633, resampling="bilinear")
        merged = Dataset.read_file(out)
        cells = merged.io.read_array(masked=True).compressed().astype("float64")
        found = merged.analysis.stats().iloc[0]
        assert found["mean"] == pytest.approx(cells.mean())
        assert found["std"] == pytest.approx(cells.std())


def _drop_no_data(raster):
    """Let the bands of an open raster declare no no-data value."""
    for index in range(1, raster.RasterCount + 1):
        raster.GetRasterBand(index).DeleteNoDataValue()


def _mask_the_first_row(raster):
    """Mask the northernmost row of an open raster, whichever way round it is stored."""
    _drop_no_data(raster)
    raster.CreateMaskBand(gdal.GMF_PER_DATASET)
    valid = np.full((raster.RasterYSize, raster.RasterXSize), 255, "uint8")
    valid[-1 if raster.GetGeoTransform()[5] > 0 else 0] = 0
    raster.GetRasterBand(1).GetMaskBand().WriteArray(valid)


class TestSouthUpSources:
    """`merge_rasters` on rasters that store their southernmost row first (#2151)."""

    @staticmethod
    def _tile(folder, name, left, cells, cell=(1.0, 1.0), south_up=False, change=None):
        """Write `cells`, given north row first, as a tile whose south-west corner is `(left, 0)`."""
        width, height = cell
        top = height * cells.shape[-2]
        grid = (left, width, 0.0, top, 0.0, -height)
        if south_up:
            grid, cells = (left, width, 0.0, 0.0, 0.0, height), cells[..., ::-1, :]
        path = write_raster(folder / name, np.ascontiguousarray(cells), (left, top))
        raster = gdal.Open(path, gdal.GA_Update)
        raster.SetGeoTransform(grid)
        if change is not None:
            change(raster)
        raster = None
        return path

    def _merged(
        self, folder, south_up, others=(), method="last", cells=None, **options
    ):
        """Merge one tile, stored either way round, with `others`; give back the raster."""
        cells = np.arange(12, dtype="float32").reshape(3, 4) if cells is None else cells
        merge_options = options.pop("merge", {})
        tile = self._tile(folder, "tile.tif", 0.0, cells, south_up=south_up, **options)
        out = str(folder / f"out_{len(list(folder.iterdir()))}.tif")
        merge_rasters([tile, *others], out, method=method, **merge_options)
        return Dataset.read_file(out)

    def _assert_alike(self, one, other):
        """Two rasters have one grid, one no-data value and the same cells."""
        assert one.geotransform == pytest.approx(other.geotransform)
        assert one.no_data_value == pytest.approx(other.no_data_value, nan_ok=True)
        assert one.dtype == other.dtype
        flags = [r.raster.GetRasterBand(1).GetMaskFlags() for r in (one, other)]
        assert flags[0] == flags[1]
        found, expected = (r.io.read_array(masked=True) for r in (one, other))
        np.testing.assert_array_equal(found.mask, expected.mask)
        np.testing.assert_array_equal(found.filled(0), expected.filled(0))

    @pytest.mark.parametrize("method", merge_mod._MERGE_METHODS)
    @pytest.mark.parametrize("order", [1, -1], ids=["first", "last"])
    def test_it_is_merged_with_a_north_up_neighbour(self, tmp_path, method, order):
        """The western half was missing from the mosaic, and nothing raised."""
        cells = np.arange(12, dtype="float32").reshape(3, 4)
        east = self._tile(tmp_path, "east.tif", 4.0, cells + 100)
        found = []
        for south_up in (True, False):
            tile = self._tile(tmp_path, "tile.tif", 0.0, cells, south_up=south_up)
            out = str(tmp_path / f"out_{south_up}.tif")
            merge_rasters([tile, east][::order], out, method=method)
            found.append(Dataset.read_file(out))
        assert found[0].shape == (1, 3, 8)
        self._assert_alike(*found)

    @pytest.mark.parametrize("method", ["last", "mean"])
    def test_it_is_merged_alone(self, tmp_path, method):
        """This raised a `RuntimeError`. The mosaic is north-up."""
        merged = self._merged(tmp_path, True, method=method)
        assert merged.geotransform == (0.0, 1.0, 0.0, 3.0, 0.0, -1.0)
        assert merged.io.read_array().tolist() == [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
        ]

    @pytest.mark.parametrize("method", ["last", "mean"])
    @pytest.mark.parametrize(
        "kind, change",
        [
            ("float32", lambda raster: raster.GetRasterBand(1).SetNoDataValue(5)),
            ("uint8", _drop_no_data),
            ("int16", lambda raster: raster.GetRasterBand(1).SetScale(0.1)),
            ("uint8", lambda raster: raster.GetRasterBand(1).SetColorInterpretation(3)),
            ("float64", lambda raster: raster.GetRasterBand(1).SetDescription("B04")),
        ],
        ids=["no-data", "every value used", "packed", "colour", "name"],
    )
    def test_what_the_file_declares_is_kept(self, tmp_path, method, kind, change):
        """Turning a raster over adds no gap, and loses no declaration."""
        cells = np.arange(256).reshape(16, 16).astype(kind)
        found = [
            self._merged(tmp_path, south_up, method=method, cells=cells, change=change)
            for south_up in (True, False)
        ]
        self._assert_alike(*found)
        bands = [raster.raster.GetRasterBand(1) for raster in found]
        for read in ("GetScale", "GetColorInterpretation", "GetDescription"):
            assert getattr(bands[0], read)() == getattr(bands[1], read)()

    @pytest.mark.parametrize("method", ["last", "max"])
    @pytest.mark.parametrize("resampling", ["nearest neighbor", "bilinear"])
    @pytest.mark.parametrize(
        "cell", [(0.7, 0.4), (0.5, 0.2), (0.33, 0.2), (0.17, 0.05)]
    )
    def test_no_cell_is_resampled(self, tmp_path, method, resampling, cell):
        """Not on cells that are not square, nor beside a tile on another grid."""
        cells = np.random.default_rng(0).normal(size=(7, 5)).astype("float64")
        other = self._tile(tmp_path, "b.tif", 2.13, cells[:4, :3], cell=cell)
        for others in ((), (other,)):
            found = [
                self._merged(
                    tmp_path,
                    south_up,
                    others,
                    method,
                    cells,
                    cell=(1 / 3, 0.1),
                    merge={"resampling": resampling},
                )
                for south_up in (True, False)
            ]
            self._assert_alike(*found)

    def test_a_mask_is_kept_beside_another_grid(self, tmp_path):
        """The tile is copied there, with what it declares."""
        cells = np.arange(16).reshape(4, 4).astype("uint8")
        other = self._tile(tmp_path, "b.tif", 4.0, cells[:2, :2] + 50, cell=(2.0, 2.0))
        found = [
            self._merged(
                tmp_path, up, (other,), cells=cells, change=_mask_the_first_row
            )
            for up in (True, False)
        ]
        assert found[0].io.read_array(masked=True).mask.any()
        self._assert_alike(*found)

    @pytest.mark.parametrize(
        "method, cell", [("mean", (2.0, 2.0)), ("last", (1.0, 1.0))]
    )
    def test_no_tile_is_copied_without_need(self, tmp_path, monkeypatch, method, cell):
        """A reduction reads strip by strip, and tiles on one grid are read exactly."""
        monkeypatch.setattr(merge_mod, "_in_memory", None)
        cells = np.ones((4, 4), "float32")
        other = self._tile(tmp_path, "b.tif", 4.0, cells, cell=cell)
        merged = self._merged(tmp_path, True, (other,), method, cells)
        assert np.nanmax(merged.io.read_array(masked=True)) == 1

    @pytest.mark.parametrize("method", ["last", "min"])
    @pytest.mark.parametrize("n", [5, 300, np.nan])
    @pytest.mark.parametrize(
        "change", [None, _drop_no_data], ids=["marker", "no marker"]
    )
    def test_n_names_the_same_cells(self, tmp_path, method, n, change):
        """What the file declares is not replaced by `n` before the merge looks at it."""
        cells = np.arange(12).reshape(3, 4).astype("float32")
        options = {"cells": cells, "change": change, "merge": {"n": n}}
        self._assert_alike(
            *(
                self._merged(tmp_path, up, method=method, **options)
                for up in (True, False)
            )
        )

    @pytest.mark.parametrize("method", ["last", "min"])
    def test_a_window_takes_the_same_cells(self, tmp_path, method):
        """`bbox` is in map coordinates, whichever row comes first in the file."""
        options = {"method": method, "merge": {"bbox": (1.0, 0.0, 3.0, 2.0)}}
        found = [
            self._merged(tmp_path, south_up, **options) for south_up in (True, False)
        ]
        assert found[0].io.read_array().tolist() == [[5, 6], [9, 10]]
        self._assert_alike(*found)

    def test_it_is_merged_with_a_rotated_neighbour(self, tmp_path):
        """The rotated one is lined up with it, and it stays in the mosaic."""
        cells = np.full((4, 4), 7, "float32")
        turn = lambda raster: raster.SetGeoTransform((5.0, 0.8, 0.6, 2.0, 0.6, -0.8))
        rotated = self._tile(tmp_path, "b.tif", 5.0, cells + 1, change=turn)
        found = [
            self._merged(tmp_path, up, (rotated,), cells=cells) for up in (True, False)
        ]
        assert (found[0].io.read_array() == 7).sum() == 16
        self._assert_alike(*found)

    def test_a_collection_merges_it(self, tmp_path):
        """`DatasetCollection.merge` passes its files to the same code."""
        cells = np.arange(12, dtype="float32").reshape(3, 4)
        tiles = [
            self._tile(tmp_path, "a.tif", 0.0, cells, south_up=True),
            self._tile(tmp_path, "b.tif", 4.0, cells, south_up=True),
        ]
        out = str(tmp_path / "out.tif")
        DatasetCollection.from_files(tiles).merge(out)
        merged = Dataset.read_file(out).io.read_array()
        assert merged.tolist() == np.hstack([cells, cells]).tolist()


class TestSourcesThatDoNotFit:
    """A z-order merge refuses the sources that GDAL would leave out of the mosaic (#2151)."""

    @pytest.mark.filterwarnings("ignore:.*does not support heterogeneous")
    @pytest.mark.parametrize("method, order", [("last", 1), ("last", -1), ("first", 1)])
    @pytest.mark.parametrize(
        "kind, bands, change, reason",
        [
            ("float32", 1, lambda band: None, "band data type"),
            ("int16", 2, lambda band: None, "band numbers"),
            ("int16", 1, lambda band: band.SetColorInterpretation(3), "color interp"),
            ("int16", 1, lambda band: band.SetScale(0.1), "band scale"),
            ("int16", 1, lambda band: band.SetOffset(5.0), "band offset"),
        ],
        ids=["type", "bands", "colour", "scale", "offset"],
    )
    def test_the_error_names_the_source_and_the_reason(
        self, tmp_path, kind, bands, change, reason, method, order
    ):
        """The mosaic came back smaller, and only GDAL's log said so."""
        write_raster(tmp_path / "a.tif", np.ones((1, 4, 4), "int16"), (0, 4))
        write_raster(tmp_path / "b.tif", np.ones((bands, 4, 4), kind), (4, 4))
        raster = gdal.Open(str(tmp_path / "b.tif"), gdal.GA_Update)
        change(raster.GetRasterBand(1))
        raster = None
        paths = [str(tmp_path / name) for name in ("a.tif", "b.tif")][::order]
        out = tmp_path / "out.tif"
        with pytest.raises(RuntimeError, match="leaves out 1 of 2 sources") as caught:
            merge_rasters(paths, str(out), method=method)
        left_out = paths[0] if method == "first" else paths[1]
        message = str(caught.value)
        assert repr(left_out) in message
        assert reason in message
        assert not out.exists()

    def test_no_cell_is_read_before(self, tmp_path, monkeypatch):
        """The headers settle it. The search for a no-data value reads the whole mosaic."""
        tiles = [
            write_raster(tmp_path / name, np.ones((4, 4), kind), (left, 4))
            for name, left, kind in (
                ("a.tif", 0, "int16"),
                ("b.tif", 8, "int16"),
                ("c.tif", 16, "float32"),
            )
        ]
        monkeypatch.setattr(merge_mod, "_settled_no_data", None)
        with pytest.raises(RuntimeError, match="leaves out 1 of 3"):
            merge_rasters(tiles, str(tmp_path / "out.tif"))

    @pytest.mark.filterwarnings("ignore:.*does not support heterogeneous")
    def test_a_credential_is_not_shown(self, tmp_path, monkeypatch):
        """The path of a source can be a signed URL."""
        good = write_raster(tmp_path / "a.tif", np.ones((4, 4), "int16"), (0, 4))
        bad = write_raster(tmp_path / "b.tif", np.ones((4, 4), "float32"), (4, 4))
        signed = "https://host/b.tif?X-Amz-Signature=hunter2"
        opened = merge_mod._open_source
        monkeypatch.setattr(
            merge_mod,
            "_open_source",
            lambda path, subject: opened(bad if path == signed else path, subject),
        )
        with pytest.raises(RuntimeError, match="leaves out 1 of 2") as caught:
            merge_rasters([good, signed], str(tmp_path / "out.tif"))
        assert "hunter2" not in str(caught.value)


class TestBandNamesAndMetadata:
    """The mosaic's bands carry the names and metadata that every tile agrees on."""

    NAMES = ("B04", "B08")
    METHODS = [method for method in merge_mod._MERGE_METHODS if method != "count"]

    @staticmethod
    def _tile(folder, name, left, names=NAMES, metadata=None, cells=None, epsg=4326):
        """Write a two-band 4x4 tile whose first column is `left`, on a shared grid."""
        cells = np.full((2, 4, 4), left, "int16") if cells is None else cells
        path = write_raster(folder / name, cells, (left, 4), epsg=epsg)
        raster = gdal.Open(path, gdal.GA_Update)
        for index, title in enumerate(names):
            band = raster.GetRasterBand(index + 1)
            band.SetDescription(title)
            band.SetMetadata(metadata or {"wavelength": str(600 + 200 * index)})
        band = raster = None
        return path

    @staticmethod
    def _read(path):
        """The names of a raster's two bands, and their metadata."""
        raster = gdal.Open(path)
        bands = [raster.GetRasterBand(index) for index in (1, 2)]
        return [b.GetDescription() for b in bands], [b.GetMetadata() for b in bands]

    @pytest.mark.parametrize("method", METHODS)
    def test_they_are_kept_when_gdal_drops_them(self, tmp_path, monkeypatch, method):
        """`BuildVRT` copies neither before GDAL 3.13, which the Windows ARM64 wheel predates."""
        build = gdal.BuildVRT

        def build_as_before_3_13(*args, **kwargs):
            mosaic = build(*args, **kwargs)
            for index in range(1, mosaic.RasterCount + 1):
                mosaic.GetRasterBand(index).SetDescription("")
                mosaic.GetRasterBand(index).SetMetadata({})
            return mosaic

        monkeypatch.setattr(gdal, "BuildVRT", build_as_before_3_13)
        tiles = [self._tile(tmp_path, "a.tif", 0), self._tile(tmp_path, "b.tif", 2)]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method=method)
        names, metadata = self._read(out)
        assert names == ["B04", "B08"]
        assert metadata == [{"wavelength": "600"}, {"wavelength": "800"}]

    @pytest.mark.parametrize("method", METHODS)
    def test_what_the_tiles_disagree_on_is_left_out(self, tmp_path, method):
        """A name or an item that is true of one tile only says nothing of the mosaic."""
        tiles = [
            self._tile(tmp_path, "a.tif", 0, ("B04", "red"), {"unit": "1", "day": "1"}),
            self._tile(
                tmp_path,
                "b.tif",
                2,
                ("B04", "nir"),
                {"unit": "1", "day": "2", "x": "y"},
            ),
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method=method)
        assert self._read(out) == (["B04", ""], [{"unit": "1"}, {"unit": "1"}])

    @pytest.mark.parametrize("method", ["last", "max"])
    def test_a_south_up_tile_has_a_say(self, tmp_path, method):
        """It is in the mosaic, so a name that it does not share is dropped."""
        tiles = [
            self._tile(tmp_path, "a.tif", 0),
            self._tile(tmp_path, "b.tif", 2, ("B04", "nir"), {"day": "2"}),
        ]
        raster = gdal.Open(tiles[1], gdal.GA_Update)
        raster.SetGeoTransform((2, 1, 0, 0, 0, 1))
        raster = None
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method=method)
        assert self._read(out) == (["B04", ""], [{}, {}])

    @pytest.mark.parametrize("method", ["first", "last", "sum"])
    def test_statistics_the_tiles_share_are_left_out(self, tmp_path, method):
        """Two tiles with the same mean overlap into a mosaic with another one."""
        cells = np.tile(np.array([0, 0, 9, 9], "int16"), (2, 4, 1))
        tiles = []
        for name, left in (("a.tif", 0), ("b.tif", 2)):
            tiles.append(self._tile(tmp_path, name, left, cells=cells))
            dataset = Dataset.read_file(tiles[-1])
            dataset.analysis.stats()
            dataset.close()
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method=method)
        merged = Dataset.read_file(out)
        expected = merged.io.read_array(band=0).mean()
        assert expected != cells.mean()
        assert merged.analysis.stats().iloc[0]["mean"] == pytest.approx(expected)

    @pytest.mark.parametrize("method", ["min", "max", "sum", "mean"])
    def test_a_reduction_leaves_out_what_describes_stored_values(
        self, tmp_path, method
    ):
        """It writes new cells and its own marker, without the variables of a tile."""
        stored = {"_FillValue": "3", "_Unsigned": "true", "VALID_MIN": "1"}
        stored |= {"grid_mapping": "crs_x", "cell_measures": "area: cell_area"}
        kept = {"units": "K", "wavelength": "600"}
        tiles = [
            self._tile(tmp_path, name, left, metadata={**stored, **kept})
            for name, left in (("a.tif", 0), ("b.tif", 2))
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method=method)
        assert self._read(out) == (["B04", "B08"], [kept, kept])

    def test_a_tally_keeps_the_names_only(self, tmp_path):
        """What describes the values of a tile, `flag_meanings` say, is untrue of a count."""
        flags = {"units": "K", "flag_values": "1 2", "flag_meanings": "good bad"}
        tiles = [
            self._tile(tmp_path, "a.tif", 0, metadata=flags),
            self._tile(tmp_path, "b.tif", 2, metadata=flags),
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method="count")
        assert self._read(out) == (["B04", "B08"], [{}, {}])

    @pytest.mark.parametrize("method", ["last", "min"])
    def test_a_netcdf_mosaic_keeps_its_crs(self, tmp_path, method):
        """`grid_mapping` names the CRS variable of the tile's own file, not the mosaic's."""
        tiles = [
            self._tile(
                tmp_path, name, left, metadata={"grid_mapping": "crs_x"}, epsg=32632
            )
            for name, left in (("a.tif", 0), ("b.tif", 2))
        ]
        out = str(tmp_path / "out.nc")
        merge_rasters(tiles, out, method=method)
        assert "32632" in gdal.Open(f'NETCDF:"{out}":Band1').GetProjection()


class TestBandCounts:
    """A reduction needs the same number of bands in every source (#2092)."""

    @staticmethod
    def _tiles(folder):
        """A tile of two bands, and one of a single band that overlaps it."""
        two = write_raster(folder / "two.tif", np.ones((2, 4, 4), "int16"), (0, 4))
        one = write_raster(folder / "one.tif", np.full((4, 4), 7, "int16"), (2, 4))
        return two, one

    @pytest.mark.parametrize("method", merge_mod._REDUCE_METHODS)
    @pytest.mark.parametrize("order", [1, -1], ids=["two first", "one first"])
    def test_another_number_of_bands_raises(self, tmp_path, method, order):
        """The single band was spread over both, or the call failed on an array shape."""
        tiles = self._tiles(tmp_path)[::order]
        out = tmp_path / "out.tif"
        with pytest.raises(ValueError, match="same number of bands") as caught:
            merge_rasters(tiles, str(out), method=method)
        message = str(caught.value)
        counts = [gdal.Open(tile).RasterCount for tile in tiles]
        assert f"has {counts[1]}, the first source has {counts[0]}" in message
        assert Path(tiles[1]).name in message
        assert not out.exists()

    def test_the_message_hides_a_credential(self, tmp_path, monkeypatch):
        """The path of a source can be a signed URL."""
        two, one = self._tiles(tmp_path)
        signed = "https://host/one.tif?X-Amz-Signature=hunter2"
        opened = merge_mod._open_source
        monkeypatch.setattr(
            merge_mod,
            "_open_source",
            lambda path, subject: opened(one if path == signed else path, subject),
        )
        with pytest.raises(ValueError, match="same number of bands") as caught:
            merge_rasters([two, signed], str(tmp_path / "out.tif"), method="min")
        assert "hunter2" not in str(caught.value)


class TestPackedSources:
    """A reduction combines the values that packed tiles decode to (#2091)."""

    @staticmethod
    def _tile(
        folder, name, cells, scale=1.0, offset=0.0, no_data=-1, epsg=4326, left=0
    ):
        """Write `cells`, stored counts of one row or more, with their packing."""
        path = write_raster(
            folder / name, np.atleast_2d(cells), (left, 2), nodata=no_data, epsg=epsg
        )
        raster = gdal.Open(path, gdal.GA_Update)
        for index in range(1, raster.RasterCount + 1):
            band = raster.GetRasterBand(index)
            band.SetScale(scale)
            band.SetOffset(offset)
            band.SetMetadata({"units": "K"})
        band = raster = None
        return path

    @pytest.mark.parametrize(
        "method, expected",
        [("min", 6.0), ("max", 6.02), ("sum", 12.02), ("mean", 6.01), ("count", 2)],
    )
    def test_the_decoded_values_are_combined(self, tmp_path, method, expected):
        """The offset of 5 is in the sum of two tiles twice, and the mosaic is not packed."""
        tiles = [
            self._tile(tmp_path, name, np.full((2, 2), count, "int16"), 0.01, 5.0)
            for name, count in (("a.tif", 100), ("b.tif", 102))
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method=method)
        merged = Dataset.read_file(out)
        assert merged.io.read_array() == pytest.approx(np.full((2, 2), expected))
        assert (merged.bands.scale, merged.bands.offset) == ([1.0], [0])

    def test_each_tile_is_decoded_with_its_own_packing(self, tmp_path):
        """`50` at a scale of 0.1 is more than `100` at a scale of 0.01."""
        tiles = [
            self._tile(tmp_path, "a.tif", np.array([[100, -1]], "int16"), 0.01),
            self._tile(tmp_path, "b.tif", np.array([[50, 50]], "int16"), 0.1),
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method="min")
        merged = Dataset.read_file(out).io.read_array()
        assert merged == pytest.approx(np.array([[1.0, 5.0]]))

    @pytest.mark.parametrize("order", [1, -1], ids=["west first", "east first"])
    @pytest.mark.parametrize(
        "west, east",
        [
            ((100, "int16", 0.01), (200, "int16", 0.1)),
            ((100, "int16", 0.01), (20, "int16", 1.0)),
            ((1, "int16", 1.0), (20, "float32", 1.0)),
        ],
        ids=["another scale", "not packed", "another type"],
    )
    def test_the_mosaic_covers_every_tile(self, tmp_path, west, east, order):
        """GDAL skips a tile unlike the first, and the part of it outside was cut off."""
        tiles = [
            self._tile(tmp_path, name, np.full((1, 2), count, kind), scale, left=left)
            for name, left, (count, kind, scale) in (
                ("w.tif", 0, west),
                ("e.tif", 1, east),
            )
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles[::order], out, method="max")
        merged = Dataset.read_file(out)
        assert merged.io.read_array() == pytest.approx(np.array([[1.0, 20.0, 20.0]]))
        assert merged.geotransform[0] == 0

    @pytest.mark.parametrize("method", ["last", "min"])
    def test_the_warning_about_markers_names_the_line_of_the_caller(
        self, tmp_path, recwarn, method
    ):
        """It is for whoever chose the tiles, not for a line of the package."""
        tiles = [
            self._tile(tmp_path, name, np.array([[7, gap]], "int16"), no_data=gap)
            for name, gap in (("a.tif", -1), ("b.tif", -2))
        ]
        merge_rasters(tiles, str(tmp_path / "out.tif"), method=method)
        blamed = [w.filename for w in recwarn if "disagree" in str(w.message)]
        assert blamed == [__file__]

    def test_markers_that_are_not_used_are_not_compared(self, tmp_path, recwarn):
        """Each tile goes by its own, and the mosaic declares neither of the two."""
        tiles = [
            self._tile(
                tmp_path, name, np.array([[100, gap]], "int16"), 0.01, no_data=gap
            )
            for name, gap in (("a.tif", -1), ("b.tif", -2))
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method="max")
        assert np.isnan(Dataset.read_file(out).no_data_value[0])
        assert not [w for w in recwarn if "disagree" in str(w.message)]

    def test_each_band_is_decoded_with_its_own_packing(self, tmp_path):
        """One band of a file can be packed and the next one not."""
        tile = self._tile(tmp_path, "a.tif", np.full((2, 2, 2), 100, "int16"))
        raster = gdal.Open(tile, gdal.GA_Update)
        raster.GetRasterBand(2).SetScale(0.01)
        raster = None
        out = str(tmp_path / "out.tif")
        merge_rasters([tile], out, method="max")
        merged = Dataset.read_file(out).io.read_array()
        assert merged[:, 0, 0] == pytest.approx([100.0, 1.0])

    @pytest.mark.parametrize("method", ["min", "max", "sum", "mean"])
    def test_an_inherited_marker_does_not_hide_a_decoded_value(self, tmp_path, method):
        """The count `1000` decodes to 0.0, which is the no-data value of the counts."""
        cells = np.array([[1000, 2000, 0]], "uint16")
        tile = self._tile(tmp_path, "a.tif", cells, 0.0001, -0.1, no_data=0)
        out = str(tmp_path / "out.tif")
        merge_rasters([tile], out, method=method)
        merged = Dataset.read_file(out)
        values = merged.io.read_array(masked=True)
        assert values.mask.tolist() == [[False, False, True]]
        assert values.compressed() == pytest.approx([0.0, 0.1])
        assert np.isnan(merged.no_data_value[0])

    @pytest.mark.parametrize(
        "packing, no_data, expected",
        [((0.1, 0.0), {"no_data_value": -5}, -5), ((1.0, 0.0), {}, -1)],
        ids=["named by the caller", "not packed"],
    )
    def test_any_other_marker_is_kept(self, tmp_path, packing, no_data, expected):
        """The caller means a value of the mosaic, and counts that are values keep theirs."""
        tile = self._tile(tmp_path, "a.tif", np.array([[7, -1]], "int16"), *packing)
        out = str(tmp_path / "out.tif")
        merge_rasters([tile], out, method="min", **no_data)
        merged = Dataset.read_file(out)
        assert merged.no_data_value == (expected,)
        assert merged.io.read_array(masked=True).mask.tolist() == [[False, True]]

    @pytest.mark.parametrize("options", [{}, {"dst_crs": 32633}])
    def test_the_unit_is_kept(self, tmp_path, options):
        """The cells hold what `units` names, reprojected or not."""
        cells = np.full((2, 2), 100, "int16")
        tile = self._tile(tmp_path, "a.tif", cells, 0.01, epsg=32632)
        out = str(tmp_path / "out.tif")
        merge_rasters([tile], out, method="max", **options)
        merged = gdal.Open(out)
        assert merged.GetRasterBand(1).GetMetadataItem("units") == "K"
        assert np.nanmax(merged.ReadAsArray()) == pytest.approx(1.0)


class TestMasksThatCameWithAFile:
    """A mask in a source file is passed on to the mosaic, as it was before #2054."""

    @pytest.mark.filterwarnings("ignore:.*use every value:UserWarning")
    @pytest.mark.parametrize(
        "grid",
        [_UPRIGHT, _ROTATED, (0, 10, 0, 0, 0, 10)],
        ids=["north-up", "rotated", "south-up"],
    )
    def test_the_masked_cells_stay_masked(self, tmp_path, grid):
        """Two tiles of one grid, 25 cells masked in each, give a mosaic with 50."""
        sources = []
        for index in range(2):
            path = str(tmp_path / f"{index}.tif")
            raster = gdal.GetDriverByName("GTiff").Create(
                path, 32, 32, 1, gdal.GDT_Byte
            )
            raster.SetProjection(sr_from_epsg(32633).ExportToWkt())
            raster.SetGeoTransform(tuple(GeoTransform(*grid).translated(32 * index, 0)))
            raster.GetRasterBand(1).WriteArray(
                np.resize(np.arange(256, dtype="uint8"), (32, 32))
            )
            raster.CreateMaskBand(gdal.GMF_PER_DATASET)
            valid = np.full((32, 32), 255, dtype="uint8")
            valid[5:10, 5:10] = 0
            raster.GetRasterBand(1).GetMaskBand().WriteArray(valid)
            raster = None
            sources.append(path)
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out)
        assert Dataset.read_file(out).io.read_array(masked=True).mask.sum() == 50

    @pytest.mark.parametrize(
        "code, n",
        [
            (gdal.GDT_Int32, np.inf),
            (gdal.GDT_Int32, -np.inf),
            (gdal.GDT_Byte, 300),
            (gdal.GDT_Float32, 1e40),
        ],
    )
    def test_an_n_the_band_cannot_hold_leaves_the_mask_alone(self, tmp_path, code, n):
        """GDAL ignores a mask once it has a value to skip, even one that no cell can hold."""
        sources = []
        for name, value, valid in (("a.tif", 1, 255), ("b.tif", 2, 0)):
            path = str(tmp_path / name)
            raster = gdal.GetDriverByName("GTiff").Create(path, 2, 1, 1, code)
            raster.SetProjection(sr_from_epsg(32633).ExportToWkt())
            raster.SetGeoTransform((0, 1, 0, 1, 0, -1))
            raster.GetRasterBand(1).WriteArray(np.array([[value, value]]))
            raster.CreateMaskBand(gdal.GMF_PER_DATASET)
            mask = np.array([[255, valid]], dtype="uint8")
            raster.GetRasterBand(1).GetMaskBand().WriteArray(mask)
            raster = None
            sources.append(path)
        out = str(tmp_path / "out.tif")
        merge_rasters(sources, out, n=n)
        assert Dataset.read_file(out).io.read_array().tolist() == [[2, 1]]

    def test_a_masked_hole_is_marked_after_reprojecting(self, tmp_path):
        """The box is full to its edges here, so the only gap is the hole of the file's mask."""
        path = str(tmp_path / "hole.tif")
        raster = gdal.GetDriverByName("GTiff").Create(path, 64, 64, 1, gdal.GDT_Byte)
        raster.SetProjection(sr_from_epsg(4326).ExportToWkt())
        raster.SetGeoTransform((10, 0.01, 0, 1, 0, -0.01))
        raster.GetRasterBand(1).Fill(5)
        raster.CreateMaskBand(gdal.GMF_PER_DATASET)
        valid = np.full((64, 64), 255, dtype="uint8")
        valid[20:40, 20:40] = 0
        raster.GetRasterBand(1).GetMaskBand().WriteArray(valid)
        raster = None
        out = str(tmp_path / "out.tif")
        merge_rasters([path], out, dst_crs=3857)
        cells = Dataset.read_file(out).io.read_array(masked=True)
        assert cells.mask[30, 30]
        assert set(np.unique(cells.compressed()).tolist()) == {5}


_REDUCED = ("min", "max", "sum", "mean")
_NAN = float("nan")


class TestSettledNoData:
    """What a merge declares, and what the cells hold that no tile covers (#2115).

    Every way to merge is asked the same questions, over tiles of counts below 9 that leave no
    gap or one of two columns. The answers were read off the code before the marker, the fill
    and the data type were settled in one place.
    """

    @staticmethod
    def _tiles(folder, declared, packed, left):
        """Two int16 tiles of 2 x 2 cells, the second one starting at `left`."""
        paths = []
        for name, cells, west in (
            ("west.tif", [[1, 2], [3, 4]], 0),
            ("east.tif", [[5, 6], [7, 8]], left),
        ):
            path = write_raster(
                folder / name, np.array(cells, "int16"), (west, 2), nodata=declared
            )
            if packed:
                raster = gdal.Open(path, gdal.GA_Update)
                raster.GetRasterBand(1).SetScale(0.5)
                raster.GetRasterBand(1).SetOffset(10.0)
                raster = None
            paths.append(path)
        return paths

    @pytest.mark.parametrize(
        "method, packed, declared, asked, gapless, gapped, gap",
        [
            (method, packed, declared, asked, *answer)
            for methods, packings, declared, asked, answer in (
                (("first", "last"), (False, True), None, {}, (None, -9999, -9999)),
                (("first", "last"), (False, True), -5, {}, (-5, -5, -5)),
                (_REDUCED, (False, True), None, {}, (_NAN, _NAN, _NAN)),
                (_REDUCED, (False,), -5, {}, (-5, -5, -5)),
                (_REDUCED, (True,), -5, {}, (_NAN, _NAN, _NAN)),
                (("count",), (False, True), None, {}, (None, None, 0)),
                (("count",), (False, True), -5, {}, (None, None, 0)),
                (("last", "max"), (True,), -5, {"no_data_value": -7}, (-7, -7, -7)),
                (("last",), (False,), -5, {"no_data_value": None}, (None, None, -5)),
                (("last",), (False,), None, {"no_data_value": None}, (None, None, 0)),
                (("max",), (False,), -5, {"no_data_value": None}, (None, None, _NAN)),
                (("last",), (False,), None, {"init": 30}, (None, 30, 30)),
                (
                    ("last",),
                    (False,),
                    -5,
                    {"no_data_value": -7, "init": 30},
                    (-7, -7, 30),
                ),
            )
            for method in methods
            for packed in packings
        ],
    )
    def test_a_mosaic(
        self, tmp_path, method, packed, declared, asked, gapless, gapped, gap
    ):
        """The marker of a mosaic without a gap, and the marker and fill of one with a gap."""
        out = str(tmp_path / "out.tif")
        for left, expected in ((2, gapless), (4, gapped)):
            tiles = self._tiles(tmp_path, declared, packed, left)
            merge_rasters(tiles, out, method=method, **asked)
            mosaic = gdal.Open(out)
            band = mosaic.GetRasterBand(1)
            marker, cells = band.GetNoDataValue(), band.ReadAsArray()
            band = mosaic = None
            assert marker == pytest.approx(expected, nan_ok=True)
        assert cells[:, 2:4] == pytest.approx(np.full((2, 2), gap), nan_ok=True)

    @pytest.mark.parametrize("packed", [False, True])
    @pytest.mark.parametrize("declared", [None, -5])
    def test_a_stack(self, tmp_path, packed, declared):
        """A stack has no uncovered cell, so it declares what its files do or nothing."""
        files = self._tiles(tmp_path, declared, packed, 0)
        stacked = stack_bands(files, path=tmp_path / "out.tif")
        assert stacked.no_data_value == (declared, declared)
        assert stacked.io.read_array(unpack=False).ravel().tolist() == [*range(1, 9)]

    @pytest.mark.parametrize(
        "method, expected",
        [
            ("max", [[10, 20], [3, 40]]),
            ("sum", [[11, 20], [3, 44]]),
            ("count", [[2, 1], [1, 2]]),
            ("mean", [[5.5, 20], [3, 22]]),
        ],
    )
    @pytest.mark.parametrize("sign", [1, -1])
    def test_a_reduction_skips_an_infinite_n(self, tmp_path, method, expected, sign):
        """An infinity is no marker, but a source can hold it, and `n` can name it."""
        gap = sign * np.inf
        tiles = [
            write_raster(tmp_path / name, np.array(cells, "float32"), (0, 2))
            for name, cells in (
                ("a.tif", [[1, gap], [3, 4]]),
                ("b.tif", [[10, 20], [gap, 40]]),
            )
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method=method, n=gap)
        assert Dataset.read_file(out).io.read_array().tolist() == expected

    @pytest.mark.parametrize("method", ["first", "last"])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("sign", [1, -1])
    def test_a_composite_skips_an_infinite_n(self, tmp_path, method, dtype, sign):
        """The tile below shows through, and a hole in both tiles takes the marker (#2133)."""
        gap = sign * np.inf
        below, above = (
            write_raster(tmp_path / name, np.array(cells, dtype), (0, 2))
            for name, cells in (
                ("below.tif", [[1, 2], [gap, 4]]),
                ("above.tif", [[gap, 20], [gap, 40]]),
            )
        )
        tiles = [below, above] if method == "last" else [above, below]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method=method, n=gap)
        merged = Dataset.read_file(out)
        assert merged.io.read_array().tolist() == [[1, 20], [-9999, 40]]
        assert merged.no_data_value == (-9999,)

    @pytest.mark.parametrize("n", [99, np.inf])
    @pytest.mark.parametrize(
        "method, expected",
        [
            ("last", [[[1, 3]], [[5, 6]]]),
            ("max", [[[2, 3]], [[7, 8]]]),
            ("sum", [[[3, 3]], [[12, 14]]]),
            ("count", [[[2, 1]], [[2, 2]]]),
            ("mean", [[[1.5, 3]], [[6, 7]]]),
        ],
    )
    def test_each_band_skips_its_own_cells(self, tmp_path, n, method, expected):
        """The second band is read where only the first holds `n`, and the first is not."""
        tiles = [
            write_raster(tmp_path / name, np.array(cells, "float32"), (0, 1))
            for name, cells in (
                ("a.tif", [[[2, 3]], [[7, 8]]]),
                ("b.tif", [[[1, n]], [[5, 6]]]),
            )
        ]
        out = str(tmp_path / "out.tif")
        merge_rasters(tiles, out, method=method, n=n)
        assert Dataset.read_file(out).io.read_array().tolist() == expected

    def test_a_collection_skips_an_infinite_n(self, tmp_path):
        """`DatasetCollection.merge` hands its `n` to the same code."""
        tiles = [
            write_raster(tmp_path / name, np.array(cells, "float32"), (0, 1))
            for name, cells in (("a.tif", [[1, 2]]), ("b.tif", [[np.inf, 20]]))
        ]
        out = tmp_path / "out.tif"
        DatasetCollection.from_files(tiles).merge(out, n=np.inf)
        assert Dataset.read_file(out).io.read_array().tolist() == [[1, 20]]

    @pytest.mark.parametrize(
        "asked", [{}, {"no_data_value": None}, {"no_data_value": _NAN}]
    )
    def test_a_tally_drops_a_marker_silently(self, tmp_path, recwarn, asked):
        """An inherited one was not asked for, and the other two would mask no count."""
        tiles = self._tiles(tmp_path, -5, False, 4)
        merge_rasters(tiles, str(tmp_path / "out.tif"), method="count", **asked)
        assert not [w for w in recwarn if "is dropped" in str(w.message)]

    @pytest.mark.parametrize(
        "declared, asked, message",
        [
            ((-5, -6), {}, "disagree"),
            ((-5, -5), {"method": "count", "no_data_value": 9}, "is dropped"),
            ((-5, -5), {"no_data_value": 1e300}, "cannot be stored"),
            ((_NAN, _NAN), {}, "cannot store"),
            ((None, None), {"init": 1}, "cannot mark"),
            ((None, None), {}, "use every value"),
        ],
    )
    def test_a_warning_names_the_line_of_the_caller(
        self, tmp_path, recwarn, declared, asked, message
    ):
        """The last four named a line of `merge.py`, which counted the frames wrong."""
        cells = np.arange(256, dtype="uint8").reshape(16, 16)
        if message != "use every value":
            cells = cells[:2, :2].astype("int16")
        tiles = [
            write_raster(tmp_path / name, cells, corner, nodata=marker)
            for name, corner, marker in zip(
                ("a.tif", "b.tif"), ((0, 0), (20, 20)), declared
            )
        ]
        merge_rasters(tiles, str(tmp_path / "out.tif"), **asked)
        blamed = [w.filename for w in recwarn if message in str(w.message)]
        assert blamed == [__file__]

    def test_the_warning_of_a_stack_names_the_line_of_the_caller(
        self, tmp_path, recwarn
    ):
        """`stack_bands` is a frame of its own, so this one named `merge.py` as well."""
        files = [
            write_raster(tmp_path / name, np.ones((2, 2)), (0, 2), nodata=marker)
            for name, marker in (("a.tif", -5), ("b.tif", -6))
        ]
        stack_bands(files)
        blamed = [w.filename for w in recwarn if "disagree" in str(w.message)]
        assert blamed == [__file__]
