"""Smoke tests for the `pyramids` raster-analysis CLI commands.

Each command in :mod:`pyramids.cli_dataset_analysis` is a thin wrapper over a
`Dataset` analysis method; these tests pin the wiring: exit codes, the written
artifact (raster / vector / CSV) or the JSON shape, and the one-line-error
contract for expected user mistakes.
"""

from __future__ import annotations

import json
import os

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from pyramids.base.georeference import GeoReference
from pyramids.cli import main
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection

pytestmark = pytest.mark.core

_GEO = GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326)


def _assert_one_line_error(rc: int, err: str) -> None:
    """Assert a handler exited 1 with a clean one-line error (no traceback).

    Args:
        rc: The return code from :func:`pyramids.cli.main`.
        err: The captured stderr text.
    """
    assert rc == 1, f"expected exit 1, got {rc}"
    assert err.startswith("error: "), f"stderr not a clean error line: {err!r}"
    assert "Traceback" not in err, "a traceback leaked to the user"
    assert "unexpected failure" not in err, (
        f"expected-error path leaked into the internal-bug branch: {err!r}"
    )


@pytest.fixture
def ramp(tmp_path) -> str:
    """An 8x8 float32 ramp (0..63) GeoTIFF on EPSG:4326 with nodata -9999.

    Returns:
        str: Path to the written raster.
    """
    path = str(tmp_path / "ramp.tif")
    Dataset.from_array(
        np.arange(64, dtype="float32").reshape(8, 8),
        no_data_value=-9999.0,
        geo_ref=_GEO,
    ).io.to_file(path)
    return path


@pytest.fixture
def gaps(tmp_path) -> str:
    """An 8x8 ramp with one no-data gap at cell (0, 0).

    Returns:
        str: Path to the written raster.
    """
    arr = np.arange(64, dtype="float32").reshape(8, 8)
    arr[0, 0] = -9999.0
    path = str(tmp_path / "gaps.tif")
    Dataset.from_array(arr, no_data_value=-9999.0, geo_ref=_GEO).io.to_file(path)
    return path


@pytest.fixture
def target(tmp_path) -> str:
    """An 8x8 int raster whose only non-zero (target) cell is (4, 4).

    Returns:
        str: Path to the written raster.
    """
    arr = np.zeros((8, 8), dtype="int32")
    arr[4, 4] = 1
    path = str(tmp_path / "target.tif")
    Dataset.from_array(arr, geo_ref=_GEO).io.to_file(path)
    return path


@pytest.fixture
def zones(tmp_path) -> str:
    """One polygon covering the raster's lower-left quadrant, on EPSG:4326.

    Returns:
        str: Path to the written GeoJSON.
    """
    fc = FeatureCollection(
        gpd.GeoDataFrame({"zone": ["a"]}, geometry=[box(0, 0, 4, 4)], crs="EPSG:4326")
    )
    path = str(tmp_path / "zones.geojson")
    fc.to_file(path)
    return path


@pytest.fixture
def kelvin(tmp_path) -> str:
    """A 2x2 Kelvin raster with its band unit labelled ``K``.

    Returns:
        str: Path to the written raster.
    """
    ds = Dataset.from_array(
        np.array([[273.15, 283.15], [293.15, 303.15]]),
        geo_ref=GeoReference(top_left_corner=(0, 2), cell_size=1.0, epsg=4326),
    )
    ds.bands.band_units = ["K"]
    path = str(tmp_path / "kelvin.tif")
    ds.io.to_file(path)
    return path


@pytest.fixture
def pan_pair(tmp_path) -> tuple[str, str]:
    """A 3-band multispectral raster and a finer 1-band pan raster, co-located.

    Returns:
        tuple[str, str]: ``(multispectral_path, pan_path)``.
    """
    rng = np.random.default_rng(0)
    geo_ms = GeoReference(top_left_corner=(31.0, 30.0), cell_size=0.01, epsg=4326)
    geo_pan = GeoReference(top_left_corner=(31.0, 30.0), cell_size=0.0025, epsg=4326)
    ms_path = str(tmp_path / "ms.tif")
    pan_path = str(tmp_path / "pan.tif")
    Dataset.from_array(
        rng.integers(0, 4000, size=(3, 32, 32)).astype("uint16"),
        geo_ref=geo_ms,
        no_data_value=None,
    ).io.to_file(ms_path)
    Dataset.from_array(
        rng.integers(0, 4000, size=(128, 128)).astype("uint16"),
        geo_ref=geo_pan,
        no_data_value=None,
    ).io.to_file(pan_path)
    return ms_path, pan_path


class TestBadBandIsACleanError:
    """A `--band` outside the raster's range is a clean user error, not an internal bug.

    The five focal/terrain verbs route through `dataset/ops/_focal.py`, which indexed
    `no_data_value[band]` with no range check — a bad `--band` raised `IndexError` and fell
    through to the `unexpected failure:` branch reserved for genuine internal bugs (#1972).
    A table-driven test over the five verbs is the right fitness function: a static source
    scan cannot tell this live defect apart from the sibling modules that are merely
    inconsistent.
    """

    @pytest.mark.parametrize(
        "verb", ["slope", "aspect", "hillshade", "focal-mean", "focal-std"]
    )
    def test_out_of_range_band_is_clean_error(self, verb, ramp, tmp_path, capsys):
        """`--band 9` on a 1-band raster exits 1 with `error:`, never `unexpected failure:`."""
        out = str(tmp_path / f"{verb}.tif")
        rc = main(["raster", verb, ramp, out, "--band", "9"])
        err = capsys.readouterr().err
        _assert_one_line_error(rc, err)
        assert "out of range" in err, f"the error should describe the bad band: {err!r}"


class TestProximity:
    """`pyramids proximity`."""

    def test_distance_to_target(self, target, tmp_path, capsys):
        """The target cell reads 0 and a two-cell offset reads 2 in PIXEL units."""
        out = str(tmp_path / "prox.tif")
        rc = main(["raster", "proximity", target, out, "--distance-units", "PIXEL"])
        assert rc == 0, capsys.readouterr().err
        dist = Dataset.read_file(out).io.read_array()
        assert float(dist[4, 4]) == 0.0, "target cell must be distance 0"
        assert float(dist[4, 6]) == pytest.approx(2.0), "two cells away must be 2"

    def test_negative_max_distance_errors(self, target, tmp_path, capsys):
        """A negative --max-distance is a clean one-line error."""
        out = str(tmp_path / "prox.tif")
        rc = main(["raster", "proximity", target, out, "--max-distance", "-1"])
        _assert_one_line_error(rc, capsys.readouterr().err)


class TestCluster:
    """`pyramids cluster`."""

    def test_labels_and_count_json(self, ramp, tmp_path, capsys):
        """A label raster is written and --json reports a positive cluster count."""
        out = str(tmp_path / "clust.tif")
        rc = main(
            ["raster", "cluster", ramp, out, "--lower", "2", "--upper", "40", "--json"]
        )
        payload = json.loads(capsys.readouterr().out)
        assert rc == 0, "cluster must exit 0"
        assert payload["output"] == out, "JSON must name the output"
        assert payload["count"] >= 1, "there must be at least one cluster"
        assert Dataset.read_file(out).shape[-2:] == (8, 8), "labels keep the grid"

    def test_overwrite_without_flag_errors(self, ramp, tmp_path, capsys):
        """Writing over an existing file without --overwrite is refused."""
        out = str(tmp_path / "clust.tif")
        open(out, "w").close()
        rc = main(["raster", "cluster", ramp, out, "--lower", "2", "--upper", "40"])
        _assert_one_line_error(rc, capsys.readouterr().err)

    def test_labels_and_count_plain(self, ramp, tmp_path, capsys):
        """Without --json the label raster is written and a count line is printed."""
        out = str(tmp_path / "clust.tif")
        rc = main(["raster", "cluster", ramp, out, "--lower", "2", "--upper", "40"])
        captured = capsys.readouterr()
        assert rc == 0, captured.err
        assert "cluster label(s)" in captured.out, "plain branch must report the count"
        assert Dataset.read_file(out).shape[-2:] == (8, 8), "labels keep the grid"


class TestZonalStats:
    """`pyramids zonal-stats`."""

    def test_json_records(self, ramp, zones, capsys):
        """--json emits one record per zone with the requested stats."""
        rc = main(
            ["raster", "zonal-stats", ramp, zones, "--stats", "mean", "count", "--json"]
        )
        records = json.loads(capsys.readouterr().out)
        assert rc == 0, "zonal-stats must exit 0"
        assert len(records) == 1, "one zone, one record"
        assert "mean" in records[0], "mean stat missing"
        assert "count" in records[0], "count stat missing"
        assert records[0]["count"] == pytest.approx(16.0), "4x4 quadrant = 16 cells"

    def test_csv_output(self, ramp, zones, tmp_path, capsys):
        """--output writes a CSV carrying the stat column."""
        out = str(tmp_path / "z.csv")
        rc = main(
            ["raster", "zonal-stats", ramp, zones, "--stats", "mean", "--output", out]
        )
        assert rc == 0, capsys.readouterr().err
        assert os.path.exists(out), "CSV not written"
        assert "mean" in open(out).read(), "CSV missing the mean column"

    def test_unknown_stat_errors(self, ramp, zones, capsys):
        """An unknown stat name is a clean one-line error."""
        rc = main(["raster", "zonal-stats", ramp, zones, "--stats", "median"])
        _assert_one_line_error(rc, capsys.readouterr().err)

    def test_out_of_range_band_clean_error(self, ramp, zones, capsys):
        """An out-of-range --band is a clean user error, not 'unexpected failure'."""
        rc = main(
            ["raster", "zonal-stats", ramp, zones, "--stats", "mean", "--band", "99"]
        )
        err = capsys.readouterr().err
        _assert_one_line_error(rc, err)
        assert "unexpected failure" not in err, (
            f"band error must be mapped cleanly: {err!r}"
        )

    def test_prints_table(self, ramp, zones, capsys):
        """Without --output or --json, the records are printed one per line."""
        rc = main(["raster", "zonal-stats", ramp, zones, "--stats", "mean", "count"])
        captured = capsys.readouterr()
        assert rc == 0, captured.err
        assert "'count'" in captured.out, "printed record must carry the stat keys"

    def test_reprojects_zones_to_raster_crs(self, ramp, tmp_path, capsys):
        """Zones in a different CRS are reprojected onto the raster's CRS."""
        fc = gpd.GeoDataFrame(
            {"zone": ["a"]}, geometry=[box(0, 0, 4, 4)], crs="EPSG:4326"
        ).to_crs("EPSG:3857")
        zones_3857 = str(tmp_path / "zones_3857.geojson")
        FeatureCollection(fc).to_file(zones_3857)
        rc = main(
            ["raster", "zonal-stats", ramp, zones_3857, "--stats", "count", "--json"]
        )
        records = json.loads(capsys.readouterr().out)
        assert rc == 0, "reprojection branch must still exit 0"
        assert records[0]["count"] == pytest.approx(16.0), "4x4 quadrant = 16 cells"


class TestMatchHistogram:
    """`pyramids match-histogram`."""

    def test_match_writes_raster(self, ramp, tmp_path, capsys):
        """The matched raster shares the source grid and exists."""
        reference = str(tmp_path / "ref.tif")
        Dataset.from_array(
            np.arange(64, dtype="float32").reshape(8, 8) * 0.5, geo_ref=_GEO
        ).io.to_file(reference)
        out = str(tmp_path / "mh.tif")
        rc = main(["raster", "match-histogram", ramp, reference, out])
        assert rc == 0, capsys.readouterr().err
        assert Dataset.read_file(out).shape[-2:] == (8, 8), "grid must be preserved"

    def test_zero_bins_errors(self, ramp, tmp_path, capsys):
        """--bins 0 is a clean one-line error."""
        reference = str(tmp_path / "ref.tif")
        Dataset.from_array(
            np.arange(64, dtype="float32").reshape(8, 8) * 0.5, geo_ref=_GEO
        ).io.to_file(reference)
        out = str(tmp_path / "mh.tif")
        rc = main(["raster", "match-histogram", ramp, reference, out, "--bins", "0"])
        _assert_one_line_error(rc, capsys.readouterr().err)


class TestPercentileStretch:
    """`pyramids percentile-stretch`."""

    def test_stretch_into_unit_range(self, ramp, tmp_path, capsys):
        """The stretched output lies within [0, 1]."""
        out = str(tmp_path / "ps.tif")
        rc = main(
            [
                "raster",
                "percentile-stretch",
                ramp,
                out,
                "--lower",
                "0",
                "--upper",
                "100",
            ]
        )
        assert rc == 0, capsys.readouterr().err
        values = Dataset.read_file(out).io.read_array()
        assert float(values.min()) >= 0.0, "stretched minimum below 0"
        assert float(values.max()) <= 1.0, "stretched maximum above 1"

    def test_equal_percentiles_error(self, ramp, tmp_path, capsys):
        """Equal lower/upper percentiles are a clean one-line error."""
        out = str(tmp_path / "ps.tif")
        rc = main(
            [
                "raster",
                "percentile-stretch",
                ramp,
                out,
                "--lower",
                "50",
                "--upper",
                "50",
            ]
        )
        _assert_one_line_error(rc, capsys.readouterr().err)


class TestPanSharpen:
    """`pyramids pan-sharpen`."""

    def test_fuse_to_pan_resolution(self, pan_pair, tmp_path, capsys):
        """The fused raster is at the pan resolution with one band per spectral band."""
        ms_path, pan_path = pan_pair
        out = str(tmp_path / "fused.tif")
        rc = main(["raster", "pan-sharpen", ms_path, pan_path, out])
        assert rc == 0, capsys.readouterr().err
        fused = Dataset.read_file(out)
        assert (fused.rows, fused.columns, fused.band_count) == (128, 128, 3)

    def test_unknown_algorithm_errors(self, pan_pair, tmp_path, capsys):
        """An unsupported --algorithm is a clean one-line error."""
        ms_path, pan_path = pan_pair
        out = str(tmp_path / "fused.tif")
        rc = main(
            ["raster", "pan-sharpen", ms_path, pan_path, out, "--algorithm", "nope"]
        )
        _assert_one_line_error(rc, capsys.readouterr().err)


class TestFillna:
    """`pyramids fillna`."""

    def test_fills_gap(self, gaps, tmp_path, capsys):
        """The gap cell takes the fill value in the output."""
        out = str(tmp_path / "filled.tif")
        rc = main(["raster", "fillna", gaps, out, "--value", "0"])
        assert rc == 0, capsys.readouterr().err
        assert float(Dataset.read_file(out).io.read_array()[0, 0]) == 0.0, (
            "gap not filled"
        )

    def test_overwrite_without_flag_errors(self, gaps, tmp_path, capsys):
        """Writing over an existing file without --overwrite is refused."""
        out = str(tmp_path / "filled.tif")
        open(out, "w").close()
        rc = main(["raster", "fillna", gaps, out, "--value", "0"])
        _assert_one_line_error(rc, capsys.readouterr().err)


class TestWhere:
    """`pyramids where`."""

    def test_keeps_selected_masks_rest(self, ramp, tmp_path, capsys):
        """Cells failing the condition become the raster's no-data value."""
        out = str(tmp_path / "where.tif")
        rc = main(["raster", "where", ramp, out, "--cond", "A > 30"])
        assert rc == 0, capsys.readouterr().err
        values = Dataset.read_file(out).io.read_array()
        assert float(values[0, 0]) == -9999.0, "unselected cell must be masked"
        assert float(values[7, 7]) == pytest.approx(63.0), "selected cell kept"

    def test_disallowed_condition_errors(self, ramp, tmp_path, capsys):
        """A condition outside the arithmetic whitelist is a clean one-line error."""
        out = str(tmp_path / "where.tif")
        rc = main(["raster", "where", ramp, out, "--cond", "__import__('os')"])
        _assert_one_line_error(rc, capsys.readouterr().err)

    def test_other_numeric_fills_unselected(self, ramp, tmp_path, capsys):
        """--other <number> fills the unselected cells with that constant."""
        out = str(tmp_path / "where.tif")
        rc = main(["raster", "where", ramp, out, "--cond", "A > 30", "--other", "5"])
        assert rc == 0, capsys.readouterr().err
        values = Dataset.read_file(out).io.read_array()
        assert float(values[0, 0]) == pytest.approx(5.0), "unselected cell must be 5"
        assert float(values[7, 7]) == pytest.approx(63.0), "selected cell kept"

    def test_other_nan_token(self, ramp, tmp_path, capsys):
        """--other nan is accepted and masks the unselected cells with NaN."""
        out = str(tmp_path / "where_nan.tif")
        rc = main(["raster", "where", ramp, out, "--cond", "A > 30", "--other", "nan"])
        assert rc == 0, capsys.readouterr().err
        values = Dataset.read_file(out).io.read_array()
        assert np.isnan(float(values[0, 0])), "unselected cell must be NaN"

    def test_other_none_token(self, ramp, tmp_path, capsys):
        """--other none is accepted (explicit NaN fill) and writes the raster."""
        out = str(tmp_path / "where_none.tif")
        rc = main(["raster", "where", ramp, out, "--cond", "A > 30", "--other", "none"])
        assert rc == 0, capsys.readouterr().err
        assert os.path.exists(out), "output must be written"

    def test_other_bad_token_errors(self, ramp, tmp_path, capsys):
        """A non-numeric --other that is neither nan nor none is a one-line error."""
        out = str(tmp_path / "where_bad.tif")
        rc = main(
            ["raster", "where", ramp, out, "--cond", "A > 30", "--other", "banana"]
        )
        _assert_one_line_error(rc, capsys.readouterr().err)


class TestConvertUnits:
    """`pyramids convert-units`."""

    def test_kelvin_to_celsius(self, kelvin, tmp_path, capsys):
        """A Kelvin raster converts to the expected Celsius values."""
        out = str(tmp_path / "celsius.tif")
        rc = main(["raster", "convert-units", kelvin, out, "--target", "celsius"])
        assert rc == 0, capsys.readouterr().err
        values = Dataset.read_file(out).io.read_array()
        assert values.tolist() == [[0.0, 10.0], [20.0, 30.0]], "bad conversion"

    def test_unsupported_target_errors(self, kelvin, tmp_path, capsys):
        """An unsupported --target unit is a clean one-line error."""
        out = str(tmp_path / "celsius.tif")
        rc = main(["raster", "convert-units", kelvin, out, "--target", "furlongs"])
        _assert_one_line_error(rc, capsys.readouterr().err)


class TestContour:
    """`pyramids contour`."""

    def test_interval_lines(self, ramp, tmp_path, capsys):
        """An interval traces LineString contours into the vector output."""
        out = str(tmp_path / "contours.geojson")
        rc = main(["raster", "contour", ramp, out, "--interval", "10"])
        assert rc == 0, capsys.readouterr().err
        lines = FeatureCollection.read_file(out)
        assert len(lines) > 0, "no contours produced"
        assert set(lines.geometry.geom_type.unique()) == {"LineString"}, "not lines"

    def test_non_positive_interval_errors(self, ramp, tmp_path, capsys):
        """A non-positive --interval is a clean one-line error."""
        out = str(tmp_path / "contours.geojson")
        rc = main(["raster", "contour", ramp, out, "--interval", "-1"])
        _assert_one_line_error(rc, capsys.readouterr().err)


class TestRasterTerrainAndFocal:
    """`pyramids raster slope|aspect|hillshade|focal-mean|focal-std|sieve` (#1900, #1904).

    Thin CLI exposure of the raster terrain + focal + sieve ops already on Dataset,
    matching the mesh CLI; the maths is covered by the engine unit tests.
    """

    def test_terrain_preserves_source_nodata(self, tmp_path):
        """A source nodata other than -9999 survives the array re-wrap (review M1)."""
        src = str(tmp_path / "dem.tif")
        Dataset.from_array(
            np.arange(64, dtype="float32").reshape(8, 8),
            no_data_value=-32768.0,
            geo_ref=GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326),
        ).io.to_file(src)
        for verb in ("slope", "aspect", "hillshade", "focal-mean", "focal-std"):
            out = str(tmp_path / f"{verb}.tif")
            assert main(["raster", verb, src, out]) == 0, verb
            nd = Dataset.read_file(out).no_data_value[0]
            assert nd == -32768.0, f"{verb} dropped the source nodata: declared {nd}"

    def test_terrain_uses_selected_band_nodata(self, tmp_path):
        """--band N declares band N's sentinel, not band 0's (review rr1 M1).

        The engine fills gaps with the selected band's no-data value, so the
        re-wrapped output must declare that same band's sentinel.
        """
        src = str(tmp_path / "mb.tif")
        Dataset.from_array(
            np.arange(32, dtype="float32").reshape(2, 4, 4),
            no_data_value=[-9999.0, -32768.0],
            geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
        ).io.to_file(src)
        for verb in ("slope", "aspect", "hillshade", "focal-mean", "focal-std"):
            out = str(tmp_path / f"{verb}.tif")
            assert main(["raster", verb, src, out, "--band", "1"]) == 0, verb
            nd = Dataset.read_file(out).no_data_value[0]
            assert nd == -32768.0, f"{verb} --band 1 declared band 0's nodata: {nd}"

    def test_slope_writes_a_raster(self, ramp, tmp_path):
        """slope writes a single-band raster on the source grid."""
        out = str(tmp_path / "slope.tif")
        assert main(["raster", "slope", ramp, out]) == 0
        back = Dataset.read_file(out)
        assert (back.rows, back.columns) == (8, 8)

    def test_slope_radians(self, ramp, tmp_path):
        """--units radians is accepted and forwarded."""
        out = str(tmp_path / "slope_rad.tif")
        assert main(["raster", "slope", ramp, out, "--units", "radians"]) == 0

    def test_aspect_writes_a_raster(self, ramp, tmp_path):
        """aspect writes a raster sharing the source grid."""
        out = str(tmp_path / "aspect.tif")
        assert main(["raster", "aspect", ramp, out]) == 0
        assert Dataset.read_file(out) is not None

    def test_hillshade_with_light_params(self, ramp, tmp_path):
        """hillshade accepts --azimuth/--altitude and writes a raster."""
        out = str(tmp_path / "hs.tif")
        assert (
            main(
                [
                    "raster",
                    "hillshade",
                    ramp,
                    out,
                    "--azimuth",
                    "300",
                    "--altitude",
                    "40",
                ]
            )
            == 0
        )
        assert Dataset.read_file(out) is not None

    def test_focal_mean_writes_a_raster(self, ramp, tmp_path):
        """focal-mean writes a smoothed raster on the source grid."""
        out = str(tmp_path / "fm.tif")
        assert main(["raster", "focal-mean", ramp, out, "--radius", "1"]) == 0
        back = Dataset.read_file(out)
        assert (back.rows, back.columns) == (8, 8)

    def test_focal_std_writes_a_raster(self, ramp, tmp_path):
        """focal-std writes a neighbourhood-std raster."""
        out = str(tmp_path / "fs.tif")
        assert main(["raster", "focal-std", ramp, out, "--radius", "1"]) == 0
        assert Dataset.read_file(out) is not None

    def test_sieve_writes_a_raster(self, ramp, tmp_path):
        """sieve drops small clumps and writes a raster."""
        out = str(tmp_path / "sieved.tif")
        assert main(["raster", "sieve", ramp, out, "--threshold", "2"]) == 0
        assert Dataset.read_file(out) is not None

    def test_sieve_requires_threshold(self, ramp, tmp_path):
        """--threshold is required; argparse rejects the call without it."""
        with pytest.raises(SystemExit):
            main(["raster", "sieve", ramp, str(tmp_path / "o.tif")])

    def test_slope_refuses_existing_output(self, ramp, tmp_path, capsys):
        """Without --overwrite, writing over an existing file is refused (non-zero exit)."""
        out = str(tmp_path / "slope.tif")
        assert main(["raster", "slope", ramp, out]) == 0
        rc = main(["raster", "slope", ramp, out])
        assert rc != 0, "a second write without --overwrite must fail"
        assert "already exists" in capsys.readouterr().err


class TestRasterGapParity:
    """#1918 — raster normalize / data-extent / fill-domain / extract-series /
    change-no-data / streamlines / set-metadata."""

    def test_normalize_writes_a_raster(self, ramp, tmp_path):
        """normalize rescales into 0..1 and writes a raster."""
        out = str(tmp_path / "norm.tif")
        assert main(["raster", "normalize", ramp, out]) == 0
        assert Dataset.read_file(out) is not None

    def test_data_extent_prints_a_bbox(self, ramp, capsys):
        """data-extent prints the map-space bbox of the data cells as JSON."""
        assert main(["raster", "data-extent", ramp, "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert "data_extent" in payload

    def test_fill_domain_writes_a_raster(self, ramp, tmp_path):
        """fill-domain fills every valid cell with a constant and writes a raster."""
        out = str(tmp_path / "filled.tif")
        assert main(["raster", "fill-domain", ramp, out, "--value", "5"]) == 0
        assert Dataset.read_file(out) is not None

    def test_change_no_data_writes_a_raster(self, ramp, tmp_path):
        """change-no-data replaces the sentinel and writes a raster."""
        out = str(tmp_path / "cnd.tif")
        assert main(["raster", "change-no-data", ramp, out, "--new-value", "0"]) == 0
        assert Dataset.read_file(out) is not None

    def test_extract_series_writes_csv(self, ramp, zones, tmp_path):
        """extract-series reads a per-band series at (polygon) features into a CSV."""
        out = str(tmp_path / "series.csv")
        assert main(["raster", "extract-series", ramp, out, "--features", zones]) == 0
        import pandas as pd

        assert len(pd.read_csv(out)) >= 1

    def test_set_metadata_in_place(self, ramp):
        """set-metadata writes a named-domain metadata item into the raster in place."""
        assert (
            main(
                [
                    "raster",
                    "set-metadata",
                    ramp,
                    "--item",
                    "FOO=bar",
                    "--domain",
                    "MYDOM",
                ]
            )
            == 0
        )
        assert Dataset.read_file(ramp).get_metadata(domain="MYDOM").get("FOO") == "bar"

    def test_streamlines_traces_a_uv_field(self, tmp_path):
        """streamlines traces a constant u/v field into line features."""
        uv = str(tmp_path / "uv.tif")
        Dataset.from_array(
            np.stack(
                [np.ones((8, 8), dtype="float32"), np.zeros((8, 8), dtype="float32")]
            ),
            geo_ref=_GEO,
        ).io.to_file(uv)
        out = str(tmp_path / "streams.geojson")
        rc = main(
            [
                "raster",
                "streamlines",
                uv,
                out,
                "--duration",
                "5",
                "--seeds",
                "10",
                "--rng",
                "0",
            ]
        )
        assert rc == 0
        assert FeatureCollection.read_file(out) is not None

    def test_particles_traces_a_timevarying_field(self, tmp_path):
        """particles traces a 2-step u/v field (constant eastward flow) into line features."""
        uv = str(tmp_path / "uv4.tif")
        Dataset.from_array(
            np.stack(
                [
                    np.ones((8, 8), dtype="float32"),
                    np.zeros((8, 8), dtype="float32"),
                    np.ones((8, 8), dtype="float32"),
                    np.zeros((8, 8), dtype="float32"),
                ]
            ),
            geo_ref=_GEO,
        ).io.to_file(uv)
        out = str(tmp_path / "tracks.geojson")
        rc = main(
            [
                "raster",
                "particles",
                uv,
                out,
                "--u-bands",
                "0",
                "2",
                "--v-bands",
                "1",
                "3",
                "--times",
                "0",
                "3600",
                "--duration",
                "5",
                "--seeds",
                "10",
                "--rng",
                "0",
            ]
        )
        assert rc == 0
        assert FeatureCollection.read_file(out) is not None
