"""Per-pixel temporal analytics on a DatasetCollection: mann_kendall / harmonic / anomaly.

Builds small in-memory collections (``datasets=`` stacks) so each pixel's time series is known
by construction, then checks the grid-attached results against the by-construction answer. These
analytics read the stack eagerly into one numpy cube (``_stacked_cube``), not through
:attr:`DatasetCollection.data`, so they need no ``[lazy]`` extra and the module is deliberately
unmarked — it runs in a dask-free environment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset, DatasetCollection

_GEO = GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326)


def _collection(series_by_pixel: dict[tuple[int, int], list[float]], shape=(2, 2)):
    """An in-memory collection whose pixel (r, c) carries the given time series.

    Args:
        series_by_pixel: Map (row, col) -> per-timestep values; missing pixels are 0.
        shape: Spatial (rows, cols).

    Returns:
        DatasetCollection: a datasets=-backed collection of ``len(series)`` steps.
    """
    length = len(next(iter(series_by_pixel.values())))
    frames = [np.zeros(shape, dtype="float64") for _ in range(length)]
    for (r, c), series in series_by_pixel.items():
        for t, value in enumerate(series):
            frames[t][r, c] = value
    scenes = [
        Dataset.from_array(frames[t], no_data_value=np.nan, geo_ref=_GEO)
        for t in range(length)
    ]
    return DatasetCollection(scenes[0], length, datasets=scenes)


class TestMannKendall:
    """`DatasetCollection.mann_kendall` — whole-record trend test, grid-attached."""

    def test_increasing_pixel_is_significant_up_trend(self):
        """A strictly increasing pixel has tau 1, direction +1 and a positive Sen slope.

        Test scenario:
            Pixel (0,0) increases 0..7 over 8 yearly steps; bands are
            [tau, p_value, direction, sens_slope].
        """
        coll = _collection({(0, 0): [float(i) for i in range(8)]})
        times = pd.date_range("2000-01-01", periods=8, freq="YS")
        ds = coll.mann_kendall(times)
        arr = ds.io.read_array()
        assert arr.shape[0] == 4, f"four bands expected, got {arr.shape}"
        tau, p_value, direction, sens = arr[0], arr[1], arr[2], arr[3]
        assert tau[0, 0] == pytest.approx(1.0), (
            f"tau of an increasing pixel is 1, got {tau[0, 0]}"
        )
        assert direction[0, 0] == 1.0, (
            f"direction +1 for a significant up-trend, got {direction[0, 0]}"
        )
        assert p_value[0, 0] < 0.05, (
            f"an 8-step monotone rise is significant, p={p_value[0, 0]}"
        )
        assert sens[0, 0] > 0.0, f"Sen slope is positive, got {sens[0, 0]}"

    def test_flat_pixel_is_no_trend(self):
        """A flat pixel has tau 0, p 1, direction 0, Sen slope 0.

        Test scenario:
            Pixel (1,1) holds 5.0 at every step.
        """
        coll = _collection({(1, 1): [5.0] * 6})
        times = pd.date_range("2000-01-01", periods=6, freq="YS")
        arr = coll.mann_kendall(times).io.read_array()
        assert arr[0][1, 1] == 0.0, f"tau 0 for a flat pixel, got {arr[0][1, 1]}"
        assert arr[1][1, 1] == 1.0, f"p 1 for a flat pixel, got {arr[1][1, 1]}"
        assert arr[2][1, 1] == 0.0, f"direction 0 for a flat pixel, got {arr[2][1, 1]}"
        assert arr[3][1, 1] == pytest.approx(0.0), (
            f"Sen slope 0 for a flat pixel, got {arr[3][1, 1]}"
        )

    def test_times_length_mismatch_raises(self):
        """A times length that does not match the stack raises ValueError.

        Test scenario:
            A 6-step collection given 3 timestamps.
        """
        coll = _collection({(0, 0): [1.0] * 6})
        with pytest.raises(ValueError, match="times has 3 entries"):
            coll.mann_kendall(pd.date_range("2000", periods=3, freq="YS"))


class TestHarmonic:
    """`DatasetCollection.harmonic` — per-pixel seasonal decomposition, grid-attached."""

    def test_recovers_annual_amplitude_and_phase(self):
        """A pixel carrying one annual harmonic recovers its amplitude and phase.

        Test scenario:
            Pixel (0,0) = 5·cos(2πt/365.25 − 0.9) sampled every 10 days for two years;
            n_harmonics=1 → bands [amp_1, phase_1, resid_sigma].
        """
        period, amp, phase = 365.25, 5.0, 0.9
        t = np.arange(0.0, 2 * period, 10.0)
        series = (amp * np.cos(2 * np.pi * t / period - phase)).tolist()
        coll = _collection({(0, 0): series})
        times = pd.to_datetime("2001-01-01") + pd.to_timedelta(t, unit="D")
        arr = coll.harmonic(times, n_harmonics=1, period=period).io.read_array()
        assert arr.shape[0] == 3, f"2K+1 == 3 bands, got {arr.shape}"
        assert arr[0][0, 0] == pytest.approx(amp, abs=1e-4), f"amp_1: {arr[0][0, 0]}"
        assert arr[1][0, 0] == pytest.approx(phase, abs=1e-4), (
            f"phase_1: {arr[1][0, 0]}"
        )

    def test_band_count_matches_n_harmonics(self):
        """Two harmonics give 5 bands (amp/phase per harmonic + resid_sigma).

        Test scenario:
            n_harmonics=2 over a short daily stack → 5 output bands.
        """
        t = np.arange(0.0, 400.0, 5.0)
        series = np.cos(2 * np.pi * t / 365.25).tolist()
        coll = _collection({(0, 0): series})
        times = pd.to_datetime("2001-01-01") + pd.to_timedelta(t, unit="D")
        arr = coll.harmonic(times, n_harmonics=2).io.read_array()
        assert arr.shape[0] == 5, f"2*2+1 == 5 bands, got {arr.shape[0]}"


class TestAnomaly:
    """`DatasetCollection.anomaly` — per-pixel departure map, returns a collection."""

    def test_returns_same_length_collection_with_year_over_year_signal(self):
        """year-2 = year-1 + C → a same-length collection with ±C/2 monthly anomalies.

        Test scenario:
            Pixel (0,0) over 24 months (2 years), year-2 raised by 8; z=False monthly anomaly
            is -4 for year-1 steps and +4 for year-2 steps.
        """
        base = np.arange(1, 13, dtype="float64")
        series = np.concatenate([base, base + 8.0]).tolist()
        coll = _collection({(0, 0): series})
        times = pd.date_range("2001-01-01", periods=24, freq="MS")
        result = coll.anomaly(times, climatology="month", z=False)
        assert isinstance(result, DatasetCollection), "anomaly returns a collection"
        assert result.time_length == 24, (
            f"same length as input, got {result.time_length}"
        )
        first = result.datasets[0].io.read_array()
        last = result.datasets[12].io.read_array()
        assert first[0, 0] == pytest.approx(-4.0), (
            f"year-1 Jan anomaly -C/2, got {first[0, 0]}"
        )
        assert last[0, 0] == pytest.approx(4.0), (
            f"year-2 Jan anomaly +C/2, got {last[0, 0]}"
        )

    def test_preserves_crs(self):
        """The anomaly collection keeps the source grid's CRS.

        Test scenario:
            An EPSG:4326 input yields an EPSG:4326 anomaly collection.
        """
        base = np.arange(1, 13, dtype="float64")
        coll = _collection({(0, 0): np.concatenate([base, base + 1.0]).tolist()})
        times = pd.date_range("2001-01-01", periods=24, freq="MS")
        result = coll.anomaly(times)
        assert result.base.epsg == 4326, (
            f"CRS preserved as EPSG:4326, got {result.base.epsg}"
        )


class TestTimeseriesMethodEdges:
    """Edge branches of the collection methods: length guards and a numeric sentinel."""

    def test_harmonic_times_length_mismatch_raises(self):
        """harmonic rejects a times length that does not match the stack."""
        coll = _collection({(0, 0): [1.0] * 6})
        with pytest.raises(ValueError, match="times has 2 entries"):
            coll.harmonic(pd.date_range("2000", periods=2, freq="YS"))

    def test_anomaly_times_length_mismatch_raises(self):
        """anomaly rejects a times length that does not match the stack."""
        coll = _collection({(0, 0): [1.0] * 6})
        with pytest.raises(ValueError, match="times has 2 entries"):
            coll.anomaly(pd.date_range("2000", periods=2, freq="MS"))

    def test_numeric_sentinel_is_excluded_through_the_method(self):
        """A declared -9999 sentinel is treated as a gap by the analytics (not as data).

        Test scenario:
            A collection declaring no_data_value=-9999 whose pixel (0,0) is strictly increasing
            except a -9999 at one step; mann_kendall still reads it as an up-trend (tau 1),
            which only holds if the sentinel is excluded rather than read as a large value.
        """
        length = 8
        frames = [np.full((1, 1), -9999.0, dtype="float64") for _ in range(length)]
        for t in range(length):
            frames[t][0, 0] = float(t)
        frames[3][0, 0] = -9999.0  # a gap mid-series, encoded as the sentinel
        scenes = [
            Dataset.from_array(frames[t], no_data_value=-9999.0, geo_ref=_GEO)
            for t in range(length)
        ]
        coll = DatasetCollection(scenes[0], length, datasets=scenes)
        arr = coll.mann_kendall(
            pd.date_range("2000-01-01", periods=length, freq="YS")
        ).io.read_array()
        assert arr[0][0, 0] == pytest.approx(1.0), (
            f"sentinel excluded → still tau 1, got {arr[0][0, 0]}"
        )


class TestTimeseriesNaTGuard:
    """mann_kendall / harmonic reject NaT / unparseable `times` (reduce_time parity, M1)."""

    def test_mann_kendall_rejects_nat_times(self):
        """An unparseable timestamp raises the documented ValueError, not a silent partial."""
        coll = _collection({(0, 0): [float(i) for i in range(6)]})
        times = ["2000", "nope", "2002", "2003", "2004", "2005"]
        with pytest.raises(ValueError, match="unparseable / NaT"):
            coll.mann_kendall(times)

    def test_harmonic_rejects_nat_times(self):
        """An unparseable timestamp raises ValueError, not an undocumented LinAlgError."""
        coll = _collection({(0, 0): [float(i) for i in range(6)]})
        times = ["2000", "nope", "2002", "2003", "2004", "2005"]
        with pytest.raises(ValueError, match="unparseable / NaT"):
            coll.harmonic(times, n_harmonics=1)


class TestMultiBandOrder:
    """Multi-band stacks emit band-major output (M2): all stats of band 0, then band 1."""

    @staticmethod
    def _two_band_collection(length=8):
        """A stack whose band 0 rises (0..length-1) and band 1 falls (0..-(length-1))."""
        scenes = []
        for t in range(length):
            arr = np.array([[[float(t)]], [[float(-t)]]])  # (2 bands, 1, 1)
            scenes.append(Dataset.from_array(arr, no_data_value=np.nan, geo_ref=_GEO))
        return DatasetCollection(scenes[0], length, datasets=scenes)

    def test_mann_kendall_is_band_major(self):
        """mann_kendall of a 2-band stack is [b0: tau,p,dir,sens, b1: tau,p,dir,sens].

        Test scenario:
            band 0 increasing (tau +1), band 1 decreasing (tau -1); band-major means arr[0] is
            band 0's tau and arr[4] is band 1's tau — not stat-major arr[1] == band 1's tau.
        """
        coll = self._two_band_collection()
        times = pd.date_range("2000-01-01", periods=8, freq="YS")
        arr = coll.mann_kendall(times).io.read_array()
        assert arr.shape[0] == 8, f"2 bands x 4 stats == 8, got {arr.shape[0]}"
        assert arr[0][0, 0] == pytest.approx(1.0), "band 0 tau (band-major slot 0)"
        assert arr[4][0, 0] == pytest.approx(-1.0), "band 1 tau (band-major slot 4)"
        assert arr[3][0, 0] > 0, "band 0 Sen slope positive (slot 3)"
        assert arr[7][0, 0] < 0, "band 1 Sen slope negative (slot 7)"


class TestOutputNoData:
    """mann_kendall / harmonic declare NaN no-data, matching the gap marker they write (M1)."""

    @staticmethod
    def _sentinel_collection(length=8):
        """A -9999-sentinel collection whose pixel (0,0) increases, (0,1) is all-sentinel."""
        scenes = []
        for t in range(length):
            arr = np.array([[float(t), -9999.0]])  # (1, 2): col1 all no-data
            scenes.append(Dataset.from_array(arr, no_data_value=-9999.0, geo_ref=_GEO))
        return DatasetCollection(scenes[0], length, datasets=scenes)

    def test_mann_kendall_output_declares_nan_no_data(self):
        """A numeric-sentinel base yields an output Dataset whose no-data is NaN.

        Test scenario:
            The all-sentinel pixel comes back NaN, so the Dataset must declare NaN no-data,
            not the base's -9999 (which never appears in the band).
        """
        coll = self._sentinel_collection()
        ds = coll.mann_kendall(pd.date_range("2000-01-01", periods=8, freq="YS"))
        assert np.isnan(ds.no_data_value[0]), (
            f"no-data should be NaN, got {ds.no_data_value}"
        )
        assert np.isnan(ds.io.read_array()[0][0, 1]), "the all-sentinel pixel is NaN"

    def test_harmonic_output_declares_nan_no_data(self):
        """harmonic likewise declares NaN no-data for a numeric-sentinel base."""
        coll = self._sentinel_collection()
        ds = coll.harmonic(
            pd.date_range("2000-01-01", periods=8, freq="YS"), n_harmonics=1
        )
        assert np.isnan(ds.no_data_value[0]), (
            f"no-data should be NaN, got {ds.no_data_value}"
        )


class TestPolyfit:
    """`DatasetCollection.polyfit` — per-pixel least-squares fit, grid-attached."""

    def test_linear_fit_recovers_slope_and_intercept(self):
        """A straight line recovers its slope and intercept, highest power first.

        Test scenario:
            Pixel (0,0) holds ``1,3,5,7`` on day offsets ``0,1,2,3`` — a line of slope ``2``
            and intercept ``1``. ``polyfit(times, 1)`` returns two bands, ``[slope, intercept]``.
        """
        coll = _collection({(0, 0): [1.0, 3.0, 5.0, 7.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        ds = coll.polyfit(times, 1)
        arr = ds.io.read_array()
        assert arr.shape[0] == 2, f"deg+1 == 2 bands expected, got {arr.shape}"
        assert arr[0][0, 0] == pytest.approx(2.0), f"slope 2.0, got {arr[0][0, 0]}"
        assert arr[1][0, 0] == pytest.approx(1.0), f"intercept 1.0, got {arr[1][0, 0]}"

    def test_output_declares_nan_no_data(self):
        """Coefficient bands are floats whose gaps are NaN, so no-data is NaN."""
        coll = _collection({(0, 0): [1.0, 3.0, 5.0, 7.0]})
        ds = coll.polyfit(pd.date_range("2000-01-01", periods=4, freq="D"), 1)
        assert np.isnan(ds.no_data_value[0]), f"no-data NaN, got {ds.no_data_value}"


class TestRank:
    """`DatasetCollection.rank` — per-pixel rank over time, a same-length collection."""

    def test_increasing_pixel_ranks_one_to_n(self):
        """A strictly increasing pixel ranks ``1..n`` across the returned steps.

        Test scenario:
            Pixel (0,0) holds ``10,20,30,40``; its rank series is ``1,2,3,4``.
        """
        coll = _collection({(0, 0): [10.0, 20.0, 30.0, 40.0]})
        ranked = coll.rank()
        assert len(ranked.datasets) == 4, (
            f"same length expected, got {len(ranked.datasets)}"
        )
        series = [ds.io.read_array()[0, 0] for ds in ranked.datasets]
        assert series == pytest.approx([1.0, 2.0, 3.0, 4.0]), (
            f"ranks 1..4, got {series}"
        )

    def test_pct_scales_ranks_into_zero_one(self):
        """`pct=True` divides each rank by the count of valid steps."""
        coll = _collection({(0, 0): [10.0, 20.0, 30.0, 40.0]})
        ranked = coll.rank(pct=True)
        series = [ds.io.read_array()[0, 0] for ds in ranked.datasets]
        assert series == pytest.approx([0.25, 0.5, 0.75, 1.0]), (
            f"pct ranks, got {series}"
        )


class TestDiff:
    """`DatasetCollection.diff` — discrete difference along time, the stack shortens by n."""

    def test_first_difference_shortens_and_labels_upper(self):
        """``diff(1)`` of ``1,3,6,10`` is ``2,3,4`` over three steps labelled times[1:].

        Test scenario:
            Pixel (0,0) is 1,3,6,10; the first difference is 2,3,4 and the result carries the
            later timestamp of each pair.
        """
        coll = _collection({(0, 0): [1.0, 3.0, 6.0, 10.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        out = coll.diff(1, times=times)
        series = [ds.io.read_array()[0, 0] for ds in out.datasets]
        assert series == pytest.approx([2.0, 3.0, 4.0]), (
            f"first difference, got {series}"
        )
        assert list(out.time) == list(times[1:]), (
            f"labelled upper, got {list(out.time)}"
        )

    def test_gap_touching_difference_is_nan(self):
        """A difference built across a gap is NaN."""
        coll = _collection({(0, 0): [1.0, np.nan, 6.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.diff(1).datasets]
        assert np.isnan(series[0]), f"gap-touching NaN at step 0, got {series}"
        assert np.isnan(series[1]), f"gap-touching NaN at step 1, got {series}"


class TestCumsum:
    """`DatasetCollection.cumsum` — running total along time, a same-length collection."""

    def test_running_total(self):
        """``cumsum`` of ``1,2,3,4`` is ``1,3,6,10`` over the same four steps."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.cumsum().datasets]
        assert series == pytest.approx([1.0, 3.0, 6.0, 10.0]), (
            f"running total, got {series}"
        )

    def test_skipna_holds_total_over_a_gap_and_nans_the_lead(self):
        """A gap adds nothing and holds the total; a leading gap stays NaN, not 0."""
        coll = _collection({(0, 0): [np.nan, 2.0, np.nan, 3.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.cumsum().datasets]
        assert np.isnan(series[0]), f"leading gap stays NaN, got {series[0]}"
        assert series[1:] == pytest.approx([2.0, 2.0, 5.0]), (
            f"holds then adds, got {series}"
        )


class TestGapFill:
    """`DatasetCollection.ffill` / `bfill` / `interpolate_na` — gap filling along time."""

    def test_ffill_carries_forward_and_leaves_leading_gap(self):
        """``ffill`` carries the last valid value forward; a leading gap stays NaN.

        Test scenario:
            Pixel (0,0) is NaN,2,NaN,NaN -> NaN,2,2,2 (the leading gap has nothing to take).
        """
        coll = _collection({(0, 0): [np.nan, 2.0, np.nan, np.nan]})
        series = [ds.io.read_array()[0, 0] for ds in coll.ffill().datasets]
        assert np.isnan(series[0]), f"leading gap stays NaN, got {series[0]}"
        assert series[1:] == pytest.approx([2.0, 2.0, 2.0]), (
            f"carried forward, got {series}"
        )

    def test_bfill_carries_backward_and_leaves_trailing_gap(self):
        """``bfill`` carries the next valid value backward; a trailing gap stays NaN."""
        coll = _collection({(0, 0): [np.nan, 2.0, np.nan, np.nan]})
        series = [ds.io.read_array()[0, 0] for ds in coll.bfill().datasets]
        assert series[:2] == pytest.approx([2.0, 2.0]), (
            f"carried backward, got {series}"
        )
        assert np.isnan(series[2]), f"trailing gap NaN at step 2, got {series}"
        assert np.isnan(series[3]), f"trailing gap NaN at step 3, got {series}"

    def test_interpolate_na_fills_interior_linearly(self):
        """A single interior gap is filled by linear interpolation of its neighbours.

        Test scenario:
            Pixel (0,0) is 0,NaN,4,6 on day offsets 0,1,2,3 -> the gap at t=1 fills to 2.0.
        """
        coll = _collection({(0, 0): [0.0, np.nan, 4.0, 6.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        series = [
            ds.io.read_array()[0, 0] for ds in coll.interpolate_na(times).datasets
        ]
        assert series == pytest.approx([0.0, 2.0, 4.0, 6.0]), (
            f"interior filled, got {series}"
        )


class TestRolling:
    """`DatasetCollection.rolling` — moving-window statistic along time, same length."""

    def test_trailing_mean_window_three(self):
        """A trailing 3-step mean: edges own fewer cells, so steps 0..1 are short.

        Test scenario:
            Pixel (0,0) is 1,2,3,4,5; trailing window=3 means -> [1, 1.5, 2, 3, 4] when a short
            edge window still reports (min_periods defaults to the window, so edges are NaN).
        """
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = coll.rolling(3)
        series = [ds.io.read_array()[0, 0] for ds in out.datasets]
        assert np.isnan(series[0]), f"short edge NaN at step 0, got {series}"
        assert np.isnan(series[1]), f"short edge NaN at step 1, got {series}"
        assert series[2:] == pytest.approx([2.0, 3.0, 4.0]), (
            f"3-step means, got {series}"
        )

    def test_min_periods_one_reports_short_edges(self):
        """With ``min_periods=1`` the short edge windows report their partial mean."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = coll.rolling(3, min_periods=1)
        series = [ds.io.read_array()[0, 0] for ds in out.datasets]
        assert series == pytest.approx([1.0, 1.5, 2.0, 3.0, 4.0]), (
            f"edges report, got {series}"
        )


def _multiband_collection(series_by_band, shape=(1, 1)):
    """A collection whose scenes are multi-band; band b, pixel (0,0) carries series_by_band[b]."""
    length = len(next(iter(series_by_band.values())))
    n_bands = len(series_by_band)
    scenes = []
    for t in range(length):
        cube = np.zeros((n_bands, *shape), dtype="float64")
        for b, series in series_by_band.items():
            cube[b, 0, 0] = series[t]
        scenes.append(Dataset.from_array(cube, no_data_value=np.nan, geo_ref=_GEO))
    return DatasetCollection(scenes[0], length, datasets=scenes)


class TestMultiBand:
    """The band-major reshape in `_wrap_reduced` and the multi-band `_wrap_series` path."""

    def test_polyfit_is_band_major(self):
        """A 2-band stack yields all coefficients of band 0, then band 1.

        Test scenario:
            Band 0 is 1,3,5,7 (slope 2, intercept 1); band 1 is 0,10,20,30 (slope 10, intercept
            0); on day offsets 0..3. polyfit(times,1) is band-major: [b0_slope, b0_int, b1_slope,
            b1_int].
        """
        coll = _multiband_collection(
            {0: [1.0, 3.0, 5.0, 7.0], 1: [0.0, 10.0, 20.0, 30.0]}
        )
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        arr = coll.polyfit(times, 1).io.read_array()
        assert arr.shape[0] == 4, f"2 bands * (deg+1) == 4, got {arr.shape}"
        got = [arr[i][0, 0] for i in range(4)]
        assert got == pytest.approx([2.0, 1.0, 10.0, 0.0]), (
            f"band-major coeffs, got {got}"
        )

    def test_rank_preserves_bands_per_step(self):
        """A multi-band same-length result keeps every band through `_wrap_series`."""
        coll = _multiband_collection({0: [10.0, 20.0, 30.0], 1: [30.0, 20.0, 10.0]})
        ranked = coll.rank()
        assert len(ranked.datasets) == 3, "same length"
        first = ranked.datasets[0].io.read_array()
        assert first.shape[0] == 2, f"two bands kept, got {first.shape}"
        assert first[0, 0, 0] == pytest.approx(1.0), "band 0 rises -> rank 1 at step 0"
        assert first[1, 0, 0] == pytest.approx(3.0), "band 1 falls -> rank 3 at step 0"


class TestDiffEdges:
    """`diff` order validation and higher orders."""

    def test_negative_order_raises(self):
        """A negative order is refused by the kernel."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0]})
        with pytest.raises(ValueError, match="non-negative"):
            coll.diff(-1)

    def test_order_at_or_above_length_raises(self):
        """An order that would leave nothing of the axis is refused."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0]})
        with pytest.raises(ValueError, match="leave nothing"):
            coll.diff(3)

    def test_second_difference(self):
        """``diff(2)`` of 1,3,6,10 is the second difference 1,1 over two steps."""
        coll = _collection({(0, 0): [1.0, 3.0, 6.0, 10.0]})
        out = coll.diff(2)
        series = [ds.io.read_array()[0, 0] for ds in out.datasets]
        assert series == pytest.approx([1.0, 1.0]), f"second difference, got {series}"


class TestKernelBranches:
    """Branches of the new kernels reachable from the collection surface."""

    def test_diff_zero_returns_the_stack_unchanged(self):
        """`diff(0)` differences nothing, so the values come back as they are."""
        coll = _collection({(0, 0): [1.0, 3.0, 6.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.diff(0).datasets]
        assert series == pytest.approx([1.0, 3.0, 6.0]), f"n=0 is a no-op, got {series}"

    def test_cumsum_without_skipna_adds_gaps_as_stored(self):
        """`skipna=False` adds the stored values as numpy does, so a gap poisons the rest."""
        coll = _collection({(0, 0): [1.0, np.nan, 3.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.cumsum(skipna=False).datasets]
        assert series[0] == pytest.approx(1.0), f"first stays 1, got {series[0]}"
        assert np.isnan(series[1]), f"NaN enters the total, got {series[1]}"
        assert np.isnan(series[2]), f"and stays, got {series[2]}"

    def test_rolling_centered_window(self):
        """A centred window averages the step and its neighbours on both sides."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0, 5.0]})
        series = [
            ds.io.read_array()[0, 0]
            for ds in coll.rolling(3, center=True, min_periods=1).datasets
        ]
        assert series == pytest.approx([1.5, 2.0, 3.0, 4.0, 4.5]), (
            f"centred mean, got {series}"
        )

    def test_rolling_non_mean_statistic(self):
        """A non-mean `how` reduces each window with that statistic."""
        coll = _collection({(0, 0): [1.0, 5.0, 2.0, 8.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.rolling(2, "max").datasets]
        assert np.isnan(series[0]), f"short edge NaN, got {series[0]}"
        assert series[1:] == pytest.approx([5.0, 5.0, 8.0]), (
            f"trailing max, got {series}"
        )

    def test_rolling_quantile(self):
        """`how='quantile'` with `q` reduces each window to that quantile."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0]})
        series = [
            ds.io.read_array()[0, 0]
            for ds in coll.rolling(3, "quantile", q=0.5, min_periods=1).datasets
        ]
        assert series == pytest.approx([1.0, 1.5, 2.0, 3.0]), (
            f"rolling median, got {series}"
        )


class TestCalculus:
    """`differentiate` / `integrate` / `cumulative_integrate` along time."""

    def test_differentiate_constant_rate(self):
        """A linear ramp differentiates to its constant rate, same length.

        Test scenario:
            Pixel (0,0) is 0,2,4,6 on day offsets 0..3; d/dt == 2.0/day at every step.
        """
        coll = _collection({(0, 0): [0.0, 2.0, 4.0, 6.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        out = coll.differentiate(times)
        series = [ds.io.read_array()[0, 0] for ds in out.datasets]
        assert len(out.datasets) == 4, "same length"
        assert series == pytest.approx([2.0, 2.0, 2.0, 2.0]), (
            f"constant rate, got {series}"
        )

    def test_integrate_trapezoidal_area(self):
        """A flat series integrates to width*height, as one grid.

        Test scenario:
            Pixel (0,0) is 1,1,1,1 on day offsets 0..3; the trapezoidal area is 3.0.
        """
        coll = _collection({(0, 0): [1.0, 1.0, 1.0, 1.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        ds = coll.integrate(times)
        assert ds.io.read_array()[0, 0] == pytest.approx(3.0), (
            "area under a flat line of height 1 over 3 days"
        )
        assert np.isnan(ds.no_data_value[0]), "float result declares NaN no-data"

    def test_cumulative_integrate_running_area(self):
        """The running integral accumulates from 0 and keeps the axis."""
        coll = _collection({(0, 0): [1.0, 1.0, 1.0, 1.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        series = [
            ds.io.read_array()[0, 0] for ds in coll.cumulative_integrate(times).datasets
        ]
        assert series == pytest.approx([0.0, 1.0, 2.0, 3.0]), (
            f"running area, got {series}"
        )


class TestCurvefit:
    """`DatasetCollection.curvefit` — arbitrary-model fit per pixel, grid-attached."""

    def test_linear_model_recovers_params(self):
        """Fitting a*x+b to a line recovers [a, b] in p0 order.

        Test scenario:
            Pixel (0,0) is 1,3,5,7 on day offsets 0..3 — a line a=2, b=1. curvefit returns two
            param bands [a, b].
        """

        def model(x, a, b):
            return a * x + b

        coll = _collection({(0, 0): [1.0, 3.0, 5.0, 7.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        arr = coll.curvefit(times, model, p0=[1.0, 0.0]).io.read_array()
        assert arr.shape[0] == 2, f"two param bands, got {arr.shape}"
        assert arr[0][0, 0] == pytest.approx(2.0), f"a == 2, got {arr[0][0, 0]}"
        assert arr[1][0, 0] == pytest.approx(1.0), f"b == 1, got {arr[1][0, 0]}"


class TestInterp:
    """`DatasetCollection.interp` / `interp_like` — resample the stack onto new times."""

    def test_interp_onto_half_steps(self):
        """Linear interpolation onto mid-points of a ramp.

        Test scenario:
            Pixel (0,0) is 0,2,4,6 on days 0..3; interpolating onto the half-days 0.5,1.5,2.5
            gives 1,3,5. Returns a 3-step collection labelled with the new times.
        """
        coll = _collection({(0, 0): [0.0, 2.0, 4.0, 6.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        new_times = pd.to_datetime(
            ["2000-01-01 12:00", "2000-01-02 12:00", "2000-01-03 12:00"]
        )
        out = coll.interp(times, new_times)
        series = [ds.io.read_array()[0, 0] for ds in out.datasets]
        assert len(out.datasets) == 3, f"3 new steps, got {len(out.datasets)}"
        assert series == pytest.approx([1.0, 3.0, 5.0]), f"linear interp, got {series}"
        assert list(out.time) == list(new_times), "labelled with the new times"

    def test_interp_like_uses_other_time(self):
        """`interp_like` interpolates onto another collection's time axis."""
        coll = _collection({(0, 0): [0.0, 2.0, 4.0, 6.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        target_times = pd.to_datetime(["2000-01-01 12:00", "2000-01-02 12:00"])
        other = _collection({(0, 0): [0.0, 0.0]})
        other.time = list(target_times)
        series = [
            ds.io.read_array()[0, 0] for ds in coll.interp_like(times, other).datasets
        ]
        assert series == pytest.approx([1.0, 3.0]), (
            f"interp onto other's time, got {series}"
        )


class TestShiftCumprod:
    """`DatasetCollection.shift` / `cumprod`."""

    def test_shift_forward_fills_vacated_with_nan(self):
        """`shift(1)` moves values one step later; the first step is NaN."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.shift(1).datasets]
        assert np.isnan(series[0]), f"vacated step NaN, got {series[0]}"
        assert series[1:] == pytest.approx([1.0, 2.0, 3.0]), (
            f"moved later, got {series}"
        )

    def test_shift_backward(self):
        """`shift(-1)` moves values one step earlier; the last step is NaN."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.shift(-1).datasets]
        assert series[:3] == pytest.approx([2.0, 3.0, 4.0]), (
            f"moved earlier, got {series}"
        )
        assert np.isnan(series[3]), f"vacated step NaN, got {series[3]}"

    def test_cumprod_running_product(self):
        """`cumprod` of 1,2,3,4 is 1,2,6,24, same length."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.cumprod().datasets]
        assert series == pytest.approx([1.0, 2.0, 6.0, 24.0]), (
            f"running product, got {series}"
        )

    def test_cumprod_skipna_holds_over_gap_and_nans_lead(self):
        """A gap multiplies by nothing and a leading gap stays NaN."""
        coll = _collection({(0, 0): [np.nan, 2.0, np.nan, 3.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.cumprod().datasets]
        assert np.isnan(series[0]), f"leading gap NaN, got {series[0]}"
        assert series[1:] == pytest.approx([2.0, 2.0, 6.0]), (
            f"holds then multiplies, got {series}"
        )


class TestWeightedPadDropna:
    """`DatasetCollection.weighted` / `pad` / `dropna`."""

    def test_weighted_mean(self):
        """Equal weights give the plain mean; zero weights drop those steps.

        Test scenario:
            Pixel (0,0) is 1,2,3,4. Equal weights -> mean 2.5; weights 0,0,1,1 -> mean 3.5.
        """
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0]})
        assert coll.weighted([1.0, 1.0, 1.0, 1.0]).io.read_array()[
            0, 0
        ] == pytest.approx(2.5)
        assert coll.weighted([0.0, 0.0, 1.0, 1.0]).io.read_array()[
            0, 0
        ] == pytest.approx(3.5)

    def test_pad_extends_with_nan(self):
        """`pad` adds NaN steps before and after; the stack grows."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0]})
        out = coll.pad(before=1, after=1)
        series = [ds.io.read_array()[0, 0] for ds in out.datasets]
        assert len(out.datasets) == 5, f"3 + 1 + 1 == 5 steps, got {len(out.datasets)}"
        assert np.isnan(series[0]), f"leading pad NaN, got {series[0]}"
        assert np.isnan(series[4]), f"trailing pad NaN, got {series[4]}"
        assert series[1:4] == pytest.approx([1.0, 2.0, 3.0]), (
            f"middle unchanged, got {series}"
        )

    def test_dropna_removes_all_gap_steps(self):
        """`dropna(how='all')` drops a timestep whose whole grid is a gap."""
        scenes_vals = [1.0, np.nan, 3.0]
        frames = [np.full((2, 2), v, dtype="float64") for v in scenes_vals]
        scenes = [
            Dataset.from_array(f, no_data_value=np.nan, geo_ref=_GEO) for f in frames
        ]
        coll = DatasetCollection(scenes[0], 3, datasets=scenes, time=[0, 1, 2])
        out = coll.dropna(how="all")
        assert len(out.datasets) == 2, (
            f"the all-NaN step dropped, got {len(out.datasets)}"
        )
        assert list(out.time) == [0, 2], (
            f"time sliced to the kept steps, got {list(out.time)}"
        )


class TestArgExtremum:
    """`DatasetCollection.argmax` / `argmin` / `idxmax` / `idxmin` — peak timing."""

    def test_argmax_argmin_indices(self):
        """The index of each pixel's peak / trough; an all-gap pixel is -1.

        Test scenario:
            Pixel (0,0) is 1,5,2,8 -> argmax 3, argmin 0; pixel (0,1) is all-NaN -> -1.
        """
        coll = _collection({(0, 0): [1.0, 5.0, 2.0, 8.0], (0, 1): [np.nan] * 4})
        amax = coll.argmax().io.read_array()
        amin = coll.argmin().io.read_array()
        assert amax[0, 0] == 3, f"argmax index, got {amax[0, 0]}"
        assert amin[0, 0] == 0, f"argmin index, got {amin[0, 0]}"
        assert amax[0, 1] == -1, f"all-gap pixel -1, got {amax[0, 1]}"
        assert coll.argmax().no_data_value[0] == -1, "arg* declares -1 no-data"

    def test_idxmax_idxmin_day_offsets(self):
        """`idx*` returns the day offset at the extremum; an all-gap pixel is NaN."""
        coll = _collection({(0, 0): [1.0, 5.0, 2.0, 8.0], (0, 1): [np.nan] * 4})
        times = pd.to_datetime(["2000-01-01", "2000-01-11", "2000-01-21", "2000-01-31"])
        imax = coll.idxmax(times).io.read_array()
        imin = coll.idxmin(times).io.read_array()
        assert imax[0, 0] == pytest.approx(30.0), f"peak at day 30, got {imax[0, 0]}"
        assert imin[0, 0] == pytest.approx(0.0), f"trough at day 0, got {imin[0, 0]}"
        assert np.isnan(imax[0, 1]), f"all-gap pixel NaN, got {imax[0, 1]}"


class TestRollingExp:
    """`DatasetCollection.rolling_exp` — exponentially-weighted moving reduction."""

    def test_adjusted_ewm_mean(self):
        """pandas' adjusted EWM: 10,10,10,20 at alpha=0.5 ends at 15.333, not 15.0.

        Test scenario:
            The normalised weighted sum over the steps so far; step 0 is the input, the last step
            is 28.75 / 1.875.
        """
        coll = _collection({(0, 0): [10.0, 10.0, 10.0, 20.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.rolling_exp(0.5).datasets]
        assert series[0] == pytest.approx(10.0), f"step 0 is the input, got {series[0]}"
        assert series[3] == pytest.approx(28.75 / 1.875), (
            f"adjusted EWM, got {series[3]}"
        )

    def test_gap_step_stays_nan(self):
        """A gap step comes back NaN rather than the carried value."""
        coll = _collection({(0, 0): [10.0, np.nan, 10.0]})
        series = [ds.io.read_array()[0, 0] for ds in coll.rolling_exp(0.5).datasets]
        assert np.isnan(series[1]), f"gap step stays NaN, got {series[1]}"

    def test_alpha_out_of_range_raises(self):
        """alpha must be in (0, 1]."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0]})
        with pytest.raises(ValueError, match="alpha must be in"):
            coll.rolling_exp(1.5)


class TestInterpSentinel:
    """`interp` must mask the numeric no-data sentinel, not blend it (review R1 H1)."""

    def test_sentinel_is_masked_not_blended(self):
        """A -9999 sentinel is a gap: interp returns NaN near it, not a value blended with it.

        Test scenario:
            Pixel (0,0) is 0, -9999(sentinel), 2, 4 on days 0..3. Interpolating onto 0.5 (next
            to the gap) must be NaN — not -4999.5, which blending the sentinel as data would give
            — while 2.5 (in the gap-free tail, between 2 and 4) still interpolates to 3.0.
        """
        frames = [np.full((1, 1), v, dtype="float64") for v in (0.0, -9999.0, 2.0, 4.0)]
        scenes = [
            Dataset.from_array(f, no_data_value=-9999.0, geo_ref=_GEO) for f in frames
        ]
        coll = DatasetCollection(scenes[0], 4, datasets=scenes)
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        new_times = pd.to_datetime(
            ["2000-01-01 12:00", "2000-01-03 12:00"]
        )  # days 0.5, 2.5
        series = [
            ds.io.read_array()[0, 0] for ds in coll.interp(times, new_times).datasets
        ]
        assert np.isnan(series[0]), (
            f"gap next to the sentinel is NaN, not blended, got {series[0]}"
        )
        assert series[1] == pytest.approx(3.0), (
            f"gap-free tail still interpolates, got {series[1]}"
        )


class TestHowValidation:
    """`weighted` / `rolling_exp` reject an unsupported `how` cleanly (review R1 M1/L1)."""

    def test_weighted_rejects_unknown_how(self):
        """An unsupported `how` raises instead of silently returning the std."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0]})
        with pytest.raises(ValueError, match="how must be one of"):
            coll.weighted([1.0, 1.0, 1.0, 1.0], how="median")

    def test_rolling_exp_rejects_unknown_how(self):
        """An unsupported `how` raises a clean ValueError, not a leaky pandas AttributeError."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0]})
        with pytest.raises(ValueError, match="how must be one of"):
            coll.rolling_exp(0.5, how="median")


class TestMultiBandTail:
    """Multi-band band-major paths for the new reducing methods (review R1 test gap)."""

    def test_curvefit_is_band_major(self):
        """A 2-band curvefit is band-major: [b0_a, b0_b, b1_a, b1_b].

        Test scenario:
            Band 0 is the line 1,3,5,7 (a=2,b=1); band 1 is 0,10,20,30 (a=10,b=0) on days 0..3.
        """

        def model(x, a, b):
            return a * x + b

        coll = _multiband_collection(
            {0: [1.0, 3.0, 5.0, 7.0], 1: [0.0, 10.0, 20.0, 30.0]}
        )
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        arr = coll.curvefit(times, model, p0=[1.0, 0.0]).io.read_array()
        got = [arr[i][0, 0] for i in range(4)]
        assert got == pytest.approx([2.0, 1.0, 10.0, 0.0]), (
            f"band-major params, got {got}"
        )

    def test_weighted_keeps_bands(self):
        """A 2-band weighted mean reduces each band to its own grid."""
        coll = _multiband_collection(
            {0: [1.0, 2.0, 3.0, 4.0], 1: [10.0, 20.0, 30.0, 40.0]}
        )
        arr = coll.weighted([1.0, 1.0, 1.0, 1.0]).io.read_array()
        assert arr.shape[0] == 2, f"two bands kept, got {arr.shape}"
        assert arr[0][0, 0] == pytest.approx(2.5), f"band 0 mean, got {arr[0][0, 0]}"
        assert arr[1][0, 0] == pytest.approx(25.0), f"band 1 mean, got {arr[1][0, 0]}"


class TestInterpTargetValidation:
    """`interp` validates `new_times` too, not just `times` (review R2 L1)."""

    def test_empty_target_raises_cleanly(self):
        """An empty `new_times` raises a clear ValueError, not a raw IndexError."""
        coll = _collection({(0, 0): [0.0, 2.0, 4.0, 6.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        with pytest.raises(ValueError, match="new_times is empty"):
            coll.interp(times, [])

    def test_nat_target_raises_unparseable(self):
        """A NaT in `new_times` raises the unparseable-times message."""
        coll = _collection({(0, 0): [0.0, 2.0, 4.0, 6.0]})
        times = pd.date_range("2000-01-01", periods=4, freq="D")
        target = [pd.Timestamp("2000-01-01 12:00"), pd.NaT]
        with pytest.raises(ValueError, match="unparseable"):
            coll.interp(times, target)


_DAYS = list(pd.date_range("2000-01-01", periods=4, freq="D"))


class TestSameLengthKeepsTime:
    """An analytic that keeps the time axis hands on the collection's own `time`."""

    @pytest.mark.parametrize(
        ("name", "args"),
        [
            ("anomaly", (_DAYS,)),
            ("bfill", ()),
            ("cumprod", ()),
            ("cumsum", ()),
            ("cumulative_integrate", (_DAYS,)),
            ("differentiate", (_DAYS,)),
            ("ffill", ()),
            ("interpolate_na", (_DAYS,)),
            ("rank", ()),
            ("rolling", (2,)),
            ("rolling_exp", (0.5,)),
            ("shift", ()),
        ],
    )
    def test_the_result_carries_the_time_of_the_stack(self, name, args):
        """Four dated steps in, the same four dates out."""
        coll = _collection({(0, 0): [1.0, 2.0, 4.0, 3.0]})
        coll.time = _DAYS
        out = getattr(coll.series, name)(*args)
        assert out.time_length == 4, f"four steps kept, got {out.time_length}"
        assert list(out.time) == _DAYS, f"the same dates, got {out.time}"


class TestRefusals:
    """Input an analytic cannot answer for is refused with a message that says why."""

    @pytest.mark.parametrize(
        ("name", "args", "message"),
        [
            ("interp", (["2000", "nope", "2002", "2003"], _DAYS), "unparseable / NaT"),
            ("weighted", ([1.0, 1.0, 1.0],), "one weight per timestep"),
            ("dropna", (), "nothing would remain"),
        ],
    )
    def test_input_that_does_not_fit_the_stack(self, name, args, message):
        """An unreadable date, a weight too few, and a stack with a gap in every step."""
        coll = _collection({(0, 0): [np.nan] * 4})
        with pytest.raises(ValueError, match=message):
            getattr(coll.series, name)(*args)

    def test_dropna_rejects_unknown_how(self):
        """`how` is `any` or `all`."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0]})
        with pytest.raises(ValueError, match="how must be 'any' or 'all', got 'some'"):
            coll.series.dropna(how="some")

    def test_interp_like_needs_a_time_on_the_other_collection(self):
        """A collection without `time` gives nothing to interpolate onto."""
        coll = _collection({(0, 0): [1.0, 2.0, 3.0, 4.0]})
        with pytest.raises(ValueError, match="carries no time axis"):
            coll.series.interp_like(_DAYS, coll)
