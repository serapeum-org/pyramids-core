"""The per-cell temporal analytics on a NetCDFBase — mann_kendall / harmonic / anomaly.

Parity with :class:`~pyramids.dataset.DatasetCollection`: each runs the same
``base/_timeseries`` kernel the collection does, wired here as an ``_AlongDim`` op that replaces
(mann_kendall / harmonic) or keeps (anomaly) the band dimension. Every plane is filled with its
step's value, so a cell's series along the band axis is known by construction and the expected
answer is written by hand.
"""

import numpy as np
import pytest

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase

NY, NX = 2, 3
_GEO = GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326)


def _variable(values, *, stamps=None, attrs=None, name="t") -> NetCDFBase:
    """A one-variable cube whose cell series along ``time`` is ``values``."""
    planes = np.stack([np.full((NY, NX), v, dtype="float64") for v in values])
    stamps = list(range(len(values))) if stamps is None else list(stamps)
    dims = ExtraDimensions(name="time", values=stamps, attrs=attrs)
    return NetCDFBase.from_array(
        planes, geo_ref=_GEO, variable_name=name, dims=dims
    ).get_variable(name)


class TestMannKendall:
    """`NetCDFBase.mann_kendall` — the trend test, `dim` replaced by a 4-stat axis."""

    def test_increasing_cell_is_significant_up_trend(self):
        """A strictly increasing cell has tau 1, direction +1 and a positive Sen slope.

        Test scenario:
            The cell series is 0..7 on day offsets 0..7; the `statistic` axis is
            [tau, p_value, direction, sens_slope].
        """
        mk = _variable([float(i) for i in range(8)]).mann_kendall("time")
        assert mk._band_dim_names == ("statistic",), mk._band_dim_names
        assert mk._band_dim_sizes == (4,), mk._band_dim_sizes
        arr = mk.read_array()
        assert arr[0, 0, 0] == pytest.approx(1.0), f"tau 1, got {arr[0, 0, 0]}"
        assert arr[2, 0, 0] == 1.0, f"direction +1, got {arr[2, 0, 0]}"
        assert arr[1, 0, 0] < 0.05, f"significant, p={arr[1, 0, 0]}"
        assert arr[3, 0, 0] > 0.0, f"positive Sen slope, got {arr[3, 0, 0]}"

    def test_matches_the_collection_bands(self):
        """The four NetCDFBase bands equal the collection's for the same series."""
        from pyramids.base.georeference import GeoReference as GR
        from pyramids.dataset import Dataset, DatasetCollection

        series = [1.0, 2.0, 2.0, 5.0, 4.0, 7.0, 8.0, 9.0]
        mk = _variable(series).mann_kendall("time").read_array()[:, 0, 0]
        geo = GR(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326)
        scenes = [
            Dataset.from_array(np.full((1, 1), v), no_data_value=np.nan, geo_ref=geo)
            for v in series
        ]
        coll = DatasetCollection(scenes[0], len(series), datasets=scenes)
        import pandas as pd

        coll_bands = coll.mann_kendall(
            pd.to_datetime([f"2000-01-0{i + 1}" for i in range(len(series))])
        ).io.read_array()[:, 0, 0]
        assert mk == pytest.approx(coll_bands, nan_ok=True), (
            f"netcdf {mk} vs collection {coll_bands}"
        )


class TestHarmonic:
    """`NetCDFBase.harmonic` — the seasonal decomposition, `dim` replaced by a harmonic axis."""

    def test_recovers_unit_amplitude(self):
        """A pure cosine of period 12 recovers amplitude 1 on its first harmonic.

        Test scenario:
            The cell series is cos(2*pi*t/12) over 12 steps; harmonic(n=1, period=12) gives
            [amp_1, phase_1, resid_sigma] and amp_1 == 1.
        """
        values = np.cos(2 * np.pi * np.arange(12) / 12.0).tolist()
        fit = _variable(values).harmonic("time", n_harmonics=1, period=12.0)
        assert fit._band_dim_names == ("harmonic",), fit._band_dim_names
        assert fit._band_dim_sizes == (3,), fit._band_dim_sizes
        assert fit.read_array()[0, 0, 0] == pytest.approx(1.0), "amp_1 == 1"


class TestAnomaly:
    """`NetCDFBase.anomaly` — the climatology departure, keeping the time axis."""

    def test_keeps_length_and_subtracts_the_month_mean(self):
        """Two identical years of monthly data give a zero anomaly everywhere.

        Test scenario:
            24 monthly steps whose value depends only on the calendar month (the same each
            year), so every month equals its own climatology -> anomaly 0, length kept at 24.
        """
        months = [float(i % 12) for i in range(24)]
        stamps = [30 * i for i in range(24)]
        var = _variable(
            months,
            stamps=stamps,
            attrs={"time": {"units": "days since 2000-01-01", "calendar": "360_day"}},
        )
        out = var.anomaly("time", climatology="doy", z=False)
        assert out._band_dim_names == ("time",), out._band_dim_names
        assert out._band_dim_sizes == (24,), out._band_dim_sizes
        arr = out.read_array()
        assert np.allclose(arr, 0.0), (
            f"identical years -> zero anomaly, got {arr[:, 0, 0]}"
        )

    def test_refuses_a_time_axis_without_cf_units(self):
        """Without CF units the offsets cannot be decoded, so anomaly refuses."""
        var = _variable([1.0, 2.0, 3.0, 4.0])
        with pytest.raises(ValueError, match="CF time units"):
            var.anomaly("time")


class TestMannKendallAxisPlacement:
    """`mann_kendall` must work when the fit dim is not the first band dim (review R2 H1)."""

    def test_time_at_second_band_axis(self):
        """A (level, time, y, x) variable tests along `time` (band axis 1), not axis 0.

        Test scenario:
            level 0 rises 0,2,4,6,8 (tau +1); level 1 falls (tau -1). `time` is replaced by the
            length-4 `statistic` axis in place (at index 1), so the result is (level, 4, y, x).
        """
        arr = np.zeros((2, 5, 1, 1), dtype="float64")
        arr[0, :, 0, 0] = [0.0, 2.0, 4.0, 6.0, 8.0]
        arr[1, :, 0, 0] = [8.0, 6.0, 4.0, 2.0, 0.0]
        var = NetCDFBase.from_array(
            arr,
            geo_ref=_GEO,
            variable_name="t",
            dims=ExtraDimensions(
                dims=[("level", [0.0, 1.0]), ("time", [0.0, 1.0, 2.0, 3.0, 4.0])]
            ),
        ).get_variable("t")
        mk = var.mann_kendall("time")
        assert mk._band_dim_names == ("level", "statistic"), mk._band_dim_names
        assert mk._band_dim_sizes == (2, 4), mk._band_dim_sizes
        out = mk.read_array()  # (level, statistic, y, x)
        assert out[0, 0, 0, 0] == pytest.approx(1.0), (
            f"level 0 tau +1, got {out[0, 0, 0, 0]}"
        )
        assert out[1, 0, 0, 0] == pytest.approx(-1.0), (
            f"level 1 tau -1, got {out[1, 0, 0, 0]}"
        )
