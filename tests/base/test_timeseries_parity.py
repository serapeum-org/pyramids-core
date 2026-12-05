"""Cross-family parity for the per-pixel along-time analytics (#1711 / #1712).

The three dataset families — :class:`~pyramids.dataset.DatasetCollection`,
:class:`~pyramids.netcdf.NetCDFBase` and :class:`~pyramids.netcdf.ugrid.MeshDataset` — run
``mann_kendall`` / ``harmonic`` / ``anomaly`` over the **same** ``base/_timeseries`` kernels. This
module is the regression guard for the drift that the sharing design exists to prevent: it builds
one known series in each family, on aligned coordinates, and asserts both that the three expose the
same surface and that they return equivalent numbers.

The coordinates are deliberately integer / day-aligned so the numeric position each family measures
against is identical (the collection reduces timestamps to day offsets, the NetCDFBase axis stores raw
offsets, and the mesh decodes its stamps — on a 0,1,2,… axis these coincide).
"""

import numpy as np
import pandas as pd
import pytest

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset, DatasetCollection
from pyramids.netcdf import ExtraDimensions, NetCDFBase
from pyramids.netcdf import GeoReference as NcGeoReference
from pyramids.netcdf.ugrid import MeshDataset

_COLL_GEO = GeoReference(top_left_corner=(0.0, 1.0), cell_size=1.0, epsg=4326)
_NC_GEO = NcGeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326)
_MESH_NODE_X = np.array([0.0, 1.0, 2.0, 3.0])
_MESH_NODE_Y = np.array([0.0, 1.0, 0.0, 1.0])
_MESH_FACES = np.array([[0, 1, 2], [1, 2, 3]])


def _collection(series, times):
    """A single-pixel collection whose one cell carries ``series`` at ``times``."""
    scenes = [
        Dataset.from_array(np.full((1, 1), v), no_data_value=np.nan, geo_ref=_COLL_GEO)
        for v in series
    ]
    return DatasetCollection(scenes[0], len(series), datasets=scenes, time=list(times))


def _netcdf(series, stamps, attrs=None):
    """A single-cell NetCDFBase variable whose one cell carries ``series`` on ``stamps``."""
    planes = np.array(series, dtype="float64").reshape(len(series), 1, 1)
    dims = ExtraDimensions(name="time", values=list(stamps), attrs=attrs)
    return NetCDFBase.from_array(
        planes, geo_ref=_NC_GEO, variable_name="v", dims=dims
    ).get_variable("v")


def _mesh(series, time_values):
    """A two-face mesh whose faces both carry ``series`` at ``time_values``."""
    values = np.stack([np.asarray(series, dtype="float64")] * 2, axis=1)
    ds = MeshDataset.from_arrays(
        node_x=_MESH_NODE_X,
        node_y=_MESH_NODE_Y,
        face_node_connectivity=_MESH_FACES,
        data={"v": values},
        data_locations={"v": "face"},
    )
    ds["v"].attributes = {**ds["v"].attributes, "time_values": list(time_values)}
    return ds


def test_the_three_families_expose_the_same_surface():
    """mann_kendall / harmonic / anomaly are reachable on all three families."""
    for method in ("mann_kendall", "harmonic", "anomaly"):
        assert hasattr(DatasetCollection, method), f"collection lacks {method}"
        assert hasattr(NetCDFBase, method), f"NetCDFBase lacks {method}"
        assert hasattr(_mesh([0.0, 1.0], [0, 1]).selection, method), (
            f"mesh lacks {method}"
        )


class TestMannKendallParity:
    """The four Mann-Kendall bands agree across the three families."""

    SERIES = [1.0, 2.0, 2.0, 5.0, 4.0, 7.0, 8.0, 9.0]

    def test_bands_match(self):
        """tau / p_value / direction / sens_slope are equal on an aligned 0..7 axis."""
        stamps = list(range(8))
        coll = self._bands_collection()
        nc = self._netcdf_bands(stamps)
        mesh = self._mesh_bands(stamps)
        assert nc == pytest.approx(coll, nan_ok=True), (
            f"netcdf {nc} vs collection {coll}"
        )
        assert mesh == pytest.approx(coll, nan_ok=True), (
            f"mesh {mesh} vs collection {coll}"
        )

    def _bands_collection(self):
        times = pd.date_range("2000-01-01", periods=8, freq="D")
        return list(
            _collection(self.SERIES, times).mann_kendall(times).io.read_array()[:, 0, 0]
        )

    def _netcdf_bands(self, stamps):
        return list(
            _netcdf(self.SERIES, stamps).mann_kendall("time").read_array()[:, 0, 0]
        )

    def _mesh_bands(self, stamps):
        fitted = _mesh(self.SERIES, [float(s) for s in stamps]).selection.mann_kendall()
        return list(fitted["v"].data[:, 0])


class TestHarmonicParity:
    """The harmonic amplitude / phase / residual bands agree across the three families."""

    def test_bands_match(self):
        """A cosine of period 12 decomposes identically on an aligned 0..11 axis."""
        series = np.cos(2 * np.pi * np.arange(12) / 12.0).tolist()
        stamps = list(range(12))
        times = pd.date_range("2000-01-01", periods=12, freq="D")
        coll = list(
            _collection(series, times)
            .harmonic(times, n_harmonics=1, period=12.0)
            .io.read_array()[:, 0, 0]
        )
        nc = list(
            _netcdf(series, stamps)
            .harmonic("time", n_harmonics=1, period=12.0)
            .read_array()[:, 0, 0]
        )
        mesh = list(
            _mesh(series, [float(s) for s in stamps])
            .selection.harmonic(n_harmonics=1, period=12.0)["v"]
            .data[:, 0]
        )
        assert nc == pytest.approx(coll), f"netcdf {nc} vs collection {coll}"
        assert mesh == pytest.approx(coll), f"mesh {mesh} vs collection {coll}"

    def test_datetime_axis_annual_cycle_is_days_in_all_three(self):
        """On a real datetime axis, `period=365.25` recovers a unit annual cycle everywhere.

        Test scenario:
            36 monthly steps carrying cos(2*pi * day_offset / 365.25) — a true annual cycle of
            amplitude 1. The mesh decodes its stamps to datetimes (where the fitting kernels now
            measure in days, not seconds), so `harmonic(period=365.25)` must land amp_1 ≈ 1.0 and
            agree with the collection and NetCDFBase siblings. Before the days fix the mesh returned
            amp_1 ≈ 0.096.
        """
        dates = pd.date_range("2000-01-01", periods=36, freq="MS")
        day_offsets = [int((d - dates[0]).days) for d in dates]
        wave = np.cos(2 * np.pi * np.array(day_offsets) / 365.25).tolist()
        coll = _collection(wave, dates).harmonic(dates, n_harmonics=1, period=365.25)
        coll_amp = float(coll.io.read_array()[0, 0, 0])
        nc_amp = float(
            _netcdf(wave, day_offsets)
            .harmonic("time", n_harmonics=1, period=365.25)
            .read_array()[0, 0, 0]
        )
        mesh_amp = float(
            _mesh(wave, list(dates))
            .selection.harmonic(n_harmonics=1, period=365.25)["v"]
            .data[0, 0]
        )
        assert coll_amp == pytest.approx(1.0, abs=1e-3), f"collection amp {coll_amp}"
        assert nc_amp == pytest.approx(coll_amp, abs=1e-6), (
            f"netcdf {nc_amp} vs {coll_amp}"
        )
        assert mesh_amp == pytest.approx(coll_amp, abs=1e-6), (
            f"mesh {mesh_amp} vs {coll_amp}"
        )


class TestAnomalyParity:
    """The monthly anomalies agree across the three families."""

    def test_values_match(self):
        """Two years of monthly data de-seasonalise identically in all three."""
        months = [
            float(i % 12) + (i // 12) for i in range(24)
        ]  # a trend on top of the cycle
        dates = pd.date_range("2000-01-01", periods=24, freq="MS")
        day_offsets = [int((d - dates[0]).days) for d in dates]
        coll = np.array(
            [
                ds.io.read_array()[0, 0]
                for ds in _collection(months, dates)
                .anomaly(dates, climatology="month", z=False)
                .datasets
            ]
        )
        nc = (
            _netcdf(
                months,
                day_offsets,
                attrs={
                    "time": {"units": "days since 2000-01-01", "calendar": "standard"}
                },
            )
            .anomaly("time", climatology="month", z=False)
            .read_array()[:, 0, 0]
        )
        mesh = (
            _mesh(months, list(dates))
            .selection.anomaly(climatology="month", z=False)["v"]
            .data[:, 0]
        )
        assert nc == pytest.approx(coll, nan_ok=True), (
            f"netcdf {nc} vs collection {coll}"
        )
        assert mesh == pytest.approx(coll, nan_ok=True), (
            f"mesh {mesh} vs collection {coll}"
        )
