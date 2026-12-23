"""Tests for `Dataset.vector.trace_particles`, the unsteady flow tracer of #1909."""

from __future__ import annotations

import numpy as np
import pytest
from geopandas import GeoDataFrame
from shapely.geometry import Point

from pyramids.dataset import Dataset, GeoReference
from pyramids.feature import FeatureCollection

pytestmark = pytest.mark.core


def _flow(steps, *, epsg: int, top_left, cell_size: float, shape=(40, 40)):
    """A raster holding one u band then one v band per time step.

    Args:
        steps: One `(u, v)` pair of constant component values per time step.
        epsg: CRS of the raster.
        top_left: Top-left corner, as `GeoReference` wants it.
        cell_size: Square cell size.
        shape: Rows and columns.

    Returns:
        Dataset: Bands ordered as all the u steps, then all the v steps.
    """
    rows, cols = shape
    u_bands = [np.full((rows, cols), u, dtype="float64") for u, _ in steps]
    v_bands = [np.full((rows, cols), v, dtype="float64") for _, v in steps]
    arr = np.stack(u_bands + v_bands)
    ref = GeoReference(top_left_corner=top_left, cell_size=cell_size, epsg=epsg)
    return Dataset.from_array(arr=arr, geo_ref=ref, no_data_value=-9999.0)


def _seed(x: float, y: float, epsg: int) -> GeoDataFrame:
    """One seed point in the raster's own CRS."""
    return GeoDataFrame(geometry=[Point(x, y)], crs=f"EPSG:{epsg}")


class TestTraceParticles:
    """Tests for the `trace_particles` method."""

    def test_a_ramping_flow_moves_a_parcel_its_average_distance(self):
        """An eastward flow growing evenly 0 to 10 m/s over an hour carries 18,000 m.

        Test scenario:
            #1909's first definition-of-done item, and the one that distinguishes this
            method from `trace_streamlines`. Tracing the first time step alone gives 0 km
            and the last alone gives 36 km; following the flow as it changes gives 18 km,
            the time-average. Verified independent of the step count -- fourth-order
            Runge-Kutta integrates a field linear in time and constant in space exactly.
        """
        flow = _flow(
            [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)],
            epsg=32633,
            top_left=(0.0, 40000.0),
            cell_size=1000.0,
        )
        out = flow.vector.trace_particles(
            u_bands=[0, 1, 2],
            v_bands=[3, 4, 5],
            times=[0.0, 1800.0, 3600.0],
            seeds=_seed(2000.0, 20000.0, 32633),
            duration=3600.0,
        )
        coords = out.geometry.iloc[0].coords
        travelled = coords[-1][0] - coords[0][0]
        assert travelled == pytest.approx(18000.0, abs=1.0), (
            f"the time-average of a 0-to-10 m/s ramp is 18,000 m, got {travelled}"
        )
        assert coords[-1][1] == pytest.approx(coords[0][1], abs=1.0), (
            f"a purely eastward flow must not move the parcel north, got {coords[-1][1]}"
        )
        assert isinstance(out, FeatureCollection), f"got {type(out).__name__}"
