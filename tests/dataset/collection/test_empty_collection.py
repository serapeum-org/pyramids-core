"""What the along-time analytics do on a collection with no timesteps (#2066)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import pyramids.dataset.collection as collection_module
from pyramids.dataset import Dataset, DatasetCollection, GeoReference

pytestmark = pytest.mark.core

NO_TIMES = pd.DatetimeIndex([])


@pytest.fixture(params=[1, 2], ids=["one band", "two bands"])
def empty(request) -> DatasetCollection:
    """A collection of zero 2 x 3 rasters."""
    base = Dataset.from_array(
        np.ones((request.param, 2, 3), dtype="int16"),
        geo_ref=GeoReference(top_left_corner=(0, 2), cell_size=1.0, epsg=4326),
        no_data_value=-9999,
    )
    return DatasetCollection(base, time_length=0)


@pytest.mark.parametrize(
    "analytic",
    [
        lambda c: c.rank(),
        lambda c: c.cumsum(lazy=False),
        lambda c: c.cumprod(lazy=False),
        lambda c: c.diff(lazy=False),
        lambda c: c.rolling(3, "mean", lazy=False),
        lambda c: c.rolling_exp(0.5),
        lambda c: c.anomaly(NO_TIMES),
        lambda c: c.ffill(),
        lambda c: c.bfill(),
        lambda c: c.shift(1),
        lambda c: c.pad(1),
        lambda c: c.dropna(),
        lambda c: c.weighted([]),
        lambda c: c.argmax(),
        lambda c: c.argmin(),
        lambda c: c.idxmax(NO_TIMES),
        lambda c: c.idxmin(NO_TIMES),
    ],
    ids=(
        "rank cumsum cumprod diff rolling rolling_exp anomaly ffill bfill shift pad dropna "
        "weighted argmax argmin idxmax idxmin"
    ).split(),
)
def test_an_analytic_refuses_an_empty_collection(empty, analytic):
    """There is nothing to compute on, so no result is made up."""
    with pytest.raises(ValueError, match="empty collection"):
        analytic(empty)


@pytest.mark.parametrize("lazy", [None, True])
def test_the_lazy_way_refuses_it_with_the_same_error(empty, monkeypatch, lazy):
    """Whether pyramids-lazy is installed makes no difference to the answer."""
    monkeypatch.setattr(collection_module, "_lazy_backend_available", lambda: True)
    with pytest.raises(ValueError, match="empty collection"):
        empty.shift(1, lazy=lazy)


@pytest.mark.parametrize("name", ["mann_kendall", "harmonic", "interpolate_na"])
def test_an_analytic_that_reads_its_times_first_fails_on_them(empty, name):
    """These look up the first of the times before they read a raster."""
    with pytest.raises(IndexError):
        getattr(empty, name)(NO_TIMES)
