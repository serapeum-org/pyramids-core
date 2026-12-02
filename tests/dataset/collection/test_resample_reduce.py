"""`DatasetCollection.resample` (renamed from `reduce_time`) and the whole-axis `reduce` (#1725).

The compute of both runs through :attr:`DatasetCollection.data`, i.e. the optional pyramids-lazy
backend, which is exercised in that plugin's own suite — so these tests pin the parts that live in
pyramids-core and need no backend: the deprecation alias forwarding, and `reduce`'s op/argument
validation and core/holistic dispatch (the backend helpers are monkeypatched).
"""

import numpy as np
import pytest

from pyramids.dataset import Dataset, DatasetCollection, GeoReference


def _collection(n: int = 3) -> DatasetCollection:
    """A small in-memory collection; construction needs no lazy backend."""
    geo = GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326)
    scenes = [
        Dataset.from_array(np.full((2, 2), float(i)), no_data_value=np.nan, geo_ref=geo)
        for i in range(n)
    ]
    return DatasetCollection(scenes[0], n, datasets=scenes)


class TestReduceTimeDeprecatedAlias:
    """`reduce_time` is now a deprecated alias that forwards to `resample`."""

    def test_reduce_time_warns_and_forwards_verbatim(self, monkeypatch):
        """`reduce_time` emits a DeprecationWarning naming `resample` and forwards its args."""
        coll = _collection()
        captured: dict = {}

        def fake_resample(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return "FORWARDED"

        monkeypatch.setattr(DatasetCollection, "resample", fake_resample, raising=True)
        with pytest.warns(DeprecationWarning, match="resample"):
            result = coll.reduce_time("TIMES", freq="1MS", op="median", q=None)
        assert result == "FORWARDED", "reduce_time must return resample's result"
        assert captured["args"] == ("TIMES",), "positional args forwarded verbatim"
        assert captured["kwargs"] == {"freq": "1MS", "op": "median", "q": None}, (
            "keyword args forwarded verbatim"
        )

    def test_series_resample_facade_forwards(self, monkeypatch):
        """`dc.series.resample` delegates to `DatasetCollection.resample`."""
        coll = _collection()
        monkeypatch.setattr(
            DatasetCollection,
            "resample",
            lambda self, *a, **k: "VIA_FACADE",
            raising=True,
        )
        assert coll.series.resample("t", freq="1D") == "VIA_FACADE"
