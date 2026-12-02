"""`DatasetCollection.resample` (renamed from `reduce_time`) and the whole-axis `reduce` (#1725).

The compute of both runs through :attr:`DatasetCollection.data`, i.e. the optional pyramids-lazy
backend, which is exercised in that plugin's own suite — so these tests pin the parts that live in
pyramids-core and need no backend: the deprecation alias forwarding, and `reduce`'s op/argument
validation and core/holistic dispatch (the backend helpers are monkeypatched).
"""

import numpy as np
import pytest

import pyramids.dataset.collection as collection_mod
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


class TestReduceDispatch:
    """`reduce(op)` routes core ops through `_reduce` and holistic ops through a single window."""

    def test_core_op_shares_the_reduce_compute_and_wraps_a_dataset(self, monkeypatch):
        """A core op calls `_reduce` (so `reduce("mean")` matches `mean()`) and wraps a Dataset."""
        coll = _collection()
        expected = np.array([[[7.0, 8.0], [9.0, 10.0]]])
        seen = {}

        def fake_reduce(self, op, *, skipna):
            seen["op"] = op
            seen["skipna"] = skipna
            return expected

        monkeypatch.setattr(DatasetCollection, "_reduce", fake_reduce, raising=True)
        result = coll.reduce("mean", skipna=False)
        assert isinstance(result, Dataset), "reduce returns a grid-attached Dataset"
        assert np.asarray(result.read_array()).ravel().tolist() == [7.0, 8.0, 9.0, 10.0]
        assert seen == {"op": "mean", "skipna": False}, "core op delegates to _reduce"

    def test_holistic_op_runs_one_all_encompassing_window(self, monkeypatch):
        """A holistic op calls `_grouped_reduce_time` with every step in one window, label 0."""
        coll = _collection(n=3)
        expected = np.array([[[1.0, 2.0], [3.0, 4.0]]])
        seen = {}

        def fake_grouped(
            data, label_array, ordered_labels, op, *, skipna, q, index, min_count=0
        ):
            seen["labels"] = np.asarray(label_array).tolist()
            seen["ordered"] = list(ordered_labels)
            seen["op"] = op
            return {0: expected}

        monkeypatch.setattr(
            collection_mod, "_grouped_reduce_time", fake_grouped, raising=True
        )
        monkeypatch.setattr(
            type(coll), "data", property(lambda self: "CUBE"), raising=False
        )
        result = coll.reduce("median")
        assert np.asarray(result.read_array()).ravel().tolist() == [1.0, 2.0, 3.0, 4.0]
        assert seen["labels"] == [0, 0, 0], "every timestep folds into one window"
        assert seen["ordered"] == [0], "exactly one output window"
        assert seen["op"] == "median"

    def test_trend_without_times_is_rejected_before_the_backend(self):
        """`trend` / `sens_slope` need the timestep spacing, so omitting times raises."""
        coll = _collection()
        with pytest.raises(ValueError, match="needs times"):
            coll.reduce("trend")

    def test_an_unknown_op_is_rejected(self):
        """An op outside TIME_REDUCE_OPS raises via the shared validator."""
        coll = _collection()
        with pytest.raises(ValueError, match="op must be one of"):
            coll.reduce("nonsense")

    def test_percentile_without_q_is_rejected(self):
        """`percentile` needs a level, so omitting q raises before any compute."""
        coll = _collection()
        with pytest.raises(ValueError):
            coll.reduce("percentile")

    def test_a_holistic_op_accepts_matching_times(self, monkeypatch):
        """Given times of the right length, a holistic op still folds into one window."""
        coll = _collection(n=3)
        expected = np.array([[[5.0, 6.0], [7.0, 8.0]]])

        def fake_grouped(
            data, label_array, ordered_labels, op, *, skipna, q, index, min_count=0
        ):
            assert len(index) == 3, "the coerced index matches the collection length"
            return {0: expected}

        monkeypatch.setattr(
            collection_mod, "_grouped_reduce_time", fake_grouped, raising=True
        )
        monkeypatch.setattr(
            type(coll), "data", property(lambda self: "CUBE"), raising=False
        )
        result = coll.reduce("trend", ["2000", "2001", "2002"])
        assert np.asarray(result.read_array()).ravel().tolist() == [5.0, 6.0, 7.0, 8.0]

    def test_times_of_the_wrong_length_are_rejected(self):
        """`times` must match the collection's timestep count."""
        coll = _collection(n=3)
        with pytest.raises(ValueError, match="entries but the collection has"):
            coll.reduce("median", ["2000", "2001"])

    def test_times_with_an_unparseable_entry_are_rejected(self):
        """An unparseable / NaT timestamp in `times` raises before any compute."""
        coll = _collection(n=3)
        with pytest.raises(ValueError, match="unparseable"):
            coll.reduce("median", ["2000", "not-a-date", "2002"])

    def test_series_reduce_facade_forwards(self, monkeypatch):
        """`dc.series.reduce` delegates to `DatasetCollection.reduce`."""
        coll = _collection()
        monkeypatch.setattr(
            DatasetCollection,
            "reduce",
            lambda self, *a, **k: "VIA_FACADE",
            raising=True,
        )
        assert coll.series.reduce("median") == "VIA_FACADE"

    def test_a_core_op_also_validates_given_times(self):
        """Given times, a core op validates them too (L1) — the Raises contract is unconditional."""
        coll = _collection(n=3)
        with pytest.raises(ValueError, match="entries but the collection has"):
            coll.reduce("mean", ["2000", "2001"])
        with pytest.raises(ValueError, match="unparseable"):
            coll.reduce("sum", ["2000", "not-a-date", "2002"])
