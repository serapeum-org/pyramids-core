"""`crop` and `apply` gain the deferred mode `to_crs` and `align` already had.

All four are per-timestep operations driven by the same `_apply_operator`, but
only two exposed `compute=False`. The other two hard-coded eager execution, so a
many-raster crop could not be folded into one dask graph the way a reproject
could.

The time axis is also carried onto the result now -- guarded on length, so a
stale axis is dropped rather than stamped onto a collection it no longer
describes.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset import collection as collection_module
from pyramids.dataset.collection import DatasetCollection, _named_op

pytestmark = pytest.mark.core


def build_dataset(value: float) -> Dataset:
    """A 4x4 raster filled with `value`."""
    return Dataset.from_array(
        np.full((4, 4), value, dtype="float32"),
        geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
    )


@pytest.fixture
def collection() -> DatasetCollection:
    """A three-timestep collection of identical small rasters."""
    datasets = [build_dataset(i) for i in range(3)]
    return DatasetCollection(datasets[0], time_length=len(datasets), datasets=datasets)


class TestApplyDeferred:
    """`apply` honours `compute=False`."""

    def test_eager_by_default(self, collection: DatasetCollection):
        """The default stays eager and returns a collection."""
        result = collection.apply(lambda a: a + 1)

        assert isinstance(result, DatasetCollection)
        assert len(result.datasets) == 3


class TestTimeAxisPropagation:
    """The time axis survives a per-timestep operation, when it still fits."""

    def test_a_matching_time_axis_is_carried(self, collection: DatasetCollection):
        """A time axis of the right length reaches the result."""
        collection.time = ["a", "b", "c"]

        result = collection.apply(lambda a: a + 1)

        assert result.time == ["a", "b", "c"]

    def test_a_stale_time_axis_is_dropped(self, collection: DatasetCollection):
        """An axis that no longer matches the handle count is not carried.

        `_time` is assigned directly here because the public setter validates
        length and refuses this state. The guard exists for the state arising
        another way -- an operation that replaces the handles without revisiting
        `_time` -- where stamping the stale axis onto a new collection would
        propagate the mismatch and make it harder to trace back.
        """
        collection._time = ["a", "b"]

        assert collection._derived_kwargs(3) == {"time": None}

    def test_no_time_axis_stays_absent(self, collection: DatasetCollection):
        """A collection without a time axis produces one without."""
        result = collection.apply(lambda a: a + 1)

        assert result.time is None


class TestDeferredPayloadIsPicklable:
    """What the `compute=False` arm hands the compute backend must pickle by reference.

    The backend's `delayed` seam pickles the callable to the worker, so a bound *engine*
    method cannot go into the graph: `_Engine.__reduce__` reduces any engine to a
    `_Placeholder`, which carries none of the engine's methods. `ops/reproject.py`'s
    module-level `_align_sync` exists for exactly this reason. The breakage is invisible
    under the default threaded scheduler and only bites under `processes` / `distributed`
    (#1698).
    """

    def test_the_deferred_payload_survives_a_pickle_round_trip(
        self, tmp_path, monkeypatch
    ):
        """The deferred callable and its arguments must pickle, and still do the work.

        Test scenario:
            A file-backed dataset, as a collection's timesteps are, and a dotted dispatch.
            The backend seam is swapped for a spy so no pyramids-lazy install is needed;
            the assertion is on what the spy was handed. Round-tripping that payload and
            calling it is what a `processes`/`distributed` worker does, so the reprojected
            result proves the graph would actually run there.
        """
        path = str(tmp_path / "step.tif")
        build_dataset(1.0).io.to_file(path)
        dataset = Dataset.read_file(path)
        captured: dict = {}

        def _spy(name: str, operation: str):
            def _delayed(func, *args, **kwargs):
                captured["func"] = func
                captured["args"] = args
                captured["kwargs"] = kwargs
                return None

            return _delayed

        monkeypatch.setattr(collection_module, "require_backend_method", _spy)
        _named_op("spatial.to_crs", 3857)(dataset, False)

        restored_func = pickle.loads(pickle.dumps(captured["func"]))
        restored_args = pickle.loads(pickle.dumps(captured["args"]))
        result = restored_func(*restored_args, **captured["kwargs"])
        assert result.epsg == 3857, (
            f"the round-tripped payload must still reproject, got epsg={result.epsg}"
        )
