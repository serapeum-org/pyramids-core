"""The `_cube(lazy=...)` seam and the streaming analytics' `lazy=` opt-in (#1726).

The streaming itself runs over `DatasetCollection.data`, i.e. the optional pyramids-lazy backend,
so the chunk-wise reduction is exercised in that plugin's suite. The tests that need it to be absent
hide it, so they give the same answer in an environment that has it.
These tests pin what lives in pyramids-core and needs no backend: the `_cube` cube-selection
(auto / force-lazy / force-eager), the non-raising availability probe's fallback, and that `rolling`
threads `lazy=` through to the seam. Monkeypatching stands in for the backend's dask cube.
"""

import numpy as np
import pytest

import pyramids.dataset.collection as collection_mod
from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.dataset import Dataset, DatasetCollection, GeoReference


def _collection(n: int = 3) -> DatasetCollection:
    """A small in-memory collection; construction needs no lazy backend."""
    geo = GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326)
    scenes = [
        Dataset.from_array(np.full((2, 2), float(i)), no_data_value=np.nan, geo_ref=geo)
        for i in range(n)
    ]
    return DatasetCollection(scenes[0], n, datasets=scenes)


@pytest.fixture
def without_a_backend(monkeypatch):
    """The lazy backend looks absent, also in an environment that has it."""

    def absent(*_args, **_kwargs):
        raise OptionalPackageDoesNotExist("no lazy backend")

    monkeypatch.setattr(collection_mod, "require_backend_method", absent)
    monkeypatch.setattr(collection_mod, "require_compute_backend", absent)


class TestCubeSelection:
    """`_cube(lazy=...)` chooses the dask cube or the eager stack."""

    def test_force_eager_returns_the_stacked_cube_even_with_a_backend(
        self, monkeypatch
    ):
        """`lazy=False` reads the eager stack even when the backend is available."""
        coll = _collection(n=3)
        monkeypatch.setattr(collection_mod, "_lazy_backend_available", lambda: True)
        monkeypatch.setattr(
            type(coll), "data", property(lambda self: "DASK"), raising=False
        )
        cube = coll.series._cube(lazy=False)
        assert isinstance(cube, np.ndarray), "lazy=False must give the eager numpy cube"
        assert cube.shape[0] == 3, "the eager cube stacks every timestep"

    def test_auto_without_a_backend_falls_back_to_eager(self, monkeypatch):
        """`lazy=None` reads eagerly when no backend is installed, instead of raising."""
        coll = _collection(n=3)
        monkeypatch.setattr(collection_mod, "_lazy_backend_available", lambda: False)
        cube = coll.series._cube(lazy=None)
        assert isinstance(cube, np.ndarray), "auto falls back to the eager cube"

    def test_auto_with_a_backend_uses_the_dask_cube(self, monkeypatch):
        """`lazy=None` uses `data` (the dask cube) when the backend is installed."""
        coll = _collection(n=3)
        monkeypatch.setattr(collection_mod, "_lazy_backend_available", lambda: True)
        monkeypatch.setattr(
            type(coll), "data", property(lambda self: "DASK"), raising=False
        )
        assert coll.series._cube(lazy=None) == "DASK", (
            "auto uses the dask cube when available"
        )

    def test_force_lazy_uses_the_dask_cube(self, monkeypatch):
        """`lazy=True` uses `data` regardless of the availability probe."""
        coll = _collection(n=3)
        monkeypatch.setattr(
            type(coll), "data", property(lambda self: "DASK"), raising=False
        )
        assert coll.series._cube(lazy=True) == "DASK", "lazy=True forces the dask cube"

    def test_the_dask_cube_opens_no_file(self, monkeypatch, tmp_path):
        """A file-backed collection hands over its dask cube without opening its files.

        Test scenario:
            The check for an empty collection counts the timesteps. Looking at `datasets` for that would
            open every file, and keep the handles for as long as the collection lives.
        """
        paths = [str(tmp_path / f"step_{index}.tif") for index in range(3)]
        for path, scene in zip(paths, _collection(n=3).datasets, strict=True):
            scene.io.to_file(path)
        coll = DatasetCollection.from_files(paths)
        monkeypatch.setattr(
            type(coll), "data", property(lambda self: "DASK"), raising=False
        )
        assert coll.series._cube(lazy=True) == "DASK"
        assert coll._datasets is None, "the files were opened"

    def test_force_lazy_without_a_backend_raises(self, without_a_backend):
        """`lazy=True` with no backend raises OptionalPackageDoesNotExist (via `data`)."""
        coll = _collection(n=3)
        with pytest.raises(OptionalPackageDoesNotExist):
            coll.series._cube(lazy=True)


class TestRollingLazy:
    """`rolling` threads `lazy=` through the `_cube` seam; the eager result is unchanged."""

    def test_force_eager_matches_the_default_eager_result(self):
        """rolling(lazy=False) equals the plain eager rolling, step for step."""
        coll = _collection(n=4)
        default = coll.rolling(2)
        forced = coll.rolling(2, lazy=False)
        got = np.stack([np.asarray(ds.io.read_array()) for ds in forced.datasets])
        want = np.stack([np.asarray(ds.io.read_array()) for ds in default.datasets])
        assert np.allclose(got, want, equal_nan=True), (
            "lazy=False changes nothing eager"
        )

    def test_lazy_true_is_routed_to_the_dask_cube(self, without_a_backend):
        """rolling(lazy=True) forces the dask path, so with no backend it raises via `data`."""
        coll = _collection(n=4)
        with pytest.raises(OptionalPackageDoesNotExist):
            coll.rolling(2, lazy=True)


_STREAMING = {
    "diff": lambda c, **k: c.diff(1, **k),
    "cumsum": lambda c, **k: c.cumsum(**k),
    "cumprod": lambda c, **k: c.cumprod(**k),
    "shift": lambda c, **k: c.shift(1, **k),
}


class TestStreamingMembersLazy:
    """diff / cumsum / cumprod / shift thread `lazy=` through the seam like rolling."""

    @pytest.mark.parametrize("name", list(_STREAMING))
    def test_force_eager_matches_the_default_eager_result(self, name):
        """`lazy=False` leaves each member's eager result unchanged, step for step."""
        call = _STREAMING[name]
        coll = _collection(n=4)
        default = call(coll)
        forced = call(coll, lazy=False)
        got = np.stack([np.asarray(d.io.read_array()) for d in forced.datasets])
        want = np.stack([np.asarray(d.io.read_array()) for d in default.datasets])
        assert np.allclose(got, want, equal_nan=True), (
            f"{name}: lazy=False changed the result"
        )

    @pytest.mark.parametrize("name", list(_STREAMING))
    def test_lazy_true_is_routed_to_the_dask_cube(self, without_a_backend, name):
        """`lazy=True` forces the dask path, so with no backend each raises via `data`."""
        call = _STREAMING[name]
        coll = _collection(n=4)
        with pytest.raises(OptionalPackageDoesNotExist):
            call(coll, lazy=True)


class TestBackendProbe:
    """`_lazy_backend_available()` probes the backend without raising."""

    def test_probe_agrees_with_the_auto_cube_choice(self):
        """The real probe returns a bool and matches what `_cube(lazy=None)` then selects.

        Exercises the actual try/except (not the monkeypatched stand-in): the backend is absent in
        the dev / bare-CI env, so the probe is False and auto falls back to the eager stack; in the
        lazy CI env it is True and auto uses the dask cube. Asserting the agreement keeps the test
        correct in both environments.
        """
        coll = _collection(n=3)
        available = collection_mod._lazy_backend_available()
        assert isinstance(available, bool), "the probe never raises; it returns a bool"
        cube = coll.series._cube(lazy=None)
        if available:
            assert not isinstance(cube, np.ndarray), (
                "with a backend, auto uses the dask cube"
            )
        else:
            assert isinstance(cube, np.ndarray), (
                "without a backend, auto falls back to eager"
            )

    def test_probe_true_when_the_backend_op_resolves(self, monkeypatch):
        """When `require_backend_method` resolves (no raise), the probe returns True.

        Covers the backend-present branch without the real pyramids-lazy backend by standing in a
        resolver that does not raise.
        """
        monkeypatch.setattr(
            collection_mod, "require_backend_method", lambda *a, **k: object()
        )
        assert collection_mod._lazy_backend_available() is True


class TestWrapSeriesSingleCompute:
    """`_wrap_series` collapses a lazy cube once at the boundary, not per step (round 2 M1)."""

    def test_the_cube_is_materialised_once_not_per_step(self):
        """A lazy-like cube is asarray'd once up front; per-step slicing never touches it again.

        A dask cube recomputes its graph on every `np.asarray(cube[step])`, so per-step collapse is
        quadratic for a cumulative op. The counting stand-in proves the cube is read once (its
        per-step `__getitem__` is never reached because the loop slices the numpy result).
        """
        coll = _collection(n=4)
        base = np.arange(4 * 2 * 2, dtype="float64").reshape(4, 2, 2)

        class _CountingCube:
            def __init__(self, arr):
                self._arr = arr
                self.getitem_calls = 0

            @property
            def shape(self):
                return self._arr.shape

            @property
            def dtype(self):
                return self._arr.dtype

            def __array__(self, dtype=None):
                return np.asarray(self._arr, dtype=dtype)

            def __getitem__(self, key):
                self.getitem_calls += 1
                return self._arr[key]

        cube = _CountingCube(base)
        out = coll.series._wrap_series(cube, time=None)
        assert cube.getitem_calls == 0, (
            "the cube is collapsed once via np.asarray, so per-step slicing hits the numpy result, "
            f"not the lazy cube (got {cube.getitem_calls} per-step accesses)"
        )
        assert len(out.datasets) == 4, "every step still becomes a scene"
