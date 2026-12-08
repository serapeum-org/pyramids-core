"""Tests for the window-addressable write target (`ds.io.write_target`, issue #1774)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from pyramids.base import _compute_backend as cb
from pyramids.base._errors import OutOfBoundsError, ReadOnlyError
from pyramids.base._locks import DummyLock
from pyramids.dataset import Dataset, GeoReference, Window


@pytest.fixture
def target_dataset(tmp_path: Path) -> Dataset:
    """An 8x8 float32 raster on disk, opened for writing."""
    return Dataset.create(
        8,
        8,
        dtype="float32",
        geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326),
        no_data_value=-9999.0,
        path=str(tmp_path / "out.tif"),
    )


class TestWriteTarget:
    """The `__setitem__`-addressable view returned by `ds.io.write_target`."""

    def test_setitem_writes_the_block(self, target_dataset: Dataset):
        """`target[rows, cols] = ndarray` lands the block at that window.

        Test scenario:
            Assigning a 4x4 block of ones at `[0:4, 0:4]` makes a read of that
            window return ones -- the DoD oracle from issue #1774.
        """
        target = target_dataset.io.write_target()
        target[0:4, 0:4] = np.ones((4, 4), dtype="float32")

        got = np.asarray(target_dataset.io.read_array())[0:4, 0:4]
        assert np.array_equal(got, np.ones((4, 4))), f"block not written: {got}"

    def test_setitem_writes_an_offset_block(self, target_dataset: Dataset):
        """A non-zero offset writes at that offset and leaves the rest alone.

        Test scenario:
            Writing twos at `[4:8, 4:8]` fills only that quadrant; the top-left
            quadrant keeps the no-data value, proving the offset is honoured.
        """
        target = target_dataset.io.write_target()
        target[4:8, 4:8] = np.full((4, 4), 2.0, dtype="float32")

        arr = np.asarray(target_dataset.io.read_array())
        assert np.array_equal(arr[4:8, 4:8], np.full((4, 4), 2.0)), arr[4:8, 4:8]
        assert np.all(arr[0:4, 0:4] == -9999.0), arr[0:4, 0:4]

    def test_shape_and_dtype_mirror_the_band(self, target_dataset: Dataset):
        """The target reports the band's shape and dtype for source validation."""
        target = target_dataset.io.write_target()
        assert target.shape == (8, 8), target.shape
        assert np.dtype(target.dtype) == np.dtype("float32"), target.dtype

    def test_a_read_only_dataset_is_refused(self, tmp_path: Path):
        """A read-only dataset cannot hand out a write target."""
        path = tmp_path / "ro.tif"
        Dataset.create(
            4,
            4,
            dtype="float32",
            geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326),
            no_data_value=-9999.0,
            path=str(path),
        )
        read_only = Dataset.read_file(str(path))
        with pytest.raises(ReadOnlyError):
            read_only.io.write_target()

    def test_a_block_past_the_edge_is_refused(self, target_dataset: Dataset):
        """A window reaching past the raster is rejected, not silently clipped."""
        target = target_dataset.io.write_target()
        with pytest.raises(Exception) as exc:
            target[6:12, 6:12] = np.ones((6, 6), dtype="float32")
        assert (
            "outside" in str(exc.value).lower() or "bound" in str(exc.value).lower()
        ), f"expected an out-of-bounds complaint, got: {exc.value}"

    def test_concurrent_block_writes_do_not_tear(self, target_dataset: Dataset):
        """Four threads writing disjoint blocks under the lock produce no torn pixels.

        Test scenario:
            Each 4x4 quadrant is written by its own thread through one shared
            target and lock; afterwards every quadrant holds exactly its own
            marker value. Exercises the GDAL-handle serialisation without dask.
        """
        target = target_dataset.io.write_target(lock=target_dataset.io.write_lock())
        # A list of pairs, not a dict: `slice` is unhashable before Python 3.12, so a
        # dict keyed by slices raises `TypeError: unhashable type: 'slice'` on py311.
        quadrants = [
            ((slice(0, 4), slice(0, 4)), 1.0),
            ((slice(0, 4), slice(4, 8)), 2.0),
            ((slice(4, 8), slice(0, 4)), 3.0),
            ((slice(4, 8), slice(4, 8)), 4.0),
        ]

        def write(item):
            key, value = item
            target[key] = np.full((4, 4), value, dtype="float32")

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(write, quadrants))

        arr = np.asarray(target_dataset.io.read_array())
        for key, value in quadrants:
            assert np.all(arr[key] == value), f"quadrant {key} torn: {arr[key]}"


class TestWriteLock:
    """`ds.io.write_lock` -- the serialising lock for windowed writes."""

    def test_the_same_dataset_yields_one_shared_mutex(self, target_dataset: Dataset):
        """Two calls share the underlying mutex, despite a fresh `_IO` per access.

        Test scenario:
            `Dataset.io` builds a new `_IO` on every access, so a lock held on the
            accessor would be a different lock each call. Holding one and probing
            the other proves they share a mutex.
        """
        first = target_dataset.io.write_lock()
        second = target_dataset.io.write_lock()
        with first:
            assert second.locked(), "write_lock() handed out two independent mutexes"


class TestWriteLockInMemory:
    """`write_lock` on a raster with no path on disk."""

    def test_an_in_memory_raster_still_gets_one_shared_mutex(self):
        """A MEM dataset (empty `file_name`) keys its lock on object identity.

        Test scenario:
            `write_lock` tokens on the dataset's path, but an in-memory raster has
            `file_name == ""`, so it falls back to `mem-<id>`. Two calls on one dataset
            must still share a mutex, and two separate datasets must not -- otherwise
            every MEM raster would serialise against every other.
        """
        first_ds = Dataset.create(
            4,
            4,
            dtype="float32",
            geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326),
            no_data_value=-9999.0,
        )
        second_ds = Dataset.create(
            4,
            4,
            dtype="float32",
            geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326),
            no_data_value=-9999.0,
        )
        assert first_ds.file_name == "", (
            f"expected a MEM raster: {first_ds.file_name!r}"
        )

        with first_ds.io.write_lock():
            assert first_ds.io.write_lock().locked(), "one dataset must share one mutex"
            assert not second_ds.io.write_lock().locked(), (
                "two in-memory datasets must not share a mutex"
            )


class TestWriteTargetKeyHandling:
    """How `WriteTarget.__setitem__` interprets and validates its key."""

    def test_a_single_slice_key_spans_every_column(self, target_dataset: Dataset):
        """`target[rows] = block` writes those rows across the full width."""
        target = target_dataset.io.write_target()
        target[0:2] = np.full((2, 8), 5.0, dtype="float32")

        arr = np.asarray(target_dataset.io.read_array())
        assert np.all(arr[0:2, :] == 5.0), arr[0:2, :]
        assert np.all(arr[2:, :] == -9999.0), arr[2:, :]

    def test_a_full_extent_key_writes_the_whole_band(self, target_dataset: Dataset):
        """`target[:, :] = block` fills the band, exercising the `slice(None)` bounds."""
        target = target_dataset.io.write_target()
        target[:, :] = np.full((8, 8), 3.0, dtype="float32")

        assert np.all(np.asarray(target_dataset.io.read_array()) == 3.0)

    @pytest.mark.parametrize(
        "key",
        [0, (0, 0), (slice(0, 2), 0), (slice(0, 2), slice(0, 2), slice(0, 2)), "rows"],
        ids=["bare-int", "int-tuple", "mixed-tuple", "three-slices", "string"],
    )
    def test_a_key_that_is_not_slices_is_refused(self, target_dataset: Dataset, key):
        """A key that is not a slice or a 2-tuple of slices raises `TypeError`.

        Args:
            key: The unsupported key form under test.
        """
        target = target_dataset.io.write_target()
        with pytest.raises(TypeError) as exc:
            target[key] = np.ones((2, 2), dtype="float32")
        assert "slice" in str(exc.value), (
            f"message must name the key contract: {exc.value}"
        )

    @pytest.mark.parametrize(
        "key",
        [(slice(0, 4, 2), slice(0, 4)), (slice(0, 4), slice(0, 4, 2))],
        ids=["strided-rows", "strided-cols"],
    )
    def test_a_strided_slice_is_refused(self, target_dataset: Dataset, key):
        """A step other than 1 raises `TypeError`; GDAL writes contiguous windows only.

        Args:
            key: A key carrying a step on one axis.
        """
        target = target_dataset.io.write_target()
        with pytest.raises(TypeError) as exc:
            target[key] = np.ones((2, 4), dtype="float32")
        assert "step" in str(exc.value), f"message must name the step: {exc.value}"

    def test_a_block_whose_shape_misses_the_window_is_refused(
        self, target_dataset: Dataset
    ):
        """A value whose shape differs from the window raises `ValueError`."""
        target = target_dataset.io.write_target()
        with pytest.raises(ValueError) as exc:
            target[0:4, 0:4] = np.ones((2, 2), dtype="float32")
        assert "does not match the window" in str(exc.value), str(exc.value)

    def test_a_negative_slice_start_is_refused(self, target_dataset: Dataset):
        """A negative offset is refused rather than wrapping like a numpy index."""
        target = target_dataset.io.write_target()
        with pytest.raises(OutOfBoundsError) as exc:
            target[-2:2, 0:2] = np.ones((4, 2), dtype="float32")
        assert "outside" in str(exc.value), str(exc.value)

    def test_repr_names_the_band_and_shape(self, target_dataset: Dataset):
        """`repr` identifies which band and extent the target writes into."""
        text = repr(target_dataset.io.write_target())
        assert "WriteTarget" in text, f"repr must name the class: {text}"
        assert "band=0" in text, f"repr must name the band: {text}"
        assert "(8, 8)" in text, f"repr must name the extent: {text}"


class TestWriteTargetLockAndBand:
    """`write_target`'s `lock` and `band` arguments."""

    def test_lock_false_opts_out_of_locking(self, target_dataset: Dataset):
        """`lock=False` installs a `DummyLock`, for a caller that locks elsewhere."""
        target = target_dataset.io.write_target(lock=False)
        assert isinstance(target._lock, DummyLock), type(target._lock)

    def test_lock_none_uses_the_shared_write_lock(self, target_dataset: Dataset):
        """`lock=None` (default) installs the dataset's shared, serialising lock."""
        target = target_dataset.io.write_target()
        with target_dataset.io.write_lock():
            assert target._lock.locked(), "default lock is not the shared write lock"

    def test_an_explicit_lock_is_used_as_given(self, target_dataset: Dataset):
        """A caller-supplied lock is installed unchanged."""
        supplied = target_dataset.io.write_lock()
        target = target_dataset.io.write_target(lock=supplied)
        assert target._lock is supplied, "a supplied lock must be used as given"

    def test_an_out_of_range_band_is_refused(self, target_dataset: Dataset):
        """A band index past the raster's band count raises."""
        with pytest.raises(Exception) as exc:
            target_dataset.io.write_target(band=5)
        assert "band" in str(exc.value).lower(), (
            f"message must name the band: {exc.value}"
        )


class LazyStandIn:
    """Duck-types a dask array for `protocols.is_lazy` (needs `dask` and `compute`)."""

    dask: dict = {}

    def __init__(self, array: np.ndarray) -> None:
        self._array = array
        self.shape = array.shape
        self.ndim = array.ndim
        self.dtype = array.dtype

    def compute(self) -> np.ndarray:
        """Return the materialised array."""
        return self._array


@pytest.fixture
def recording_backend(monkeypatch):
    """Install a fake compute backend that records the lazy-write call and stores blocks.

    Mimics `dask.array.store`: it decomposes the source into 2x2 blocks and assigns each
    through the target, so a mid-store failure leaves earlier blocks committed -- which is
    what makes a partial write observable.
    """
    calls: list[dict] = []

    class _Backend:
        api_version = cb.COMPUTE_BACKEND_API_VERSION

        def write_raster_array_lazy(self, array, target, *, region=None, lock=None):
            calls.append(
                {"array": array, "target": target, "region": region, "lock": lock}
            )
            block = np.asarray(array.compute())
            row_slice, col_slice = region
            row_off = row_slice.start or 0
            col_off = col_slice.start or 0
            for i in range(0, block.shape[-2], 2):
                for j in range(0, block.shape[-1], 2):
                    sub = block[..., i : i + 2, j : j + 2]
                    target[
                        row_off + i : row_off + i + sub.shape[-2],
                        col_off + j : col_off + j + sub.shape[-1],
                    ] = sub

    backend = _Backend()
    monkeypatch.setattr(cb, "_CACHE", {"lazy": backend})
    yield backend, calls
    cb.clear_compute_backend_cache()


class TestLazyWriteDispatch:
    """`write_array`'s lazy branch: the window it hands over, and when it refuses."""

    def test_an_out_of_bounds_lazy_window_writes_nothing(
        self, target_dataset: Dataset, recording_backend
    ):
        """An out-of-range lazy window is refused before any byte is written.

        Test scenario:
            The eager path rejects `top_left_corner=[6, 6]` for a 6x6 block on an 8x8
            raster atomically. The lazy path must do the same: raise `OutOfBoundsError`
            and leave every cell at the no-data value, rather than committing the
            in-bounds blocks first and failing mid-store.
        """
        _backend, _calls = recording_backend
        lazy = LazyStandIn(np.ones((6, 6), dtype="float32"))

        with pytest.raises(OutOfBoundsError):
            target_dataset.io.write_array(lazy, top_left_corner=[6, 6])

        arr = np.asarray(target_dataset.io.read_array())
        assert np.all(arr == -9999.0), (
            f"an out-of-bounds lazy write must not mutate the raster, got {arr}"
        )

    def test_a_3d_lazy_array_is_refused_by_pyramids_not_gdal(
        self, target_dataset: Dataset, recording_backend
    ):
        """A 3D lazy array is refused with a branded message before any byte is written.

        Test scenario:
            A write target addresses one band, so the lazy path cannot serve
            `write_array`'s documented 3D multi-band form. It must say so itself -- the
            eager path's wording -- rather than letting a `(bands, rows, cols)` block
            reach GDAL, which answers with a bare `ValueError: expected array of dim 2`
            after earlier blocks have already been committed.
        """
        _backend, _calls = recording_backend
        lazy = LazyStandIn(np.ones((3, 4, 4), dtype="float32"))

        with pytest.raises(ValueError) as exc:
            target_dataset.io.write_array(lazy)

        assert "2D" in str(exc.value), (
            f"message must name the 2D requirement: {exc.value}"
        )
        arr = np.asarray(target_dataset.io.read_array())
        assert np.all(arr == -9999.0), f"a refused lazy write must not mutate: {arr}"

    def test_a_block_of_the_wrong_ndim_is_refused_by_the_target(
        self, target_dataset: Dataset
    ):
        """A block whose ndim differs from the window is refused by pyramids, not GDAL."""
        target = target_dataset.io.write_target()
        with pytest.raises(ValueError) as exc:
            target[0:2, 0:2] = np.ones((1, 2, 2), dtype="float32")
        assert "does not match the window" in str(exc.value), str(exc.value)

    def test_the_dispatch_hands_the_backend_absolute_region_and_a_real_lock(
        self, target_dataset: Dataset, recording_backend
    ):
        """The backend receives the window as absolute cell slices, plus the real mutex.

        Test scenario:
            `region` is the single most likely thing for a plugin to get wrong, so pin it:
            `top_left_corner=[2, 3]` with a 4x4 block must arrive as
            `(slice(2, 6), slice(3, 7))` -- absolute, not block-relative. The target itself
            carries a `DummyLock` because the real lock is passed separately; locking in
            both places on one token would self-deadlock a non-reentrant mutex.
        """
        _backend, calls = recording_backend
        lazy = LazyStandIn(np.ones((4, 4), dtype="float32"))

        target_dataset.io.write_array(lazy, top_left_corner=[2, 3])

        assert len(calls) == 1, f"expected one dispatch, got {len(calls)}"
        call = calls[0]
        assert call["region"] == (slice(2, 6), slice(3, 7)), (
            f"region must be absolute cell slices, got {call['region']}"
        )
        assert isinstance(call["target"]._lock, DummyLock), (
            f"the target must not lock; the backend holds the real one: {call['target']._lock}"
        )
        assert call["lock"] is not None, "the backend must be handed a lock"
        assert not isinstance(call["lock"], DummyLock), (
            f"the backend's lock must be a real mutex, got {call['lock']}"
        )
        assert np.all(np.asarray(target_dataset.io.read_array())[2:6, 3:7] == 1.0)

    def test_band_none_dispatches_to_band_zero(
        self, target_dataset: Dataset, recording_backend
    ):
        """`band=None` resolves to band 0 for the single-band target."""
        _backend, calls = recording_backend
        target_dataset.io.write_array(LazyStandIn(np.ones((2, 2), dtype="float32")))
        assert calls[0]["target"]._band == 0, calls[0]["target"]._band


class TestWriteTargetMultiBand:
    """`write_target(band=N)` on a raster with several bands."""

    @pytest.fixture
    def three_band(self, tmp_path: Path) -> Dataset:
        """A 4x4 float32 raster with three bands, opened for writing."""
        return Dataset.create(
            4,
            4,
            dtype="float32",
            bands=3,
            geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326),
            no_data_value=-9999.0,
            path=str(tmp_path / "three.tif"),
        )

    def test_band_one_is_the_band_that_changes(self, three_band: Dataset):
        """A write through `band=1` lands in band 1 and leaves bands 0 and 2 untouched.

        Test scenario:
            `GetRasterBand(self._band + 1)` is the only place the GDAL one-based off-by-one
            lives, so pin it: writing 7.0 through `band=1` must leave the other two bands
            entirely at the no-data value.
        """
        three_band.io.write_target(band=1)[0:2, 0:2] = np.full(
            (2, 2), 7.0, dtype="float32"
        )

        stack = np.asarray(three_band.io.read_array())
        assert np.all(stack[1][0:2, 0:2] == 7.0), stack[1]
        assert np.all(stack[0] == -9999.0), f"band 0 must be untouched: {stack[0]}"
        assert np.all(stack[2] == -9999.0), f"band 2 must be untouched: {stack[2]}"

    def test_a_lazy_2d_write_without_band_is_refused_on_a_multi_band_raster(
        self, three_band: Dataset, recording_backend
    ):
        """A 2-D lazy array needs an explicit `band` when the raster has several.

        Test scenario:
            The eager path refuses the same call -- GDAL's `DatasetWriteArray` wants one
            plane per band and answers `ValueError: expected array of dim 3`. The lazy
            path must not instead pick band 0 silently, leaving a partially written
            raster with no diagnostic. This is the mirror of the 3-D case: there the array
            had too many dimensions for one band, here it has too few for all of them.
        """
        _backend, calls = recording_backend

        lazy = LazyStandIn(np.full((4, 4), 9.0, dtype="float32"))

        with pytest.raises(ValueError) as exc:
            three_band.io.write_array(lazy)

        assert "band" in str(exc.value), f"message must name band=: {exc.value}"
        assert not calls, "nothing should have been dispatched to the backend"
        stack = np.asarray(three_band.io.read_array())
        assert np.all(stack == -9999.0), f"no band may be written: {stack}"

    def test_a_lazy_2d_write_with_an_explicit_band_is_accepted(
        self, three_band: Dataset, recording_backend
    ):
        """With `band=` given, a 2-D lazy write into a multi-band raster proceeds."""
        _backend, calls = recording_backend

        three_band.io.write_array(
            LazyStandIn(np.full((2, 2), 4.0, dtype="float32")),
            band=2,
            top_left_corner=[0, 0],
        )

        assert len(calls) == 1, f"expected one dispatch, got {len(calls)}"
        stack = np.asarray(three_band.io.read_array())
        assert np.all(stack[2][0:2, 0:2] == 4.0), stack[2]
        assert np.all(stack[0] == -9999.0), stack[0]

    def test_dtype_is_read_from_the_targeted_band(self, three_band: Dataset):
        """`dtype` indexes `numpy_dtype` by the target's own band."""
        assert np.dtype(three_band.io.write_target(band=2).dtype) == np.dtype("float32")


class TestTheDatasetIsFlushed:
    """The dataset's cache -- not just the band's -- is flushed after a write.

    `GDALRasterBand::FlushCache` does not flush a GTiff's directory, so the eager path
    flushes the dataset too. These pin that the new paths do the same. They assert the
    flush *happens* rather than that a second handle can see the bytes: whether a separate
    `gdal.Open` observes an unclosed dataset's blocks is driver- and platform-dependent
    (it does on Windows, it does not on the Linux CI runner), so asserting visibility
    would be asserting something GDAL does not promise.
    """

    @staticmethod
    def _count_dataset_flushes(dataset: Dataset, monkeypatch) -> list[int]:
        """Count calls to the dataset-level `FlushCache`, leaving the real one in place."""
        calls: list[int] = []
        original = dataset._raster.FlushCache

        def counted(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(dataset._raster, "FlushCache", counted)
        return calls

    def test_a_lazy_write_array_flushes_the_dataset(
        self, target_dataset: Dataset, recording_backend, monkeypatch
    ):
        """The lazy branch flushes the dataset, as its eager sibling does.

        Test scenario:
            The branch used to `return` early, jumping over the method's trailing
            `self._ds._raster.FlushCache()`. It is now the first arm of an if/elif/else,
            so that flush runs for a lazy write too.
        """
        _backend, _calls = recording_backend
        flushes = self._count_dataset_flushes(target_dataset, monkeypatch)

        target_dataset.io.write_array(
            LazyStandIn(np.full((4, 4), 5.0, dtype="float32")), top_left_corner=[0, 0]
        )

        assert flushes, "the lazy path must flush the dataset, not only the band"

    def test_an_eager_write_array_flushes_the_dataset(
        self, target_dataset: Dataset, monkeypatch
    ):
        """The eager path flushes the dataset -- the parity the lazy path is held to."""
        flushes = self._count_dataset_flushes(target_dataset, monkeypatch)

        target_dataset.io.write_array(np.full((4, 4), 5.0, dtype="float32"), band=0)

        assert flushes, "the eager path is expected to flush the dataset"

    def test_target_flush_flushes_the_dataset(
        self, target_dataset: Dataset, monkeypatch
    ):
        """`WriteTarget.flush()` reaches the dataset, which `__setitem__` alone does not.

        Test scenario:
            `__setitem__` flushes only the band it wrote, so a caller driving
            `dask.array.store` directly needs `flush()` to flush the dataset once the
            store finishes. Counting before and after separates the two.
        """
        target = target_dataset.io.write_target()
        flushes = self._count_dataset_flushes(target_dataset, monkeypatch)

        target[0:4, 0:4] = np.full((4, 4), 6.0, dtype="float32")
        after_setitem = len(flushes)
        target.flush()

        assert after_setitem == 0, "__setitem__ must not flush the dataset per block"
        assert len(flushes) == 1, (
            f"flush() must flush the dataset once, got {len(flushes)}"
        )


class TestLazyRegionFromAWindow:
    """The `window=` form's x-first order vs the row-first `region` handed to the backend."""

    def test_the_window_form_maps_x_first_to_row_first_region_slices(
        self, target_dataset: Dataset, recording_backend
    ):
        """A `Window` is x-first, but `region` is row-first; the transposition is pinned.

        Test scenario:
            `Window(col_off=2, row_off=1, cols=3, rows=2)` must arrive as
            `(slice(1, 3), slice(2, 5))` -- rows first, columns second, in absolute cells.
            Inverting the two is the easiest mistake in this seam, and the
            `top_left_corner` test cannot catch it because that form is already row-first.
        """
        _backend, calls = recording_backend
        lazy = LazyStandIn(np.ones((2, 3), dtype="float32"))

        target_dataset.io.write_array(
            lazy, window=Window(col_off=2, row_off=1, cols=3, rows=2)
        )

        assert calls[0]["region"] == (slice(1, 3), slice(2, 5)), (
            f"region must be row-first absolute slices, got {calls[0]['region']}"
        )
        assert np.all(np.asarray(target_dataset.io.read_array())[1:3, 2:5] == 1.0)
