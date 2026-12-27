"""Tests for thread-safe parallel reads via per-thread GDAL handles.

Covers `read_array(thread_safe=True)` on the eager path (serial equivalence,
parallel disjoint and overlapping windows, racing first reads, vsimem
support, MEM rejection, error-contract parity, handle identity per thread,
close() releasing the manager) and the lazy path (`chunks=` with
`thread_safe=True`, with and without an explicit lock, equality with the
locked default).
"""

from __future__ import annotations

import os
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr

from pyramids.base._errors import OutOfBoundsError
from pyramids.base._file_manager import ThreadLocalFileManager, gdal_raster_open
from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.dataset.engines import io as io_engine
from pyramids.dataset.window import Window
from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core


@pytest.fixture(scope="function")
def tiled_raster(tmp_path):
    """A 256x256 float32 ramp written as a 64x64-tiled GeoTIFF.

    Returns:
        tuple[Dataset, np.ndarray]: The opened dataset and its full array.
    """
    path = str(tmp_path / "tiled.tif")
    arr = np.arange(256 * 256, dtype="float32").reshape(256, 256)
    Dataset.from_array(
        arr,
        geo_ref=GeoReference(top_left_corner=(0, 256), cell_size=1.0, epsg=4326),
    ).io.to_file(path, creation_options=["TILED=YES", "BLOCKXSIZE=64", "BLOCKYSIZE=64"])
    return Dataset.read_file(path), arr


class TestThreadSafeEagerReads:
    """read_array(thread_safe=True) on the eager path."""

    def test_serial_equivalence(self, tiled_raster):
        """A thread-safe read equals the default shared-handle read."""
        ds, _ = tiled_raster
        np.testing.assert_array_equal(
            ds.io.read_array(band=0, thread_safe=True),
            ds.io.read_array(band=0),
            err_msg="thread-safe path must produce identical pixels",
        )

    def test_window_object_accepted(self, tiled_raster):
        """A Window object is accepted on the thread-safe path (regression: H1).

        Test scenario:
            ``read_array(window=Window(...), thread_safe=True)`` must produce the
            same pixels as the default path with the same Window, rather than
            raising "window must be a list of 4 integers".
        """
        ds, _ = tiled_raster
        win = Window(32, 64, 48, 16)
        np.testing.assert_array_equal(
            ds.io.read_array(band=0, window=win, thread_safe=True),
            ds.io.read_array(band=0, window=win),
            err_msg="thread-safe path must accept a Window like the default path",
        )

    def test_parallel_disjoint_windows(self, tiled_raster):
        """64 disjoint windows read from 8 threads match the source exactly.

        Test scenario:
            Each 32x32 window equals the corresponding source slice — no
            garbage, no cross-thread corruption.
        """
        ds, arr = tiled_raster
        windows = [[c * 32, r * 32, 32, 32] for r in range(8) for c in range(8)]

        def read(window):
            return window, ds.io.read_array(band=0, window=window, thread_safe=True)

        with ThreadPoolExecutor(max_workers=8) as pool:
            for window, block in pool.map(read, windows):
                col, row, cols, rows = window
                np.testing.assert_array_equal(
                    block,
                    arr[row : row + rows, col : col + cols],
                    err_msg=f"window {window} corrupted under concurrency",
                )

    def test_parallel_overlapping_windows(self, tiled_raster):
        """32 concurrent reads of the same window are all identical.

        Test scenario:
            Overlapping read-only access across threads is safe and
            deterministic with per-thread handles.
        """
        ds, _ = tiled_raster

        def read(_):
            return ds.io.read_array(band=0, window=[10, 10, 100, 100], thread_safe=True)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(read, range(32)))
        for result in results[1:]:
            np.testing.assert_array_equal(
                result, results[0], err_msg="concurrent overlapping reads diverged"
            )

    def test_concurrent_first_reads_create_one_manager(self, tiled_raster):
        """Eight simultaneous first reads agree and leave one cached manager.

        Test scenario:
            All threads hit the lazy manager-creation branch at the same
            time (barrier-released); the creation lock must leave exactly
            one manager cached on the Dataset and every read correct.
        """
        ds, arr = tiled_raster
        barrier = threading.Barrier(8)

        def read(_):
            barrier.wait()
            return ds.io.read_array(band=0, window=[0, 0, 64, 64], thread_safe=True)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(read, range(8)))
        for result in results:
            np.testing.assert_array_equal(
                result, arr[:64, :64], err_msg="racing first reads diverged"
            )
        assert ds._thread_manager is not None, "manager must be cached after reads"

    def test_vsimem_path_supported(self):
        """A /vsimem/ raster reads through per-thread handles.

        Test scenario:
            The GDAL virtual filesystem is process-global, so vsimem paths
            are reopenable and must be accepted by the thread-safe path.
        """
        path = "/vsimem/thread_safe_reads.tif"
        arr = np.arange(64, dtype="float32").reshape(8, 8)
        mem = Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326),
        )
        copy = gdal.GetDriverByName("GTiff").CreateCopy(path, mem.raster)
        copy.FlushCache()
        copy = None
        ds = Dataset.read_file(path)
        try:
            np.testing.assert_array_equal(
                ds.io.read_array(band=0, thread_safe=True),
                arr,
                err_msg="vsimem thread-safe read returned wrong pixels",
            )
        finally:
            ds.close()
            gdal.Unlink(path)

    def test_mem_dataset_rejected(self):
        """A pure in-memory MEM dataset raises a clear ValueError.

        Test scenario:
            MEM datasets have no reopenable path for per-thread handles.
        """
        mem = Dataset.from_array(
            np.ones((4, 4)),
            geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
        )
        with pytest.raises(ValueError, match="reopenable path"):
            mem.io.read_array(thread_safe=True)

    def test_multi_band_and_all_bands(self, tmp_path):
        """thread-safe reads cover single-band, all-bands, and windowed forms."""
        path = str(tmp_path / "mb.tif")
        arr = np.stack([np.full((8, 8), i, dtype="float32") for i in range(3)])
        Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326),
        ).io.to_file(path)
        ds = Dataset.read_file(path)
        np.testing.assert_array_equal(
            ds.io.read_array(thread_safe=True), arr, err_msg="all-bands read wrong"
        )
        np.testing.assert_array_equal(
            ds.io.read_array(band=2, thread_safe=True),
            arr[2],
            err_msg="band read wrong",
        )
        windowed = ds.io.read_array(window=[1, 1, 4, 3], thread_safe=True)
        assert windowed.shape == (3, 3, 4), f"windowed all-bands shape {windowed.shape}"
        np.testing.assert_array_equal(
            windowed,
            ds.io.read_array(window=[1, 1, 4, 3]),
            err_msg="windowed all-bands read diverged from the default path",
        )

    def test_bbox_window_matches_default(self, tiled_raster):
        """A bbox read on the thread-safe path equals the default path.

        Test scenario:
            bbox is converted to a FeatureCollection window upstream; the
            thread-safe path must resolve it identically to _read_block.
        """
        ds, _ = tiled_raster
        bbox = (10.0, 200.0, 42.0, 232.0)
        np.testing.assert_array_equal(
            ds.io.read_array(band=0, bbox=bbox, thread_safe=True),
            ds.io.read_array(band=0, bbox=bbox),
            err_msg="bbox thread-safe read diverged from the default path",
        )

    def test_invalid_band_rejected_before_any_handle(self, tiled_raster):
        """An out-of-range band raises ValueError, like the default path.

        Test scenario:
            Validation runs before the per-thread manager is created, so a
            bad band leaves no manager behind.
        """
        ds, _ = tiled_raster
        with pytest.raises(ValueError, match="is out of range for a"):
            ds.io.read_array(band=99, thread_safe=True)
        assert ds._thread_manager is None, "failed validation must not open handles"

    def test_invalid_window_type_rejected(self, tiled_raster):
        """A non-list window raises the same ValueError as _read_block."""
        ds, _ = tiled_raster
        with pytest.raises(ValueError, match="window must be a Window or a list"):
            ds.io.read_array(band=0, window="0,0,4,4", thread_safe=True)

    def test_wrong_length_window_rejected(self, tiled_raster):
        """A 3-element window raises a clear length error, not an opaque GDAL one."""
        ds, _ = tiled_raster
        with pytest.raises(ValueError, match="list of 4 integers"):
            ds.io.read_array(band=0, window=[0, 0, 4], thread_safe=True)

    def test_boundless_with_thread_safe_rejected(self, tiled_raster):
        """boundless=True + thread_safe=True raises, not a silent shared-handle read (L4)."""
        ds, _ = tiled_raster
        with pytest.raises(NotImplementedError, match="boundless=True.*thread_safe"):
            ds.io.read_array(
                band=0, window=[0, 0, 4, 4], boundless=True, thread_safe=True
            )

    def test_out_shape_with_thread_safe_rejected(self, tiled_raster):
        """out_shape + thread_safe=True raises, not a silent shared-handle read (L12)."""
        ds, _ = tiled_raster
        with pytest.raises(NotImplementedError, match="out_shape.*thread_safe"):
            ds.io.read_array(band=0, out_shape=(8, 8), thread_safe=True)

    def test_out_of_bounds_window_contract(self, tiled_raster):
        """An OOB window raises OutOfBoundsError, matching the default path.

        Test scenario:
            The thread-safe path translates GDAL's access-window error into
            the same domain exception _read_block raises.
        """
        ds, _ = tiled_raster
        with pytest.raises(OutOfBoundsError, match="out of the raster bounds"):
            ds.io.read_array(band=0, window=[250, 250, 32, 32], thread_safe=True)

    def test_default_path_untouched(self, tiled_raster):
        """thread_safe=False (default) never creates the per-thread manager."""
        ds, _ = tiled_raster
        ds.io.read_array(band=0)
        assert getattr(ds, "_thread_manager", None) is None, (
            "default reads must not allocate the thread-local manager"
        )


class TestThreadLocalManagerSemantics:
    """The per-(thread, dataset) handle identity contract."""

    def test_one_handle_per_thread(self, tiled_raster):
        """The same thread reuses its handle; different threads get their own."""
        ds, _ = tiled_raster
        ds.io.read_array(band=0, thread_safe=True)
        manager = ds._thread_manager
        main_handle_1 = manager.acquire()
        main_handle_2 = manager.acquire()
        assert main_handle_1 is main_handle_2, "same thread must reuse its handle"
        seen = {}

        def grab():
            seen[threading.get_ident()] = id(manager.acquire())

        worker = threading.Thread(target=grab)
        worker.start()
        worker.join()
        worker_handle_id = next(iter(seen.values()))
        assert worker_handle_id != id(main_handle_1), (
            "different threads must hold different handles"
        )

    def test_close_releases_thread_manager(self, tmp_path):
        """close() drops the per-thread manager and unlocks the file.

        Test scenario:
            After close() the cached manager is gone and the file can be
            deleted — on Windows a lingering read-only handle would make
            os.remove fail with a sharing violation.
        """
        path = str(tmp_path / "closable.tif")
        Dataset.from_array(
            np.ones((8, 8), dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326),
        ).io.to_file(path)
        ds = Dataset.read_file(path)
        ds.io.read_array(band=0, thread_safe=True)
        assert ds._thread_manager is not None, "read must have cached the manager"
        ds.close()
        assert ds._thread_manager is None, "close() must drop the manager"
        with pytest.raises(ValueError, match="closed Dataset"):
            ds.io.read_array(band=0, thread_safe=True)
        assert ds._thread_manager is None, "a rejected read must not re-cache"
        os.remove(path)

    def test_close_releases_worker_thread_handles(self, tmp_path):
        """close() releases handles opened by OTHER threads, not just the caller (H4).

        Test scenario:
            A worker thread performs a thread-safe read (opening its own per-thread
            handle) and exits. ``close()`` must close that worker's handle too — the
            manager tracks every handle, not just the closing thread's — so the file
            becomes deletable (on Windows a lingering read handle locks the file).
        """
        path = str(tmp_path / "worker.tif")
        Dataset.from_array(
            np.arange(64, dtype="float32").reshape(8, 8),
            geo_ref=GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326),
        ).io.to_file(path)
        ds = Dataset.read_file(path)

        def worker():
            ds.io.read_array(band=0, thread_safe=True)

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        manager = ds._thread_manager
        assert manager is not None and len(manager._handles) >= 1, (
            "the worker thread's handle must be tracked on the manager"
        )
        ds.close()
        assert manager._handles == [], "close() must release every tracked handle"
        assert ds._thread_manager is None, "close() must drop the manager"
        os.remove(path)
        assert not os.path.exists(path), "file must be unlocked after close()"

    def test_get_thread_manager_rejects_closed_dataset(self, tmp_path):
        """_get_thread_manager refuses to re-cache a manager after close (L5).

        Test scenario:
            After close() nulls the raster, building a new per-thread manager
            would re-open and re-lock the file. The creation path re-checks the
            closed state under the lock and raises instead.
        """
        path = str(tmp_path / "closed.tif")
        Dataset.from_array(
            np.ones((8, 8), dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326),
        ).io.to_file(path)
        ds = Dataset.read_file(path)
        ds.close()
        with pytest.raises(ValueError, match="closed Dataset"):
            ds.io._get_thread_manager()
        os.remove(path)

    def test_manager_is_pickle_safe(self, tiled_raster):
        """The manager survives a pickle round-trip (dask-graph requirement)."""
        ds, _ = tiled_raster
        manager = ThreadLocalFileManager(gdal_raster_open, ds.file_name, "read_only")
        restored = pickle.loads(pickle.dumps(manager))
        handle = restored.acquire()
        assert handle.RasterXSize == 256, "restored manager must reopen the file"


class TestThreadSafeLazyReads:
    """The lazy thread-safe path's MEM-rejection guard.

    Not ``lazy``-marked: this guard raises before any backend is reached (a MEM
    dataset has no reopenable path), so it runs in the plugin-free core env. The
    actual dask wiring (chunks= + lock=False + thread_safe=True) lives in the
    pyramids-lazy plugin's suite.
    """

    def test_mem_dataset_rejected_on_lazy_path(self):
        """The lazy thread-safe path rejects MEM datasets too."""
        mem = Dataset.from_array(
            np.ones((8, 8)),
            geo_ref=GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326),
        )
        with pytest.raises(ValueError, match="reopenable path"):
            mem.io.read_array(chunks=4, lock=False, thread_safe=True)


class TestReopenUsesTheProvedSource:
    """Tests that a reopen resolves the real source, not the cosmetic label."""

    @staticmethod
    def _write(path: str, value: float, size: int = 8) -> str:
        """A small georeferenced single-band raster filled with `value`."""
        raster = gdal.GetDriverByName("GTiff").Create(
            path, size, size, 1, gdal.GDT_Float32
        )
        raster.SetGeoTransform((0.0, 1.0, 0.0, float(size), 0.0, -1.0))
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(4326)
        raster.SetProjection(srs.ExportToWkt())
        raster.GetRasterBand(1).WriteArray(
            np.full((size, size), float(value), dtype="float32")
        )
        raster = None
        return path

    def test_a_cosmetic_name_does_not_reopen_a_file_from_the_cwd(
        self, tmp_path, monkeypatch
    ):
        """A thread-safe read never returns an unrelated raster's pixels.

        Test scenario:
            Issue #2003. `from_bytes(data, name="dem.tif")` stamps a cosmetic label, and
            the thread-safe path handed that label straight to GDAL -- so with a `dem.tif`
            sitting in the working directory it reopened THAT file and returned its
            pixels. Measured before the fix: the ordinary read gave 999.0 (the real data)
            while the thread-safe read gave 111.0 (the decoy). `_reopenable_source`
            already resolved the correct `/vsimem/` path; it simply was not consulted.
        """
        decoy = self._write(str(tmp_path / "dem.tif"), 111.0)
        payload = Path(self._write(str(tmp_path / "other.tif"), 999.0)).read_bytes()
        monkeypatch.chdir(tmp_path)
        assert Path(decoy).exists(), "the decoy must sit in the working directory"

        dataset = Dataset.from_bytes(payload, name="dem.tif")
        plain = np.unique(dataset.io.read_array()).tolist()
        assert plain == [999.0], (
            f"the ordinary read must see the real data, got {plain}"
        )
        thread_safe = np.unique(dataset.io.read_array(thread_safe=True)).tolist()
        assert thread_safe == [999.0], (
            f"the thread-safe read must return the same raster, got {thread_safe} -- "
            f"111.0 means it reopened the decoy from the working directory"
        )

    def test_a_lazy_read_opens_the_real_raster(self, tmp_path, monkeypatch):
        """The lazy reader's file handle reads the raster, not a file sharing its label.

        Test scenario:
            Issue #2003 for `read_array(chunks=...)`. The lazy backend is not installed
            here, so a stand-in keeps what it is handed, and the pixels are read through
            the handle that a chunk task would open.
        """
        self._write(str(tmp_path / "dem.tif"), 111.0)
        payload = Path(self._write(str(tmp_path / "other.tif"), 999.0)).read_bytes()
        monkeypatch.chdir(tmp_path)
        handed_over = {}

        def backend(reader, **kwargs):
            handed_over.update(kwargs)
            return np.zeros(kwargs["shape"])

        monkeypatch.setattr(io_engine, "require_backend_method", lambda *names: backend)
        # Kept in a name: the in-memory file goes when the dataset does.
        dataset = Dataset.from_bytes(payload, name="dem.tif")
        dataset.io.read_array(chunks=4)
        with handed_over["manager"].acquire_context() as handle:
            assert handle.GetRasterBand(1).ReadAsArray()[0, 0] == 999.0


class TestReopenProbeFallsBackSafely:
    """Tests the probe's failure arm: an unopenable or mismatched description."""

    def test_a_description_that_no_longer_opens_yields_none(self):
        """When the reopen raises, the resolver answers `None` rather than propagating.

        Test scenario:
            Issue #2003's fallback. `_reopenable_name` proves a description by reopening
            it, and the whole point of the proof is that a description which does NOT
            reopen must be treated as unprovable -- materialise instead -- rather than
            handed to a caller or allowed to raise out of a state read. Exercised with a
            real GDAL failure: the `/vsimem/` file the description names is replaced with
            non-raster bytes, so `gdal.OpenEx` raises
            `RuntimeError: not recognized as being in a supported file format`.
        """
        path = "/vsimem/reopen_probe_live.tif"
        raster = gdal.GetDriverByName("GTiff").Create(path, 8, 8, 1, gdal.GDT_Float32)
        raster.SetGeoTransform((0.0, 1.0, 0.0, 8.0, 0.0, -1.0))
        raster.GetRasterBand(1).WriteArray(np.ones((8, 8), dtype="float32"))
        raster.FlushCache()
        dataset = Dataset(raster)
        try:
            assert dataset._reopenable_name() == path, (
                f"a live /vsimem/ raster must prove reopenable, got "
                f"{dataset._reopenable_name()!r}"
            )
            gdal.FileFromMemBuffer(path, b"this is not a raster")
            assert dataset._reopenable_name() is None, (
                "a description that no longer opens must resolve to None"
            )
        finally:
            gdal.Unlink(path)

    def test_a_mem_dataset_has_no_reopenable_name(self):
        """A pure in-memory raster reports `None`, since nothing can reopen it.

        Test scenario:
            Issue #2003. `from_array` yields a `memory` driver with an empty description,
            which is the other way the resolver answers `None` -- and the case
            `_require_reopenable_path`'s message has always described.
        """
        dataset = Dataset.from_array(
            np.ones((1, 8, 8), dtype="float32"),
            no_data_value=-9999.0,
            geo_ref=GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326),
        )
        assert dataset.driver_type == "memory", (
            f"the fixture must be a MEM dataset, got {dataset.driver_type}"
        )
        assert dataset._reopenable_name() is None, (
            "a MEM dataset cannot be reopened and must say so"
        )

    @pytest.mark.parametrize(
        "size, x_origin",
        [
            ((9, 8, 1), 500000.0),
            ((8, 9, 1), 500000.0),
            ((8, 8, 2), 500000.0),
            ((8, 8, 1), 500001.0),
        ],
        ids=["columns", "rows", "bands", "one cell east"],
    )
    def test_one_difference_in_the_grid_is_enough_to_refuse(self, size, x_origin):
        """A file replaced by one that differs only in shape, bands or position is not trusted (#2003)."""
        path = "/vsimem/reopen_one_difference.tif"

        def write(size, x_origin):
            raster = gdal.GetDriverByName("GTiff").Create(path, *size, gdal.GDT_Float32)
            raster.SetGeoTransform((x_origin, 1.0, 0.0, 5400000.0, 0.0, -1.0))
            raster.FlushCache()
            return raster

        dataset = Dataset(write((8, 8, 1), 500000.0))
        try:
            assert dataset._reopenable_name() == path, "the untouched file is trusted"
            gdal.Unlink(path)
            write(size, x_origin)
            assert dataset._reopenable_name() is None
        finally:
            dataset.close()
            gdal.Unlink(path)

    def test_the_probe_opens_with_the_captured_credentials(self, tmp_path, monkeypatch):
        """A source that opens only under the dataset's own GDAL config still proves reopenable (#2003)."""
        path = TestReopenUsesTheProvedSource._write(str(tmp_path / "signed.tif"), 1.0)
        dataset = Dataset.read_file(path)
        open_ex = gdal.OpenEx

        def signed_only(*args, **kwargs):
            if gdal.GetConfigOption("AWS_REQUEST_PAYER") != "requester":
                raise RuntimeError("403 Forbidden")
            return open_ex(*args, **kwargs)

        monkeypatch.setattr(gdal, "OpenEx", signed_only)
        assert dataset._reopenable_name() is None, "unsigned, the source is refused"
        dataset.attach_gdal_env({"AWS_REQUEST_PAYER": "requester"})
        assert dataset._reopenable_name() == dataset.raster.GetDescription()


class TestReopenRefusalMessage:
    """The refusal names the reads that need a second handle, and why this one cannot."""

    @pytest.mark.parametrize("kwargs", [{"thread_safe": True}, {"chunks": 4}])
    def test_a_raster_with_no_path_says_so(self, kwargs):
        """A warped view is not an in-memory dataset, and the message does not call it one."""
        source = Dataset.from_array(
            np.ones((8, 8), dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(5, 48), cell_size=0.01, epsg=4326),
        )
        view = source.spatial.to_crs(3857)
        with pytest.raises(ValueError, match="reopenable path") as refusal:
            view.io.read_array(**kwargs)
        message = str(refusal.value)
        assert "chunks=" in message
        assert "thread_safe=True" in message
        assert "it has no path of its own" in message
        assert "in-memory" not in message

    def test_a_memory_raster_named_after_a_file_has_no_path(self, tmp_path):
        """A `MEM` raster whose description names a file with the same grid is never read from that file."""
        path = TestReopenUsesTheProvedSource._write(str(tmp_path / "dem.tif"), 111.0)
        raster = gdal.GetDriverByName("MEM").CreateCopy(path, gdal.Open(path))
        raster.GetRasterBand(1).Fill(999.0)
        assert raster.GetDescription() == path, "the raster must carry the file's name"
        dataset = Dataset(raster)
        with pytest.raises(ValueError, match="it has no path of its own"):
            dataset.io.read_array(thread_safe=True)

    def test_a_path_that_changed_is_quoted(self):
        """A file replaced by a different grid is named, so the caller knows which one."""
        path = "/vsimem/reopen_refusal_changed.tif"
        driver = gdal.GetDriverByName("GTiff")
        dataset = Dataset(driver.Create(path, 8, 8, 1, gdal.GDT_Float32))
        try:
            gdal.Unlink(path)
            driver.Create(path, 4, 4, 1, gdal.GDT_Float32).FlushCache()
            with pytest.raises(ValueError, match="no longer opens") as refusal:
                dataset.io.read_array(thread_safe=True)
            assert path in str(refusal.value)
        finally:
            dataset.close()
            gdal.Unlink(path)


class TestLazyReadOfMixedBandTypes:
    """A lazy read is as wide as the bands it reads, like the plain one."""

    @pytest.mark.parametrize("band", [None, 1])
    def test_the_type_covers_the_bands_that_are_read(self, monkeypatch, band):
        """A float band after a byte band is not read as bytes, alone or in the stack."""
        path = "/vsimem/lazy_mixed_types.vrt"
        sources = []
        for index, kind in enumerate((gdal.GDT_Byte, gdal.GDT_Float32)):
            name = f"/vsimem/lazy_mixed_types_{index}.tif"
            raster = gdal.GetDriverByName("GTiff").Create(name, 4, 4, 1, kind)
            raster.GetRasterBand(1).Fill((7, 1234.5)[index])
            raster.FlushCache()
            sources.append(name)
        gdal.BuildVRT(path, sources, separate=True).FlushCache()
        types = []

        def backend(reader, **kwargs):
            types.append(kwargs["dtype"])
            return np.zeros(kwargs["shape"])

        monkeypatch.setattr(io_engine, "require_backend_method", lambda *names: backend)
        dataset = Dataset.read_file(path)
        try:
            dataset.io.read_array(band=band, chunks=2)
            assert types == [dataset.io.read_array(band=band).dtype]
        finally:
            dataset.close()
            for name in (path, *sources):
                gdal.Unlink(name)


class TestOldParameterName:
    """`threadsafe=` is the old name of `thread_safe=`, and still works until 0.100.0."""

    @pytest.fixture(params=["raster", "netCDF"])
    def dataset(self, request, tiled_raster):
        """A GeoTIFF, and a netCDF file, whose `io` engine overrides `read_array`."""
        if request.param == "raster":
            opened, _ = tiled_raster
        else:
            opened = NetCDFBase.read_file(
                "tests/data/netcdf/coards__4v__1d3-3d1__y-desc.nc",
                open_as_multi_dimensional=False,
            )
        yield opened
        opened.close()

    def test_the_old_name_reads_the_same_and_warns_once(self, dataset):
        """The warning points at the caller's line, which is the one to change."""
        with pytest.warns(DeprecationWarning, match="use `thread_safe=`") as caught:
            old = dataset.io.read_array(threadsafe=True)
        assert [w.filename for w in caught] == [__file__]
        np.testing.assert_array_equal(old, dataset.io.read_array(thread_safe=True))

    @pytest.mark.filterwarnings("ignore:.*use `thread_safe=`:DeprecationWarning")
    def test_the_old_name_still_reaches_the_reopen_check(self):
        """`threadsafe=True` is honoured rather than swallowed: it needs a path too."""
        memory = Dataset.from_array(
            np.ones((4, 4)),
            geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
        )
        with pytest.raises(ValueError, match="reopenable path"):
            memory.io.read_array(threadsafe=True)

    def test_both_names_together_are_refused(self, dataset):
        """There is no way to tell which one was meant."""
        with pytest.raises(TypeError, match="both `thread_safe` and its old name"):
            dataset.io.read_array(thread_safe=True, threadsafe=False)
