"""GPU dispatch for the datacube reductions (CUDA-free, fake backends).

The three along-time reductions — `mann_kendall_axis`, `theil_sen_axis`, `harmonic_axis` — offload
their all-finite column subset to a `pyramids.gpu_backend` backend's `cube_reduce_gpu` when one is
installed and the finite-pixel count clears the measured crossover; otherwise, and for gappy columns
and on any device error, they run the existing NumPy path. These tests use in-memory fake backends
(no CuPy, no GPU), so they run on the GPU-less CI floor and assert the dispatch wiring, not a kernel.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.base import _gpu_backend as gb
from pyramids.base._timeseries import (
    _GPU_CUBE_CROSSOVER,
    harmonic_axis,
    mann_kendall_axis,
    theil_sen_axis,
)

pytestmark = pytest.mark.core

_SIDE = 128  # 128 * 128 == _GPU_CUBE_CROSSOVER finite pixels, the measured offload crossover


def _recording_backend(result_for):
    """A GpuBackend whose `cube_reduce_gpu` records its call and returns `result_for(op, m)`."""
    calls = []

    class _Backend:
        api_version = gb.GPU_BACKEND_API_VERSION

        def is_available(self):
            return True

        def cube_reduce_gpu(self, block, op, **kwargs):
            calls.append((op, kwargs, block.shape))
            return result_for(op, block.shape[1])

    return _Backend(), calls


@pytest.fixture
def _no_backend(monkeypatch):
    """Force the GPU seam to resolve nothing, so the reductions take their NumPy path."""
    monkeypatch.setattr(gb, "_CACHE", {})
    monkeypatch.setattr(gb, "extra_missing", lambda name: True)


def _install(monkeypatch, backend):
    """Publish `backend` as the resolved GPU backend for the duration of a test."""
    monkeypatch.setattr(gb, "_CACHE", {"cuda": backend})


class TestMannKendallGpuDispatch:
    """`mann_kendall_axis` offloads its all-finite columns to `cube_reduce_gpu('mann_kendall')`."""

    def _cube(self, steps=5, side=_SIDE, dtype=np.float64):
        rng = np.random.default_rng(0)
        return rng.standard_normal((steps, side, side)).astype(dtype)

    def test_offloads_finite_block_with_alpha(self, monkeypatch):
        """A large all-finite cube offloads, forwarding alpha, and the result flows through."""
        backend, calls = _recording_backend(lambda op, m: np.full((4, m), 7.0))
        _install(monkeypatch, backend)
        out = mann_kendall_axis(self._cube(), axis=0, alpha=0.01)
        assert calls, "cube_reduce_gpu must be invoked for a large all-finite block"
        op, kwargs, shape = calls[0]
        assert op == "mann_kendall", f"expected op 'mann_kendall', got {op!r}"
        assert kwargs == {"alpha": 0.01}, f"must forward alpha, got {kwargs!r}"
        assert shape == (5, _SIDE * _SIDE), (
            f"must pass the finite (k, m) block, got {shape}"
        )
        assert np.all(out == 7.0), (
            "the offloaded result must flow through mann_kendall_axis"
        )


class TestHarmonicGpuDispatch:
    """`harmonic_axis` offloads its all-finite columns to `cube_reduce_gpu('harmonic')`."""

    def test_offloads_finite_block_with_harmonic_params(self, monkeypatch):
        """A large all-finite cube offloads, forwarding coord/n_harmonics/period (5 bands at K=2)."""
        backend, calls = _recording_backend(lambda op, m: np.full((5, m), 3.0))
        _install(monkeypatch, backend)
        cube = np.random.default_rng(1).standard_normal((8, _SIDE, _SIDE))
        out = harmonic_axis(
            cube, np.arange(8, dtype=float), axis=0, n_harmonics=2, period=365.25
        )
        assert calls, "cube_reduce_gpu must be invoked for a large all-finite block"
        op, kwargs, shape = calls[0]
        assert op == "harmonic", f"expected op 'harmonic', got {op!r}"
        assert set(kwargs) == {"coord", "n_harmonics", "period"}, (
            f"kwargs: {set(kwargs)}"
        )
        assert kwargs["n_harmonics"] == 2, f"must forward n_harmonics, got {kwargs!r}"
        assert kwargs["period"] == 365.25, f"must forward period, got {kwargs!r}"
        assert shape == (8, _SIDE * _SIDE), (
            f"must pass the finite (k, m) block, got {shape}"
        )
        assert np.all(out == 3.0), (
            "the offloaded result must flow through harmonic_axis"
        )


class TestSensSlopeGpuDispatch:
    """`theil_sen_axis` offloads its all-finite columns to `cube_reduce_gpu('sens_slope')`."""

    def test_offloads_finite_block_with_coord(self, monkeypatch):
        """A large all-finite cube offloads, forwarding the numeric coord, result (m,) flows."""
        backend, calls = _recording_backend(lambda op, m: np.full(m, 9.0))
        _install(monkeypatch, backend)
        cube = np.random.default_rng(2).standard_normal((6, _SIDE, _SIDE))
        out = theil_sen_axis(cube, np.arange(6, dtype=float), axis=0)
        assert calls, "cube_reduce_gpu must be invoked for a large all-finite block"
        op, kwargs, shape = calls[0]
        assert op == "sens_slope", f"expected op 'sens_slope', got {op!r}"
        assert set(kwargs) == {"coord"}, (
            f"sens_slope must forward only coord, got {set(kwargs)}"
        )
        assert shape == (6, _SIDE * _SIDE), (
            f"must pass the finite (k, m) block, got {shape}"
        )
        assert np.all(out == 9.0), (
            "the offloaded result must flow through theil_sen_axis"
        )


class TestCubeDispatchGatingAndFallback:
    """The shared gate + fallback: crossover, gappy split, device error, dtype guard."""

    def test_no_backend_runs_cpu_on_a_large_block(self, monkeypatch, _no_backend):
        """A large all-finite block with no backend installed resolves None and runs the NumPy path."""
        cube = np.random.default_rng(7).standard_normal((6, _SIDE, _SIDE))
        out = theil_sen_axis(cube, np.arange(6, dtype=float), axis=0)
        assert out.shape == (_SIDE, _SIDE), f"wrong shape with no backend: {out.shape}"
        assert np.isfinite(out).all(), (
            "with no backend the reduction must give a finite CPU result"
        )

    def test_below_crossover_does_not_offload(self, monkeypatch):
        """A sub-crossover finite-pixel count keeps the NumPy path even with a backend installed."""
        backend, calls = _recording_backend(lambda op, m: np.full((4, m), 7.0))
        _install(monkeypatch, backend)
        cube = np.random.default_rng(3).standard_normal((5, 64, 64))  # 4096 < 16384
        out = mann_kendall_axis(cube, axis=0)
        assert not calls, "a sub-crossover block must not offload"
        assert out.shape == (4, 64, 64), f"wrong shape: {out.shape}"
        assert np.isfinite(out).all(), "the CPU path must give a finite result"

    def test_gappy_columns_stay_cpu_while_finite_offload(self, monkeypatch):
        """Finite columns offload; a gappy column is computed on the CPU, not the GPU sentinel."""
        backend, calls = _recording_backend(lambda op, m: np.full((4, m), 7.0))
        _install(monkeypatch, backend)
        side = 130  # 16900 pixels; one gappy column still leaves 16899 >= the 16384 crossover
        cube = np.random.default_rng(5).standard_normal((6, side, side))
        cube[0, 0, 0] = np.nan  # makes column (0, 0) gappy (5 finite steps)
        out = mann_kendall_axis(cube, axis=0)
        assert calls, "the finite subset must still offload"
        assert calls[0][2] == (6, side * side - 1), (
            "the gappy column must be excluded from offload"
        )
        assert not np.all(out[:, 0, 0] == 7.0), (
            "the gappy column must be CPU, not the sentinel"
        )
        assert np.all(out[:, 10, 10] == 7.0), (
            "a finite pixel must carry the offloaded value"
        )

    def test_raising_backend_falls_back_to_cpu(self, monkeypatch):
        """A device error in cube_reduce_gpu warns and degrades to the NumPy kernel."""

        class _Boom:
            api_version = gb.GPU_BACKEND_API_VERSION

            def is_available(self):
                return True

            def cube_reduce_gpu(self, block, op, **kwargs):
                raise RuntimeError("device OOM")

        _install(monkeypatch, _Boom())
        cube = np.random.default_rng(6).standard_normal((5, _SIDE, _SIDE))
        with pytest.warns(RuntimeWarning, match="fell back to the CPU"):
            out = mann_kendall_axis(cube, axis=0)
        assert out.shape == (4, _SIDE, _SIDE), f"wrong shape: {out.shape}"
        assert np.isfinite(out).all(), "the CPU fallback must give a finite result"

    def test_non_float_block_is_not_offloaded(self, monkeypatch):
        """The defensive dtype guard returns None for a non-float block (backend untouched)."""
        from pyramids.base._timeseries import _cube_reduce_gpu

        backend, calls = _recording_backend(lambda op, m: np.full((4, m), 7.0))
        _install(monkeypatch, backend)
        block = np.ones((5, _SIDE * _SIDE), dtype=np.int32)
        assert _cube_reduce_gpu("mann_kendall", block, alpha=0.05) is None
        assert not calls, "a non-float block must not reach the backend"
