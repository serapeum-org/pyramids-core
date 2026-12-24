"""Tests for the interp/fill/time/calculus ``pyramids mesh`` commands.

Each command is a thin 1:1 wrapper over a :class:`~pyramids.netcdf.ugrid.MeshDataset`
method: it reads a mesh, applies one transform, and writes a new mesh file. The registrator
(:func:`pyramids.cli_ugrid_interp.add_ugrid_interp_commands`) is wired onto a throwaway
``mesh`` subparser here — exactly as the top-level CLI wires it — and each case dispatches
through ``args.func(args)`` so the handlers are exercised without depending on the orchestrator
wiring. Happy paths assert a ``0`` exit and that the written mesh re-opens; error paths assert
the handler raises (``pyramids.cli.main`` owns turning that into the ``error:`` exit).

These are extras-free (core): meshes are built in memory, written with ``to_file`` and re-read
via the GDAL multidimensional path, and the time/value kernels fall back to NumPy/SciPy.
"""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from pyramids._cli_groups import add_group
from pyramids.cli_ugrid_interp import add_ugrid_interp_commands
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.dataset import TIME_CALENDAR_ATTR, TIME_UNITS_ATTR

pytestmark = pytest.mark.core

_NODE_X = np.array([0.0, 1.0, 1.0, 0.0])
_NODE_Y = np.array([0.0, 0.0, 1.0, 1.0])
_FACES = np.array([[0, 1, 2], [0, 2, 3]])


def _dispatch(argv: list[str]) -> int:
    """Register the group on a throwaway parser and run the selected command.

    Args:
        argv: The argument vector, e.g. ``["mesh", "advanced", "integrate", src, dst]``.

    Returns:
        int: The handler's exit code.
    """
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="group", required=True)
    mesh = sub.add_parser("mesh")
    msub = mesh.add_subparsers(dest="command", required=True)
    advanced = add_group(
        msub, "advanced", "power-user primitives (accessors, array/dim mechanics)"
    )
    add_ugrid_interp_commands(
        add_group(msub, "interp", "interpolation, regridding, sampling"), advanced
    )
    args = parser.parse_args(argv)
    return args.func(args)


def _temporal(values: list) -> MeshDataset:
    """A two-face mesh carrying one temporal ``depth`` variable of shape ``(n_time, 2)``.

    Args:
        values: The per-step face values.

    Returns:
        MeshDataset: The in-memory mesh with a positional time axis.
    """
    data = np.asarray(values, dtype="float64")
    mesh = MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_FACES,
        data={"depth": data},
        data_locations={"depth": "face"},
    )
    mesh["depth"].dimensions = ("time", "mesh2d_nFaces")
    mesh["depth"].attributes = {
        **mesh["depth"].attributes,
        "time_values": list(range(len(values))),
    }
    return mesh


def _cf(values: list) -> MeshDataset:
    """A temporal mesh whose time axis carries a decoded CF calendar.

    The CF ``units``/``calendar`` attributes survive the NetCDFBase roundtrip, so the read-back
    mesh presents real dates — which ``resample`` / ``convert-calendar`` / ``interp-calendar``
    require.

    Args:
        values: The per-step face values.

    Returns:
        MeshDataset: The in-memory mesh with a CF time axis.
    """
    mesh = _temporal(values)
    mesh["depth"].attributes = {
        **mesh["depth"].attributes,
        TIME_UNITS_ATTR: "days since 2000-01-01",
        TIME_CALENDAR_ATTR: "standard",
    }
    return mesh


def _reopen_has_depth(path: str) -> bool:
    """Return whether the mesh at ``path`` re-opens with a ``depth`` variable.

    Args:
        path: The written mesh path.

    Returns:
        bool: ``True`` when the file reads back carrying ``depth``.
    """
    return "depth" in MeshDataset.read_file(path).variable_names


@pytest.fixture
def plain(tmp_path) -> str:
    """A written three-step mesh with finite values."""
    path = str(tmp_path / "plain.nc")
    _temporal([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).io.to_file(path)
    return path


@pytest.fixture
def gappy(tmp_path) -> str:
    """A written three-step mesh whose middle step is all missing."""
    path = str(tmp_path / "gappy.nc")
    _temporal([[1.0, 2.0], [np.nan, np.nan], [5.0, 6.0]]).io.to_file(path)
    return path


@pytest.fixture
def cf(tmp_path) -> str:
    """A written three-step mesh carrying a CF (dated) time axis."""
    path = str(tmp_path / "cf.nc")
    _cf([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).io.to_file(path)
    return path


@pytest.fixture
def unitful(tmp_path) -> str:
    """A written mesh whose ``depth`` variable declares Kelvin units."""
    path = str(tmp_path / "unit.nc")
    mesh = _temporal([[300.0, 301.0], [302.0, 303.0], [304.0, 305.0]])
    mesh["depth"].units = "K"
    mesh.io.to_file(path)
    return path


class TestInterpolation:
    """``interp-like`` / ``interp-time`` / ``interp-calendar``."""

    def test_interp_like(self, plain, tmp_path):
        """interp-like interpolates the mesh onto another mesh's grid."""
        out = str(tmp_path / "out.nc")
        assert (
            _dispatch(["mesh", "interp", "interp-like", plain, out, "--other", plain])
            == 0
        )
        assert _reopen_has_depth(out)

    def test_interp_time(self, plain, tmp_path):
        """interp-time resamples onto new (positional) time coordinates."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            ["mesh", "interp", "interp-time", plain, out, "--time", "0.5", "1.5"]
        )
        assert rc == 0
        assert _reopen_has_depth(out)

    def test_interp_time_method_and_bounds(self, plain, tmp_path):
        """The --method / --bounds choices are forwarded to interp_time."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            [
                "mesh",
                "interp",
                "interp-time",
                plain,
                out,
                "--time",
                "1.0",
                "--method",
                "nearest",
                "--bounds",
                "clamp",
            ]
        )
        assert rc == 0
        assert _reopen_has_depth(out)

    def test_interp_calendar(self, cf, tmp_path):
        """interp-calendar interpolates onto a target mesh's time axis."""
        out = str(tmp_path / "out.nc")
        assert (
            _dispatch(["mesh", "interp", "interp-calendar", cf, out, "--target", cf])
            == 0
        )
        assert _reopen_has_depth(out)


class TestCalendar:
    """``convert-calendar``."""

    def test_convert_calendar(self, cf, tmp_path):
        """convert-calendar recasts the time axis to the requested calendar."""
        out = str(tmp_path / "out.nc")
        assert (
            _dispatch(
                ["mesh", "interp", "convert-calendar", cf, out, "--calendar", "noleap"]
            )
            == 0
        )
        assert _reopen_has_depth(out)


class TestFillFamily:
    """``interpolate-na`` / ``fillna`` / ``ffill`` / ``bfill`` / ``fill-na-spatial`` /
    ``laplace-interpolate`` — the post-#1463 fill family."""

    def test_interpolate_na(self, gappy, tmp_path):
        """interpolate-na fills gaps by interpolating along the time axis."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "interp", "interpolate-na", gappy, out]) == 0
        assert _reopen_has_depth(out)

    def test_interpolate_na_no_use_coordinate(self, gappy, tmp_path):
        """--no-use-coordinate switches interpolation to index positions."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            ["mesh", "interp", "interpolate-na", gappy, out, "--no-use-coordinate"]
        )
        assert rc == 0
        assert _reopen_has_depth(out)

    def test_fillna(self, gappy, tmp_path):
        """fillna replaces missing values with the --value constant."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "interp", "fillna", gappy, out, "--value", "0"]) == 0
        assert _reopen_has_depth(out)

    def test_ffill(self, gappy, tmp_path):
        """ffill forward-fills gaps along the time axis."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "advanced", "ffill", gappy, out]) == 0
        assert _reopen_has_depth(out)

    def test_bfill(self, gappy, tmp_path):
        """bfill back-fills gaps along the time axis."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "advanced", "bfill", gappy, out, "--limit", "1"]) == 0
        assert _reopen_has_depth(out)

    def test_fill_na_spatial(self, gappy, tmp_path):
        """fill-na-spatial fills gaps from nearby cells in space."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "interp", "fill-na-spatial", gappy, out]) == 0
        assert _reopen_has_depth(out)

    def test_laplace_interpolate(self, gappy, tmp_path):
        """laplace-interpolate fills gaps via a graph-Laplacian solve."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            [
                "mesh",
                "interp",
                "laplace-interpolate",
                gappy,
                out,
                "--no-weights",
                "--direct-solve",
            ]
        )
        assert rc == 0
        assert _reopen_has_depth(out)


class TestWindowed:
    """``resample`` / ``rolling`` / ``coarsen``."""

    def test_resample(self, cf, tmp_path):
        """resample bins the dated time axis to a frequency and reduces."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "interp", "resample", cf, out, "--freq", "2D"]) == 0
        assert _reopen_has_depth(out)

    def test_resample_no_skipna(self, cf, tmp_path):
        """--no-skipna is forwarded to resample."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            ["mesh", "interp", "resample", cf, out, "--freq", "2D", "--no-skipna"]
        )
        assert rc == 0
        assert _reopen_has_depth(out)

    def test_rolling(self, plain, tmp_path):
        """rolling applies a moving-window reduction along the time axis."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            [
                "mesh",
                "advanced",
                "rolling",
                plain,
                out,
                "--window",
                "2",
                "--center",
                "--min-periods",
                "1",
            ]
        )
        assert rc == 0
        assert _reopen_has_depth(out)

    def test_coarsen(self, plain, tmp_path):
        """coarsen block-reduces the time axis by a window.

        Passes `--boundary trim` because the fixture has three steps and the window is two.
        Dropping the remainder was the default until #1816 aligned `--boundary` with
        `pyramids nc coarsen`, whose default is `exact`; the command's behaviour under `trim`
        is what it always was.
        """
        out = str(tmp_path / "out.nc")
        assert (
            _dispatch(
                [
                    "mesh",
                    "advanced",
                    "coarsen",
                    plain,
                    out,
                    "--window",
                    "2",
                    "--boundary",
                    "trim",
                ]
            )
            == 0
        )
        assert _reopen_has_depth(out)

    def test_coarsen_refuses_a_ragged_axis_by_default(self, plain, tmp_path):
        """Without `--boundary`, a leftover step is an error rather than a silent trim.

        The CLI mirrors the library default (#1816), so `pyramids mesh coarsen` on an axis that
        is not a multiple of the window now reports the problem instead of quietly reducing a
        shorter series than asked for.
        """
        out = str(tmp_path / "out.nc")
        with pytest.raises(ValueError, match=r"boundary='exact'"):
            _dispatch(["mesh", "advanced", "coarsen", plain, out, "--window", "2"])

    def test_coarsen_pad_keeps_the_remainder(self, plain, tmp_path):
        """`--boundary pad` reduces the short tail as its own block."""
        out = str(tmp_path / "out.nc")
        assert (
            _dispatch(
                [
                    "mesh",
                    "advanced",
                    "coarsen",
                    plain,
                    out,
                    "--window",
                    "2",
                    "--boundary",
                    "pad",
                ]
            )
            == 0
        )
        assert _reopen_has_depth(out)


class TestCalculus:
    """``integrate`` / ``cumulative-integrate`` / ``differentiate``."""

    def test_integrate(self, plain, tmp_path):
        """integrate collapses the time axis to a single integral."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "advanced", "integrate", plain, out]) == 0
        assert _reopen_has_depth(out)

    def test_cumulative_integrate(self, plain, tmp_path):
        """cumulative-integrate produces a running integral along the time axis."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "advanced", "cumulative-integrate", plain, out]) == 0
        assert _reopen_has_depth(out)

    def test_differentiate(self, plain, tmp_path):
        """differentiate produces the derivative along the time axis."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "advanced", "differentiate", plain, out]) == 0
        assert _reopen_has_depth(out)


class TestValueTransforms:
    """``convert-units`` / ``shift`` / ``dropna``."""

    def test_convert_units(self, unitful, tmp_path):
        """convert-units converts the named variable to target units."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            [
                "mesh",
                "interp",
                "convert-units",
                unitful,
                out,
                "--to",
                "celsius",
                "--var",
                "depth",
            ]
        )
        assert rc == 0
        reopened = MeshDataset.read_file(out)
        np.testing.assert_allclose(
            np.asarray(reopened["depth"].data)[0], [26.85, 27.85]
        )

    def test_shift(self, plain, tmp_path):
        """shift moves values along the time axis by --periods."""
        out = str(tmp_path / "out.nc")
        assert (
            _dispatch(["mesh", "advanced", "shift", plain, out, "--periods", "1"]) == 0
        )
        assert _reopen_has_depth(out)

    def test_dropna(self, gappy, tmp_path):
        """dropna drops time steps that carry missing values."""
        out = str(tmp_path / "out.nc")
        assert (
            _dispatch(["mesh", "advanced", "dropna", gappy, out, "--how", "any"]) == 0
        )
        assert _reopen_has_depth(out)


class TestErrors:
    """Shared guards: the overwrite refusal and the clean unknown-variable error."""

    def test_refuses_existing_without_overwrite(self, plain, tmp_path):
        """A second write to the same path without --overwrite raises ValueError."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "advanced", "integrate", plain, out]) == 0
        with pytest.raises(ValueError, match="already exists"):
            _dispatch(["mesh", "advanced", "integrate", plain, out])

    def test_overwrite_allows_replacing(self, plain, tmp_path):
        """--overwrite replaces an existing output."""
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "advanced", "integrate", plain, out]) == 0
        assert (
            _dispatch(["mesh", "advanced", "integrate", plain, out, "--overwrite"]) == 0
        )

    def test_unknown_variable_is_clean_valueerror(self, plain, tmp_path):
        """A typo'd --var surfaces as ValueError (remapped from KeyError), not KeyError."""
        out = str(tmp_path / "out.nc")
        with pytest.raises(ValueError, match="data variable"):
            _dispatch(["mesh", "advanced", "integrate", plain, out, "--var", "nope"])


class TestMeshAnalyticsTail:
    """`pyramids mesh advanced` xarray-style analytics tail (issue #1903).

    Thin CLI exposure of the batch selection-engine ops beside the already exposed
    rolling/coarsen/ffill verbs; `ffill`/`bfill` already existed and are not re-added.
    """

    @staticmethod
    def _file(tmp_path, steps=6):
        """A written two-face mesh with a monotone `steps`-long temporal ramp."""
        path = str(tmp_path / "tail.nc")
        _temporal([[float(i), float(i) + 0.5] for i in range(steps)]).io.to_file(path)
        return path

    @pytest.mark.parametrize(
        "argv_tail",
        [
            ["diff"],
            ["diff", "--n", "2", "--label", "lower"],
            ["rank"],
            ["rank", "--pct"],
            ["sortby"],
            ["sortby", "--descending"],
            ["cumsum"],
            ["cumsum", "--no-skipna"],
            ["cumprod"],
            ["argmin"],
            ["argmax"],
            ["idxmin"],
            ["idxmax"],
        ],
    )
    def test_tail_verb_round_trips(self, tmp_path, argv_tail):
        """Each mesh tail verb exits 0 and writes a file that re-reads with `depth`."""
        src = self._file(tmp_path)
        out = str(tmp_path / "out.nc")
        rc = _dispatch(["mesh", "advanced", argv_tail[0], src, out, *argv_tail[1:]])
        assert rc == 0, f"mesh {argv_tail[0]} should exit 0"
        assert _reopen_has_depth(out), "output must re-read with depth"

    def test_cumsum_accumulates(self, tmp_path):
        """cumsum writes the running sum along the time axis for each face."""
        src = str(tmp_path / "c.nc")
        _temporal([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]).io.to_file(src)
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "advanced", "cumsum", src, out]) == 0
        col0 = np.asarray(MeshDataset.read_file(out)["depth"].data)[:, 0].tolist()
        assert col0 == [1.0, 3.0, 6.0], f"got {col0}"

    def test_ffill_bfill_still_present(self, tmp_path):
        """The pre-existing ffill/bfill verbs are untouched by the new tail ops."""
        src = self._file(tmp_path)
        assert (
            _dispatch(["mesh", "advanced", "ffill", src, str(tmp_path / "f.nc")]) == 0
        )
        assert (
            _dispatch(["mesh", "advanced", "bfill", src, str(tmp_path / "b.nc")]) == 0
        )


class TestSelectionParity:
    """#1914 — mesh `advanced` verbs mirroring the nc selection analytics tail."""

    @pytest.fixture
    def two_var(self, tmp_path) -> str:
        """A written mesh with a temporal `depth` plus a static `zbed` face variable."""
        path = str(tmp_path / "two.nc")
        mesh = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={
                "depth": np.array([[1.0, 2.0], [3.0, 4.0]]),
                "zbed": np.array([5.0, 6.0]),
            },
            data_locations={"depth": "face", "zbed": "face"},
        )
        mesh["depth"].dimensions = ("time", "mesh2d_nFaces")
        mesh["depth"].attributes = {
            **mesh["depth"].attributes,
            "time_values": [0, 1],
        }
        mesh.io.to_file(path)
        return path

    def test_reduce_collapses_time(self, plain, tmp_path):
        """reduce collapses the time axis to one statistic, keeping the variable."""
        out = str(tmp_path / "out.nc")
        assert (
            _dispatch(["mesh", "advanced", "reduce", plain, out, "--how", "mean"]) == 0
        )
        assert _reopen_has_depth(out)

    def test_cumulative_runs_a_total(self, tmp_path):
        """cumulative (sum) writes the running total, matching cumsum."""
        src = str(tmp_path / "c.nc")
        _temporal([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]).io.to_file(src)
        out = str(tmp_path / "out.nc")
        assert _dispatch(["mesh", "advanced", "cumulative", src, out]) == 0
        col0 = np.asarray(MeshDataset.read_file(out)["depth"].data)[:, 0].tolist()
        assert col0 == [1.0, 3.0, 6.0], f"got {col0}"

    def test_interp_resamples_time(self, plain, tmp_path):
        """interp (xarray spelling) resamples onto new time coordinates."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            ["mesh", "advanced", "interp", plain, out, "--time", "0.5", "1.5"]
        )
        assert rc == 0
        assert _reopen_has_depth(out)

    def test_pad_extends_the_axis(self, plain, tmp_path):
        """pad adds a constant-filled step to each end of the time axis."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            ["mesh", "advanced", "pad", plain, out, "--width", "1", "--value", "0"]
        )
        assert rc == 0
        steps = np.asarray(MeshDataset.read_file(out)["depth"].data).shape[0]
        assert steps == 5, (
            f"three steps padded by one each side should be five, got {steps}"
        )

    def test_rolling_exp_smooths(self, plain, tmp_path):
        """rolling-exp writes an exponentially-weighted smoothing of each face series."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            ["mesh", "advanced", "rolling-exp", plain, out, "--alpha", "0.5"]
        )
        assert rc == 0
        assert _reopen_has_depth(out)

    def test_groupby_bins_keeps_a_step_on_the_first_edge(self, plain, tmp_path):
        """The command includes the first edge, though the method now leaves it out (#1923)."""
        out = str(tmp_path / "g.nc")
        edges = ["0", "1", "50"]
        command = ["mesh", "advanced", "groupby-bins", plain, out, "--bins", *edges]
        assert _dispatch(command) == 0
        with pytest.raises(ValueError, match="outside every bin"):
            _dispatch([*command, "--overwrite", "--no-include-lowest"])

    def test_groupby_bins_reduces_each_bin(self, plain, tmp_path):
        """groupby-bins bins the time axis and reduces each bin to one step."""
        out = str(tmp_path / "out.nc")
        assert (
            _dispatch(["mesh", "advanced", "groupby-bins", plain, out, "--bins", "2"])
            == 0
        )
        assert _reopen_has_depth(out)

    def test_assign_coords_restamps(self, plain, tmp_path):
        """assign-coords replaces the time stamps without moving data."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            [
                "mesh",
                "advanced",
                "assign-coords",
                plain,
                out,
                "--time",
                "10",
                "20",
                "30",
            ]
        )
        assert rc == 0
        assert _reopen_has_depth(out)

    def test_rename_dims_relabels(self, plain, tmp_path):
        """rename-dims relabels a non-time dimension, keeping the variable."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            [
                "mesh",
                "advanced",
                "rename-dims",
                plain,
                out,
                "--map",
                "mesh2d_nFaces=cells",
            ]
        )
        assert rc == 0
        assert _reopen_has_depth(out)

    def test_drop_dims_ignores_absent(self, plain, tmp_path):
        """drop-dims with errors=ignore passes over an absent dimension, keeping depth."""
        out = str(tmp_path / "out.nc")
        rc = _dispatch(
            [
                "mesh",
                "advanced",
                "drop-dims",
                plain,
                out,
                "--dims",
                "nope",
                "--errors",
                "ignore",
            ]
        )
        assert rc == 0
        assert _reopen_has_depth(out)

    def test_set_and_reset_coords(self, two_var, tmp_path):
        """set-coords promotes a variable, reset-coords demotes it back; depth survives both."""
        promoted = str(tmp_path / "promoted.nc")
        assert (
            _dispatch(
                ["mesh", "advanced", "set-coords", two_var, promoted, "--names", "zbed"]
            )
            == 0
        )
        assert _reopen_has_depth(promoted)
        demoted = str(tmp_path / "demoted.nc")
        assert _dispatch(["mesh", "advanced", "reset-coords", promoted, demoted]) == 0
        assert _reopen_has_depth(demoted)

    def test_update_writes_variables_in(self, plain, tmp_path):
        """update writes another mesh's variables into this one, in place."""
        out = str(tmp_path / "out.nc")
        assert (
            _dispatch(["mesh", "advanced", "update", plain, out, "--other", plain]) == 0
        )
        assert _reopen_has_depth(out)

    def test_pad_rejects_three_widths(self, plain, tmp_path):
        """pad rejects a 3rd+ --width value instead of silently dropping it (review N2)."""
        with pytest.raises(ValueError, match="width"):
            _dispatch(
                [
                    "mesh",
                    "advanced",
                    "pad",
                    plain,
                    str(tmp_path / "o.nc"),
                    "--width",
                    "1",
                    "2",
                    "3",
                ]
            )
