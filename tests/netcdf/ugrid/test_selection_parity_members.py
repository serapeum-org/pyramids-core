"""Members #1840 restores to `mesh.selection` so it stops diverging from `NetCDFBase`.

Each is a capability `NetCDFBase` exposes through its own `Selection` engine and the mesh's engine
lacked. The mesh spells them without a `dim`, because time is its only non-spatial axis — the
convention #1818 established for `cumsum`/`cumprod`/`coarsen`.
"""

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset

NODE_X = np.array([0.0, 1.0, 1.0, 0.0])
NODE_Y = np.array([0.0, 0.0, 1.0, 1.0])
FACES = np.array([[0, 1, 2], [0, 2, 3]])


def _mesh(values, stamps=None):
    """A two-face mesh carrying one temporal variable `d` of shape (n_time, 2)."""
    data = np.asarray(values, dtype="float64")
    mesh = MeshDataset.from_arrays(
        node_x=NODE_X,
        node_y=NODE_Y,
        face_node_connectivity=FACES,
        data={"d": data},
        data_locations={"d": "face"},
    )
    var = mesh.variables["d"]
    var.attributes = {
        **var.attributes,
        "time_values": list(stamps if stamps is not None else range(len(data))),
    }
    return mesh


def _col0(mesh):
    """The first face's series, as a list."""
    return np.asarray(mesh["d"].data)[:, 0].tolist()


class TestCumulative:
    """`mesh.selection.cumulative()` — xarray's accessor spelling over cumsum/cumprod."""

    def test_sum_matches_cumsum(self):
        """`cumulative().sum()` is exactly what `cumsum()` answers."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

        assert _col0(mesh.selection.cumulative().sum()) == _col0(
            mesh.selection.cumsum()
        )

    def test_prod_matches_cumprod(self):
        """`cumulative().prod()` is exactly what `cumprod()` answers."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

        assert _col0(mesh.selection.cumulative().prod()) == _col0(
            mesh.selection.cumprod()
        )

    def test_the_running_total_is_the_expected_series(self):
        """`[1, 2, 3]` accumulates to `[1, 3, 6]`."""
        mesh = _mesh([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

        assert _col0(mesh.selection.cumulative().sum()) == [1.0, 3.0, 6.0]

    def test_skipna_reaches_the_reducer(self):
        """`skipna=False` forwards, so a gap propagates rather than being skipped."""
        mesh = _mesh([[1.0, 1.0], [np.nan, 2.0], [3.0, 3.0]])

        out = _col0(mesh.selection.cumulative().sum(skipna=False))

        assert out[0] == 1.0, out
        assert all(np.isnan(v) for v in out[1:]), out

    def test_skipna_true_is_the_default(self):
        """The default skips the gap and carries the running value across it."""
        mesh = _mesh([[1.0, 1.0], [np.nan, 2.0], [3.0, 3.0]])

        assert _col0(mesh.selection.cumulative().sum()) == _col0(
            mesh.selection.cumsum(skipna=True)
        )

    def test_the_accessor_reprs_itself(self):
        """The accessor names itself, as the NetCDF one does."""
        assert "Cumulative" in repr(
            _mesh([[1.0, 1.0], [2.0, 2.0]]).selection.cumulative()
        )

    def test_a_mesh_with_no_temporal_variable_is_refused(self):
        """Accumulating needs a time axis, so the refusal comes when the accessor is built."""
        mesh = MeshDataset.from_arrays(
            node_x=NODE_X, node_y=NODE_Y, face_node_connectivity=FACES
        )

        with pytest.raises(ValueError):
            mesh.selection.cumulative()


class TestInterp:
    """`mesh.selection.interp(time=...)` — xarray's spelling over `interp_time`."""

    def test_it_matches_interp_time(self):
        """`interp(time=targets)` is exactly what `interp_time(targets)` answers."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]], stamps=[0.0, 1.0, 2.0])

        viaspelling = mesh.selection.interp(time=[0.5, 1.5])
        direct = mesh.selection.interp_time([0.5, 1.5])

        assert _col0(viaspelling) == _col0(direct), (_col0(viaspelling), _col0(direct))

    def test_it_interpolates_onto_the_midpoints(self):
        """A linear ramp sampled between its stamps gives the midpoint values."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]], stamps=[0.0, 1.0, 2.0])

        assert _col0(mesh.selection.interp(time=[0.5, 1.5])) == [5.0, 15.0]

    def test_the_method_is_forwarded(self):
        """`method="nearest"` reaches the interpolation rather than being ignored."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]], stamps=[0.0, 1.0, 2.0])

        nearest = _col0(mesh.selection.interp("nearest", time=[0.4]))
        linear = _col0(mesh.selection.interp("linear", time=[0.4]))

        assert nearest != linear, (nearest, linear)
        assert nearest == _col0(mesh.selection.interp_time([0.4], method="nearest"))

    def test_a_dimension_other_than_time_is_refused(self):
        """Time is the mesh's only interpolable axis, so another name is an error."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)time"):
            mesh.selection.interp(face=[0.5])

    def test_no_dimension_at_all_is_refused(self):
        """Calling it with no target coordinates names what is missing."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)time"):
            mesh.selection.interp()

    def test_more_than_one_dimension_is_refused(self):
        """A mesh has one axis, so two dim=targets pairs cannot both apply."""
        mesh = _mesh([[0.0, 0.0], [10.0, 10.0]], stamps=[0.0, 1.0])

        with pytest.raises(ValueError, match=r"(?i)time"):
            mesh.selection.interp(time=[0.5], layer=[1.0])
