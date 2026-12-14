"""Edge contracts for the along-time members: short axes, padding, and declared sentinels.

Each test here pins a defect found in round 2 of #1816's review, in code that round 1 of the
same review introduced. The values asserted were measured against `NetCDFBase`'s own kernels
before the fixes landed, so each assertion fails on the pre-fix code.
"""

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset

NODE_X = np.array([0.0, 1.0, 1.0, 0.0])
NODE_Y = np.array([0.0, 0.0, 1.0, 1.0])
FACES = np.array([[0, 1, 2], [0, 2, 3]])


def _mesh(data, stamps=None):
    """Build a two-face mesh whose variables carry the given face data and time stamps."""
    mesh = MeshDataset.from_arrays(
        node_x=NODE_X,
        node_y=NODE_Y,
        face_node_connectivity=FACES,
        data=data,
        data_locations=dict.fromkeys(data, "face"),
    )
    for name, steps in (stamps or {}).items():
        var = mesh.variables[name]
        var.attributes = {**var.attributes, "time_values": steps}
    return mesh


class TestInterpLikeShortAxis:
    """`interp_like`'s minimum-source-steps guard, checked per variable."""

    def test_the_guard_names_the_short_variable_not_the_dataset_axis(self):
        """A short variable beside a long one is refused by name, not by scipy.

        Test scenario:
            The guard first read the dataset's own axis (the FIRST temporal variable), so a
            5-step variable beside a 3-step one satisfied cubic's minimum of 4 and the short
            one then reached scipy, which raised "The number of derivatives at boundaries does
            not match" -- the exact message the guard replaces.
        """
        mesh = _mesh(
            {
                "long": np.arange(10.0).reshape(5, 2),
                "short": np.arange(6.0).reshape(3, 2),
            },
            {"long": [0.0, 1.0, 2.0, 3.0, 4.0], "short": [0.0, 1.0, 2.0]},
        )
        target = _mesh({"long": np.zeros((2, 2))}, {"long": [0.5, 1.5]})

        with pytest.raises(ValueError) as excinfo:
            mesh.selection.interp_like(target, method="cubic")

        message = str(excinfo.value)
        assert "'short'" in message, (
            f"the refusal should name the short variable: {message}"
        )
        assert "at least 4 source steps" in message, (
            f"it should state the minimum: {message}"
        )
        assert "derivatives at boundaries" not in message, (
            f"scipy's message must not leak through the guard: {message}"
        )

    def test_a_long_enough_variable_still_interpolates(self):
        """Cubic over five source steps is accepted, so the guard is not over-broad."""
        mesh = _mesh(
            {"d": np.arange(10.0).reshape(5, 2)}, {"d": [0.0, 1.0, 2.0, 3.0, 4.0]}
        )
        target = _mesh({"d": np.zeros((2, 2))}, {"d": [0.5, 1.5]})

        out = mesh.selection.interp_like(target, method="cubic")

        assert np.asarray(out["d"].data).shape == (2, 2), (
            "cubic should interpolate 5 -> 2"
        )


class TestCoarsenPadding:
    """`boundary="pad"` on an axis shorter than one window."""

    def test_pad_bins_an_axis_shorter_than_one_window(self):
        """Two steps under window 5 pad up to one block instead of being refused.

        Test scenario:
            The too-short decision ran before `window_positions` and refused every boundary,
            including `pad` -- which exists precisely to make a short axis binnable, and which
            `window_positions` itself names as the remedy.
        """
        mesh = _mesh({"d": np.array([[1.0, 2.0], [3.0, 4.0]])})

        out = mesh.selection.coarsen(window=5, boundary="pad")

        assert np.asarray(out["d"].data).tolist() == [[2.0, 3.0]], (
            "padding should average the two real steps and skip the NaN fill"
        )

    @pytest.mark.parametrize("boundary", ["exact", "trim"])
    def test_the_other_boundaries_still_refuse_a_short_axis(self, boundary):
        """`exact` and `trim` keep refusing, so only `pad` gained the exemption.

        Args:
            boundary: the non-padding boundary under test.
        """
        mesh = _mesh({"d": np.array([[1.0, 2.0], [3.0, 4.0]])})

        with pytest.raises(ValueError, match="no variable has as many as"):
            mesh.selection.coarsen(window=5, boundary=boundary)


class TestSkipnaReadsSentinelsAsValues:
    """`skipna=False` must search raw values, as `NetCDFBase`'s kernels do."""

    @pytest.fixture
    def sentinel_mesh(self):
        """A variable declaring -9999.0, whose raw maximum sits after the sentinel."""
        mesh = _mesh(
            {"d": np.array([[1.0, 1.0], [-9999.0, 2.0], [3.0, 3.0], [2.0, 4.0]])}
        )
        mesh.variables["d"].nodata = -9999.0
        return mesh

    def test_argmax_does_not_let_a_declared_sentinel_win(self, sentinel_mesh):
        """The sentinel is a value under skipna=False, so index 2 wins, not index 1.

        Test scenario:
            The declared sentinel was blanked to NaN before the search, and NaN then won
            `np.argmax`, so the mesh answered the sentinel's own index. The twin searches the
            raw values and answers 2.
        """
        out = sentinel_mesh.selection.argmax(skipna=False)["d"]

        assert np.asarray(out.data).ravel()[0] == 2, (
            "argmax(skipna=False) must match the twin's raw search"
        )

    def test_argmin_agrees_with_the_raw_minimum(self, sentinel_mesh):
        """Under skipna=False the sentinel IS the minimum, so index 1 wins."""
        out = sentinel_mesh.selection.argmin(skipna=False)["d"]

        assert np.asarray(out.data).ravel()[0] == 1, (
            "the sentinel is the smallest raw value, so argmin should select it"
        )

    def test_skipna_true_still_skips_the_sentinel(self, sentinel_mesh):
        """skipna=True is unchanged: the sentinel is a gap and index 2 wins."""
        out = sentinel_mesh.selection.argmax(skipna=True)["d"]

        assert np.asarray(out.data).ravel()[0] == 2, (
            "skipna=True must still skip the gap"
        )


class TestCoarsenReducerVocabulary:
    """What `coarsen` refuses, and what its refusal claims it takes."""

    @pytest.mark.parametrize("how", ["count", "all", "any"])
    def test_the_counting_reducers_stay_excluded(self, how):
        """A counting reducer is refused because its flag band carries FLAG_NO_DATA.

        Args:
            how: the counting reducer under test.
        """
        mesh = _mesh({"d": np.array([[1.0, 2.0], [3.0, 4.0]])})

        with pytest.raises(ValueError, match="counting reducers"):
            mesh.selection.coarsen(window=2, how=how)

    @pytest.mark.parametrize("how", ["var", "prod"])
    def test_the_refusal_names_the_reducers_coarsen_actually_takes(self, how):
        """`var` and `prod` reach coarsen, so the refusal must list them.

        Test scenario:
            The gate moved to the shared `_check_reduce_how` to pair `q` with `quantile`, which
            widened what coarsen accepts; the refusal still quoted the six documented names, so
            it named a vocabulary that disagreed with the gate.

        Args:
            how: a reducer the shared gate admits beyond the six documented names.
        """
        mesh = _mesh({"d": np.array([[1.0, 2.0], [3.0, 4.0]])})

        out = mesh.selection.coarsen(window=2, how=how)
        assert out is not None, f"coarsen should accept how={how!r}"

        with pytest.raises(ValueError) as excinfo:
            mesh.selection.coarsen(window=2, how="count")
        assert how in str(excinfo.value), (
            f"the refusal should list {how!r} among what coarsen takes: {excinfo.value}"
        )
