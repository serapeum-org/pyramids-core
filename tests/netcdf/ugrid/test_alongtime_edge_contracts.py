"""Edge contracts for the along-time members: short axes, padding, and declared sentinels.

Each test here pins a defect found in round 2 of #1816's review, in code that round 1 of the
same review introduced. The values asserted were measured against `NetCDFBase`'s own kernels
before the fixes landed, so each assertion fails on the pre-fix code.
"""

import numpy as np
import pytest

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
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


class TestCoarsenReadsSentinelsAsValues:
    """`coarsen(skipna=False)` against the twin and the mesh `reduce` (#1935)."""

    SENTINEL = -9999.0

    def _both(self, gap):
        """The same three steps on a mesh and on a cube, one step of cell 0 being a gap."""
        steps = np.array([[1.0, 2.0], [gap, 4.0], [3.0, 1.0]])
        mesh = _mesh({"t": steps})
        mesh.variables["t"].nodata = self.SENTINEL
        cube = NetCDFBase.from_array(
            steps.reshape(3, 1, 2),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
            variable_name="t",
            no_data_value=self.SENTINEL,
            dims=ExtraDimensions(name="time", values=[0.0, 1.0, 2.0]),
        )
        return mesh.selection, cube.get_variable("t")

    @pytest.mark.parametrize("gap", [SENTINEL, np.nan], ids=["sentinel", "nan"])
    @pytest.mark.parametrize("skipna", [True, False])
    @pytest.mark.parametrize(
        ("window", "boundary"), [(3, "exact"), (2, "pad"), (2, "trim")]
    )
    def test_it_answers_what_the_twin_answers(self, gap, skipna, window, boundary):
        on_mesh, cube = self._both(gap)
        options = {"how": "mean", "boundary": boundary, "skipna": skipna}

        got = on_mesh.coarsen(window, **options)["t"].data
        twin = cube.coarsen("time", window, **options).read_array()

        np.testing.assert_allclose(np.ravel(got), np.ravel(twin))

    @pytest.mark.parametrize(
        ("how", "expected"), [("mean", -9995.0 / 3), ("sum", -9995.0), ("max", 3.0)]
    )
    def test_one_window_over_every_step_is_the_reduction(self, how, expected):
        on_mesh, _ = self._both(self.SENTINEL)

        coarse = on_mesh.coarsen(3, how, skipna=False)["t"].data.ravel()

        assert coarse[0] == pytest.approx(expected)
        whole = on_mesh.reduce(how, skipna=False)["t"].data.ravel()
        np.testing.assert_allclose(coarse, whole)


class TestCumulativeReadsSentinelsAsValues:
    """`cumsum`/`cumprod` under `skipna=False`, against the twin's committed assertions.

    `tests/netcdf/selection/test_along_dim_edges.py::TestCumSumWithoutSkipping` pins the twin's
    side of this on `[1, NDV, 4, 8]`; the values below are that fixture's, so the two classes are
    compared on identical input.
    """

    @pytest.fixture
    def sentinel_mesh(self):
        """A variable declaring -9999.0 over the twin's fixture values."""
        mesh = _mesh(
            {"v": np.array([[1.0, 1.0], [-9999.0, 1.0], [4.0, 1.0], [8.0, 1.0]])}
        )
        mesh.variables["v"].nodata = -9999.0
        return mesh

    def test_the_sentinel_is_added_as_a_number(self, sentinel_mesh):
        """The accumulation totals the sentinel instead of propagating it as a gap.

        Test scenario:
            The shared value-feed blanked the declared sentinel to NaN before the kernel ran, so
            every step after the gap came back as the gap. The twin adds it in: the same input
            gives [1, -9998, -9994, -9986] there.
        """
        out = sentinel_mesh.selection.cumsum(skipna=False)["v"]

        assert np.asarray(out.data)[:, 0].tolist() == [
            1.0,
            -9998.0,
            -9994.0,
            -9986.0,
        ], "cumsum(skipna=False) must total the sentinel as the twin does"

    def test_the_result_declares_no_no_data_value(self, sentinel_mesh):
        """Nothing in the total is a gap, so nothing is declared one."""
        out = sentinel_mesh.selection.cumsum(skipna=False)["v"]

        assert out.nodata is None, (
            f"a total holding no gaps must declare no sentinel, got {out.nodata}"
        )

    def test_skipping_gaps_still_declares_the_sentinel(self, sentinel_mesh):
        """The default keeps gaps as gaps and keeps the declaration."""
        out = sentinel_mesh.selection.cumsum(skipna=True)["v"]

        assert out.nodata == pytest.approx(-9999.0), (
            f"skipna=True must keep the declaration, got {out.nodata}"
        )

    def test_a_true_nan_still_propagates(self):
        """With no sentinel declared, a real NaN propagates under skipna=False."""
        mesh = _mesh({"v": np.array([[1.0, 1.0], [np.nan, 1.0], [3.0, 1.0]])})

        out = np.asarray(mesh.selection.cumsum(skipna=False)["v"].data)[:, 0]

        assert out[0] == 1.0, "the first step is unaffected"
        assert np.isnan(out[1:]).all(), (
            "a true NaN still poisons the rest of the accumulation"
        )
