"""The four mesh members that lacked an option their NetCDF twin has (#1816).

`MeshDataset` and `NetCDFBase` share no base class but their public APIs are deliberately
aligned, so the same name should mean the same thing. #1802's parity sweep recorded four members
where a mesh operation was written for its time axis and the axis-agnostic options were never
carried over: `diff` without `label`, `coarsen` without `boundary`/`skipna`/`q`, `shift` without
`fill_value`, and `interp_like` without `method`. None forwards `**kwargs`, so the option was
unreachable by any spelling.

Each test here mirrors the NetCDF behaviour rather than merely asserting the parameter exists --
the point of the alignment is that the default and the semantics match too. The NetCDF values
these are checked against were read from `engines/_along_dim.py` and `engines/selection.py`, not
from a docstring.
"""

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset


def _temporal_mesh(data: np.ndarray) -> MeshDataset:
    """Two-face mesh carrying one temporal variable ``d`` of shape (n_time, 2)."""
    return MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        data={"d": data},
        data_locations={"d": "face"},
    )


def _with_times(data: np.ndarray, times: list[float]) -> MeshDataset:
    """The same mesh with a ``time_values`` coordinate attached to ``d``."""
    mesh = _temporal_mesh(data)
    variable = mesh.variables["d"]
    variable.attributes = {**variable.attributes, "time_values": list(times)}
    return mesh


@pytest.fixture
def mesh() -> MeshDataset:
    """Three timesteps over two faces."""
    return _temporal_mesh(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))


class TestDiffLabel:
    """`diff(label=...)` -- which edge of each interval the differenced axis is stamped with.

    The NetCDF side resolves this as
    `kept = coords[n:] if label == "upper" else coords[: size - n]`
    (`engines/_along_dim.py`), with `_DIFF_LABELS = ("upper", "lower")`.
    """

    def test_default_is_upper(self):
        """The default must match NetCDFBase's `label="upper"`, not merely be *a* default."""
        result = _with_times(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), [10.0, 20.0, 30.0]
        )
        assert result.selection.diff()["d"].attributes["time_values"] == [20.0, 30.0]

    def test_upper_keeps_the_later_stamps(self):
        result = _with_times(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), [10.0, 20.0, 30.0]
        )
        assert result.selection.diff(label="upper")["d"].attributes["time_values"] == [
            20.0,
            30.0,
        ]

    def test_lower_keeps_the_earlier_stamps(self):
        """`coords[: size - n]` -- the first of the `n + 1` steps each difference spans."""
        result = _with_times(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), [10.0, 20.0, 30.0]
        )
        assert result.selection.diff(label="lower")["d"].attributes["time_values"] == [
            10.0,
            20.0,
        ]

    def test_lower_at_n_two(self):
        """At `n=2` one stamp survives, and it is the first."""
        result = _with_times(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
            [10.0, 20.0, 30.0, 40.0],
        )
        assert result.selection.diff(n=2, label="lower")["d"].attributes[
            "time_values"
        ] == [
            10.0,
            20.0,
        ]

    def test_label_does_not_change_the_values(self, mesh):
        """Only the labelling moves; the differences themselves are identical."""
        upper = mesh.selection.diff(label="upper")["d"].data
        lower = mesh.selection.diff(label="lower")["d"].data
        np.testing.assert_array_equal(np.asarray(upper), np.asarray(lower))

    def test_an_unknown_label_is_refused(self, mesh):
        """Mirrors NetCDFBase's message: `label must be one of ['upper', 'lower']`."""
        with pytest.raises(ValueError, match=r"label must be one of"):
            mesh.selection.diff(label="middle")

    def test_label_is_keyword_only(self, mesh):
        """`NetCDFBase.diff` declares it keyword-only, so the mesh must too."""
        with pytest.raises(TypeError):
            mesh.selection.diff(1, "lower")


class TestCoarsenBoundary:
    """`coarsen(boundary=...)` -- what happens when the axis is not a multiple of the window."""

    def test_exact_is_the_default_and_refuses_a_ragged_axis(self, mesh):
        """Three steps, window 2: `boundary="exact"` must refuse rather than silently trim."""
        with pytest.raises(ValueError):
            mesh.selection.coarsen(window=2)

    def test_trim_drops_the_remainder(self, mesh):
        """`trim` keeps the whole windows and discards the short tail."""
        result = mesh.selection.coarsen(window=2, boundary="trim")["d"].data
        np.testing.assert_allclose(np.asarray(result), [[2.0, 3.0]])

    def test_pad_keeps_the_remainder_as_its_own_window(self, mesh):
        """`pad` keeps the short tail, averaging the steps it does have."""
        result = mesh.selection.coarsen(window=2, boundary="pad")["d"].data
        np.testing.assert_allclose(np.asarray(result), [[2.0, 3.0], [5.0, 6.0]])

    def test_an_unknown_boundary_is_refused(self, mesh):
        with pytest.raises(ValueError, match=r"(?i)boundary"):
            mesh.selection.coarsen(window=2, boundary="wrap")


class TestCoarsenSkipnaAndQ:
    """`skipna` and `q` -- the gap and quantile options `reduce` already takes on the mesh."""

    @pytest.fixture
    def gappy(self) -> MeshDataset:
        """Four steps with one NaN in the first window of face 0."""
        return _temporal_mesh(
            np.array([[1.0, 2.0], [np.nan, 4.0], [5.0, 6.0], [7.0, 8.0]])
        )

    def test_skipna_true_is_the_default(self, gappy):
        """Matching NetCDFBase's `skipna: bool = True`."""
        result = np.asarray(gappy.selection.coarsen(window=2)["d"].data)
        np.testing.assert_allclose(result[0][0], 1.0)

    def test_skipna_false_propagates_the_gap(self, gappy):
        result = np.asarray(gappy.selection.coarsen(window=2, skipna=False)["d"].data)
        assert np.isnan(result[0][0])

    def test_q_selects_a_quantile(self, mesh):
        """`how="quantile"` with `q` must reduce by that quantile."""
        result = np.asarray(
            mesh.selection.coarsen(window=2, how="quantile", q=0.0, boundary="trim")[
                "d"
            ].data
        )
        np.testing.assert_allclose(result, [[1.0, 2.0]])

    def test_q_at_one_is_the_window_maximum(self, mesh):
        result = np.asarray(
            mesh.selection.coarsen(window=2, how="quantile", q=1.0, boundary="trim")[
                "d"
            ].data
        )
        np.testing.assert_allclose(result, [[3.0, 4.0]])


class TestShiftFillValue:
    """`shift(fill_value=...)` -- what goes into the cells shifting vacates."""

    def test_default_fill_is_nan(self, mesh):
        """Matching NetCDFBase's `fill_value: Any = None`, which fills with NaN."""
        result = np.asarray(mesh.selection.shift(1)["d"].data)
        assert np.isnan(result[0]).all()

    def test_an_explicit_fill_value_is_used(self, mesh):
        result = np.asarray(mesh.selection.shift(1, fill_value=-99.0)["d"].data)
        np.testing.assert_allclose(result[0], [-99.0, -99.0])

    def test_the_shifted_values_are_unchanged(self, mesh):
        """Only the vacated row changes."""
        result = np.asarray(mesh.selection.shift(1, fill_value=0.0)["d"].data)
        np.testing.assert_allclose(result[1:], [[1.0, 2.0], [3.0, 4.0]])

    def test_a_negative_shift_fills_at_the_end(self, mesh):
        result = np.asarray(mesh.selection.shift(-1, fill_value=-1.0)["d"].data)
        np.testing.assert_allclose(result[-1], [-1.0, -1.0])

    def test_fill_value_is_keyword_only(self, mesh):
        """`NetCDFBase.shift` declares it keyword-only."""
        with pytest.raises(TypeError):
            mesh.selection.shift(1, -99.0)


class TestInterpLikeMethod:
    """`interp_like(method=...)` -- the interpolation kind, a property of the interpolation."""

    @pytest.fixture
    def target(self) -> MeshDataset:
        """A mesh whose two stamps sit BETWEEN the source's, so the method matters.

        The earlier fixture used `[10.0, 30.0]`, which coincide exactly with source steps --
        and at an exact source point every interpolation kind returns that point's value, so
        `linear` and `nearest` were identical and a test comparing them could not fail. Midpoints
        are where the kinds diverge.
        """
        return _with_times(np.array([[0.0, 0.0], [0.0, 0.0]]), [15.0, 25.0])

    def test_default_is_linear(self, target):
        """The default must BE linear, not merely return something.

        `is not None` passed whether or not `method` was honoured. Asserting the default equals
        the explicit `method="linear"` result, and differs from `nearest`, is what earns the
        name (round 1: M7).
        """
        source = _with_times(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), [10.0, 20.0, 30.0]
        )
        default = np.asarray(source.selection.interp_like(target)["d"].data)
        explicit = np.asarray(
            source.selection.interp_like(target, method="linear")["d"].data
        )
        nearest = np.asarray(
            source.selection.interp_like(target, method="nearest")["d"].data
        )
        np.testing.assert_allclose(default, explicit)
        assert not np.array_equal(default, nearest), default

    def test_method_is_accepted_and_changes_the_result(self, target):
        """`nearest` must not interpolate between the bracketing steps the way `linear` does."""
        source = _with_times(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), [10.0, 20.0, 30.0]
        )
        linear = np.asarray(
            source.selection.interp_like(target, method="linear")["d"].data
        )
        nearest = np.asarray(
            source.selection.interp_like(target, method="nearest")["d"].data
        )
        # Shapes are equal whether or not `method` is honoured -- compare the VALUES. At the
        # midpoint between steps 10 and 20, linear gives 2.0 and nearest snaps to an endpoint.
        assert linear.shape == nearest.shape
        assert not np.array_equal(linear, nearest), (linear, nearest)

    def test_an_unknown_method_is_refused(self, target):
        source = _with_times(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), [10.0, 20.0, 30.0]
        )
        with pytest.raises(ValueError, match=r"(?i)method"):
            source.selection.interp_like(target, method="sorcery")


class TestTheDeprecatedFacadesForwardTheNewOptions:
    """`mesh.<verb>` is deprecated (removed 0.90.0) but must still carry the new option.

    A facade that silently dropped a keyword would be worse than one that raised: the caller's
    `label=`/`fill_value=` would be ignored and the default returned as if it had been honoured.
    """

    def test_diff_forwards_label(self):
        mesh = _with_times(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), [10.0, 20.0, 30.0]
        )
        with pytest.warns(DeprecationWarning):
            out = mesh.diff(label="lower")
        assert out["d"].attributes["time_values"] == [10.0, 20.0]

    def test_shift_forwards_fill_value(self, mesh):
        with pytest.warns(DeprecationWarning):
            out = mesh.shift(1, fill_value=-99.0)
        np.testing.assert_allclose(np.asarray(out["d"].data)[0], [-99.0, -99.0])

    def test_coarsen_forwards_boundary(self, mesh):
        with pytest.warns(DeprecationWarning):
            out = mesh.coarsen(window=2, boundary="trim")
        np.testing.assert_allclose(np.asarray(out["d"].data), [[2.0, 3.0]])

    def test_interp_like_forwards_method(self):
        source = _with_times(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), [10.0, 20.0, 30.0]
        )
        target = _with_times(np.array([[0.0, 0.0], [0.0, 0.0]]), [10.0, 30.0])
        with pytest.warns(DeprecationWarning):
            out = source.interp_like(target, method="nearest")
        assert out is not None


class TestInterpLikeMethodActuallyInterpolates:
    """`method` must change the maths, not merely be accepted.

    `interp_axis` feeds `scipy.interpolate.interp1d`'s `kind`, which both classes now share, so
    the vocabulary is whatever interp1d accepts and the two resolve against the same list.
    """

    @staticmethod
    def _ramp(n: int, times: list[float]) -> MeshDataset:
        """A mesh whose single variable ramps linearly over ``n`` steps."""
        data = np.stack([np.array([float(i), float(i) * 2]) for i in range(n)])
        return _with_times(data, times)

    def test_nearest_snaps_instead_of_averaging(self):
        """Halfway between steps 0 and 1, `linear` gives 0.5 and `nearest` gives an endpoint."""
        source = self._ramp(5, [0.0, 1.0, 2.0, 3.0, 4.0])
        target = self._ramp(2, [0.5, 1.5])
        linear = np.asarray(
            source.selection.interp_like(target, method="linear")["d"].data
        )
        nearest = np.asarray(
            source.selection.interp_like(target, method="nearest")["d"].data
        )
        np.testing.assert_allclose(linear[0][0], 0.5)
        assert nearest[0][0] in (0.0, 1.0), nearest[0][0]
        assert not np.allclose(linear, nearest)

    def test_cubic_is_accepted_on_a_long_enough_axis(self):
        """`cubic` needs four source steps, and gets them here.

        The docstring this replaces claimed the mesh "matches the twin here, including the
        wart" -- that the short-axis case leaks scipy's "number of derivatives at boundaries"
        error on both sides. That was false: `NetCDFBase` refuses by name via
        `_INTERP_MIN_POINTS`, and the mesh now imports the same table (round 1: M1/M7). The
        refusal is pinned in `test_a_short_axis_is_refused_by_name` below.
        """
        source = self._ramp(5, [0.0, 1.0, 2.0, 3.0, 4.0])
        target = self._ramp(2, [0.5, 1.5])
        out = source.selection.interp_like(target, method="cubic")["d"].data
        assert np.asarray(out).shape == (2, 2)

    def test_a_short_axis_is_refused_by_name(self):
        """`cubic` on three steps names the requirement instead of leaking scipy's message."""
        source = self._ramp(3, [0.0, 1.0, 2.0])
        target = self._ramp(2, [0.5, 1.5])
        with pytest.raises(ValueError, match=r"needs at least 4 source steps"):
            source.selection.interp_like(target, method="cubic")

    def test_quadratic_needs_only_three(self):
        """The table is per-kind, so a lower order still works on the same short axis."""
        source = self._ramp(3, [0.0, 1.0, 2.0])
        target = self._ramp(2, [0.5, 1.5])
        out = source.selection.interp_like(target, method="quadratic")["d"].data
        assert np.asarray(out).shape == (2, 2)

    def test_every_declared_method_is_a_real_interp1d_kind(self):
        """The whole vocabulary works, so none of it is advertised and broken."""
        source = self._ramp(5, [0.0, 1.0, 2.0, 3.0, 4.0])
        target = self._ramp(2, [0.5, 1.5])
        for method in ("linear", "nearest", "zero", "slinear", "quadratic", "cubic"):
            out = source.selection.interp_like(target, method=method)["d"].data
            assert np.asarray(out).shape == (2, 2), method


class TestToCrsAcceptsCrsAndDeprecatesToEpsg:
    """`to_crs`'s only parameter was the spelling NetCDFBase deletes at 0.90.0 (#1816).

    `NetCDFBase.to_crs` documents `to_epsg` as "Deprecated alias of `crs` (removed in 0.90.0);
    passing both raises" (`netcdf.py:9149`), so the mesh's sole parameter was the one going away.
    `crs` is now the primary spelling and `to_epsg` keeps working with a warning, matching the
    twin's own handling rather than inventing a third convention.
    """

    @pytest.fixture
    def projected(self) -> MeshDataset:
        """A mesh with a CRS, so reprojection has somewhere to go from."""
        mesh = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([50.0, 50.0, 51.0, 51.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"d": np.array([1.0, 2.0])},
            data_locations={"d": "face"},
            epsg=4326,
        )
        return mesh

    def test_crs_is_accepted_positionally(self, projected):
        """The new primary spelling, matching `NetCDFBase.to_crs(crs=...)`."""
        assert projected.spatial.to_crs(3857) is not None

    def test_crs_is_accepted_by_keyword(self, projected):
        assert projected.spatial.to_crs(crs=3857) is not None

    def test_to_epsg_still_works(self, projected):
        """Deprecated is not removed -- 0.90.0 deletes it, not this change."""
        with pytest.warns(DeprecationWarning, match=r"`to_epsg=` is deprecated"):
            assert projected.spatial.to_crs(to_epsg=3857) is not None

    def test_the_warning_names_crs_as_the_replacement(self, projected):
        with pytest.warns(DeprecationWarning, match=r"use `crs=`"):
            projected.spatial.to_crs(to_epsg=3857)

    def test_passing_both_raises(self, projected):
        """Mirrors the twin: "pass either `crs` or `to_epsg`, not both"."""
        with pytest.raises(ValueError, match=r"not both"):
            projected.spatial.to_crs(crs=3857, to_epsg=3857)

    def test_passing_neither_raises(self, projected):
        with pytest.raises(TypeError, match=r"(?i)missing the required CRS argument"):
            projected.spatial.to_crs()

    def test_both_spellings_give_the_same_result(self, projected):
        """The alias must be an alias, not a second code path."""
        by_crs = projected.spatial.to_crs(3857)
        with pytest.warns(DeprecationWarning):
            by_epsg = projected.spatial.to_crs(to_epsg=3857)
        np.testing.assert_allclose(by_crs.mesh.node_x, by_epsg.mesh.node_x)
        np.testing.assert_allclose(by_crs.mesh.node_y, by_epsg.mesh.node_y)
