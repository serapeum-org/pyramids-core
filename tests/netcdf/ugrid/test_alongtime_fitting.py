"""Along-time fitting, calculus, ranking and binning on a mesh (issue #1377).

Every expectation here is computed analytically rather than captured from a previous run: the
data is an exact ramp or an exact exponential, so the right answer is known before the code is
called. That is what makes these tests able to catch a plausible-looking wrong answer.
"""

import numpy as np
import pandas as pd
import pytest

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase
from pyramids.netcdf.ugrid import MeshDataset

pytestmark = pytest.mark.core

_NODE_X = np.array([0.0, 1.0, 2.0, 3.0])
_NODE_Y = np.array([0.0, 1.0, 0.0, 1.0])
_FACES = np.array([[0, 1, 2], [1, 2, 3]])


def _temporal(values, time_values=None):
    """A two-face mesh carrying ``values`` shaped (n_time, 2)."""
    ds = MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_FACES,
        data={"v": np.asarray(values, dtype="float64")},
        data_locations={"v": "face"},
    )
    if time_values is not None:
        # The attribute is the carrier the reader itself writes the decoded stamps into.
        ds["v"].attributes = {**ds["v"].attributes, "time_values": list(time_values)}
    return ds


# v = 10*t on face 0 and 20*t on face 1, for t = 0, 1, 2 - an exact linear ramp, so every
# derived quantity below has a closed-form answer.
_RAMP = np.array([[0.0, 0.0], [10.0, 20.0], [20.0, 40.0]])


class TestPolyfit:
    """Per-face trend fitting."""

    def test_a_linear_ramp_recovers_its_slope_and_intercept(self):
        """The trend map: a degree-1 fit gives each face's own rate."""
        coeffs = _temporal(_RAMP).selection.polyfit(1)["v"].data
        assert coeffs[0].tolist() == pytest.approx([10.0, 20.0]), "slopes"
        assert coeffs[1].tolist() == pytest.approx([0.0, 0.0]), "intercepts"

    def test_the_time_axis_becomes_a_coefficient_axis(self):
        fitted = _temporal(_RAMP).selection.polyfit(2)["v"]
        assert fitted.data.shape == (3, 2), "deg 2 -> 3 coefficients, 2 faces"
        assert "coefficient" in fitted.dimensions
        assert not fitted.has_time, "a fit is no longer a time series"

    def test_highest_power_comes_first(self):
        """numpy.polyfit's order, which the docstring promises."""
        quadratic = np.array([[0.0, 0.0], [1.0, 2.0], [4.0, 8.0]])  # t^2 and 2t^2
        coeffs = _temporal(quadratic).selection.polyfit(2)["v"].data
        assert coeffs[0].tolist() == pytest.approx([1.0, 2.0]), "the t^2 term leads"

    def test_too_few_steps_for_the_degree_is_refused(self):
        subject = _temporal(_RAMP)
        with pytest.raises(ValueError, match="at least"):
            subject.selection.polyfit(5)

    def test_a_negative_degree_is_refused(self):
        subject = _temporal(_RAMP)
        with pytest.raises(ValueError, match="non-negative"):
            subject.selection.polyfit(-1)

    def test_a_static_dataset_is_refused(self):
        static = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={"v": np.array([1.0, 2.0])},
            data_locations={"v": "face"},
        )
        with pytest.raises(ValueError):
            static.selection.polyfit(1)


class TestCurvefit:
    """The arbitrary-model generalisation of polyfit."""

    @staticmethod
    def _exponential(x, a, b):
        return a * np.exp(b * x)

    def test_an_exact_exponential_is_recovered(self):
        """a=2, b=0.5 on face 0; a=3, b=-0.25 on face 1."""
        t = np.arange(5.0)
        values = np.stack([2 * np.exp(0.5 * t), 3 * np.exp(-0.25 * t)], axis=1)
        fitted = _temporal(values).selection.curvefit(self._exponential)["v"].data
        assert fitted[0].tolist() == pytest.approx([2.0, 3.0], rel=1e-6), "amplitudes"
        assert fitted[1].tolist() == pytest.approx([0.5, -0.25], rel=1e-6), "rates"

    def test_one_unfittable_face_does_not_lose_the_others(self):
        """A failed fit is per element: that face is NaN, the rest still come back."""
        t = np.arange(5.0)
        values = np.stack([2 * np.exp(0.5 * t), np.full(5, np.nan)], axis=1)
        fitted = _temporal(values).selection.curvefit(self._exponential)["v"].data
        assert fitted[:, 0].tolist() == pytest.approx([2.0, 0.5], rel=1e-6)
        assert np.isnan(fitted[:, 1]).all(), "the unfittable face alone is NaN"

    # The data is an exact quadratic, so the fit is perfect and its residual variance is
    # zero - which leaves scipy unable to estimate a covariance and warning about it. That is
    # a statement about the data being noiseless, not about the fit being wrong.
    @pytest.mark.filterwarnings("ignore:Covariance of the parameters")
    def test_the_parameter_count_is_read_from_the_model(self):
        """Without p0 the signature decides how many parameters come back."""
        quadratic = np.array([[0.0, 0.0], [1.0, 2.0], [4.0, 8.0], [9.0, 18.0]])
        fitted = _temporal(quadratic).selection.curvefit(
            lambda x, a, b, c: a * x**2 + b * x + c
        )["v"]
        assert fitted.data.shape[0] == 3
        assert "parameter" in fitted.dimensions


class TestCurvefitOptions:
    """`bounds` and `full` answer what they answer on `NetCDFBase.curvefit` (#1934)."""

    STEPS = np.array([[1.0, 5.0], [3.0, 1.0], [5.0, 4.0], [7.0, 2.0]])

    @staticmethod
    def _line(x, a, b):
        return a * x + b

    @staticmethod
    def _stuck(x, a, b):
        """A model `curve_fit` gives up on without raising, handing `p0` back."""
        return a * np.exp(-b * (x + 1000.0))

    def _both(self, model, **options):
        """The fit of the same two series on a mesh and on a cube, as `(parameter, series)`."""
        stamps = [0.0, 1.0, 2.0, 3.0]
        cube = NetCDFBase.from_array(
            self.STEPS.reshape(4, 1, 2),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
            variable_name="v",
            dims=ExtraDimensions(name="time", values=stamps),
        ).get_variable("v")
        mesh = _temporal(self.STEPS, time_values=stamps).selection
        got = mesh.curvefit(model, [1.0, 1.0], **options)["v"].data
        twin = cube.curvefit("time", model, [1.0, 1.0], **options).read_array()
        return got, twin.reshape(got.shape)

    @pytest.mark.parametrize("full", [False, True])
    @pytest.mark.parametrize(
        "bounds",
        [None, (0.0, 10.0), ([0.0, -10.0], [10.0, 10.0]), ([0.0], [10.0])],
        ids=["none", "scalars", "per parameter", "one entry"],
    )
    def test_it_answers_what_the_twin_answers(self, bounds, full):
        got, twin = self._both(self._line, bounds=bounds, full=full)
        assert np.isfinite(got).all(), got
        np.testing.assert_allclose(got, twin)

    def test_a_bound_holds_the_slope(self):
        """The second face falls by 0.6 a step, which a slope of at least 0 cannot follow."""
        free, _ = self._both(self._line)
        held, _ = self._both(self._line, bounds=([0.0, -10.0], [10.0, 10.0]))
        assert free[0].tolist() == pytest.approx([2.0, -0.6])
        assert held[0].tolist() == pytest.approx([2.0, 0.0], abs=1e-6)
        assert held[1].tolist() == pytest.approx([1.0, 3.0], abs=1e-6)

    @pytest.mark.filterwarnings("ignore:Covariance of the parameters")
    def test_the_residual_tells_a_failed_fit(self):
        """Both faces come back as `p0`, and only the residual, which comes first, says so."""
        got, twin = self._both(self._stuck, full=True)
        assert got.tolist() == [[84.0, 46.0], [1.0, 1.0], [1.0, 1.0]]
        np.testing.assert_allclose(got, twin)

    def test_a_face_that_cannot_be_fitted_has_no_residual(self):
        values = self.STEPS.copy()
        values[1:, 1] = np.nan
        fitted = _temporal(values).selection.curvefit(self._line, full=True)["v"].data
        assert fitted[0, 0] == pytest.approx(0.0, abs=1e-12)
        assert np.isnan(fitted[:, 1]).all()

    def test_bounds_work_without_a_first_guess(self):
        mesh = _temporal(self.STEPS, time_values=[0.0, 1.0, 2.0, 3.0]).selection
        fitted = mesh.curvefit(self._line, bounds=(0.0, 10.0))["v"].data
        assert fitted[0].tolist() == pytest.approx([2.0, 0.0], abs=1e-6)

    @pytest.mark.parametrize(
        ("bounds", "message"),
        [
            (([5.0, 0.0], [1.0, 9.0]), "below its upper"),
            (([1.0, 0.0], [1.0, 9.0]), "below its upper"),
            ((0.0, None), "below its upper"),
            (([np.nan, 0.0], [9.0, 9.0]), "below its upper"),
            ((2.0, 9.0), "inside its bounds"),
            (([0.0] * 3, [9.0] * 3), "1 or 2 entries"),
        ],
    )
    def test_bounds_it_refuses(self, bounds, message):
        mesh = _temporal(self.STEPS).selection
        with pytest.raises(ValueError, match=message):
            mesh.curvefit(self._line, [1.0, 1.0], bounds=bounds)

    def test_bounds_that_are_not_a_pair(self):
        mesh = _temporal(self.STEPS).selection
        with pytest.raises(TypeError, match="pair"):
            mesh.curvefit(self._line, [1.0, 1.0], bounds=10.0)


class TestDifferentiate:
    """Rates along time."""

    def test_a_linear_ramp_has_a_constant_rate(self):
        result = _temporal(_RAMP).selection.differentiate()["v"].data
        assert np.allclose(result, [[10.0, 20.0]] * 3)

    def test_the_shape_is_preserved(self):
        assert _temporal(_RAMP).selection.differentiate()["v"].data.shape == _RAMP.shape

    def test_uneven_spacing_is_honoured(self):
        """Stamps 0, 1, 3: the step from 1 to 3 is twice as long, so the same value change is
        half the rate. A kernel assuming a uniform step would report 10 throughout."""
        values = np.array([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]])
        result = (
            _temporal(values, time_values=[0.0, 1.0, 3.0])
            .selection.differentiate()["v"]
            .data
        )
        assert result[-1].tolist() == pytest.approx([5.0, 5.0]), "10 over 2 units"


class TestIntegrate:
    """The definite integral consumes the axis."""

    def test_a_linear_ramp_integrates_to_the_triangle_area(self):
        """v = 10t over t in [0, 2] is 0.5 * 2 * 20 = 20; the second face doubles it."""
        result = _temporal(_RAMP).selection.integrate()["v"]
        assert result.data.tolist() == pytest.approx([20.0, 40.0])

    def test_the_result_is_static(self):
        result = _temporal(_RAMP).selection.integrate()["v"]
        assert not result.has_time, "the axis was consumed"
        assert result.data.shape == (2,), "one value per face"


class TestCalculusHonoursTheSentinel:
    """D3: differentiate / integrate / cumulative_integrate must mask the declared gap.

    Before the fix the sentinel was integrated as a measurement, so face 1 answered
    ``-9997`` instead of a missing marker, declaring ``nodata=None`` so nothing downstream
    could tell. The kernels now mask the gap to ``NaN`` (the documented convention) and the
    gap-free face is unchanged.
    """

    def _gappy(self):
        """Face 0 is clean (1,10,20 over t=0,1,2); face 1's middle step is a -9999 gap."""
        ds = _temporal(np.array([[0.0, 1.0], [10.0, -9999.0], [20.0, 3.0]]))
        ds["v"].nodata = -9999.0
        return ds

    def test_integrate_masks_the_gap(self):
        out = self._gappy().selection.integrate()["v"].data
        assert out[0] == pytest.approx(20.0), "the clean face is unchanged"
        assert np.isnan(out[1]), "the gap is missing, not -9997"

    def test_differentiate_masks_the_gap(self):
        out = self._gappy().selection.differentiate()["v"].data
        assert out[:, 0].tolist() == pytest.approx([10.0, 10.0, 10.0])
        assert np.isnan(out[:, 1]).any(), "the gap no longer differentiates as data"

    def test_cumulative_integrate_masks_the_gap(self):
        out = self._gappy().selection.cumulative_integrate()["v"].data
        assert out[:, 0].tolist() == pytest.approx([0.0, 5.0, 20.0])
        assert np.isnan(out[-1, 1]), (
            "the running total is poisoned past the gap, not -9997"
        )

    def test_the_kernels_do_not_mutate_the_source(self):
        """The in-place NaN mask must copy first, or the live variable buffer corrupts."""
        ds = self._gappy()
        before = np.array(ds["v"].data, copy=True)
        ds.selection.integrate()
        ds.selection.differentiate()
        ds.selection.cumulative_integrate()
        assert np.array_equal(ds["v"].data, before), "the source variable was mutated"

    def test_rank_and_polyfit_are_unchanged(self):
        """The regression fence: the two members that already honoured nodata still do."""
        ds = self._gappy()
        rank = ds.selection.rank()["v"].data
        assert np.isnan(rank[1, 1]), "the gap is still excluded from ranking"
        slopes = ds.selection.polyfit(1)["v"].data
        assert slopes[0, 1] == pytest.approx(1.0), "still fitted over the finite steps"


class TestCumulativeIntegrate:
    """The running integral keeps the axis."""

    def test_it_accumulates_trapezoidally_from_zero(self):
        """0; then (0+10)/2 = 5; then 5 + (10+20)/2 = 20."""
        result = _temporal(_RAMP).selection.cumulative_integrate()["v"].data
        assert result[:, 0].tolist() == pytest.approx([0.0, 5.0, 20.0])
        assert result[:, 1].tolist() == pytest.approx([0.0, 10.0, 40.0])

    def test_the_last_step_equals_the_definite_integral(self):
        """The two must agree, or one of them is wrong."""
        ds = _temporal(_RAMP)
        assert ds.selection.cumulative_integrate()["v"].data[
            -1
        ].tolist() == pytest.approx(ds.selection.integrate()["v"].data.tolist())

    def test_the_shape_is_preserved(self):
        assert (
            _temporal(_RAMP).selection.cumulative_integrate()["v"].data.shape
            == _RAMP.shape
        )


class TestRank:
    """Per-face exceedance ranking."""

    def test_a_rising_series_ranks_in_order_from_one(self):
        assert np.allclose(
            _temporal(_RAMP).selection.rank()["v"].data,
            [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
        )

    def test_ties_share_their_mean_rank(self):
        """Two equal values at ranks 1 and 2 both report 1.5, as the raster version does."""
        values = np.array([[5.0, 1.0], [5.0, 2.0], [9.0, 3.0]])
        ranked = _temporal(values).selection.rank()["v"].data
        assert ranked[:, 0].tolist() == pytest.approx([1.5, 1.5, 3.0])

    def test_it_needs_no_date_coordinate(self):
        """Positional time is enough - which is the point of keeping rank in scope."""
        assert _temporal(_RAMP).time_stamp == [0, 1, 2]
        assert _temporal(_RAMP).selection.rank()["v"].data.shape == _RAMP.shape


class TestCoarsen:
    """Positional block binning - the option resample cannot provide."""

    def test_it_averages_full_blocks(self):
        """mean(0, 10) = 5 and mean(0, 20) = 10."""
        result = _temporal(_RAMP).selection.coarsen(2, boundary="trim")["v"].data
        assert np.allclose(result, [[5.0, 10.0]])

    def test_a_partial_trailing_block_is_dropped_under_trim(self):
        """3 steps with window 2 gives ONE bin, not a second half-full one that would read as
        a dip in the series.

        Renamed and made explicit: dropping the remainder was the DEFAULT until #1816 aligned
        `boundary` with `NetCDFBase.coarsen`, whose default is `"exact"`. The behaviour this
        pins is unchanged, it is just no longer what you get without asking -- `boundary="pad"`
        is the option that keeps the short block.
        """
        assert _temporal(_RAMP).selection.coarsen(2, boundary="trim")[
            "v"
        ].data.shape == (1, 2)

    def test_each_bin_is_stamped_with_its_first_coordinate(self):
        values = np.arange(8.0).reshape(4, 2)
        coarsened = _temporal(
            values, time_values=[10.0, 20.0, 30.0, 40.0]
        ).selection.coarsen(2, boundary="trim")
        assert coarsened.time_stamp == [10.0, 30.0]

    def test_other_reducers(self):
        assert np.allclose(
            _temporal(_RAMP).selection.coarsen(2, "sum", boundary="trim")["v"].data,
            [[10.0, 20.0]],
        )
        assert np.allclose(
            _temporal(_RAMP).selection.coarsen(2, "max", boundary="trim")["v"].data,
            [[10.0, 20.0]],
        )

    def test_it_skips_the_sentinel_instead_of_averaging_it(self):
        """D6: coarsen was the one binning path that averaged -9999 as data.

        mean(1.0, -9999.0) under skipna is 1.0, as MeshDataset.reduce and the cube answer;
        it used to return -4999.0 while still declaring nodata=-9999.0.
        """
        ds = _temporal(np.array([[1.0, 1.0], [-9999.0, 3.0], [2.0, 2.0], [4.0, 4.0]]))
        ds["v"].nodata = -9999.0
        assert ds.selection.coarsen(2, "mean", boundary="trim")["v"].data.tolist() == [
            [1.0, 2.0],
            [3.0, 3.0],
        ]
        assert ds.selection.coarsen(2, "sum", boundary="trim")["v"].data.tolist() == [
            [1.0, 4.0],
            [6.0, 6.0],
        ]
        assert ds.selection.coarsen(2, "min", boundary="trim")["v"].data.tolist() == [
            [1.0, 1.0],
            [2.0, 2.0],
        ]

    def test_coarsen_does_not_mutate_the_source(self):
        """The in-place NaN mask must copy first."""
        ds = _temporal(np.array([[1.0, 1.0], [-9999.0, 3.0], [2.0, 2.0], [4.0, 4.0]]))
        ds["v"].nodata = -9999.0
        before = np.array(ds["v"].data, copy=True)
        ds.selection.coarsen(2, "mean", boundary="trim")
        assert np.array_equal(ds["v"].data, before)
        assert np.allclose(
            _temporal(_RAMP).selection.coarsen(2, "min", boundary="trim")["v"].data,
            [[0.0, 0.0]],
        )

    def test_an_unknown_reducer_is_refused(self):
        subject = _temporal(_RAMP)
        with pytest.raises(ValueError, match="how must be one of"):
            subject.selection.coarsen(2, "geometric-mean", boundary="trim")

    def test_a_window_longer_than_the_axis_is_refused(self):
        """Rather than silently reporting nothing.

        The message changed with the sweep policy (round 2 L12): a sweep now passes a short
        variable through rather than failing the whole call, so this refusal is the one that
        fires when NO variable could be binned - the call would otherwise return the dataset
        unchanged and look like success.
        """
        subject = _temporal(_RAMP)
        with pytest.raises(ValueError, match="would report nothing at all"):
            subject.selection.coarsen(99)

    def test_a_sweep_passes_a_short_variable_through(self):
        """One variable too short for the window must not lose the whole sweep - the choice
        `convert_units` makes for a variable with no units to convert from."""
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={"a": np.zeros((3, 2)), "b": np.ones((1, 2))},
            data_locations={"a": "face", "b": "face"},
        )
        result = ds.selection.coarsen(2, boundary="trim")
        assert result["a"].data.shape[0] == 1, "binned"
        assert result["b"].data.shape[0] == 1, "passed through untouched"

    def test_naming_a_short_variable_still_raises(self):
        """A named variable is a request, not a sweep."""
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={"a": np.zeros((3, 2)), "b": np.ones((1, 2))},
            data_locations={"a": "face", "b": "face"},
        )
        with pytest.raises(ValueError, match="nothing to report"):
            ds.selection.coarsen(2, variable_name="b", boundary="trim")

    def test_a_window_below_one_is_refused(self):
        subject = _temporal(_RAMP)
        with pytest.raises(ValueError, match="at least 1"):
            subject.selection.coarsen(0)

    def test_window_one_is_a_no_op(self):
        assert np.allclose(
            _temporal(_RAMP).selection.coarsen(1, boundary="trim")["v"].data, _RAMP
        )


class TestCoarsenCollapse:
    """D6 dedup: mesh coarsen routes through the shared reduction primitives.

    The second binning kernel ``pyramids.base._timeseries.coarsen_axis`` is deleted and mesh
    coarsen is expressed with ``window_positions`` + ``reduce_groups``. These cases pin the
    behaviour that must stay byte-identical across that collapse — the all-missing-block
    convention, every reducer, the labels, and the warning suppression the old kernel had.
    """

    def test_the_second_binning_kernel_is_gone(self):
        """There must be exactly one coarsen implementation after the collapse."""
        import pyramids.base._timeseries as ts

        assert not hasattr(ts, "coarsen_axis"), "coarsen_axis survived the collapse"
        with pytest.raises(ImportError):
            from pyramids.base._timeseries import coarsen_axis  # noqa: F401

    @pytest.mark.parametrize("how", ["mean", "sum", "min", "max", "median", "std"])
    def test_an_all_missing_block_is_nan_even_with_a_sentinel(self, how):
        """A fully-sentinel block reports NaN for every reducer, as the old kernel did — the
        result still declares its nodata, but the binned value is a gap, not the sentinel.

        Args:
            how: The reducer under test.
        """
        ds = _temporal(
            np.array([[-9999.0, -9999.0], [-9999.0, -9999.0], [2.0, 2.0], [4.0, 4.0]])
        )
        ds["v"].nodata = -9999.0
        out = ds.selection.coarsen(2, how, boundary="trim")["v"]
        assert np.isnan(out.data[0]).all(), f"{how}: the empty block must be missing"
        assert np.isfinite(out.data[1]).all(), f"{how}: the full block must be finite"
        assert out.nodata == -9999.0, "the result still declares its sentinel"

    @pytest.mark.parametrize("how", ["mean", "sum", "min", "max", "median", "std"])
    def test_an_all_missing_block_is_nan_without_a_sentinel(self, how):
        """With nodata ``None`` a NaN block stays NaN — the same gap convention.

        Args:
            how: The reducer under test.
        """
        ds = _temporal(
            np.array([[np.nan, np.nan], [np.nan, np.nan], [2.0, 2.0], [4.0, 4.0]])
        )
        out = ds.selection.coarsen(2, how, boundary="trim")["v"]
        assert np.isnan(out.data[0]).all(), f"{how}: the empty block must be missing"

    def test_median_and_std_over_a_gap(self):
        """The two reducers the happy-path cases do not touch, over a sentinel gap."""
        ds = _temporal(np.array([[1.0, 1.0], [-9999.0, 3.0], [2.0, 2.0], [4.0, 4.0]]))
        ds["v"].nodata = -9999.0
        assert ds.selection.coarsen(2, "median", boundary="trim")[
            "v"
        ].data.tolist() == [
            [1.0, 2.0],
            [3.0, 3.0],
        ]
        assert ds.selection.coarsen(2, "std", boundary="trim")["v"].data.tolist() == [
            [0.0, 1.0],
            [1.0, 1.0],
        ]

    @pytest.mark.parametrize("how", ["mean", "min", "max", "median"])
    def test_no_runtime_warning_leaks_from_an_empty_block(self, how, recwarn):
        """The nan-aware reducers warn on an all-NaN slice; the collapse must keep suppressing
        it, as the old kernel did.

        Args:
            how: The reducer under test.
            recwarn: pytest fixture capturing warnings.
        """
        ds = _temporal(
            np.array([[np.nan, np.nan], [np.nan, np.nan], [1.0, 1.0], [3.0, 3.0]])
        )
        ds.selection.coarsen(2, how, boundary="trim")
        leaked = [
            w
            for w in recwarn
            if "empty slice" in str(w.message) or "All-NaN" in str(w.message)
        ]
        assert not leaked, f"{how} leaked {len(leaked)} warning(s)"

    def test_it_matches_the_shared_reduce_groups_path(self):
        """Parity: the mesh result equals ``reduce_groups`` applied to the same positions, so
        the two really are one implementation."""
        from pyramids.base._reductions import reduce_groups, window_positions

        values = np.array(
            [[1.0, 5.0], [-9999.0, 3.0], [2.0, 8.0], [4.0, 4.0], [6.0, 2.0]]
        )
        ds = _temporal(values)
        ds["v"].nodata = -9999.0
        for how in ("mean", "sum", "min", "max", "median", "std"):
            mesh = ds.selection.coarsen(2, how, boundary="trim")["v"].data
            masked = np.where(values == -9999.0, np.nan, values)
            _resized, positions = window_positions("time", values.shape[0], 2, "trim")
            expected = reduce_groups(masked, 0, positions, how, True, None)
            np.testing.assert_array_equal(np.asarray(mesh), np.asarray(expected))


class TestInterpLike:
    """Putting two runs on a common axis."""

    def test_it_lands_on_the_target_stamps(self):
        """v = 10t at t = 0, 1.5, 4 is 0, 15, 40 (and doubled on face 1)."""
        source = _temporal(np.stack([np.arange(5.0) * 10, np.arange(5.0) * 20], axis=1))
        target = _temporal(np.zeros((3, 2)), time_values=[0.0, 1.5, 4.0])
        result = source.selection.interp_like(target)["v"]
        assert np.allclose(result.data, [[0.0, 0.0], [15.0, 30.0], [40.0, 80.0]])

    def test_the_time_coordinate_becomes_the_targets(self):
        source = _temporal(np.stack([np.arange(5.0) * 10, np.arange(5.0) * 20], axis=1))
        target = _temporal(np.zeros((3, 2)), time_values=[0.0, 1.5, 4.0])
        assert source.selection.interp_like(target).time_stamp == [0.0, 1.5, 4.0]

    def test_it_does_not_extrapolate(self):
        """A stamp beyond the source span is a gap, not an invented value."""
        source = _temporal(np.stack([np.arange(5.0) * 10, np.arange(5.0) * 20], axis=1))
        target = _temporal(np.zeros((2, 2)), time_values=[2.0, 99.0])
        result = source.selection.interp_like(target)["v"].data
        assert result[0].tolist() == pytest.approx([20.0, 40.0]), "inside the span"
        assert np.isnan(result[1]).all(), "outside it - a gap"

    def test_a_different_mesh_is_refused(self):
        source = _temporal(_RAMP)
        other = MeshDataset.from_arrays(
            node_x=np.array([0.0, 5.0, 5.0]),
            node_y=np.array([0.0, 0.0, 5.0]),
            face_node_connectivity=np.array([[0, 1, 2]]),
            data={"v": np.zeros((2, 1))},
            data_locations={"v": "face"},
        )
        with pytest.raises(Exception, match="(?i)mesh|topolog|align"):
            source.selection.interp_like(other)


def _two_variables():
    """A mesh with two temporal variables, to exercise the `variable_name` selection."""
    ds = MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_FACES,
        data={"a": _RAMP.copy(), "b": _RAMP.copy() * 3.0},
        data_locations={"a": "face", "b": "face"},
    )
    return ds


class TestVariableSelection:
    """Naming one variable must leave the others alone.

    Each along-time member documents `variable_name=None` as "every temporal variable", so the
    selective branch is a documented feature in its own right - and one that silently
    transforming the wrong variable would make very hard to notice.
    """

    def test_polyfit_touches_only_the_named_variable(self):
        result = _two_variables().selection.polyfit(1, variable_name="a")
        assert result["a"].data[0].tolist() == pytest.approx([10.0, 20.0]), "fitted"
        assert np.allclose(result["b"].data, _RAMP * 3.0), "untouched"

    def test_differentiate_touches_only_the_named_variable(self):
        result = _two_variables().selection.differentiate(variable_name="a")
        assert np.allclose(result["a"].data, [[10.0, 20.0]] * 3)
        assert np.allclose(result["b"].data, _RAMP * 3.0), "untouched"

    def test_integrate_touches_only_the_named_variable(self):
        result = _two_variables().selection.integrate(variable_name="a")
        assert result["a"].data.tolist() == pytest.approx([20.0, 40.0])
        assert result["b"].has_time, "the other variable keeps its time axis"

    def test_cumulative_integrate_touches_only_the_named_variable(self):
        result = _two_variables().selection.cumulative_integrate(variable_name="a")
        assert result["a"].data[:, 0].tolist() == pytest.approx([0.0, 5.0, 20.0])
        assert np.allclose(result["b"].data, _RAMP * 3.0), "untouched"

    def test_rank_touches_only_the_named_variable(self):
        result = _two_variables().selection.rank(variable_name="a")
        assert np.allclose(result["a"].data, [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        assert np.allclose(result["b"].data, _RAMP * 3.0), "untouched"

    def test_coarsen_touches_only_the_named_variable(self):
        result = _two_variables().selection.coarsen(
            2, variable_name="a", boundary="trim"
        )
        assert result["a"].data.shape == (1, 2), "re-binned"
        assert result["b"].data.shape == (3, 2), "untouched"

    def test_curvefit_touches_only_the_named_variable(self):
        result = _two_variables().selection.curvefit(
            lambda x, m, c: m * x + c, variable_name="a"
        )
        assert result["a"].data.shape == (2, 2), "two parameters"
        assert np.allclose(result["b"].data, _RAMP * 3.0), "untouched"

    def test_both_variables_are_transformed_by_default(self):
        """The default is every temporal variable, which is the other half of the branch."""
        result = _two_variables().selection.differentiate()
        assert np.allclose(result["a"].data, [[10.0, 20.0]] * 3)
        assert np.allclose(result["b"].data, [[30.0, 60.0]] * 3)


def _ragged():
    """Two temporal variables of different lengths, which a mesh file may legitimately hold.

    A per-timestep map variable beside a per-output-interval one is normal D-Flow FM output.
    """
    ds = MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_FACES,
        data={"a": _RAMP.copy(), "b": np.arange(10.0).reshape(5, 2)},
        data_locations={"a": "face", "b": "face"},
    )
    return ds


class TestPerVariableTimeCoordinate:
    """Each variable must be transformed against ITS OWN time coordinate (review H3).

    The coordinate used to come from `self.time_stamp`, which is the FIRST temporal
    variable's - so a dataset holding axes of different lengths either died with a raw numpy
    message naming nothing, or, worse, succeeded while producing an inconsistent coordinate.
    """

    def test_differentiate_handles_ragged_axes(self):
        """Both variables come back, each differentiated over its own number of steps."""
        result = _ragged().selection.differentiate()
        assert result["a"].data.shape == (3, 2)
        assert result["b"].data.shape == (5, 2)

    def test_coarsen_labels_match_the_data_it_produced(self):
        """The silent case: `b` got 2 steps of data but 1 coordinate label, and that
        inconsistent pair then fed the on-disk time-coordinate writer."""
        result = _ragged().selection.coarsen(2, boundary="trim")
        for name in ("a", "b"):
            variable = result[name]
            labels = variable.attributes["time_values"]
            assert len(labels) == variable.data.shape[0], (
                f"{name}: {variable.data.shape[0]} steps but {len(labels)} labels"
            )

    def test_coarsen_bins_each_variable_by_its_own_length(self):
        """3 steps -> 1 full block; 5 steps -> 2 full blocks."""
        result = _ragged().selection.coarsen(2, boundary="trim")
        assert result["a"].data.shape == (1, 2)
        assert result["b"].data.shape == (2, 2)

    def test_integrate_handles_ragged_axes(self):
        result = _ragged().selection.integrate()
        assert result["a"].data.shape == (2,)
        assert result["b"].data.shape == (2,)

    def test_polyfit_handles_ragged_axes(self):
        result = _ragged().selection.polyfit(1)
        assert result["a"].data.shape == (2, 2)
        assert result["b"].data.shape == (2, 2)

    def test_each_variable_uses_its_own_stamps_not_the_first_variables(self):
        """Same step count, different stamps: the dangerous silent case, since nothing about
        the shapes reveals that the wrong coordinate was used.

        `a` is stamped 0, 1, 2 and `b` is stamped 0, 10, 20 over the same values, so `b`'s
        derivative must be a tenth of `a`'s.
        """
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={"a": _RAMP.copy(), "b": _RAMP.copy()},
            data_locations={"a": "face", "b": "face"},
        )
        ds["a"].attributes = {**ds["a"].attributes, "time_values": [0.0, 1.0, 2.0]}
        ds["b"].attributes = {**ds["b"].attributes, "time_values": [0.0, 10.0, 20.0]}
        result = ds.selection.differentiate()
        assert result["a"].data[0].tolist() == pytest.approx([10.0, 20.0])
        assert result["b"].data[0].tolist() == pytest.approx([1.0, 2.0]), (
            "b is stamped ten times wider, so its rate is a tenth"
        )


class TestUnknownVariableNameIsRefused:
    """A typo'd `variable_name` must not look like a successful operation (review M2).

    These members loop the variables and skip the ones whose name does not match, so an
    unknown name matched nothing and the dataset came back unchanged with no error - a typo
    read as a successful fit or conversion. The eleven facade members added alongside them go
    through `_facade_variable` and raise, so the two halves disagreed.
    """

    @pytest.mark.parametrize(
        "call",
        [
            lambda ds: ds.selection.polyfit(1, variable_name="nope"),
            lambda ds: ds.selection.curvefit(
                lambda x, m, c: m * x + c, variable_name="nope"
            ),
            lambda ds: ds.selection.differentiate(variable_name="nope"),
            lambda ds: ds.selection.cumulative_integrate(variable_name="nope"),
            lambda ds: ds.selection.integrate(variable_name="nope"),
            lambda ds: ds.selection.coarsen(2, variable_name="nope", boundary="trim"),
            lambda ds: ds.selection.rank(variable_name="nope"),
            lambda ds: ds.convert_units("celsius", variable_name="nope"),
        ],
        ids=[
            "polyfit",
            "curvefit",
            "differentiate",
            "cumulative_integrate",
            "integrate",
            "coarsen",
            "rank",
            "convert_units",
        ],
    )
    def test_each_member_refuses_an_unknown_name(self, call):
        """Each member refuses the name instead of returning the dataset unchanged.

        Args:
        call: The member invoked with a name the dataset does not have.
        """
        dataset = _two_variables()
        with pytest.raises(KeyError, match="nope"):
            call(dataset)

    def test_the_message_lists_the_names_that_do_exist(self):
        """So the fix is obvious from the error rather than requiring a dir() call."""
        dataset = _two_variables()
        with pytest.raises(KeyError) as info:
            dataset.selection.differentiate(variable_name="nope")
        message = str(info.value)
        assert "'a'" in message
        assert "'b'" in message

    def test_a_known_name_is_unaffected(self):
        result = _two_variables().selection.differentiate(variable_name="a")
        assert np.allclose(result["a"].data, [[10.0, 20.0]] * 3)


class TestIntegrateStaticResult:
    """`integrate` consumes the time axis, so its result must look static (review M10)."""

    @staticmethod
    def _stamped(active=None):
        from pyramids.netcdf.ugrid.dataset import TIME_CALENDAR_ATTR, TIME_UNITS_ATTR

        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={"d": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
            data_locations={"d": "face"},
        )
        ds["d"].dimensions = ("time", "mesh2d_nFaces")
        ds["d"].attributes = {
            **ds["d"].attributes,
            "time_values": [0.0, 1.0, 2.0],
            TIME_UNITS_ATTR: "days since 2000-01-01",
            TIME_CALENDAR_ATTR: "standard",
        }
        if active is not None:
            ds["d"].active = np.asarray(active, dtype=bool)
        return ds

    def test_a_static_active_mask_survives_as_it_does_through_reduce(self):
        """`active=None` force-dropped the mask, while `_static_from`'s own docstring says the
        implicit carry exists so a static mask survives a time reduction. `reduce` keeps it,
        so the two time-collapsing paths disagreed."""
        result = self._stamped(active=[True, False]).selection.integrate()["d"]
        assert result.active is not None, "the static mask was dropped"
        assert result.active.tolist() == [True, False]

    def test_the_stale_calendar_metadata_is_dropped(self):
        """The result has no time axis, so CF time units describe nothing - and the writer
        would re-encode against them."""
        from pyramids.netcdf.ugrid.dataset import TIME_CALENDAR_ATTR, TIME_UNITS_ATTR

        result = self._stamped().selection.integrate()["d"]
        assert not result.has_time
        assert TIME_UNITS_ATTR not in result.attributes
        assert TIME_CALENDAR_ATTR not in result.attributes
        assert "time_values" not in result.attributes

    def test_it_agrees_with_polyfit_which_already_stripped_all_three(self):
        """The two static-producing paths added in this work must declare the same thing."""
        from pyramids.netcdf.ugrid.dataset import TIME_CALENDAR_ATTR, TIME_UNITS_ATTR

        ds = self._stamped()
        for key in ("time_values", TIME_UNITS_ATTR, TIME_CALENDAR_ATTR):
            assert (key in ds.selection.integrate()["d"].attributes) == (
                key in ds.selection.polyfit(1)["d"].attributes
            ), f"integrate and polyfit disagree about {key!r}"

    def test_a_per_step_mask_is_still_dropped(self):
        """A mask with one row per step cannot follow an axis that no longer exists."""
        ds = self._stamped()
        ds["d"].active = np.array(
            [[True, True], [False, False], [True, True]], dtype=bool
        )
        assert ds.selection.integrate()["d"].active is None


class TestRaggedDatasetCannotBeWritten:
    """A dataset whose temporal variables disagree in length must say so (round 2 H2).

    The writer registers ONE `"time"` dimension, sized from the first temporal variable, so a
    ragged dataset cannot be written at all - and said so only through GDAL's internals:

        RuntimeError: arrayStartIdx[0] + (count[0]-1) * arrayStep[0] >= 2

    The round-1 per-variable fix made such a dataset easy to produce (`coarsen` on one named
    variable), and its docstring advertises mixed lengths as legitimate for reading.
    """

    @staticmethod
    def _two_equal():
        return MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={"a": np.zeros((4, 2)), "b": np.ones((4, 2))},
            data_locations={"a": "face", "b": "face"},
        )

    def test_a_selective_coarsen_then_write_is_refused_with_a_clear_message(
        self, tmp_path
    ):
        ragged = self._two_equal().selection.coarsen(
            2, variable_name="a", boundary="trim"
        )
        assert ragged["a"].n_time_steps == 2
        assert ragged["b"].n_time_steps == 4
        destination = str(tmp_path / "ragged.nc")
        with pytest.raises(ValueError, match="(?i)time step|step count|same number"):
            ragged.io.to_file(destination)

    def test_the_message_names_the_variables_and_their_lengths(self, tmp_path):
        ragged = self._two_equal().selection.coarsen(
            2, variable_name="a", boundary="trim"
        )
        destination = str(tmp_path / "ragged2.nc")
        with pytest.raises(ValueError) as info:
            ragged.io.to_file(destination)
        message = str(info.value)
        assert "'a'" in message, message
        assert "'b'" in message, message
        assert "2" in message, message
        assert "4" in message, message

    def test_coarsening_every_variable_writes_fine(self, tmp_path):
        """The ordinary sweep keeps the lengths equal, so it still writes."""
        path = tmp_path / "even.nc"
        self._two_equal().selection.coarsen(2, boundary="trim").io.to_file(str(path))
        assert path.stat().st_size > 0

    def test_a_dataset_with_one_temporal_variable_writes_fine(self, tmp_path):
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={"a": np.zeros((4, 2)), "static": np.array([1.0, 2.0])},
            data_locations={"a": "face", "static": "face"},
        )
        path = tmp_path / "one_temporal.nc"
        ds.selection.coarsen(2, variable_name="a", boundary="trim").io.to_file(
            str(path)
        )
        assert path.stat().st_size > 0, "a static variable must not count as ragged"


class TestUnknownVariableMessageParity:
    """Both halves of the API must say the same thing about the same typo (round 2 M1).

    The round-1 guard's docstring claimed parity with the facade members, and only the
    exception TYPE matched: thirteen facade members raised a bare `KeyError('nope')`, naming
    neither the operation nor the available variables. This pins the wording across both
    halves so a future member cannot quietly join the bare-KeyError group.
    """

    @staticmethod
    def _single():
        return MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={"v": np.array([1.0, 2.0])},
            data_locations={"v": "face"},
        )

    @pytest.mark.parametrize(
        "call",
        [
            lambda ds: ds.selection.polyfit(1, variable_name="nope"),
            lambda ds: ds.selection.differentiate(variable_name="nope"),
            lambda ds: ds.selection.integrate(variable_name="nope"),
            lambda ds: ds.selection.coarsen(2, variable_name="nope", boundary="trim"),
            lambda ds: ds.selection.rank(variable_name="nope"),
            lambda ds: ds.convert_units("celsius", variable_name="nope"),
            lambda ds: ds.terrain.slope(variable_name="nope"),
            lambda ds: ds.terrain.aspect(variable_name="nope"),
            lambda ds: ds.terrain.hillshade(variable_name="nope"),
            lambda ds: ds.analysis.focal_mean(variable_name="nope"),
            lambda ds: ds.analysis.focal_std(variable_name="nope"),
            lambda ds: ds.analysis.focal_apply(np.median, variable_name="nope"),
            lambda ds: ds.analysis.get_histogram(variable_name="nope"),
            lambda ds: ds.vector.cluster(1, 2, variable_name="nope"),
            lambda ds: ds.analysis.footprint(variable_name="nope"),
            lambda ds: ds.analysis.where(np.array([True, True]), variable_name="nope"),
            lambda ds: ds.analysis.apply(np.abs, variable_name="nope"),
            lambda ds: ds.glyph.to_image(variable_name="nope"),
            lambda ds: ds.glyph.animate(variable_name="nope"),
        ],
        ids=[
            "polyfit",
            "differentiate",
            "integrate",
            "coarsen",
            "rank",
            "convert_units",
            "slope",
            "aspect",
            "hillshade",
            "focal_mean",
            "focal_std",
            "focal_apply",
            "get_histogram",
            "cluster",
            "footprint",
            "where",
            "apply",
            "to_image",
            "animate",
        ],
    )
    def test_every_member_names_the_operation_and_the_alternatives(self, call):
        """Both halves of the API name the operation and list the real variables.

        Args:
        call: The member invoked with a name the dataset does not have.
        """
        dataset = self._single()
        with pytest.raises(KeyError) as info:
            call(dataset)
        message = str(info.value)
        assert "is not a data variable" in message, message
        assert "['v']" in message, f"the available names are not listed: {message}"


class TestDerivedResultsDeclareNoSourceSentinel:
    """A derived quantity must not inherit the input's sentinel (round 2 M2).

    `cluster` was fixed in round 1 on the stated ground that "a sentinel that IS representable
    but describes the input, not the answer" must not be carried onto a different quantity.
    The along-time members build their results without going through `_rewrap` and kept it -
    `rank` most visibly, writing NaN for the gaps while still declaring `_FillValue = -9999`,
    so `to_file` stamped a marker the data does not use.
    """

    @staticmethod
    def _with_sentinel():
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={"d": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
            data_locations={"d": "face"},
        )
        ds["d"].nodata = -9999.0
        return ds

    @pytest.mark.parametrize(
        "call",
        [
            lambda ds: ds.selection.polyfit(1),
            lambda ds: ds.selection.curvefit(lambda x, m, c: m * x + c),
            lambda ds: ds.selection.rank(),
            lambda ds: ds.selection.differentiate(),
            lambda ds: ds.selection.cumulative_integrate(),
            lambda ds: ds.selection.integrate(),
        ],
        ids=["polyfit", "curvefit", "rank", "differentiate", "cumulative", "integrate"],
    )
    def test_the_result_declares_no_nodata(self, call):
        """A derived quantity declares no sentinel of its own.

        Args:
        call: The member whose result is a different quantity from its input.
        """
        result = call(self._with_sentinel())["d"]
        assert result.nodata is None, f"carried the source sentinel: {result.nodata}"

    def test_the_source_is_untouched(self):
        ds = self._with_sentinel()
        ds.selection.rank()
        assert ds["d"].nodata == -9999.0

    def test_convert_units_keeps_the_sentinel(self):
        """The legitimate exception: the values stay the same quantity, just rescaled, and
        the sentinel is deliberately preserved there."""
        ds = self._with_sentinel()
        ds["d"].units = "K"
        assert ds.convert_units("celsius")["d"].nodata == -9999.0


class TestStaticMaskSurvivesInterpolation:
    """A static element mask is unaffected by re-stamping the axis (round 2 M3).

    Round 1 changed `integrate` from `active=None` to the implicit carry, and gave `coarsen`
    the same treatment, on the ground that a static mask describes the elements rather than
    the steps. The two interpolation members were left dropping it.
    """

    @staticmethod
    def _masked():
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_FACES,
            data={"d": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
            data_locations={"d": "face"},
        )
        ds["d"].active = np.array([True, False], dtype=bool)
        return ds

    def test_interp_like_keeps_a_static_mask(self):
        ds = self._masked()
        assert ds.selection.interp_like(ds)["d"].active is not None
        assert ds.selection.interp_like(ds)["d"].active.tolist() == [True, False]

    def test_it_agrees_with_integrate_and_coarsen(self):
        """All three time-axis members must treat a static mask the same way."""
        ds = self._masked()
        for result in (
            ds.selection.interp_like(ds),
            ds.selection.integrate(),
            ds.selection.coarsen(2, boundary="trim"),
        ):
            assert result["d"].active is not None, "a static mask was dropped"

    def test_a_per_step_mask_is_still_dropped_by_interp_like(self):
        """It cannot follow an axis that was re-stamped to a different length."""
        ds = self._masked()
        ds["d"].active = np.array(
            [[True, True], [False, False], [True, True]], dtype=bool
        )
        assert ds.selection.interp_like(ds)["d"].active is None


# A strictly increasing 5-step ramp per face: 2*t on face 0, 3*t on face 1. Five steps so the
# Mann-Kendall test has enough points to reach significance (the kernel NaNs a <4-step series).
_RAMP5 = np.array([[0.0, 0.0], [2.0, 3.0], [4.0, 6.0], [6.0, 9.0], [8.0, 12.0]])


class TestMannKendall:
    """Per-face Mann-Kendall trend test with Sen's slope (#1712)."""

    def test_increasing_face_is_a_significant_up_trend(self):
        """A strictly increasing face has tau 1, direction +1 and a positive Sen slope.

        Test scenario:
            Face 0 rises 0,2,4,6,8 over five steps; the `statistic` axis is
            [tau, p_value, direction, sens_slope].
        """
        mk = _temporal(_RAMP5, time_values=[0.0, 1.0, 2.0, 3.0, 4.0]).selection
        fitted = mk.mann_kendall()["v"]
        assert "statistic" in fitted.dimensions, fitted.dimensions
        assert fitted.data.shape == (4, 2), "4 statistics, 2 faces"
        assert not fitted.has_time, "a trend test is no longer a time series"
        tau, _p, direction, sens = fitted.data[:, 0]
        assert tau == pytest.approx(1.0), f"tau 1, got {tau}"
        assert direction == 1.0, f"direction +1, got {direction}"
        assert sens == pytest.approx(2.0), f"Sen slope 2/step, got {sens}"


class TestHarmonic:
    """Per-face harmonic decomposition (#1712)."""

    def test_recovers_unit_amplitude(self):
        """A pure cosine of period 12 recovers amplitude 1 on its first harmonic."""
        wave = np.cos(2 * np.pi * np.arange(12) / 12.0)
        values = np.stack([wave, wave], axis=1)  # (12, 2)
        fitted = _temporal(values).selection.harmonic(n_harmonics=1, period=12.0)["v"]
        assert "harmonic" in fitted.dimensions, fitted.dimensions
        assert fitted.data.shape == (3, 2), "2K+1 == 3 bands, 2 faces"
        assert fitted.data[0, 0] == pytest.approx(1.0), "amp_1 == 1"


class TestAnomaly:
    """Per-face climatology departure, keeping the time axis (#1712)."""

    def test_two_identical_years_give_zero_anomaly(self):
        """Each month equals its own climatology, so every anomaly is 0 and length is kept.

        Test scenario:
            24 monthly steps whose value is the calendar month, identical across the two years.
        """
        months = np.array([float(i % 12) for i in range(24)])
        values = np.stack([months, months], axis=1)  # (24, 2)
        stamps = list(pd.date_range("2000-01-01", periods=24, freq="MS"))
        out = _temporal(values, time_values=stamps).selection.anomaly(
            climatology="month", z=False
        )["v"]
        assert out.data.shape == (24, 2), "time axis kept"
        assert out.has_time, "an anomaly stays a time series"
        assert np.allclose(out.data, 0.0), (
            f"identical years -> zero, got {out.data[:, 0]}"
        )


class TestAnomalyRefusesPositionalAxis:
    """Mesh `anomaly` must refuse a positional (unstamped) axis (review R2 M1)."""

    def test_unstamped_mesh_raises(self):
        """Without decoded datetime stamps the calendar grouping is meaningless, so it raises."""
        mesh = _temporal(_RAMP5)
        with pytest.raises(ValueError, match="numeric / positional"):
            mesh.selection.anomaly(climatology="month")
